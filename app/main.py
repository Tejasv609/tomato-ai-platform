"""Tomato AI Platform — gateway + control plane (FastAPI).

Hot path (POST /v1/chat/completions), in order:
  auth (per-team API key) -> RPM check -> budget check -> blocked-topics
  -> PII redaction -> prompt-registry render -> semantic-cache lookup
  -> policy routing with retry/fallback/circuit-breaker -> provider call
  -> JSON-schema validation (+ one repair retry) -> usage accounting
  -> async trace emit -> response.
Everything after "usage accounting" is off the critical path: traces are
enqueued, never written synchronously by the request handler.
"""
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from . import ab as ab_mod
from . import agent as agent_mod
from . import budgets, dashboard, guardrails, prompts as prompt_mod, shadow as shadow_mod, store
from .cache import SemanticCache
from .config import MODEL_META, settings
from .providers import ProviderError, available_provider_names, build_providers
from .routing import Router
from .traces import TraceQueue


def err(status: int, message: str, code: str, etype: str = "invalid_request_error"):
    return JSONResponse(status_code=status, content={
        "error": {"message": message, "type": etype, "code": code}})


def create_app() -> FastAPI:
    store.init_db()
    providers = build_providers()
    router = Router(providers)
    cache = SemanticCache()
    limiter = budgets.RateLimiter()
    trace_queue = TraceQueue()
    shadow_manager = shadow_mod.ShadowManager(providers)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(trace_queue.run_worker())
        yield
        task.cancel()

    app = FastAPI(title="Tomato AI Platform", lifespan=lifespan)
    app.state.providers = providers
    app.state.router = router
    app.state.cache = cache
    app.state.trace_queue = trace_queue
    app.state.shadow = shadow_manager

    # -- helpers ------------------------------------------------------------
    def authenticate(request: Request):
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            return None, None
        key = auth[7:].strip()
        s = store.session()
        try:
            row = s.get(store.ApiKey, key)
            if not row:
                return None, None
            team = s.get(store.Team, row.team_id)
            return row, team
        finally:
            s.close()

    async def emit_trace(**kw):
        await trace_queue.emit(kw)
        try:  # keep traces flowing even without the separate worker process
            asyncio.get_running_loop().create_task(trace_queue.drain_once())
        except RuntimeError:
            pass

    def chaos_provider(request: Request):
        h = request.headers.get("x-tomato-chaos", "")
        if h.startswith("fail-provider="):
            return h.split("=", 1)[1].strip()
        return None

    def completion_body(model, result, usage_cost=None):
        msg = {"role": "assistant", "content": result.get("content")}
        if result.get("tool_calls"):
            msg["tool_calls"] = result["tool_calls"]
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex[:16],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": msg,
                         "finish_reason": result.get("finish_reason", "stop")}],
            "usage": result.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0},
        }

    # -- gateway ------------------------------------------------------------
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        started = time.monotonic()
        key_row, team = authenticate(request)
        if team is None:
            return err(401, "Invalid or missing API key", "invalid_api_key",
                       "authentication_error")
        body = await request.json()
        messages = body.get("messages") or []
        model_req = body.get("model") or "auto"
        tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        temperature = body.get("temperature")
        response_format = body.get("response_format")
        stream = bool(body.get("stream"))
        chaos = chaos_provider(request)

        async def trace(status, provider=None, model=None, usage=None,
                        cache_hit=False, fallback=False, preview=""):
            await emit_trace(
                team_id=team.id, route="/v1/chat/completions", provider=provider,
                model=model,
                prompt_tokens=int((usage or {}).get("prompt_tokens", 0)),
                completion_tokens=int((usage or {}).get("completion_tokens", 0)),
                cost_inr=budgets.cost_inr(model or "", int((usage or {}).get("prompt_tokens", 0)),
                                          int((usage or {}).get("completion_tokens", 0)))
                if model and not cache_hit else 0.0,
                latency_ms=(time.monotonic() - started) * 1000,
                cache_hit=cache_hit, fallback_used=fallback, status=status,
                redacted_preview=preview[:200])

        # Rate limit (per key) then budget (per team): both fail fast, 429.
        if not limiter.allow(key_row.key, key_row.rpm):
            await trace("rate_limited")
            return err(429, "Rate limit exceeded: requests per minute", "rate_limit_exceeded",
                       "rate_limit_error")
        exceeded = budgets.budget_exceeded(team)
        if exceeded:
            await trace("budget_exceeded")
            return err(429, exceeded, "budget_exceeded", "rate_limit_error")

        # Prompt registry render (promote-without-deploy: reads active pointer).
        prompt_ref = body.get("prompt_ref")
        if prompt_ref:
            got = prompt_mod.get_template(prompt_ref.get("name", ""),
                                          prompt_ref.get("version"))
            if got:
                template, _v = got
                rendered = prompt_mod.render(template, prompt_ref.get("variables") or {})
                messages = [{"role": "system", "content": rendered}] + messages

        # Guardrails: blocked topics on raw text, then redact before provider.
        topic = guardrails.check_blocked_topics(messages, team.blocked_topics or [])
        if topic:
            await trace("blocked", preview=guardrails.redact_text(
                " ".join(m.get("content", "") for m in messages if isinstance(m.get("content"), str))))
            return err(400, f"Request blocked by policy: topic '{topic}'", "policy_violation",
                       "content_policy_error")
        safe_messages = guardrails.redact_messages(messages)
        preview = guardrails.redact_text(" ".join(
            m.get("content", "") for m in messages
            if m.get("role") == "user" and isinstance(m.get("content"), str)))
        prompt_text = "\n".join(m.get("content", "") for m in safe_messages
                                if isinstance(m.get("content"), str))

        # A/B routing (bonus): unpinned, non-streaming requests only. An
        # active experiment bypasses the cache so one arm never serves
        # the other arm's cached answer.
        ab_decision = None
        effective_model = model_req
        if not stream and model_req not in MODEL_META:
            ab_decision = ab_mod.decide(team.id, prompt_text)
            if ab_decision:
                effective_model = ab_decision[1]

        # Semantic cache (non-streaming, low-temperature / opted-in only).
        cacheable = SemanticCache.cacheable(
            temperature=temperature, tools=tools, stream=stream,
            opt_in=request.headers.get("x-tomato-cache", "") == "allow")
        if ab_decision:
            cacheable = False
        if cacheable:
            hit = await cache.lookup(team.id, prompt_text)
            if hit is not None:
                budgets.record_usage(team.id, key_row.key, hit.get("_provider"),
                                     hit.get("_model"), hit.get("usage"), cache_hit=True)
                await trace("ok", provider=hit.get("_provider"), model=hit.get("_model"),
                            usage=hit.get("usage"), cache_hit=True, preview=preview)
                return JSONResponse(content={k: v for k, v in hit.items()
                                             if not k.startswith("_")})

        async def call_provider(provider, model, msgs=safe_messages):
            return await provider.complete(messages=msgs, model=model, tools=tools,
                                           temperature=temperature,
                                           response_format=response_format,
                                           tool_choice=tool_choice)

        if stream:
            return await _stream_response(
                router=router, team=team, key_row=key_row, model_req=model_req,
                chaos=chaos, safe_messages=safe_messages, tools=tools,
                tool_choice=tool_choice,
                temperature=temperature, response_format=response_format,
                started=started, trace=trace, preview=preview)

        try:
            result, pname, model, fallback = await router.execute(
                policy=team.policy, requested_model=effective_model, chaos_fail=chaos,
                call=call_provider)
        except ProviderError as e:
            if ab_decision:
                ab_mod.record_event(team.id, ab_decision[0], effective_model,
                                    (time.monotonic() - started) * 1000, 0.0,
                                    error=True)
            await trace("error", preview=preview)
            return err(502, f"All providers failed: {e.message}", "provider_error",
                       "api_error")

        # JSON-schema validation with exactly one automatic repair retry.
        ok, info = guardrails.validate_json_schema(result.get("content"), response_format)
        if not ok:
            repair = guardrails.repair_messages(safe_messages, result.get("content") or "",
                                                str(info), response_format)
            try:
                result2, pname, model, fb2 = await router.execute(
                    policy=team.policy, requested_model=model, chaos_fail=chaos,
                    call=lambda p, m: p.complete(messages=repair, model=m, tools=tools,
                                                 temperature=temperature,
                                                 response_format=response_format,
                                                 tool_choice=tool_choice))
                fallback = fallback or fb2
                ok2, info2 = guardrails.validate_json_schema(result2.get("content"),
                                                             response_format)
                if not ok2:
                    await trace("error", provider=pname, model=model,
                                usage=result2.get("usage"), fallback=fallback, preview=preview)
                    return err(502, f"Output failed schema validation after repair: {info2}",
                               "schema_validation_failed", "api_error")
                result = result2
            except ProviderError as e:
                await trace("error", preview=preview)
                return err(502, f"Schema repair call failed: {e.message}", "provider_error",
                           "api_error")

        usage = result.get("usage") or {}
        budgets.record_usage(team.id, key_row.key, pname, model, usage)
        await trace("ok", provider=pname, model=model, usage=usage,
                    fallback=fallback, preview=preview)
        if ab_decision:
            ab_mod.record_event(
                team.id, ab_decision[0], model,
                (time.monotonic() - started) * 1000,
                budgets.cost_inr(model, int(usage.get("prompt_tokens", 0)),
                                 int(usage.get("completion_tokens", 0))))
        # G3 shadow: fire-and-forget, off the hot path. The response below
        # never awaits it; shadow spend never touches team budgets.
        if isinstance(result.get("content"), str) and not result.get("tool_calls"):
            shadow_manager.maybe_schedule(
                team_id=team.id, safe_messages=safe_messages,
                primary_provider=pname, primary_model=model,
                primary_result=result,
                primary_latency_ms=(time.monotonic() - started) * 1000,
                preview=preview)
        body_out = completion_body(model, result)
        if cacheable:
            await cache.store(team.id, prompt_text,
                              {**body_out, "_provider": pname, "_model": model})
        return JSONResponse(content=body_out)

    async def _stream_response(*, router, team, key_row, model_req, chaos,
                               safe_messages, tools, tool_choice, temperature,
                               response_format, started, trace, preview):
        """Streaming with fallback: a leg is only committed once its first
        chunk arrives; provider errors before that fall through to the
        next candidate (this is what keeps chaos-on streams alive)."""
        legs = router.candidates(team.policy, model_req)

        async def gen():
            last_err = None
            for idx, (pname, model) in enumerate(legs):
                breaker = router.breakers[pname]
                if chaos == pname:
                    breaker.on_failure()
                    last_err = ProviderError(503, f"chaos: {pname} forced to fail")
                    continue
                if not breaker.allow():
                    last_err = ProviderError(503, f"circuit open for {pname}")
                    continue
                try:
                    agen = router.providers[pname].stream(
                        messages=safe_messages, model=model, tools=tools,
                        temperature=temperature, response_format=response_format,
                        tool_choice=tool_choice)
                    first = await agen.__anext__()
                except ProviderError as e:
                    breaker.on_failure()
                    last_err = e
                    continue
                except StopAsyncIteration:
                    breaker.on_failure()
                    continue
                # Committed to this leg.
                breaker.on_success()
                usage = {}
                chunk_id = "chatcmpl-" + uuid.uuid4().hex[:16]

                def sse(delta, finish, usage=None):
                    payload = {"id": chunk_id, "object": "chat.completion.chunk",
                               "created": int(time.time()), "model": model,
                               "choices": [{"index": 0, "delta": delta,
                                            "finish_reason": finish}]}
                    if usage:
                        payload["usage"] = usage
                    return f"data: {json.dumps(payload)}\n\n"

                yield sse(first.get("delta", {}), first.get("finish_reason"))
                async for chunk in agen:
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    yield sse(chunk.get("delta", {}), chunk.get("finish_reason"),
                              usage if chunk.get("finish_reason") else None)
                yield "data: [DONE]\n\n"
                budgets.record_usage(team.id, key_row.key, pname, model, usage)
                await trace("ok", provider=pname, model=model, usage=usage,
                            fallback=idx > 0, preview=preview)
                return
            await trace("error", preview=preview)
            yield f"data: {json.dumps({'error': {'message': str(last_err), 'code': 'provider_error'}})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    # -- eval test hooks (exact contract; env-flagged) -----------------------
    @app.post("/api/eval/team")
    async def eval_team(request: Request):
        if not settings.enable_eval_hooks:
            return err(404, "Not found", "not_found")
        body = await request.json() if (await request.body()) else {}
        team, key = _create_team(name="eval-team", policy="cheapest",
                                 budget_inr=float(body.get("budget_inr", 100000)),
                                 rpm=int(body.get("rpm", 600)),
                                 blocked_topics=body.get("blocked_topics") or [])
        return {"api_key": key}

    @app.get("/api/eval/providers")
    async def eval_providers():
        if not settings.enable_eval_hooks:
            return err(404, "Not found", "not_found")
        return {"providers": available_provider_names(providers)}

    # -- control plane --------------------------------------------------------
    def _create_team(name, policy, budget_inr, rpm, blocked_topics):
        s = store.session()
        try:
            team = store.Team(id=store.new_team_id(), name=name, policy=policy,
                              budget_inr=budget_inr, blocked_topics=blocked_topics)
            key = store.new_api_key()
            s.add(team)
            s.add(store.ApiKey(key=key, team_id=team.id, rpm=rpm))
            s.commit()
            return team, key
        finally:
            s.close()

    @app.post("/api/teams")
    async def create_team_api(request: Request):
        body = await request.json()
        team, key = _create_team(
            name=body.get("name", "team"), policy=body.get("policy", "cheapest"),
            budget_inr=float(body.get("budget_inr", 100000)),
            rpm=int(body.get("rpm", 600)),
            blocked_topics=body.get("blocked_topics") or [])
        return {"team_id": team.id, "api_key": key}

    @app.post("/admin/teams")
    async def create_team_form(name: str = Form(...), policy: str = Form("cheapest"),
                               budget_inr: float = Form(100000), rpm: int = Form(600)):
        team, key = _create_team(name, policy, budget_inr, rpm, [])
        return HTMLResponse(f"<p>Team {team.name} created. API key: <code>{key}</code></p>"
                            f"<p><a href='/dashboard'>Back to dashboard</a></p>")

    @app.get("/api/teams")
    async def list_teams():
        s = store.session()
        try:
            return [{"id": t.id, "name": t.name, "policy": t.policy,
                     "budget_inr": t.budget_inr,
                     "spend_inr": budgets.team_spend_inr(t.id),
                     "blocked_topics": t.blocked_topics}
                    for t in s.query(store.Team).all()]
        finally:
            s.close()

    @app.get("/api/metrics")
    async def metrics_api():
        return dashboard.metrics(cache)

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard_page():
        await trace_queue.drain_once()
        return dashboard.render_dashboard(cache)

    # -- G3 shadow traffic ------------------------------------------------------
    @app.post("/api/shadow/config")
    async def set_shadow_config(request: Request):
        key_row, team = authenticate(request)
        if team is None:
            return err(401, "Invalid or missing API key", "invalid_api_key",
                       "authentication_error")
        body = await request.json()
        try:
            cfg = shadow_mod.set_config(
                team.id, body["candidate_model"],
                float(body.get("sample_rate", 0.1)),
                bool(body.get("enabled", True)))
        except (KeyError, ValueError) as e:
            return err(400, str(e), "invalid_shadow_config")
        return cfg

    @app.get("/api/shadow/config")
    async def get_shadow_config(request: Request):
        key_row, team = authenticate(request)
        if team is None:
            return err(401, "Invalid or missing API key", "invalid_api_key",
                       "authentication_error")
        return shadow_mod.get_config(team.id) or {"enabled": False}

    @app.get("/api/shadow/report")
    async def shadow_report(request: Request):
        rep = shadow_mod.report(request.query_params.get("team_id"))
        if request.query_params.get("format") == "markdown":
            from fastapi.responses import PlainTextResponse
            return PlainTextResponse(shadow_mod.report_markdown(rep),
                                     media_type="text/markdown")
        return rep

    # -- A/B routing --------------------------------------------------------------
    @app.post("/api/ab/config")
    async def set_ab_config(request: Request):
        key_row, team = authenticate(request)
        if team is None:
            return err(401, "Invalid or missing API key", "invalid_api_key",
                       "authentication_error")
        body = await request.json()
        try:
            cfg = ab_mod.set_config(
                team.id, body["model_a"], body["model_b"],
                float(body.get("weight_a", 0.5)),
                bool(body.get("enabled", True)))
        except (KeyError, ValueError) as e:
            return err(400, str(e), "invalid_ab_config")
        return cfg

    @app.get("/api/ab/report")
    async def ab_report(request: Request):
        return ab_mod.report(request.query_params.get("team_id"))

    # -- prompt registry + evals ---------------------------------------------
    @app.post("/api/prompts")
    async def create_prompt(request: Request):
        body = await request.json()
        v = prompt_mod.create_or_version(body["name"], body["template"])
        return {"name": body["name"], "version": v}

    @app.post("/api/prompts/{name}/promote")
    async def promote_prompt(name: str, request: Request):
        body = await request.json()
        ok = prompt_mod.promote(name, int(body["version"]))
        if not ok:
            return err(404, "Prompt or version not found", "not_found")
        return {"name": name, "active_version": int(body["version"])}

    @app.post("/api/prompts/{name}/render")
    async def render_prompt(name: str, request: Request):
        body = await request.json()
        got = prompt_mod.get_template(name, body.get("version"))
        if not got:
            return err(404, "Prompt not found", "not_found")
        template, version = got
        return {"name": name, "version": version,
                "rendered": prompt_mod.render(template, body.get("variables") or {})}

    @app.post("/api/evals/datasets")
    async def create_dataset(request: Request):
        body = await request.json()
        prompt_mod.save_dataset(body["name"], body["items"])
        return {"name": body["name"], "items": len(body["items"])}

    @app.post("/api/evals/run")
    async def run_eval_api(request: Request):
        body = await request.json()
        report = await prompt_mod.run_eval(
            router=router, prompt_name=body["prompt"],
            versions=body.get("versions", [1, 2]),
            models=body.get("models", ["tomato-mock-1", "tomato-mock-2"]),
            dataset_name=body["dataset"])
        report["markdown"] = prompt_mod.report_markdown(report)
        return report

    # -- reference agent -------------------------------------------------------
    @app.post("/api/agent/refund")
    async def refund_agent(request: Request):
        body = await request.json()
        key_row, team = authenticate(request)
        if team is None:
            return err(401, "Invalid or missing API key", "invalid_api_key",
                       "authentication_error")

        async def gateway_call(payload):
            # Goes through the real gateway handler: auth, guardrails,
            # budgets, routing and tracing all apply to agent traffic.
            import httpx
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport,
                                         base_url="http://tomato") as c:
                r = await c.post("/v1/chat/completions", json=payload,
                                 headers={"Authorization": f"Bearer {key_row.key}"})
                r.raise_for_status()
                return r.json()

        result = await agent_mod.run_refund_agent(
            gateway_call=gateway_call, order_id=body.get("order_id", "ORD-1001"),
            reason=body.get("reason", "Customer requested a refund"),
            model=body.get("model", "auto"))
        await trace_queue.drain_once()
        return result

    @app.get("/")
    async def root(request: Request):
        if "text/html" in request.headers.get("accept", ""):
            return HTMLResponse(
                "<!doctype html><html><head><title>Tomato AI Platform</title>"
                "<style>body{font-family:system-ui,sans-serif;max-width:720px;"
                "margin:48px auto;padding:0 20px;line-height:1.55}"
                "a{color:#c0392b}</style></head><body>"
                "<h1>Tomato AI Platform</h1>"
                "<p>The OpenAI-compatible LLM gateway 40 teams ship on: policy "
                "routing across Groq and Gemini with fallbacks, retries and a "
                "circuit breaker, per-team budgets and rate limits, a per-team "
                "semantic cache, PII guardrails (incl. Hindi), a prompt registry "
                "with evals, async tracing, shadow traffic, A/B routing, an MCP "
                "server, and a refund-resolution agent running through the "
                "gateway.</p><ul>"
                "<li><a href='/dashboard'>Admin dashboard</a> — p50/p95 latency, "
                "error rate, spend by team, traces</li>"
                "<li><a href='/docs'>API docs</a> — POST /v1/chat/completions, "
                "eval hooks, prompt registry, agent</li>"
                "<li><a href='/healthz'>Health</a></li></ul>"
                "<p>Test access: <code>POST /api/eval/team</code> returns an API "
                "key; <code>GET /api/eval/providers</code> lists providers.</p>"
                "</body></html>")
        return {"service": "Tomato AI Platform",
                "description": "OpenAI-compatible LLM gateway: routing, fallbacks, "
                               "budgets, semantic cache, guardrails, prompt registry, "
                               "evals, tracing, refund agent.",
                "docs": "/docs", "dashboard": "/dashboard", "health": "/healthz",
                "chat_completions": "POST /v1/chat/completions",
                "providers": available_provider_names(providers)}

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "providers": available_provider_names(providers),
                "eval_hooks": settings.enable_eval_hooks}

    return app


app = create_app()
