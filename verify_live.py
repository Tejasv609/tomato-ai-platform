#!/usr/bin/env python3
"""Live verification: mimics AccioJob's automated tests against a running
Tomato gateway (local uvicorn or the deployed URL).

Usage:
    python verify_live.py [base_url]        # default http://localhost:8000

Prints PASS/FAIL per check with a summary; exits non-zero on any failure.
Stdlib only (urllib) so it runs anywhere, including a fresh clone.
Requires the target to run with ENABLE_EVAL_HOOKS=1.
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")

RESULTS = []


def record(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def req(method, path, body=None, key=None, headers=None, timeout=60):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        r.add_header("Content-Type", "application/json")
    if key:
        r.add_header("Authorization", f"Bearer {key}")
    for k, v in (headers or {}).items():
        r.add_header(k, v)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return 0, f"request error: {e}"


def jreq(method, path, body=None, key=None, headers=None, timeout=60):
    status, text = req(method, path, body, key, headers, timeout)
    try:
        return status, json.loads(text)
    except json.JSONDecodeError:
        return status, {}


def make_team(**kw):
    status, data = jreq("POST", "/api/eval/team", kw or {"rpm": 600})
    assert status == 200 and data.get("api_key"), f"eval/team -> {status} {data}"
    return data["api_key"]


def chat(key, **kw):
    body = {"model": "auto", "messages": [{"role": "user", "content": "hello tomato"}]}
    body.update(kw)
    return jreq("POST", "/v1/chat/completions", body, key=key)


def main():
    print(f"Verifying Tomato gateway at {BASE}\n")

    # 1. Health + eval hooks -------------------------------------------------
    status, data = jreq("GET", "/healthz")
    record("healthz", status == 200 and data.get("status") == "ok", f"status={status}")
    if status != 200:
        print("\nGateway unreachable — aborting.")
        return 1

    status, data = jreq("GET", "/api/eval/providers")
    providers = data.get("providers") or []
    record("GET /api/eval/providers", status == 200 and len(providers) > 0,
           f"providers={providers}")
    has_mock = "mock" in providers

    try:
        key = make_team()
        record("POST /api/eval/team", True, "api_key issued")
    except AssertionError as e:
        record("POST /api/eval/team", False, str(e))
        print("\nCannot continue without a team key.")
        return 1

    # 2. Basic completion + model=auto --------------------------------------
    status, data = chat(key)
    ok = (status == 200 and data.get("object") == "chat.completion"
          and bool(data.get("choices", [{}])[0].get("message", {}).get("content"))
          and data.get("usage", {}).get("prompt_tokens", 0) > 0)
    record("chat completion shape (model=auto)", ok, f"status={status} model={data.get('model')}")

    status, _ = jreq("POST", "/v1/chat/completions",
                     {"model": "auto", "messages": []})
    record("auth required (401 without key)", status == 401, f"status={status}")

    # 3. Streaming SSE --------------------------------------------------------
    body = {"model": "auto", "stream": True,
            "messages": [{"role": "user", "content": "stream please"}]}
    status, text = req("POST", "/v1/chat/completions", body, key=key)
    record("streaming SSE shape",
           status == 200 and "chat.completion.chunk" in text and text.strip().endswith("[DONE]"),
           f"status={status}")

    # 4. Tool-call passthrough --------------------------------------------------
    tools = [{"type": "function", "function": {
        "name": "lookup_order", "description": "Look up an order by id",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]}}}]
    status, data = chat(key, tools=tools,
                        tool_choice={"type": "function", "function": {"name": "lookup_order"}},
                        messages=[{"role": "user", "content": "Use lookup_order for order ORD-1001"}])
    msg = (data.get("choices") or [{}])[0].get("message", {})
    tcs = msg.get("tool_calls") or []
    ok = status == 200 and tcs and tcs[0].get("function", {}).get("name") == "lookup_order"
    if ok:
        try:
            args = json.loads(tcs[0]["function"]["arguments"])
            ok = args.get("order_id") == "ORD-1001"
        except Exception:
            ok = False
    record("tool-call passthrough", ok, f"status={status} tool_calls={len(tcs)}")

    # 5. Chaos fallback -----------------------------------------------------------
    chaos_target = "mock" if has_mock else (providers[0] if providers else "mock")
    body = {"model": "tomato-mock-1" if has_mock else "auto",
            "messages": [{"role": "user", "content": "chaos probe"}]}
    status, data = jreq("POST", "/v1/chat/completions", body, key=key,
                        headers={"X-Tomato-Chaos": f"fail-provider={chaos_target}"})
    record("X-Tomato-Chaos fallback still succeeds", status == 200,
           f"status={status} model={data.get('model')}")

    # 6. Budget 429 ------------------------------------------------------------------
    bkey = make_team(budget_inr=0.0000001)
    codes = [chat(bkey)[0] for _ in range(3)]
    record("budget exceeded -> 429", 429 in codes, f"codes={codes}")

    # 7. RPM 429 -----------------------------------------------------------------------
    rkey = make_team(rpm=2)
    codes = [chat(rkey)[0] for _ in range(3)]
    record("RPM exceeded -> 429", codes[:2] == [200, 200] and codes[2] == 429,
           f"codes={codes}")

    # 8. PII redaction (English + Hindi) -------------------------------------------------
    pii = ("Call +91 9876543210, mail tejasv.test@example.com, "
           "Aadhaar 1234 5678 9012, PAN ABCDE1234F")
    status, data = chat(key, messages=[{"role": "user", "content": pii}])
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    _, metrics = jreq("GET", "/api/metrics")
    previews = " ".join(t.get("preview", "") for t in metrics.get("recent_traces", []))
    raws = ("9876543210", "tejasv.test@example.com", "1234 5678 9012", "ABCDE1234F")
    ok = status == 200 and all(r not in content and r not in previews for r in raws)
    if str(data.get("model","")).startswith("tomato-mock"):  # mock echoes input; markers must show
        ok = ok and "[REDACTED:PHONE]" in content and "[REDACTED:PAN]" in content
    record("PII redaction (EN) before provider + traces", ok, f"status={status}")

    hindi = "मेरा मोबाइल नंबर ९८७६५४३२१० है, आधार १२३४ ५६७८ ९०१२"
    status, data = chat(key, messages=[{"role": "user", "content": hindi}])
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    _, metrics = jreq("GET", "/api/metrics")
    previews = " ".join(t.get("preview", "") for t in metrics.get("recent_traces", []))
    ok = (status == 200 and "९८७६५४३२१०" not in content and "१२३४" not in content
          and "९८७६५४३२१०" not in previews and "१२३४" not in previews)
    if str(data.get("model","")).startswith("tomato-mock"):
        ok = ok and "[REDACTED:PHONE]" in content and "[REDACTED:AADHAAR]" in content
    record("PII redaction (Hindi/Devanagari)", ok, f"status={status}")

    # 9. Semantic cache hit + cross-team isolation ------------------------------------------
    _, m0 = jreq("GET", "/api/metrics")
    hits0 = m0.get("cache_hits", 0)
    msg = [{"role": "user", "content": "what is the refund window for earbuds verify"}]
    s1, d1 = chat(key, temperature=0, messages=msg)
    s2, d2 = chat(key, temperature=0, messages=msg)
    _, m1 = jreq("GET", "/api/metrics")
    same = (d1.get("choices") or [{}])[0].get("message", {}).get("content") == \
           (d2.get("choices") or [{}])[0].get("message", {}).get("content")
    record("semantic cache hit", s1 == 200 and s2 == 200 and same
           and m1.get("cache_hits", 0) == hits0 + 1,
           f"hits {hits0}->{m1.get('cache_hits')}")
    other_key = make_team()
    s3, _ = chat(other_key, temperature=0, messages=msg)
    _, m2 = jreq("GET", "/api/metrics")
    record("cache cross-team isolation", s3 == 200 and m2.get("cache_hits", 0) == hits0 + 1,
           f"hits after other team={m2.get('cache_hits')}")

    # 10. Schema-shaped output (repair path exercised by unit tests) -------------------------
    schema = {"type": "json_schema", "json_schema": {"name": "ans", "schema": {
        "type": "object",
        "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["answer", "confidence"], "additionalProperties": False}}}
    status, data = chat(key, response_format=schema,
                        messages=[{"role": "user", "content": "answer in json: what is 2+2?"}])
    ok = False
    if status == 200:
        try:
            parsed = json.loads(data["choices"][0]["message"]["content"])
            ok = isinstance(parsed.get("answer"), str) and isinstance(parsed.get("confidence"), (int, float))
        except Exception:
            ok = False
    record("JSON-schema output valid (repair-safe)", ok, f"status={status}")

    # 11. Shadow traffic (G3) -------------------------------------------------------------------
    candidate = "tomato-mock-2" if has_mock else None
    if candidate:
        s, _ = jreq("POST", "/api/shadow/config",
                    {"candidate_model": candidate, "sample_rate": 1.0}, key=key)
        chat(key, messages=[{"role": "user", "content": "shadow verify probe"}])
        ok = False
        for _ in range(20):  # shadow is async; poll briefly
            _, rep = jreq("GET", "/api/shadow/report")
            if rep.get("totals", {}).get("comparisons", 0) >= 1:
                ok = True
                break
            time.sleep(0.25)
        record("shadow traffic comparison recorded", s == 200 and ok,
               f"comparisons={rep.get('totals', {}).get('comparisons') if ok else 0}")
    else:
        record("shadow traffic comparison recorded", False, "no mock candidate available")

    # 12. Refund agent end-to-end ------------------------------------------------------------------
    status, data = jreq("POST", "/api/agent/refund",
                        {"order_id": "ORD-1001", "reason": "earbuds stopped working"}, key=key)
    tools_used = [t.get("tool") for t in data.get("transcript", []) if "tool" in t]
    ok = (status == 200 and "refund" in (data.get("final_answer") or "").lower()
          and "issue_refund" in tools_used)
    record("refund agent end-to-end", ok, f"status={status} tools={tools_used}")

    # 13. Dashboard ---------------------------------------------------------------------------------
    status, text = req("GET", "/dashboard")
    record("dashboard 200", status == 200 and "p95 latency" in text, f"status={status}")

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{passed}/{len(RESULTS)} checks passed")
    failed = [n for n, ok, _ in RESULTS if not ok]
    if failed:
        print("Failed:", ", ".join(failed))
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
