"""Provider adapters.

Every provider exposes the same async interface:
  complete(messages, model, tools, temperature, response_format) -> dict
  stream(...) -> async iterator of OpenAI-shaped chunk dicts

Real providers speak the OpenAI wire format (OpenAI, Groq and Gemini all
expose OpenAI-compatible endpoints), so one HTTP adapter serves all three.
Two deterministic mock providers ("mock", "mock2") make the whole platform
testable offline and give the chaos/fallback tests a second leg to land on.
Provider names are stable strings: openai, groq, gemini, mock, mock2.
"""
import asyncio
import json
import re
import time

import httpx

from .config import settings


class ProviderError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _messages_text(messages) -> str:
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.extend(p.get("text", "") for p in c if isinstance(p, dict))
    return "\n".join(parts)


class MockProvider:
    """Deterministic offline provider.

    Behaviour:
    - Echoes a grounded answer derived from the last user message.
    - If tools are offered, acts as a small scripted agent brain for the
      refund demo: lookup_order -> check_refund_eligibility -> issue_refund
      -> final answer. This makes M8 demonstrable with no API keys; with a
      real provider key the same loop runs on the real model.
    - If response_format requests a JSON schema, returns schema-shaped JSON
      (used by the guardrail repair tests via the `fail_schema_once` flag
      the test-suite toggles through the X-Tomato-Mock header path).
    """

    def __init__(self, name: str = "mock"):
        self.name = name
        self.fail_schema_once = False  # test toggle: first JSON answer is invalid

    async def _sleep(self):
        if settings.mock_delay_ms:
            await asyncio.sleep(settings.mock_delay_ms / 1000.0)

    def _agent_step(self, messages, tools):
        """Return a tool_call dict or None (meaning: answer with text)."""
        if not tools:
            return None
        tool_names = {t.get("function", {}).get("name") for t in tools}
        results = [m for m in messages if m.get("role") == "tool"]
        text = _messages_text(messages)
        order_match = re.search(r"ORD-\d+", text)
        order_id = order_match.group(0) if order_match else "ORD-1001"
        done = {m.get("name") for m in results}
        if "lookup_order" in tool_names and "lookup_order" not in done:
            return ("lookup_order", {"order_id": order_id})
        if "check_refund_eligibility" in tool_names and "check_refund_eligibility" not in done:
            return ("check_refund_eligibility", {"order_id": order_id})
        if "issue_refund" in tool_names and "issue_refund" not in done:
            elig = next((m for m in results if m.get("name") == "check_refund_eligibility"), None)
            if elig and '"eligible": true' in (elig.get("content") or ""):
                return ("issue_refund", {"order_id": order_id})
        return None

    def _final_text(self, messages, response_format) -> str:
        results = [m for m in messages if m.get("role") == "tool"]
        if results:
            refund = next((m for m in results if m.get("name") == "issue_refund"), None)
            if refund:
                return ("Your refund has been issued. " + (refund.get("content") or ""))
            elig = next((m for m in results if m.get("name") == "check_refund_eligibility"), None)
            if elig:
                return "Refund decision: " + (elig.get("content") or "")
        if response_format and response_format.get("type") == "json_schema":
            if self.fail_schema_once:
                self.fail_schema_once = False
                return '{"answer": 42}'  # wrong type on purpose (repair test)
            return '{"answer": "mock answer", "confidence": 0.9}'
        last_user = next((m.get("content", "") for m in reversed(messages)
                          if m.get("role") == "user"), "")
        if isinstance(last_user, list):
            last_user = _messages_text([{"content": last_user}])
        return f"[{self.name}] Answer to: {str(last_user)[:200]}"

    async def complete(self, *, messages, model, tools=None, temperature=None,
                       response_format=None, tool_choice=None) -> dict:
        await self._sleep()
        step = self._agent_step(messages, tools)
        prompt_tokens = _estimate_tokens(_messages_text(messages))
        if step:
            fname, args = step
            return {
                "content": None,
                "tool_calls": [{
                    "id": f"call_{fname}",
                    "type": "function",
                    "function": {"name": fname, "arguments": json.dumps(args)},
                }],
                "finish_reason": "tool_calls",
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 8},
            }
        text = self._final_text(messages, response_format)
        return {
            "content": text,
            "tool_calls": None,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": _estimate_tokens(text)},
        }

    async def stream(self, *, messages, model, tools=None, temperature=None,
                     response_format=None, tool_choice=None):
        result = await self.complete(messages=messages, model=model, tools=tools,
                                     temperature=temperature,
                                     response_format=response_format,
                                     tool_choice=tool_choice)
        if result["tool_calls"]:
            yield {"delta": {"role": "assistant", "tool_calls": result["tool_calls"]},
                   "finish_reason": None}
            yield {"delta": {}, "finish_reason": "tool_calls",
                   "usage": result["usage"]}
            return
        words = result["content"].split(" ")
        yield {"delta": {"role": "assistant", "content": ""}, "finish_reason": None}
        for w in words:
            yield {"delta": {"content": w + " "}, "finish_reason": None}
        yield {"delta": {}, "finish_reason": "stop", "usage": result["usage"]}


class OpenAICompatProvider:
    """HTTP adapter for OpenAI-compatible chat endpoints (OpenAI/Groq/Gemini)."""

    def __init__(self, name: str, base_url: str, api_key: str):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _payload(self, messages, model, tools, temperature, response_format, stream,
                 tool_choice=None):
        p = {"model": model, "messages": messages, "stream": stream}
        if tools:
            p["tools"] = tools
        if tool_choice is not None:
            p["tool_choice"] = tool_choice
        if temperature is not None:
            p["temperature"] = temperature
        if response_format:
            p["response_format"] = response_format
        if stream:
            p["stream_options"] = {"include_usage": True}
        return p

    async def complete(self, *, messages, model, tools=None, temperature=None,
                       response_format=None, tool_choice=None) -> dict:
        if not self.configured:
            raise ProviderError(503, f"{self.name} not configured (missing API key)")
        payload = self._payload(messages, model, tools, temperature, response_format,
                                False, tool_choice=tool_choice)
        try:
            async with httpx.AsyncClient(timeout=settings.provider_timeout_seconds) as c:
                r = await c.post(f"{self.base_url}/chat/completions", json=payload,
                                 headers={"Authorization": f"Bearer {self.api_key}"})
        except httpx.TimeoutException:
            raise ProviderError(504, f"{self.name} timed out")
        except httpx.HTTPError as e:
            raise ProviderError(502, f"{self.name} transport error: {e}")
        if r.status_code != 200:
            raise ProviderError(r.status_code, f"{self.name} error {r.status_code}: {r.text[:200]}")
        data = r.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        return {
            "content": msg.get("content"),
            "tool_calls": msg.get("tool_calls"),
            "finish_reason": choice.get("finish_reason", "stop"),
            "usage": data.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0},
        }

    async def stream(self, *, messages, model, tools=None, temperature=None,
                     response_format=None, tool_choice=None):
        if not self.configured:
            raise ProviderError(503, f"{self.name} not configured (missing API key)")
        payload = self._payload(messages, model, tools, temperature, response_format,
                                True, tool_choice=tool_choice)
        usage = None
        try:
            async with httpx.AsyncClient(timeout=settings.provider_timeout_seconds) as c:
                async with c.stream("POST", f"{self.base_url}/chat/completions",
                                    json=payload,
                                    headers={"Authorization": f"Bearer {self.api_key}"}) as r:
                    if r.status_code != 200:
                        body = await r.aread()
                        raise ProviderError(r.status_code,
                                            f"{self.name} error {r.status_code}: {body[:200]}")
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choice = (chunk.get("choices") or [{}])[0]
                        yield {"delta": choice.get("delta", {}),
                               "finish_reason": choice.get("finish_reason"),
                               "usage": usage}
        except httpx.TimeoutException:
            raise ProviderError(504, f"{self.name} timed out")


def build_providers() -> dict:
    return {
        "openai": OpenAICompatProvider("openai", settings.openai_base_url, settings.openai_api_key),
        "groq": OpenAICompatProvider("groq", settings.groq_base_url, settings.groq_api_key),
        "gemini": OpenAICompatProvider("gemini", settings.gemini_base_url, settings.gemini_api_key),
        "mock": MockProvider("mock"),
        "mock2": MockProvider("mock2"),
    }


def available_provider_names(providers: dict) -> list:
    """Names the chaos header accepts: configured real providers + mocks.

    Mocks are always available so offline tests and the chaos contract work
    with zero keys; in production the same code path serves real providers.
    """
    names = []
    for name, p in providers.items():
        if isinstance(p, MockProvider) or getattr(p, "configured", False):
            names.append(name)
    return names
