"""Reference agent (M8): Tomato refund-resolution agent.

The agent talks to LLMs ONLY through the gateway (an in-process ASGI call
to POST /v1/chat/completions with a team API key), so every step lands in
traces/budgets/guardrails exactly like production traffic. Tools run
against the mock orders DB in the control-plane store.
"""
import json

from . import store

TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_order",
        "description": "Look up an order by id (status, amount, delivery age).",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "check_refund_eligibility",
        "description": "Check whether an order is inside its refund window.",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "issue_refund",
        "description": "Issue a refund for an eligible order.",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]}}},
]


def _get_order(order_id: str):
    s = store.session()
    try:
        return s.get(store.Order, order_id)
    finally:
        s.close()


def run_tool(name: str, args: dict) -> dict:
    order_id = args.get("order_id", "")
    if name == "lookup_order":
        o = _get_order(order_id)
        if not o:
            return {"found": False, "order_id": order_id}
        return {"found": True, "order_id": o.id, "customer": o.customer,
                "item": o.item, "amount_inr": o.amount_inr, "status": o.status,
                "delivered_days_ago": o.delivered_days_ago,
                "refund_window_days": o.refund_window_days}
    if name == "check_refund_eligibility":
        o = _get_order(order_id)
        if not o:
            return {"eligible": False, "reason": "order not found"}
        if o.status == "refunded":
            return {"eligible": False, "reason": "already refunded"}
        if o.status != "delivered":
            return {"eligible": False, "reason": f"order is {o.status}, not delivered"}
        if o.delivered_days_ago > o.refund_window_days:
            return {"eligible": False,
                    "reason": f"delivered {o.delivered_days_ago} days ago, outside the "
                              f"{o.refund_window_days}-day refund window"}
        return {"eligible": True,
                "reason": f"delivered {o.delivered_days_ago} days ago, inside the "
                          f"{o.refund_window_days}-day window"}
    if name == "issue_refund":
        s = store.session()
        try:
            o = s.get(store.Order, order_id)
            if not o:
                return {"issued": False, "reason": "order not found"}
            o.status = "refunded"
            s.commit()
            return {"issued": True, "order_id": o.id, "amount_inr": o.amount_inr,
                    "message": f"Refund of ₹{o.amount_inr} issued for order {o.id}."}
        finally:
            s.close()
    return {"error": f"unknown tool {name}"}


async def run_refund_agent(*, gateway_call, order_id: str, reason: str,
                           model: str = "auto", max_steps: int = 6) -> dict:
    """Drive the tool-calling loop through the gateway.

    `gateway_call(payload) -> dict` is injected by main.py (ASGI call with
    the agent team's API key), keeping this module transport-agnostic.
    """
    messages = [
        {"role": "system", "content": (
            "You are Tomato's refund-resolution agent. Use the tools to look up "
            "the order, check refund eligibility, and if eligible is true you MUST "
            "call issue_refund in the same turn without asking the customer for "
            "confirmation. Only summarise after issue_refund returns, or if "
            "eligible is false. Then summarise the outcome for the customer.")},
        {"role": "user", "content": (
            f"I want a refund for order {order_id}. Reason: {reason}")},
    ]
    transcript = []
    for _ in range(max_steps):
        resp = await gateway_call({"model": model, "messages": messages,
                                   "tools": TOOLS, "temperature": 0})
        choice = resp["choices"][0]
        msg = choice["message"]
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            transcript.append({"role": "assistant", "content": msg.get("content")})
            return {"order_id": order_id, "final_answer": msg.get("content"),
                    "transcript": transcript}
        messages.append({"role": "assistant", "content": msg.get("content"),
                         "tool_calls": tool_calls})
        for tc in tool_calls:
            fn = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"] or "{}")
            result = run_tool(fn, args)
            transcript.append({"tool": fn, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.get("id", fn),
                             "name": fn, "content": json.dumps(result)})
    return {"order_id": order_id, "final_answer": "Agent step limit reached.",
            "transcript": transcript}
