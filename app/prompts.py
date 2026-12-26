"""Prompt registry + eval runner (M6).

Prompts are versioned templates with {{variables}}. Promotion flips the
active_version pointer — no deploy, no restart; the next request renders
the new version. The eval runner executes a dataset against
(prompt v1, v2) x (model A, B) through the same provider path the gateway
uses and reports accuracy / latency / cost per cell.
"""
import json
import re
import time

from . import store
from .budgets import cost_inr

_VAR = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def render(template: str, variables: dict) -> str:
    def sub(m):
        key = m.group(1)
        return str(variables.get(key, m.group(0)))
    return _VAR.sub(sub, template)


def create_or_version(name: str, template: str) -> int:
    s = store.session()
    try:
        p = s.get(store.Prompt, name)
        if p is None:
            p = store.Prompt(name=name, active_version=1)
            s.add(p)
            version = 1
        else:
            version = (s.query(store.PromptVersion)
                       .filter(store.PromptVersion.name == name).count()) + 1
        s.add(store.PromptVersion(name=name, version=version, template=template))
        s.commit()
        return version
    finally:
        s.close()


def promote(name: str, version: int) -> bool:
    s = store.session()
    try:
        p = s.get(store.Prompt, name)
        exists = s.query(store.PromptVersion).filter(
            store.PromptVersion.name == name,
            store.PromptVersion.version == version).first()
        if p is None or exists is None:
            return False
        p.active_version = version
        s.commit()
        return True
    finally:
        s.close()


def get_template(name: str, version: int | None = None) -> tuple[str, int] | None:
    s = store.session()
    try:
        p = s.get(store.Prompt, name)
        if p is None:
            return None
        v = version or p.active_version
        row = s.query(store.PromptVersion).filter(
            store.PromptVersion.name == name,
            store.PromptVersion.version == v).first()
        return (row.template, v) if row else None
    finally:
        s.close()


def save_dataset(name: str, items: list):
    s = store.session()
    try:
        s.merge(store.EvalDataset(name=name, items=items))
        s.commit()
    finally:
        s.close()


def get_dataset(name: str) -> list | None:
    s = store.session()
    try:
        d = s.get(store.EvalDataset, name)
        return list(d.items) if d else None
    finally:
        s.close()


def _score(output: str, item: dict) -> float:
    expected = item.get("expected_contains") or []
    if isinstance(expected, str):
        expected = [expected]
    if not expected:
        return 1.0 if output else 0.0
    hits = sum(1 for e in expected if e.lower() in (output or "").lower())
    return hits / len(expected)


async def run_eval(*, router, prompt_name: str, versions: list[int],
                   models: list[str], dataset_name: str) -> dict:
    """Compare prompt versions x models. Returns a JSON-serialisable report."""
    items = get_dataset(dataset_name) or []
    cells = []
    for version in versions:
        got = get_template(prompt_name, version)
        if not got:
            continue
        template, _ = got
        for model in models:
            scores, latencies, costs = [], [], []
            for item in items:
                variables = dict(item.get("variables") or {})
                variables.setdefault("input", item.get("input", ""))
                text = render(template, variables)
                messages = [{"role": "user", "content": text}]
                start = time.monotonic()
                try:
                    result, pname, used_model, _ = await router.execute(
                        policy="cheapest", requested_model=model, chaos_fail=None,
                        call=lambda p, m: p.complete(messages=messages, model=m))
                    output = result.get("content") or ""
                    usage = result.get("usage") or {}
                except Exception as e:  # a failed cell scores 0, never crashes the run
                    output, usage, used_model = "", {}, model
                latencies.append((time.monotonic() - start) * 1000)
                scores.append(_score(output, item))
                costs.append(cost_inr(used_model, int(usage.get("prompt_tokens", 0)),
                                      int(usage.get("completion_tokens", 0))))
            n = max(1, len(items))
            cells.append({
                "prompt_version": version, "model": model,
                "accuracy": round(sum(scores) / n, 4),
                "avg_latency_ms": round(sum(latencies) / n, 2),
                "total_cost_inr": round(sum(costs), 6),
                "items": len(items),
            })
    report = {"prompt": prompt_name, "dataset": dataset_name, "cells": cells,
              "generated_at": time.time()}
    return report


def report_markdown(report: dict) -> str:
    lines = [f"# Eval report: {report['prompt']} on {report['dataset']}", "",
             "| Prompt | Model | Accuracy | Avg latency (ms) | Cost (₹) | Items |",
             "|---|---|---|---|---|---|"]
    for c in report["cells"]:
        lines.append(f"| v{c['prompt_version']} | {c['model']} | {c['accuracy']} | "
                     f"{c['avg_latency_ms']} | {c['total_cost_inr']} | {c['items']} |")
    return "\n".join(lines) + "\n"
