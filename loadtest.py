"""Load test (G2): 50 concurrent streams against the mock provider.

Measures end-to-end stream latency; with MOCK_PROVIDER_DELAY_MS=0 the mock
adds ~0 provider time, so measured latency ~= gateway overhead (auth,
guardrails, routing, SSE framing, accounting, trace emit). Reports p50/p95.

Usage: python loadtest.py [--concurrency 50] [--requests 200]
"""
import argparse
import asyncio
import os
import statistics
import time

os.environ.setdefault("ENABLE_EVAL_HOOKS", "1")
os.environ.setdefault("DATABASE_URL", "sqlite:///./loadtest.db")
os.environ.setdefault("MOCK_PROVIDER_DELAY_MS", "0")

import httpx

from app.main import create_app


async def one_stream(client, key, i):
    start = time.monotonic()
    first_token = None
    async with client.stream(
        "POST", "/v1/chat/completions",
        json={"model": "auto", "stream": True,
              "messages": [{"role": "user", "content": f"load test prompt {i}"}]},
        headers={"Authorization": f"Bearer {key}"}) as r:
        async for _ in r.aiter_text():
            if first_token is None:
                first_token = (time.monotonic() - start) * 1000
    return (time.monotonic() - start) * 1000, first_token or 0


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=50)
    ap.add_argument("--requests", type=int, default=200)
    args = ap.parse_args()

    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t",
                                 timeout=60) as client:
        r = await client.post("/api/eval/team", json={"rpm": 100000})
        key = r.json()["api_key"]
        sem = asyncio.Semaphore(args.concurrency)
        latencies, ttfts = [], []

        async def bounded(i):
            async with sem:
                total, ttft = await one_stream(client, key, i)
                latencies.append(total)
                ttfts.append(ttft)

        start = time.monotonic()
        await asyncio.gather(*(bounded(i) for i in range(args.requests)))
        wall = time.monotonic() - start

    def pct(v, q):
        v = sorted(v)
        return round(v[min(len(v) - 1, int(q * len(v)))], 2)

    print(f"requests={args.requests} concurrency={args.concurrency} wall={wall:.2f}s "
          f"rps={args.requests / wall:.1f}")
    print(f"stream total latency ms: p50={pct(latencies, 0.5)} p95={pct(latencies, 0.95)} "
          f"max={round(max(latencies), 2)}")
    print(f"time-to-first-token ms:  p50={pct(ttfts, 0.5)} p95={pct(ttfts, 0.95)}")
    print("provider: mock with 0ms artificial delay -> latency ~= gateway overhead "
          "(local, in-process ASGI transport; excludes network)")


if __name__ == "__main__":
    asyncio.run(main())
