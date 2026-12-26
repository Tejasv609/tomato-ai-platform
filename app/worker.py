"""Trace worker service: drains the trace queue into the trace store.

Runs as its own container in Docker Compose (Redis Streams transport).
In single-process local runs the gateway drains in-process instead.
"""
import asyncio

from . import store
from .traces import TraceQueue


async def main():
    store.init_db()
    queue = TraceQueue()
    print(f"trace worker started (redis={queue.uses_redis})", flush=True)
    await queue.run_worker(interval=0.5)


if __name__ == "__main__":
    asyncio.run(main())
