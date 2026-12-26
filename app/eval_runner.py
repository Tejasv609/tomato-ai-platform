"""Eval runner CLI (background-job entrypoint for M6).

Usage:
  python -m app.eval_runner --prompt support-reply --versions 1 2 \
      --models tomato-mock-1 tomato-mock-2 --dataset support-golden
Writes eval-report.json and eval-report.md to the working directory.
"""
import argparse
import asyncio
import json

from . import prompts as prompt_mod
from . import store
from .providers import build_providers
from .routing import Router


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--versions", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--models", nargs="+", default=["tomato-mock-1", "tomato-mock-2"])
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()

    store.init_db()
    router = Router(build_providers())
    report = await prompt_mod.run_eval(
        router=router, prompt_name=args.prompt, versions=args.versions,
        models=args.models, dataset_name=args.dataset)
    with open("eval-report.json", "w") as f:
        json.dump(report, f, indent=2)
    md = prompt_mod.report_markdown(report)
    with open("eval-report.md", "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    asyncio.run(main())
