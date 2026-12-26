"""CLI: print the shadow-traffic comparison report as markdown.

Usage: python -m app.shadow_report [--team TEAM_ID]
"""
import argparse

from . import shadow, store


def main():
    ap = argparse.ArgumentParser(description="Shadow traffic report")
    ap.add_argument("--team", default=None, help="restrict to one team_id")
    args = ap.parse_args()
    store.init_db()
    print(shadow.report_markdown(shadow.report(args.team)))


if __name__ == "__main__":
    main()
