from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.data_catalog import (
    DEFAULT_ROBOCUP_DATA_URL,
    build_catalog_report,
    fetch_index,
    filter_archives,
    parse_apache_index,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Catalog official RoboCup2D data archives without downloading them."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_ROBOCUP_DATA_URL,
        help="Apache index URL containing RoboCup2D archive links.",
    )
    parser.add_argument(
        "--team",
        action="append",
        default=[],
        help="Team name to filter by. Can be provided more than once.",
    )
    parser.add_argument(
        "--require-all-teams",
        action="store_true",
        help="Require every --team value to appear in an archive name.",
    )
    parser.add_argument(
        "--kind",
        choices=["all", "csv", "rcg", "other"],
        default="csv",
        help="Archive type to list.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Maximum number of matching archives to include in the report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional markdown report path. Prints to stdout when omitted.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout in seconds.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    html = fetch_index(args.base_url, timeout=args.timeout)
    archives = parse_apache_index(html, args.base_url)
    filtered = filter_archives(
        archives,
        teams=args.team,
        kind=args.kind,
        require_all_teams=args.require_all_teams,
    )
    report = build_catalog_report(
        base_url=args.base_url,
        archives=filtered,
        teams=args.team,
        kind=args.kind,
        require_all_teams=args.require_all_teams,
        limit=args.limit,
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
