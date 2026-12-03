"""CLI entrypoints for ``python -m alfars`` (read-only Factor Board server)."""

from __future__ import annotations

import argparse
import sys


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m alfars",
        description="alfars local research utilities.",
    )
    sub = parser.add_subparsers(dest="command")

    board = sub.add_parser(
        "board",
        help="Launch the read-only local Factor Board web server (Train-only OOS firewall).",
    )
    board.add_argument(
        "--store-dir",
        default=None,
        help="FactorWarehouse store directory (defaults to ALFARS_WAREHOUSE_DIR).",
    )
    board.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1 loopback).",
    )
    board.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port (default: 8765; use 0 for an ephemeral free port).",
    )
    board.add_argument(
        "--asset-class",
        default=None,
        help="Optional default asset_class to select on load.",
    )
    board.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the Factor Board URL in the default browser.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command != "board":
        parser.print_help()
        return 0

    import alfars

    try:
        alfars.FactorWarehouse.serve(
            args.store_dir,
            host=args.host,
            port=args.port,
            asset_class=args.asset_class,
            open_browser=args.open_browser,
            background=False,
        )
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
