"""Compatibility entry point for the refactored async brain daemon.

Use `python chat_daemon.py` for interactive operation or
`python chat_daemon.py --test` for a short lifecycle smoke run.
"""
from runtime.cli import main, build_daemon


def run_daemon(max_cycles: int | None = None):
    import asyncio
    daemon = build_daemon()
    return asyncio.run(daemon.run(max_cycles=max_cycles))


if __name__ == "__main__":
    raise SystemExit(main())
