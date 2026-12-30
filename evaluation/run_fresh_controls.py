"""Explicit reproduction only: python3 -B evaluation/run_fresh_controls.py > receipt.json."""

import json
import platform

if __package__:
    from .fresh_panel import panel_suite
    from .fresh_grid import grid_suite
    from .fresh_checks import run_checks
else:
    from fresh_panel import panel_suite
    from fresh_grid import grid_suite
    from fresh_checks import run_checks


def run():
    result = {"protocol": "fresh-reasoning-controls-v1",
              "python": platform.python_version(),
              "panel": panel_suite(), "grid": grid_suite()}
    result["checks"] = run_checks(result)
    return result


def canonical(result):
    return (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


if __name__ == "__main__":
    import sys
    result = run()
    sys.stdout.buffer.write(canonical(result))
    sys.exit(0 if result["checks"]["success"] else 1)
