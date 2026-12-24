"""Fixed-window spectral summary on both previously pinned AJILE12 assets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import ajile_range_probe as probe
from data.empirical.human_patchseq.acquire import _require

FIRST = Path(__file__).with_name("ajile_first_range_qc.json")


def check_reproduction(expected, actual):
    for k in ("dataset_id", "version", "doi", "asset_id", "source_file_bytes", "provider_sha256_metadata"):
        _require(expected[k] == actual[k], "first source identity differs")
    basic = dict(actual["neural"])
    basic["sampled_windows"] = [{k:v for k,v in w.items() if k != "spectral"}
                               for w in basic["sampled_windows"]]
    _require(basic == expected["neural"], "first fixed-window voltage statistics differ")


def run():
    expected = json.loads(FIRST.read_text(encoding="utf-8"))
    first = probe.run(0, spectral=True)
    check_reproduction(expected, first)
    second = probe.run(1, spectral=True)
    _require(first["asset_id"] != second["asset_id"], "two distinct pinned assets required")
    return {"dataset_id": "DANDI:000055", "version": first["version"], "assets": [first, second],
            "first_basic_statistics_reproduced": True, "model_promotion": False,
            "limitations": [
                "Two distinct source path groups, not population generalization.",
                "Three one-second windows/eight channels per source, uncorrected rectangular spectral leakage.",
                "Nonfinite channels excluded entirely, no interpolation or behavioral/clinical interpretation.",
                "Voltage spectra are descriptive; the current spiking simulator has no validated ECoG observation model.",
                "No whole-file verification or model fit; separate per-source byte budgets preserved.",
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
