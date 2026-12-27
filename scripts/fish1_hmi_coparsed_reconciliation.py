"""Coverage-aware same-workbook Fish1 HMI directional pair reconciliation.

A diagnostic of two export views, not independent anatomical replication.
Never union input/output graphs, infer anatomical absence, match individual
synapses by coordinates, or assign biological weights, E/I, or delays.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import zipfile

from scripts import fish1_static_qc as qc

BASE = "b20c9e3d1e28b6145e0bda395a5dcc54a616acf9"
QC_BLOB = "ff36f144397c5ea3ae4878fd1d4b25e945af3a68"
QC_SHA256 = "8a3b0c2a1b5ccf99de599424ba61374fd022ce9f16a09869ca22db899f539421"
REPORT_BLOB = "ff87dd8a75ee0f41ade746c8d396b50fcabfb633"
REPORT_SHA256 = "bf604d139fbbd1f52a735876494eaadad2735fd597a61d459979720c1bfb8b3b"
WORKBOOK = "HMI_analysis/data/em_zfish1_dataframe.xlsx"
REPORT_PATH = (Path(__file__).resolve().parents[1] /
               "data/empirical/fish1_static/actual_structural_qc.json")
REPORT_MAX = 64 * 1024
MAX_QUERY_ROWS = 4096
MAX_CONTACTS_PER_DIRECTION = 100_000
MAX_COPARSED_ORDERED_PAIRS = 100_000
DIRECTIONS = ("inputs", "outputs")
ROW_STATES = ("complete", "missing", "malformed", "unlisted")
PAIR_CATEGORIES = ("both_positive_equal", "both_positive_unequal",
                   "output_positive_only", "input_positive_only",
                   "neither_positive_observed")


@dataclass(frozen=True)
class RowState:
    status: str
    contacts: int
    identified: int
    unknown: int
    malformed: int

    @property
    def strict_literal(self):
        return self.status == "complete" and not self.unknown and not self.malformed


@dataclass
class Views:
    states: dict[str, dict[int, RowState]]
    pairs: dict[str, Counter]
    qc: dict


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def verify_blob(data, blob, sha256):
    if git_blob(data) != blob or hashlib.sha256(data).hexdigest() != sha256:
        raise qc.Refusal("exact source/report pin changed")


def load_prior_report(path):
    with path.open("rb") as stream:
        raw = stream.read(REPORT_MAX + 1)
    if len(raw) > REPORT_MAX:
        raise qc.Refusal("prior QC report size cap")
    verify_blob(raw, REPORT_BLOB, REPORT_SHA256)
    try:
        report = json.loads(raw)["HMI"]
        if report["pins"] != qc.PINS["HMI"]:
            raise qc.Refusal("prior QC refers to different HMI archive")
        result = report["contacts"]
        if result["directions_not_summed"] is not True:
            raise qc.Refusal("prior directional accounting contract")
        return result
    except (KeyError, ValueError, TypeError) as exc:
        if isinstance(exc, qc.Refusal):
            raise
        raise qc.Refusal("prior QC schema") from exc


def read_rows(path):
    verify_blob(Path(qc.__file__).read_bytes(), QC_BLOB, QC_SHA256)
    blob = qc.read_pinned(path, "HMI")
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            files = qc.safe_zip(zf)
            member = qc.resolve_member(files, WORKBOOK)
            return bounded_rows(qc.hmi_workbook_rows(zf.read(member)))
    except zipfile.BadZipFile as exc:
        raise qc.Refusal("HMI archive ZIP refused") from exc


def bounded_rows(rows):
    result = []
    for row in rows:
        if len(result) >= MAX_QUERY_ROWS:
            raise qc.Refusal("query row limit")
        result.append(row)
    return result


def collect(rows):
    states = {name: {} for name in DIRECTIONS}
    pairs = {name: Counter() for name in DIRECTIONS}
    counts = {name: Counter() for name in DIRECTIONS}
    workbook = Counter()
    queries = set()
    for row in rows:
        workbook["rows"] += 1
        if workbook["rows"] > MAX_QUERY_ROWS:
            raise qc.Refusal("query row limit")
        try:
            value = row["Cell ID"]
            if type(value) is int and value > (1 << 53) - 1:
                raise qc.Refusal("unsafe Excel numeric identity")
            query = qc.exact_id(value)
        except qc.Refusal:
            workbook["invalid_query_rows"] += 1
            continue
        if query in queries:
            raise qc.Refusal("duplicate query row; possible duplicated export")
        queries.add(query)
        for name in DIRECTIONS:
            sequence = qc.contact_sequence(row[name])
            totals = counts[name]
            totals[sequence.status + "_rows"] += 1
            per = Counter()
            if sequence.status == "complete":
                totals["empty_complete_rows"] += not sequence.records
                totals["contacts"] += len(sequence.records)
                if totals["contacts"] > MAX_CONTACTS_PER_DIRECTION:
                    raise qc.Refusal("per-direction contact limit")
                for item in sequence.records:
                    status, endpoint = qc.contact_endpoint(item)
                    totals[status + "_contacts"] += 1
                    per[status] += 1
                    if status == "identified":
                        # The same ordered pair orientation as the original
                        # QC parser: input row identifies a source; output
                        # row identifies a target. Keep both counters separate.
                        key = (endpoint, query) if name == "inputs" else (query, endpoint)
                        pairs[name][key] += 1
                        totals["self_contacts"] += endpoint == query
            states[name][query] = RowState(sequence.status, len(sequence.records),
                                          per["identified"], per["unknown"], per["malformed"])
    workbook["unique_query_ids"] = len(queries)
    workbook.setdefault("duplicate_query_rows", 0)
    workbook.setdefault("invalid_query_rows", 0)
    for name in DIRECTIONS:
        totals = counts[name]
        totals["distinct_identified_directed_pairs"] = len(pairs[name])
        for key in ("complete_rows", "missing_rows", "malformed_rows",
                    "empty_complete_rows", "contacts", "identified_contacts",
                    "unknown_contacts", "malformed_contacts", "self_contacts"):
            totals.setdefault(key, 0)
        if workbook["unique_query_ids"] != sum(totals[k] for k in
                                                ("complete_rows", "missing_rows", "malformed_rows")):
            raise qc.Refusal("row accounting")
        if totals["contacts"] != sum(totals[k] for k in
                                    ("identified_contacts", "unknown_contacts", "malformed_contacts")):
            raise qc.Refusal("contact accounting")
        if sum(pairs[name].values()) != totals["identified_contacts"]:
            raise qc.Refusal("pair multiplicities not conserved")
    if workbook["rows"] != workbook["unique_query_ids"] + workbook["invalid_query_rows"]:
        raise qc.Refusal("workbook row accounting")
    totals = {"workbook": dict(workbook),
              "inputs": dict(counts["inputs"]), "outputs": dict(counts["outputs"]),
              "identified_pair_overlap_between_direction_tables": len(
                  set(pairs["inputs"]) & set(pairs["outputs"])),
              "directions_not_summed": True}
    return Views(states, pairs, totals)


def eligible(view: Views, *, strict=False):
    def good(row):
        return row.strict_literal if strict else row.status == "complete"
    source_rows = sorted(i for i, row in view.states["outputs"].items() if good(row))
    target_rows = sorted(i for i, row in view.states["inputs"].items() if good(row))
    if len(source_rows) * len(target_rows) > MAX_COPARSED_ORDERED_PAIRS:
        raise qc.Refusal("co-parsed ordered pair limit")
    return source_rows, target_rows


def compare_stratum(view: Views, *, strict=False):
    sources, targets = eligible(view, strict=strict)
    out_counts, in_counts = view.pairs["outputs"], view.pairs["inputs"]
    categories = Counter({k: 0 for k in PAIR_CATEGORIES})
    # Per-view positive contact sums are retained separately by category.
    multiplicities = {k: {"output_observed_contacts": 0, "input_observed_contacts": 0}
                      for k in PAIR_CATEGORIES}
    self_pairs = discrepancy = self_positive = 0
    for source in sources:
        for target in targets:
            out, inp = out_counts.get((source, target), 0), in_counts.get((source, target), 0)
            if out and inp:
                label = "both_positive_equal" if out == inp else "both_positive_unequal"
                discrepancy += abs(out-inp)
            elif out:
                label = "output_positive_only"
            elif inp:
                label = "input_positive_only"
            else:
                label = "neither_positive_observed"
            categories[label] += 1
            multiplicities[label]["output_observed_contacts"] += out
            multiplicities[label]["input_observed_contacts"] += inp
            self_pairs += source == target
            self_positive += source == target and bool(out or inp)
    denominator = len(sources) * len(targets)
    if sum(categories.values()) != denominator:
        raise qc.Refusal("co-parsed pair denominator mismatch")
    return {"eligible_output_source_rows": len(sources),
            "eligible_input_target_rows": len(targets),
            "coparsed_ordered_pairs_including_self": denominator,
            "self_ordered_pairs": self_pairs, "self_with_positive_observation": self_positive,
            "ordered_pair_categories": dict(categories),
            "multiplicity_by_category_kept_separate": multiplicities,
            "absolute_contact_count_difference_only_both_positive": discrepancy,
            "both_positive_pairs": categories["both_positive_equal"] + categories["both_positive_unequal"],
            "absence_interpretation": "not positively observed in that export; not anatomical absence",
            "strict_literal_only": strict}


def counterpart_availability(view: Views, name):
    """Partition existing positive pairs by opposite row's parse availability."""
    if name not in DIRECTIONS:
        raise qc.Refusal("unknown direction")
    opposite = "inputs" if name == "outputs" else "outputs"
    index = 1 if name == "outputs" else 0
    result = {state: {"positive_directed_pairs": 0, "observed_contact_multiplicity": 0}
              for state in ROW_STATES}
    for pair, multiplicity in view.pairs[name].items():
        row = view.states[opposite].get(pair[index])
        status = row.status if row is not None else "unlisted"
        result[status]["positive_directed_pairs"] += 1
        result[status]["observed_contact_multiplicity"] += multiplicity
    if sum(x["positive_directed_pairs"] for x in result.values()) != len(view.pairs[name]):
        raise qc.Refusal("opposite-row pair partition mismatch")
    if sum(x["observed_contact_multiplicity"] for x in result.values()) != sum(view.pairs[name].values()):
        raise qc.Refusal("opposite-row contact partition mismatch")
    return result


def summarize(view: Views):
    all_rows = compare_stratum(view)
    strict = compare_stratum(view, strict=True)
    if strict["coparsed_ordered_pairs_including_self"] > all_rows["coparsed_ordered_pairs_including_self"]:
        raise qc.Refusal("strict stratum not nested")
    for k in PAIR_CATEGORIES:
        if strict["ordered_pair_categories"][k] > all_rows["ordered_pair_categories"][k]:
            raise qc.Refusal("strict category not nested")
    if all_rows["both_positive_pairs"] != view.qc["identified_pair_overlap_between_direction_tables"]:
        raise qc.Refusal("both-positive pair overlap conservation")
    availability = {d: counterpart_availability(view, d) for d in DIRECTIONS}
    sums = all_rows["multiplicity_by_category_kept_separate"]
    for name, label in (("outputs", "output_observed_contacts"), ("inputs", "input_observed_contacts")):
        if sum(x[label] for x in sums.values()) != availability[name]["complete"]["observed_contact_multiplicity"]:
            raise qc.Refusal("co-parsed contact totals disagree with availability")
    return {"kind": "fish1_hmi_coparsed_directional_reconciliation_v1",
            "source_hmi_pin": dict(qc.PINS["HMI"]),
            "base_commit": BASE, "source_validator_blob": QC_BLOB,
            "source_validator_sha256": QC_SHA256,
            "prior_qc_report_blob": REPORT_BLOB, "prior_qc_report_sha256": REPORT_SHA256,
            "source_qc": view.qc,
            "all_coparsed": all_rows, "strict_all_tuples_identified": strict,
            "positive_pair_counterpart_row_availability": availability,
            "direction_contact_multiplicities_never_summed_or_unioned": True,
            "strict_literal_definition": "parsed fields with no unknown/malformed tuples; not anatomically exhaustive",
            "already_disclosed_pair_overlap": view.qc["identified_pair_overlap_between_direction_tables"],
            "same_workbook_diagnostic_not_independent_replication": True,
            "individual_synapse_identity_or_coordinate_match": "not established",
            "ten_hmi_cross_join": False,
            "output_only_model_graph_unchanged": True,
            "physiological_sign_delay_weight_inferred": False,
            "biological_validation": "not_established",
            "functional_integration_ready": False}


def run(hmi, prior_qc):
    expected = load_prior_report(prior_qc)
    rows = read_rows(hmi)
    # Compare the new independent collection accounting to both previously
    # verified aggregate counters and the existing parser. No tuning target.
    existing = qc.hmi_descriptive(rows)
    if existing != expected:
        raise qc.Refusal("existing QC recomputation differs from prior report")
    view = collect(rows)
    if view.qc != expected:
        raise qc.Refusal("reconciliation accounting differs from prior report")
    result = summarize(view)
    result["prior_qc_counters_exact"] = True
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hmi", type=Path, required=True)
    p.add_argument("--qc-report", type=Path, default=REPORT_PATH)
    args = p.parse_args()
    try:
        result = run(args.hmi, args.qc_report)
    except Exception as exc:
        print(json.dumps({"status": "refused", "reason_type": type(exc).__name__}, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
