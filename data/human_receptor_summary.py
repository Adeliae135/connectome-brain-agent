"""Opt-in schema and exact-extraction identity; no model or network operations."""

import csv
import hashlib
import io
import re
from dataclasses import dataclass

SOURCE_DOI = "10.3389/fnana.2017.00078"
SOURCE_PDF_SIZE = 911466
SOURCE_PDF_SHA256 = "cdf360d4ad4a8d5ffc3b085cff16c8fd9f0b7bad103456aac0990c9ad3592863"
EXTRACTION_SIZE = 197507
EXTRACTION_SHA256 = "41a028256ac2ebd73f6a00ca3ca744dfb23618a0ec5eae4e59e19a38bb64b3d9"

ASSAYS = ("AMPA", "NMDA", "kainate", "GABAᴀ", "GABAᴀ/BZ", "GABAᴃ",
          "M₁", "M₂", "M₃", "α₄β₂", "α₁", "α₂", "5-HT₁ᴀ", "5-HT₂", "D₁")
AREAS = ("1", "2", "3a", "3b", "V1", "V2d", "V2v", "V3A", "V3d", "V3v",
         "V4v", "FG1", "FG2", "37B", "37L", "37M", "41", "42", "20", "21",
         "22", "36", "38", "5L", "5M", "PGa", "PGp", "PFt", "PFm", "24",
         "32", "23", "31", "4", "6", "8", "9", "10L", "10M", "11", "44",
         "45", "46", "47")
STRATA = ("supragranular", "granular", "infragranular", "all_layers")
FIELDS = ("source_pdf_page", "receptor_as_printed", "cytoarchitectonic_area",
          "stratum", "mean_fmol_per_mg_protein", "sd_fmol_per_mg_protein",
          "cv_as_printed", "descriptive_cv_ratio_check")
PRESENT_FLAGS = ("compatible_after_rounding",
                 "not_explained_by_simple_rounded_sd_over_mean")
EXPECTED = frozenset((r, a, s) for r in ASSAYS for a in AREAS for s in STRATA)
MISSING = frozenset((r, "24", "granular") for r in ASSAYS)
_UINT = r"(?:0|[1-9][0-9]*)"
_CV = _UINT + r"\.[0-9]{3}"


@dataclass(frozen=True)
class ReceptorSummary:
    source_pdf_page: int
    receptor_as_printed: str
    cytoarchitectonic_area: str
    stratum: str
    mean_fmol_per_mg_protein: int | None
    sd_fmol_per_mg_protein: int | None
    cv_as_printed: str | None
    descriptive_cv_ratio_check: str


def parse_s2_schema(text: str) -> tuple[ReceptorSummary, ...]:
    """Require exact key set, source-page bounds, numeric syntax and nulls.

    A shape-conforming table may be fabricated. This parser does not compare
    its values to the empirical source or recompute the report-only CV flag.
    """
    if not isinstance(text, str):
        raise TypeError("CSV text must be a string")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows = []
    seen = set()
    pages = {}
    try:
        if tuple(next(reader, ())) != FIELDS:
            raise ValueError("unexpected S2 CSV header")
        for fields in reader:
            if len(fields) != len(FIELDS):
                raise ValueError("unexpected S2 CSV row width")
            page, assay, area, stratum, mean, sd, cv, flag = fields
            key = (assay, area, stratum)
            if key not in EXPECTED or key in seen:
                raise ValueError("unexpected or duplicate S2 key")
            seen.add(key)
            if not re.fullmatch(_UINT, page) or not 1 <= int(page) <= 24:
                raise ValueError("invalid S2 page")
            pg = int(page)
            if pages.setdefault((assay, area), pg) != pg:
                raise ValueError("inconsistent S2 page within area/assay")
            if key in MISSING:
                if (mean, sd, cv, flag) != ("", "", "", "not_available"):
                    raise ValueError("missing S2 triple must be wholly absent")
                parsed_mean = parsed_sd = parsed_cv = None
            else:
                if (not re.fullmatch(_UINT, mean) or not re.fullmatch(_UINT, sd)
                        or not re.fullmatch(_CV, cv) or flag not in PRESENT_FLAGS):
                    raise ValueError("invalid present S2 triple or flag")
                parsed_mean, parsed_sd, parsed_cv = int(mean), int(sd), cv
            rows.append(ReceptorSummary(pg, assay, area, stratum,
                                        parsed_mean, parsed_sd, parsed_cv, flag))
    except csv.Error as exc:
        raise ValueError("invalid S2 CSV syntax") from exc
    if seen != EXPECTED:
        raise ValueError("incomplete S2 key set")
    return tuple(rows)


def serialize_s2_schema(rows) -> str:
    """Round-trip schema values; does not establish source provenance."""
    snapshot = tuple(rows)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    for row in snapshot:
        if not isinstance(row, ReceptorSummary):
            raise TypeError("expected ReceptorSummary")
        writer.writerow(tuple(getattr(row, field) for field in FIELDS))
    text = stream.getvalue()
    if parse_s2_schema(text) != snapshot:
        raise ValueError("S2 schema values did not round-trip")
    return text


def load_pinned_s2_csv(raw: bytes) -> tuple[ReceptorSummary, ...]:
    """Require the exact independently reviewed project extraction bytes."""
    if type(raw) is not bytes:
        # A subclass could override decode after hashing the underlying bytes.
        raise TypeError("S2 extraction must be built-in bytes")
    if (len(raw) != EXTRACTION_SIZE
            or hashlib.sha256(raw).hexdigest() != EXTRACTION_SHA256):
        raise ValueError("S2 extraction does not match the reviewed byte pin")
    return parse_s2_schema(raw.decode("utf-8"))
