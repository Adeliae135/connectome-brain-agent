"""Bounded read-only QC of generation-pinned Fish1 static analysis archives.

No network, execution of archived code, CAVE refresh, extraction, or pickle.
The observed results are descriptive; they cannot establish synaptic weights,
physiological signs, cell identities across releases, or a whole-brain graph.
"""
from __future__ import annotations

import argparse
import ast
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import tokenize
import xml.etree.ElementTree as ET
import unicodedata
import zipfile

SOURCE = "https://fish1-release.storage.googleapis.com/paper.html"
POLICY = "https://fish1-release.storage.googleapis.com/data_policy.html"
SCHEMA_GUIDE = "https://fish1-release.storage.googleapis.com/programmatic.html"
PAPER = "https://doi.org/10.1101/2025.06.10.658982"
PINS = {
    "TEN": {"generation": "1777086199106112", "size": 3487626,
            "md5": "d7a4e02a30f9ea60edb809cc2ed730b6",
            "sha256": "fa18e512cdf4eaceb195ae0ee4b9812ec0c85b3a0a20969a085ac38b2da4fe92"},
    "HMI": {"generation": "1778524806228774", "size": 1467376,
            "md5": "d7949e9619c0dec09b334f7962945daa",
            "sha256": "5507d2d32e0a111faf8a07ab69edb33f8325f4a1bbc3c74ddd5fb33f6383feca"},
}
MAX_ID = (1 << 64) - 1
MAX_ENTRIES = 512
MAX_MEMBER = 32 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_RATIO = 200
MAX_LIST_BYTES = 1_000_000
MAX_LIST_ITEMS = 50_000
MAX_ROWS = 500_000
_ID = re.compile(r"[0-9]{1,20}", re.ASCII)
_ELLIPSIS = re.compile(r"(?<!\.)\.\.\.(?!\.)")
_NUMPY_SEQ = re.compile(r"[0-9 \t\n\r]*", re.ASCII)


class Refusal(ValueError):
    """Input outside the declared parser/dataset contract."""


@dataclass(frozen=True)
class IntSequence:
    status: str
    values: tuple[int, ...] = ()


def exact_id(value, *, allow_zero=False) -> int:
    """Only exact integer identity; never round float/scientific strings."""
    if type(value) is str:
        if _ID.fullmatch(value) is None:
            raise Refusal("noncanonical decimal identity")
        value = int(value)
    elif type(value) is not int:
        raise Refusal("identity must be exact integer or decimal text")
    if not ((0 if allow_zero else 1) <= value <= MAX_ID):
        raise Refusal("identity outside uint64 range")
    return value


def numpy_int_sequence(value: str) -> IntSequence:
    """Flat whitespace-separated int sequence with optional [] only.

    NumPy's literal ellipsis indicates lost members: the entire row is excluded,
    never reconstructed or partially counted, even when endpoints look valid.
    """
    if type(value) is not str:
        return IntSequence("malformed")
    try:
        if len(value.encode("utf-8")) > MAX_LIST_BYTES:
            return IntSequence("malformed")
    except UnicodeError:
        return IntSequence("malformed")
    text = value.strip()
    if not text:
        return IntSequence("missing")
    if ".." in text:
        # Ellipsis recognition does not admit the surrounding text as valid.
        if _ELLIPSIS.search(text) and re.fullmatch(r"[\d\s.\[\]]+", text, re.ASCII):
            return IntSequence("truncated")
        return IntSequence("malformed")
    if text.startswith("[") or text.endswith("]"):
        if not (text.startswith("[") and text.endswith("]")):
            return IntSequence("malformed")
        text = text[1:-1]
    if _NUMPY_SEQ.fullmatch(text) is None:
        return IntSequence("malformed")
    tokens = text.split()
    if len(tokens) > MAX_LIST_ITEMS:
        return IntSequence("malformed")
    try:
        values = tuple(exact_id(item) for item in tokens)
    except Refusal:
        return IntSequence("malformed")
    return IntSequence("complete", values)


def _safe_member_name(name: str, is_dir: bool) -> str:
    if not name or "\0" in name or "\\" in name or ":" in name or name.startswith("/"):
        raise Refusal("unsafe ZIP member name")
    if any(ord(c) < 32 for c in name):
        raise Refusal("ZIP member contains control character")
    relative = name[:-1] if is_dir and name.endswith("/") else name
    parts = relative.split("/")
    if not relative or any(p in ("", ".", "..") or p.endswith((".", " ")) for p in parts):
        raise Refusal("ambiguous ZIP path component")
    if PurePosixPath(relative).is_absolute():
        raise Refusal("absolute ZIP path")
    return unicodedata.normalize("NFC", relative).casefold()


def safe_zip(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Validate complete directory and CRC/length, without extracting anything."""
    infos = zf.infolist()
    if len(infos) > MAX_ENTRIES:
        raise Refusal("ZIP entry cap exceeded")
    total = 0
    normalized = {}
    files = {}
    for info in infos:
        if info.orig_filename != info.filename:
            raise Refusal("ZIP member name changed during decoding")
        key = _safe_member_name(info.filename, info.is_dir())
        if key in normalized:
            raise Refusal("duplicate normalized ZIP path")
        normalized[key] = info.is_dir()
        mode = (info.external_attr >> 16) & 0xFFFF
        ftype = stat.S_IFMT(mode)
        if ftype not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise Refusal("ZIP link or special entry refused")
        if (ftype == stat.S_IFDIR and not info.is_dir()) or (
            ftype == stat.S_IFREG and info.is_dir()
        ):
            raise Refusal("ZIP entry type/path mismatch")
        if info.flag_bits & 0x41:
            raise Refusal("encrypted ZIP member")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise Refusal("unsupported ZIP compression")
        if info.file_size < 0 or info.compress_size < 0:
            raise Refusal("negative ZIP size")
        if info.file_size > MAX_MEMBER or (
            info.file_size and (not info.compress_size or
                                info.file_size > MAX_RATIO * info.compress_size)
        ):
            raise Refusal("ZIP expanded-size or ratio cap exceeded")
        total += info.file_size
        if total > MAX_EXPANDED:
            raise Refusal("ZIP total expanded-size cap exceeded")
        if info.is_dir():
            if info.file_size:
                raise Refusal("directory entry contains data")
        else:
            files[info.filename] = info
    for key in normalized:
        parts = key.split("/")
        for n in range(1, len(parts)):
            prefix = "/".join(parts[:n])
            if prefix in normalized and not normalized[prefix]:
                raise Refusal("file/parent ZIP collision")
    for info in infos:
        # Stream capped members, including any malformed nonempty directories,
        # and require the ZIP reader's CRC and actual byte count.
        count = 0
        try:
            with zf.open(info) as src:
                while True:
                    block = src.read(65536)
                    if not block:
                        break
                    count += len(block)
                    if count > info.file_size or count > MAX_MEMBER:
                        raise Refusal("ZIP actual size exceeds declaration")
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
            raise Refusal("ZIP stream/CRC rejected") from exc
        if count != info.file_size:
            raise Refusal("ZIP actual length differs")
    return files


def read_pinned(path: Path, role: str) -> bytes:
    pin = PINS[role]
    with path.open("rb") as fh:
        data = fh.read(pin["size"] + 1)
    if len(data) != pin["size"]:
        raise Refusal(f"{role} archive length pin mismatch")
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != pin["md5"]:
        raise Refusal(f"{role} archive MD5 pin mismatch")
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise Refusal(f"{role} archive SHA256 pin mismatch")
    return data


def resolve_member(files, name: str) -> str:
    if name not in files:
        raise Refusal("required archive member missing: " + name)
    return name


def csv_rows(zf, name, required):
    """Strict exact headers, row width, row and field caps; raw strings only."""
    info = zf.getinfo(name)
    with zf.open(info) as stream, io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
        previous = csv.field_size_limit(MAX_LIST_BYTES)
        try:
            reader = csv.DictReader(text, strict=True)
            header = reader.fieldnames
            if header is None or len(set(header)) != len(header) or not set(required) <= set(header):
                raise Refusal("missing or duplicate required CSV header: " + name)
            for index, row in enumerate(reader, 1):
                if index > MAX_ROWS or None in row or any(v is None for v in row.values()):
                    raise Refusal("CSV row cap or column count violation: " + name)
                yield row
        except (UnicodeError, csv.Error) as exc:
            raise Refusal("CSV encoding/grammar rejected: " + name) from exc
        finally:
            csv.field_size_limit(previous)


def ten_direction(rows, direction):
    syn_col = direction + "_synapses"
    soma_col = direction + "_with_soma"
    counts = Counter()
    queries = set()
    for row in rows:
        counts["rows"] += 1
        try:
            query = exact_id(row["query_neuron"])
        except Refusal:
            counts["invalid_query"] += 1
            continue
        if query in queries:
            counts["duplicate_queries"] += 1
        queries.add(query)
        syn = numpy_int_sequence(row[syn_col])
        soma = numpy_int_sequence(row[soma_col])
        if "truncated" in (syn.status, soma.status):
            counts["truncated_rows"] += 1
            continue
        if "malformed" in (syn.status, soma.status):
            counts["malformed_rows"] += 1
            continue
        counts["synapse_list_" + syn.status + "_rows"] += 1
        counts["with_soma_list_" + soma.status + "_rows"] += 1
        # A missing with-soma field is NOT an observed empty list, but a
        # complete synapse list can still be reported independently. Rows
        # with truncation or malformed syntax were excluded in their entirety.
        if syn.status == "complete":
            counts["synapse_entries"] += len(syn.values)
            counts["synapse_explicit_empty_rows"] += not syn.values
        if soma.status == "complete":
            counts["with_soma_entries"] += len(soma.values)
            counts["with_soma_explicit_empty_rows"] += not soma.values
        if "missing" in (syn.status, soma.status):
            counts["missing_rows"] += 1
            continue
        counts["complete_rows"] += 1
        # Descriptive multiset coverage only; no premise that endpoints are
        # stable synapse IDs or that all with-soma fields are filtered lists.
        difference = Counter(soma.values) - Counter(syn.values)
        counts["with_soma_not_in_synapse_entries"] += sum(difference.values())
        counts["with_soma_non_subset_rows"] += bool(difference)
    counts["unique_query_ids"] = len(queries)
    for key in ("rows", "invalid_query", "duplicate_queries", "truncated_rows",
                "malformed_rows", "missing_rows", "complete_rows",
                "synapse_entries", "with_soma_entries",
                "synapse_list_complete_rows", "synapse_list_missing_rows",
                "with_soma_list_complete_rows", "with_soma_list_missing_rows",
                "synapse_explicit_empty_rows", "with_soma_explicit_empty_rows",
                "with_soma_not_in_synapse_entries",
                "with_soma_non_subset_rows", "unique_query_ids"):
        counts.setdefault(key, 0)
    if counts["rows"] != sum(counts[k] for k in (
        "invalid_query", "truncated_rows", "malformed_rows", "missing_rows", "complete_rows"
    )):
        raise Refusal("TEN row accounting invariant")
    return dict(counts)


def id_mapping(rows):
    counts = Counter()
    lores_to_hires = defaultdict(set)
    hires_to_lores = defaultdict(set)
    edges = set()
    for row in rows:
        counts["rows"] += 1
        try:
            low = exact_id(row["lores_id"])
            high = exact_id(row["hires_id_agglo"])
        except Refusal:
            counts["invalid_rows"] += 1
            continue
        counts["valid_rows"] += 1
        edge = (low, high)
        counts["duplicate_valid_pairs"] += edge in edges
        edges.add(edge)
        lores_to_hires[low].add(high)
        hires_to_lores[high].add(low)
    counts["unique_valid_pairs"] = len(edges)
    counts["unique_valid_lores"] = len(lores_to_hires)
    counts["unique_valid_hires"] = len(hires_to_lores)
    counts["lores_with_multiple_hires"] = sum(len(v) > 1 for v in lores_to_hires.values())
    counts["hires_with_multiple_lores"] = sum(len(v) > 1 for v in hires_to_lores.values())
    for key in ("rows", "invalid_rows", "valid_rows", "duplicate_valid_pairs"):
        counts.setdefault(key, 0)
    if counts["rows"] != counts["invalid_rows"] + counts["valid_rows"]:
        raise Refusal("TEN mapping row accounting invariant")
    return dict(counts)


EXPECTED_HMI_HEADER = (
    "Cell ID", "name", "classifier", "inputs", "outputs",
    "reconstruction_status", "final_neurotransmitter_ID", "network_level",
)
MAX_CONTACTS = 50_000
MAX_LITERAL_CHARS = 1024
MAX_TOKEN_COUNT = 650_000


@dataclass(frozen=True)
class ContactSequence:
    status: str
    records: tuple[tuple, ...] = ()


def contact_sequence(value) -> ContactSequence:
    """Strict bounded literal list of 5-tuples of scalars; never eval code.

    First validate token grammar; it excludes nested structures, names,
    operators, f-strings, calls, comprehensions and implicit concatenation.
    Then inspect an AST, requiring literal scalar types exactly.
    """
    # Author export uses n/a to mark unavailable tracing; it is neither a
    # malformed contact list nor evidence of an observed empty list.
    if value is None or (type(value) is str and value.strip().lower() in ("", "n/a")):
        return ContactSequence("missing")
    if type(value) is not str:
        return ContactSequence("malformed")
    try:
        if len(value.encode("utf-8")) > MAX_LIST_BYTES:
            return ContactSequence("malformed")
    except UnicodeError:
        return ContactSequence("malformed")
    text = value.strip()
    tokens = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            typ, raw = token.type, token.string
            if typ in (tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER):
                continue
            if typ not in (tokenize.NUMBER, tokenize.STRING, tokenize.OP):
                return ContactSequence("malformed")
            if typ == tokenize.OP and raw not in ("[", "]", "(", ")", ",", "-", "+"):
                return ContactSequence("malformed")
            if len(raw) > MAX_LITERAL_CHARS:
                return ContactSequence("malformed")
            # Python numeric literal syntax is not the identity grammar; the
            # endpoint validator below still requires a decimal exact value.
            if typ == tokenize.NUMBER and re.fullmatch(
                r"[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?",
                raw, re.ASCII,
            ) is None:
                return ContactSequence("malformed")
            if typ == tokenize.STRING and not raw.startswith(("'", '"')):
                return ContactSequence("malformed")
            tokens.append((typ, raw))
            if len(tokens) > MAX_TOKEN_COUNT:
                return ContactSequence("malformed")
    except (tokenize.TokenError, SyntaxError, IndentationError, UnicodeError):
        return ContactSequence("malformed")

    i = 0
    def take(raw):
        nonlocal i
        if i >= len(tokens) or tokens[i] != (tokenize.OP, raw):
            raise Refusal("contact literal grammar")
        i += 1

    def peek(raw):
        return i < len(tokens) and tokens[i] == (tokenize.OP, raw)

    def scalar():
        nonlocal i
        if peek("-"):
            i += 1
            if i >= len(tokens) or tokens[i][0] != tokenize.NUMBER:
                raise Refusal("invalid signed scalar")
        if i >= len(tokens) or tokens[i][0] not in (tokenize.NUMBER, tokenize.STRING):
            raise Refusal("contact scalar expected")
        i += 1

    records = 0
    try:
        take("[")
        while not peek("]"):
            take("(")
            for field in range(5):
                if field:
                    take(",")
                scalar()
            if peek(","):
                take(",")
            take(")")
            records += 1
            if records > MAX_CONTACTS:
                raise Refusal("contact record cap")
            if not peek("]"):
                take(",")
        take("]")
        if i != len(tokens):
            raise Refusal("trailing contact expression")
        # The token grammar has already bounded depth and width.
        node = ast.parse(text, mode="eval").body
        if type(node) is not ast.List or len(node.elts) != records:
            raise Refusal("outer contact AST is not a literal list")
        parsed = []
        for record in node.elts:
            if type(record) is not ast.Tuple or len(record.elts) != 5:
                raise Refusal("contact AST is not a 5-tuple")
            values = []
            for leaf in record.elts:
                if type(leaf) is ast.Constant and type(leaf.value) in (str, int, float):
                    val = leaf.value
                elif type(leaf) is ast.UnaryOp and type(leaf.op) in (ast.UAdd, ast.USub):
                    if type(leaf.operand) is not ast.Constant or type(leaf.operand.value) not in (int, float):
                        raise Refusal("nonliteral signed scalar")
                    val = leaf.operand.value * (-1 if type(leaf.op) is ast.USub else 1)
                else:
                    raise Refusal("nonliteral contact value")
                if type(val) is str and len(val) > MAX_LITERAL_CHARS:
                    raise Refusal("expanded contact string cap")
                values.append(val)
            parsed.append(tuple(values))
    except (Refusal, SyntaxError, ValueError, RecursionError, OverflowError, MemoryError):
        return ContactSequence("malformed")
    return ContactSequence("complete", tuple(parsed))


def contact_endpoint(record):
    """Conservative voxel-coordinate grammar and exact endpoint identities.

    XYZ must be uint64 integer-like values (zero allowed, no decimal/float);
    unknown endpoint is exactly the source '-' token. Fifth auxiliary field
    is not semantically interpreted; it is not a physiological strength.
    """
    endpoint, x, y, z, _aux = record
    try:
        for coordinate in (x, y, z):
            exact_id(coordinate, allow_zero=True)
        if type(endpoint) is str and endpoint == "-":
            return "unknown", None
        return "identified", exact_id(endpoint)
    except Refusal:
        return "malformed", None


def hmi_workbook_rows(blob: bytes):
    """Read only a safe bounded nested XLSX, refusing macros/XML declarations.

    Optional openpyxl dependency is required; absence is a refusal, not a skip.
    Its own parser receives bytes only after nested ZIP/XML inspection.
    No formulas are evaluated or accepted as source fields.
    """
    try:
        import openpyxl
    except ImportError as exc:
        raise Refusal("openpyxl required for HMI workbook") from exc
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as nested:
            members = safe_zip(nested)
            for name in members:
                lower = name.casefold()
                if lower.endswith((".bin", ".xlsm", ".vba")) or "externallink" in lower:
                    raise Refusal("XLSX active or external member refused")
                if lower.endswith((".xml", ".rels")):
                    try:
                        xml = nested.read(name).decode("utf-8-sig")
                    except UnicodeError as exc:
                        raise Refusal("XLSX XML not strict UTF-8") from exc
                    if "\0" in xml or re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", xml, re.I):
                        raise Refusal("XLSX XML declaration refused")
                    try:
                        root = ET.fromstring(xml)
                    except ET.ParseError as exc:
                        raise Refusal("XLSX XML parse rejected") from exc
                    for element in root.iter():
                        for key, value in element.attrib.items():
                            attr = key.rsplit("}", 1)[-1].casefold()
                            if attr == "targetmode" and value.casefold() != "internal":
                                raise Refusal("XLSX external relationship refused")
                            if attr == "target" and re.match(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)", value):
                                raise Refusal("XLSX URI relationship refused")
                            if attr == "contenttype" and any(
                                marker in value.casefold() for marker in ("macroenabled", "vba")
                            ):
                                raise Refusal("XLSX macro content type refused")
        workbook = openpyxl.load_workbook(io.BytesIO(blob), read_only=True,
                                          data_only=False, keep_links=False)
    except Refusal:
        raise
    except Exception as exc:
        raise Refusal("XLSX parser rejected workbook") from exc
    try:
        if workbook.sheetnames != ["Sheet1"]:
            raise Refusal("HMI workbook sheet contract differs")
        sheet = workbook["Sheet1"]
        if sheet.max_row is not None and sheet.max_row > MAX_ROWS + 1:
            raise Refusal("HMI worksheet row cap")
        if sheet.max_column is not None and sheet.max_column > len(EXPECTED_HMI_HEADER):
            raise Refusal("HMI worksheet column contract differs")
        # Ignore possibly false dimension declarations; validate emitted rows.
        sheet.reset_dimensions()
        iterator = iter(sheet.iter_rows())
        header = next(iterator, ())
        if tuple(cell.value for cell in header) != EXPECTED_HMI_HEADER:
            raise Refusal("HMI workbook header contract differs")
        for index, row in enumerate(iterator, 1):
            if index > MAX_ROWS or len(row) > len(EXPECTED_HMI_HEADER):
                raise Refusal("HMI worksheet row/column cap")
            # Excel empty trailing values may be omitted; no semantic default.
            values = [cell.value for cell in row]
            values += [None] * (len(EXPECTED_HMI_HEADER) - len(values))
            if any(cell.data_type in ("f", "e") for cell in row):
                raise Refusal("HMI formula/error cell refused")
            yield dict(zip(EXPECTED_HMI_HEADER, values))
    finally:
        workbook.close()


def hmi_descriptive(rows):
    """Count individual direction contacts; no combined total or graph promotion."""
    workbook = Counter()
    query_ids = set()
    per_direction = {d: Counter() for d in ("inputs", "outputs")}
    pairs = {d: set() for d in per_direction}
    for row in rows:
        workbook["rows"] += 1
        raw_query = row["Cell ID"]
        try:
            # Excel numeric cells beyond its lossless integer range cannot
            # prove identity; exact decimal text is permitted across uint64.
            if type(raw_query) is int and raw_query > (1 << 53) - 1:
                raise Refusal("unsafe Excel numeric identity")
            query = exact_id(raw_query)
        except Refusal:
            workbook["invalid_query_rows"] += 1
            continue
        workbook["duplicate_query_rows"] += query in query_ids
        query_ids.add(query)
        for direction, counts in per_direction.items():
            seq = contact_sequence(row[direction])
            counts[seq.status + "_rows"] += 1
            if seq.status != "complete":
                continue
            counts["empty_complete_rows"] += not seq.records
            counts["contacts"] += len(seq.records)
            for record in seq.records:
                status, other = contact_endpoint(record)
                counts[status + "_contacts"] += 1
                if status == "identified":
                    pair = (other, query) if direction == "inputs" else (query, other)
                    pairs[direction].add(pair)
                    counts["self_contacts"] += other == query
    workbook["unique_query_ids"] = len(query_ids)
    workbook.setdefault("invalid_query_rows", 0)
    workbook.setdefault("duplicate_query_rows", 0)
    for direction, counts in per_direction.items():
        counts["distinct_identified_directed_pairs"] = len(pairs[direction])
        for key in ("complete_rows", "missing_rows", "malformed_rows",
                    "empty_complete_rows", "contacts", "identified_contacts",
                    "unknown_contacts", "malformed_contacts", "self_contacts"):
            counts.setdefault(key, 0)
        if workbook["rows"] - workbook["invalid_query_rows"] != sum(
            counts[k] for k in ("complete_rows", "missing_rows", "malformed_rows")
        ):
            raise Refusal("HMI direction row accounting invariant")
        if counts["contacts"] != (
            counts["identified_contacts"] + counts["unknown_contacts"] +
            counts["malformed_contacts"]
        ):
            raise Refusal("HMI contact accounting invariant")
    return {
        "workbook": dict(workbook),
        **{d: dict(c) for d, c in per_direction.items()},
        "identified_pair_overlap_between_direction_tables":
            len(pairs["inputs"] & pairs["outputs"]),
        "directions_not_summed": True,
    }


def ten_size_summary(rows):
    result = Counter()
    for row in rows:
        result["rows"] += 1
        try:
            exact_id(row["pre_neuron_id"])
            exact_id(row["post_id"])
        except Refusal:
            result["invalid_endpoint_rows"] += 1
        try:
            values = [float(row[name]) for name in ("bbx", "bby", "bbz")]
            if any(not math.isfinite(x) or x < 0 for x in values):
                raise ValueError("not a nonnegative finite dimension")
        except (ValueError, OverflowError):
            result["invalid_dimension_rows"] += 1
    result.setdefault("invalid_endpoint_rows", 0)
    result.setdefault("invalid_dimension_rows", 0)
    return dict(result)


def headerless_ids(zf, name):
    counts = Counter()
    seen = set()
    with zf.open(name) as stream, io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
        for n, line in enumerate(text, 1):
            if n > MAX_ROWS or len(line) > 1024:
                raise Refusal("headerless ID row/size cap")
            counts["rows"] += 1
            try:
                ident = exact_id(line.strip())
            except Refusal:
                counts["invalid_rows"] += 1
                continue
            counts["duplicate_valid_rows"] += ident in seen
            seen.add(ident)
    counts["unique_valid_ids"] = len(seen)
    counts.setdefault("invalid_rows", 0)
    counts.setdefault("duplicate_valid_rows", 0)
    return dict(counts)


def table_inventory(zf, name, required=()):
    """Row counts only; no inference from unknown annotation columns."""
    count = sum(1 for _ in csv_rows(zf, name, required))
    return {"rows": count, "interpretation": "inventory only"}


def archive_summary(zf, role):
    files = safe_zip(zf)
    report = {
        "zip_members_including_directories": len(zf.infolist()),
        "zip_expanded_bytes": sum(i.file_size for i in zf.infolist()),
        "integrity": "directory, caps, CRC and streamed lengths checked",
        "pins": PINS[role],
        "segmentation_materialization": "not established by archive generation",
    }
    if role == "TEN":
        for d in ("incoming", "outgoing"):
            name = resolve_member(files, "TEN_analysis/" + d + "_synapses.csv")
            required = ("query_neuron", d + "_synapses", d + "_with_soma")
            report[d] = ten_direction(csv_rows(zf, name, required), d)
        name = resolve_member(files, "TEN_analysis/agglomerated_segments_and_soma_ids.csv")
        report["mapping"] = id_mapping(csv_rows(zf, name, ("lores_id", "hires_id_agglo")))
        name = resolve_member(files, "TEN_analysis/synapse_sizes.csv")
        report["synapse_sizes"] = ten_size_summary(csv_rows(
            zf, name, ("pre_neuron_id", "bbx", "bby", "bbz", "post_id")
        ))
        report["DMV_ids"] = headerless_ids(zf, resolve_member(files, "TEN_analysis/DMVIDs.csv"))
        report["DMV_input_ids"] = headerless_ids(zf, resolve_member(files, "TEN_analysis/DMV_InputsIDs.csv"))
        report["TEN_categories"] = table_inventory(zf, resolve_member(files, "TEN_analysis/TEN_cats.csv"))
    elif role == "HMI":
        workbook = resolve_member(files, "HMI_analysis/data/em_zfish1_dataframe.xlsx")
        report["contacts"] = hmi_descriptive(hmi_workbook_rows(zf.read(workbook)))
        name = resolve_member(files, "HMI_analysis/data/cave_somas_in_big_box.csv")
        report["cached_soma"] = table_inventory(
            zf, name,
            ("id", "created", "superceded_id", "valid", "classification_system",
             "cell_type", "pt_supervoxel_id", "pt_root_id", "pt_position",
             "_x", "_y", "_z", "_cell_id"),
        )
    else:
        raise Refusal("unrecognized archive role")
    return report


def run(ten: Path, hmi: Path):
    result = {
        "schema_version": 1,
        "source": SOURCE,
        "policy": POLICY,
        "schema_guide": SCHEMA_GUIDE,
        "paper": PAPER,
        "scope": ("Static 7-dpf zebrafish analysis exports only; descriptions "
                  "not physiological weights, signs, cross-release identity, "
                  "whole-brain wiring or model validation."),
        "archive_generation_note": "Receipt SHA256/MD5 pins bind known generation bytes; no network.",
        "status": "bounded_descriptive_qc_completed",
        "functional_integration_ready": False,
        "biological_validation": "not_established",
    }
    for role, path in (("TEN", ten), ("HMI", hmi)):
        blob = read_pinned(path, role)
        try:
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                result[role] = archive_summary(zf, role)
        except zipfile.BadZipFile as exc:
            raise Refusal("archive ZIP parse/CRC refused") from exc
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ten", type=Path, required=True)
    parser.add_argument("--hmi", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.ten, args.hmi)
    except Exception as exc:
        # Output contains no raw rows or IDs. Refusal text only for our own
        # controlled messages; other library exceptions can expose input.
        message = str(exc) if isinstance(exc, Refusal) else type(exc).__name__
        print(json.dumps({"status": "refused", "reason": message}, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
