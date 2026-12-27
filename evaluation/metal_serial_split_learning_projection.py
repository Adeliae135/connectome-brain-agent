"""Opt-in exact serial group-ended split keys for dynamic FP32 Metal emission.

The original packed source/group/row key is retained and guarded. The
candidate uses checked 16-bit source and 8-bit learned-row-offset planes
plus eight cumulative byte endpoints per target. No arithmetic changes.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

BASE_COMMIT = "4f78e24ab5b1486b4835484d6ea2ac7ea219ce86"
BASE_TREE = "c79e3d18da0b0e4111d080cd55039cbea20ce046"
SOURCE_SHA256 = {
    "evaluation/native_metal_learning_chunk.py": "1f7a21e3d818f28e33472a9baeabdd792dbaecf8dbac3e7c71eed4295cc5550c",
    "evaluation/native_metal_contiguous_budget.py": "5824b4c1411b001ad4c31df4e26494aae85a83c5f7fb582416c3d278ad64dec6",
    "evaluation/metal_contiguous_budget.py": "f05bbb001e932a4d805773c04d71842a0374d6fe7010dca86dc81d9290a09264",
}
MAX_NEURONS = 65536
MAX_EDGES = 1048576
MAX_DEGREE = 255


def verify_sources(root=None):
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    for path, expected in SOURCE_SHA256.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise RuntimeError("serial split source drift: " + path)


def _bounded_int(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def _array(a, dtype, shape):
    return (type(a) is np.ndarray and a.dtype == np.dtype(dtype)
            and a.shape == shape and a.flags.c_contiguous)


def split_group_layout(ptr, degree, key, target_ptr, present, n, e, d=4):
    """Prove source/group/row reconstruction and old row bijection before binding.

    All arrays are owning or read-only CPU views of the original checked
    private layout. Original canonical target-major row order is unchanged.
    Degree and padding caps are exact refusal conditions, not truncation.
    """
    if (sys.byteorder != "little" or not _bounded_int(n, 1, MAX_NEURONS)
            or not _bounded_int(e, 1, MAX_EDGES) or type(d) is not int or d != 4):
        raise ValueError("serial split bounded four-delay domain")
    if type(key) is not np.ndarray or key.ndim != 1:
        raise ValueError("serial split key shape")
    p = int(key.size)
    blocks = (n + 31) // 32
    if not e <= p <= 2 * e:
        raise ValueError("serial split padded slots exceed declared cap")
    if not (_array(ptr, np.int32, (blocks + 1,))
            and _array(degree, np.int32, (n,))
            and _array(key, np.int32, (p,))
            and _array(target_ptr, np.int32, (n + 1,))
            and _array(present, np.uint8, (8,))):
        raise ValueError("serial split layout dtype/shape/contiguity")
    # int64 pointer differences, avoiding overflow from malformed int32.
    q = ptr.astype(np.int64)
    b = target_ptr.astype(np.int64)
    deg = degree.astype(np.int64)
    if (q[0] != 0 or q[-1] != p or np.any(np.diff(q) < 0)
            or np.any(np.diff(q) % 32) or b[0] != 0 or b[-1] != e
            or np.any(deg < 0) or np.any(deg > MAX_DEGREE)
            or not np.array_equal(np.diff(b), deg)
            or np.any(present > 1)):
        raise ValueError("serial split pointer/degree/group bounds")
    if np.any(deg > np.diff(q)[np.arange(n) // 32] // 32):
        raise ValueError("serial split degree exceeds SELL block")

    target = np.repeat(np.arange(n, dtype=np.int64), deg)
    row_rank = np.arange(e, dtype=np.int64) - b[target]
    block = target // 32
    addr = q[block] + 32 * row_rank + target % 32
    if (np.any(addr < q[block]) or np.any(addr >= q[block + 1])
            or np.any(addr < 0) or np.any(addr >= p)):
        raise ValueError("serial split live slot outside checked block")
    live_mask = np.zeros(p, dtype=np.bool_)
    live_mask[addr] = True
    if int(live_mask.sum()) != e or np.any(key[~live_mask] != 0):
        raise ValueError("serial split live slot identity/padding drift")
    live = key[addr].astype(np.int64)
    sb = max(1, (n - 1).bit_length())
    src = live & ((1 << sb) - 1)
    group = (live >> sb) & 7
    offset = live >> (sb + 3)
    if (np.any(live < 0) or np.any(src >= n) or np.any(offset < 0)
            or np.any(offset >= deg[target]) or np.any(offset > MAX_DEGREE)
            or np.any(present[group] != 1)):
        raise ValueError("serial split live source/group/row bounds")
    if np.any((target[1:] == target[:-1]) & (group[1:] < group[:-1])):
        raise ValueError("serial split group order changed")
    rows = b[target] + offset
    # All target-major learned rows are used exactly once, not sorted or
    # relabeled by this candidate. Duplicate targets and source edges are valid.
    if not np.all(np.bincount(rows, minlength=e) == 1):
        raise ValueError("serial split learned row mapping is not bijective")

    counts = np.bincount(target * 8 + group, minlength=n * 8).reshape(n, 8)
    ends = np.cumsum(counts, axis=1)
    if not np.array_equal(ends[:, -1], deg) or np.any(ends > MAX_DEGREE):
        raise ValueError("serial split endpoint partition mismatch")
    words = np.zeros((2, n), dtype=np.uint32)
    for g in range(8):
        words[g // 4] |= ends[:, g].astype(np.uint32) << (8 * (g % 4))
    decoded = np.stack([(words[g // 4] >> (8 * (g % 4))) & 255
                        for g in range(8)], axis=1)
    if not np.array_equal(decoded, ends):
        raise ValueError("serial split endpoint round trip failed")

    planes = np.zeros(3 * p, dtype=np.uint8)
    src_plane = planes[:2 * p].view("<u2")
    off_plane = planes[2 * p:]
    src_plane[addr] = src.astype(np.uint16)
    off_plane[addr] = offset.astype(np.uint8)
    # Recover the complete old key, deriving group solely from new endpoints.
    actual_group = np.zeros(e, dtype=np.int64)
    for g in range(8):
        actual_group += row_rank >= decoded[target, g]
    if np.any(actual_group >= 8):
        raise ValueError("serial split endpoint decode escaped group")
    rebuilt = (src_plane[addr].astype(np.int64) | (actual_group << sb)
               | (off_plane[addr].astype(np.int64) << (sb + 3)))
    if not np.array_equal(rebuilt, live):
        raise ValueError("serial split old key reconstruction failed")
    if np.any(src_plane[~live_mask]) or np.any(off_plane[~live_mask]):
        raise ValueError("serial split padding changed")
    return planes, words.view(np.int32), {
        "padded_slots": p,
        "max_degree": int(deg.max()),
        "old_key_bytes": 4 * p,
        "split_key_bytes": 3 * p,
        "packed_group_end_bytes": 8 * n,
        "extra_resident_with_guard_bytes": 2 * (3 * p + 8 * n),
        "logical_old_live_key_bytes_per_step": 4 * e,
        "logical_new_live_key_and_end_bytes_per_step": 3 * e + 8 * n,
    }


def _one(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError("serial split verified shader anchor changed")
    return text.replace(before, after)


def serial_split_source(source, n):
    """Replace only emission traversal in the already pinned contiguous-budget source."""
    if not _bounded_int(n, 1, MAX_NEURONS):
        raise ValueError("serial split source domain")
    begin = source.index("kernel void emit_project(")
    end = source.index("inline float clip_local", begin)
    fragment = source[begin:end]
    sb = max(1, (n - 1).bit_length())
    # Check the exact expected source structure before replacing the loop.
    prefix = "    bool valid=true;\n    int g=0;\n    float sum=0.0f;"
    old_load = f"int source=packed&{(1 << sb) - 1},offset=packed>>{sb + 3};"
    required = ("const device int* key [[buffer(4)]]",
                "const device int* target_ptr [[buffer(5)]]",
                "if(row_base<0||row_end<row_base||row_end>e||row_end-row_base!=end)",
                "int address=base+rank*32+lane,packed=key[address],group=",
                "if(sp[t*n+source])sum=sum+weights[row];",
                old_load)
    if any(fragment.count(a) != 1 for a in required):
        raise RuntimeError("serial split original emission fragment changed")
    if fragment.count("float next=ring[pos]+sum;") != 2 or fragment.count("ring[pos]=next;") != 2:
        raise RuntimeError("serial split original flush anchors changed")
    tail = "    ok[i]=int(bool(ok[i])&&valid&&rank==end);"
    if fragment.count(prefix) != 1 or fragment.count(tail) != 1:
        raise RuntimeError("serial split original emission loop changed")
    fragment = _one(fragment,
        "constant int* time_step [[buffer(11)]],uint tid [[thread_position_in_grid]]) {",
        """constant int* time_step [[buffer(11)]],
    const device uchar* split [[buffer(12)]],
    const device int* group_ends [[buffer(13)]],
    uint tid [[thread_position_in_grid]]) {""")
    p = fragment.index(prefix)
    q = fragment.index(tail, p)
    new = """    if(d!=4||n>65536||e<1||e>1048576||slots<e||slots>2*e){
        ok[i]=0;return;
    }
    if(end>255){ok[i]=0;return;}
    const device ushort* source_keys=reinterpret_cast<const device ushort*>(split);
    const device uchar* local_rows=split+2*slots;
    uint word0=as_type<uint>(group_ends[i]),word1=as_type<uint>(group_ends[n+i]);
    bool valid=true;
    for(int g=0;g<8;++g){
        uint word=(g<4)?word0:word1;
        int group_end=int((word>>uint(8*(g&3)))&255u);
        if(group_end<rank||group_end>end||(!present[g]&&group_end!=rank)){
            ok[i]=0;return;
        }
        float sum=0.0f;
        for(;rank<group_end;++rank){
            int address=base+rank*32+lane;
            int source=int(source_keys[address]),offset=int(local_rows[address]);
            if(offset<0||offset>=row_end-row_base){ok[i]=0;return;}
            int row=row_base+offset;
            if(source<0||source>=n||row<0||row>=e){ok[i]=0;return;}
            if(sp[t*n+source])sum=sum+weights[row];
        }
        if(present[g]){
            int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;
            device float* ring=g%2?pi:pe;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0.0f&&isfinite(next)&&next>=0.0f;
            ring[pos]=next;
        }
    }
"""
    # The original key pointer/ABI remains attached; the existing full
    # per-chunk guard and exact one-time reconstruction protect the old
    # group/order conditions for each live slot. Group endpoints now checked
    # inside each target thread, including absent and empty groups.
    return source[:begin] + fragment[:p] + new + fragment[q:] + source[end:]
