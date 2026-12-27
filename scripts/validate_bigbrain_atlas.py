"""Offline, read-only QA of the two pinned BigBrain 2015 volumes.

Requires NumPy; no network or output files. JSON output contains aggregates only.
Run: python validate_bigbrain_atlas.py --self-test
     python validate_bigbrain_atlas.py DIRECTORY_CONTAINING_AUTHORIZED_FILES
"""
import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import unittest

import numpy as np

PINS = (
    ("full8_1000um_optbal.nii.gz", 726447,
     "02e9c7455ff0991f47563401da569fc83fc3ff371e6bf61081aae17ad26cef6f",
     (140, 154, 121), 1.0),
    ("full8_400um_optbal.nii.gz", 10294542,
     "69942d807e14bdfca8c6dddc300076b35fa8c63f94f2485374383ccd7a573c95",
     (348, 386, 303), 0.4),
)
LIMIT = 16 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_volume(data, shape, spacing):
    require(len(data) >= 352, "short header")
    u = lambda fmt, off: struct.unpack_from("<" + fmt, data, off)
    require(u("i", 0) == (348,) and data[344:348] == b"n+1\0", "NIfTI-1 only")
    dims = u("8h", 40)
    require(dims[0] == 3 and tuple(dims[1:4]) == shape, "wrong shape")
    require(u("2h", 70) == (2, 8), "uint8 required")
    require((data[123] & 7) == 2, "spatial units must be mm")
    require(u("2h", 252) == (0, 1), "expected absent qform and scanner sform")
    require(u("3f", 108) == (352.0, 257.0, 0.0), "wrong scale or offset")
    pix = np.asarray(u("8f", 76)[1:4])
    a = np.asarray([u("4f", off) for off in (280, 296, 312)])
    require(np.isfinite(a).all() and np.isfinite(pix).all(), "nonfinite affine")
    require(np.allclose(pix, spacing, rtol=1e-6, atol=0), "unexpected spacing")
    require(np.allclose(a[:, :3], np.diag(pix), rtol=1e-6, atol=1e-9),
            "unexpected affine orientation or spacing")
    require(np.linalg.det(a[:, :3]) > 0, "singular/reflected affine")
    require(len(data) == 352 + math.prod(shape), "incorrect payload length")
    v = np.frombuffer(data, np.uint8, offset=352).reshape(shape, order="F")
    hist = np.bincount(v.ravel(order="K"), minlength=256)
    require(int(hist.sum()) == math.prod(shape), "incomplete payload scan")
    used = np.flatnonzero(hist)
    require(np.isfinite(used * 257.0).all(), "nonfinite decoded intensity")
    return v, a, {"shape_xyz": list(shape), "voxel_count": int(hist.sum()),
                  "finite_decoded_count": int(hist.sum()), "pixdim_mm": pix.tolist(),
                  "sform": a.tolist(), "sform_det_mm3": float(np.linalg.det(a[:, :3])),
                  "qform_code": 0, "sform_code": 1,
                  "stored_minmax": [int(used[0]), int(used[-1])],
                  "decoded_minmax": [int(used[0])*257, int(used[-1])*257]}


def read_pin(directory, pin):
    name, length, sha, shape, spacing = pin
    f = directory / name
    require(f.stat().st_size == length and length < LIMIT, "wrong compressed length")
    raw = f.read_bytes()
    require(len(raw) == length and hashlib.sha256(raw).hexdigest() == sha, "pin mismatch")
    expected = 352 + math.prod(shape)
    # Read beyond the expected EOF to validate gzip trailer without unbounded expansion.
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as z:
        data = z.read(expected + 1)
    require(len(data) == expected, "wrong decompressed length")
    volume, affine, meta = parse_volume(data, shape, spacing)
    meta.update(filename=name, compressed_bytes=length, decompressed_bytes=len(data),
                sha256=sha, gzip_integrity=True)
    return volume, affine, meta


def support(q, shape):
    return np.all(np.isfinite(q) & (q >= 0) &
                  (q <= np.asarray(shape)[:, None] - 1), axis=0)


def nearest(volume, q):
    require(support(q, volume.shape).all(), "nearest extrapolation")
    idx = np.floor(q + 0.5).astype(np.int64)
    return volume[tuple(idx)].astype(np.float64)


def trilinear(volume, q):
    require(support(q, volume.shape).all(), "trilinear extrapolation")
    lo = np.floor(q).astype(np.int64)
    hi = np.minimum(lo + 1, np.asarray(volume.shape)[:, None] - 1)
    frac = q - lo
    result = np.zeros(q.shape[1], dtype=np.float64)
    for k in range(8):
        bits = ((k >> 2) & 1, (k >> 1) & 1, k & 1)
        idx = tuple(hi[i] if t else lo[i] for i, t in enumerate(bits))
        weight = np.prod([frac[i] if t else 1-frac[i]
                          for i, t in enumerate(bits)], axis=0)
        result += weight * volume[idx]
    return result


def compare(ref, a, fine, b):
    m = np.linalg.solve(b[:, :3], a[:, :3])
    t = np.linalg.solve(b[:, :3], a[:, 3] - b[:, 3])
    require(np.isfinite(m).all() and np.isfinite(t).all(), "nonfinite map")
    xx, yy = np.indices(ref.shape[:2])
    xy = np.vstack((xx.ravel(), yy.ravel()))
    sums = {}
    counts = dict(reference_all=0, aligned=0, control=0, common=0,
                  common_nonendpoint=0)
    for z in range(ref.shape[2]):  # bounded slice memory
        q = np.vstack((xy, np.full(xy.shape[1], z, dtype=np.float64)))
        naive = m @ q
        mapped = naive + t[:, None]
        s0, s1 = support(naive, fine.shape), support(mapped, fine.shape)
        both = s0 & s1
        counts["reference_all"] += len(both)
        counts["aligned"] += int(s1.sum())
        counts["control"] += int(s0.sum())
        counts["common"] += int(both.sum())
        x = ref[:, :, z].ravel()[both].astype(np.float64)
        mid = (x >= 1) & (x <= 254)
        counts["common_nonendpoint"] += int(mid.sum())
        for mode, pos in (("affine", mapped[:, both]), ("origin_naive", naive[:, both])):
            for kernel in (nearest, trilinear):
                y = kernel(fine, pos)
                for subset, pick in (("all", np.ones(len(x), dtype=bool)),
                                     ("ref_1_to_254", mid)):
                    u, v = x[pick]*257, y[pick]*257
                    e = v - u
                    stats = np.array([len(u), np.abs(e).sum(), np.dot(e, e),
                                      u.sum(), v.sum(), np.dot(u, u),
                                      np.dot(v, v), np.dot(u, v)], dtype=np.float64)
                    key = (mode, kernel.__name__, subset)
                    sums[key] = sums.get(key, np.zeros(8)) + stats
    require(counts["common"] > 0, "no common support")
    rows = []
    for key, s in sorted(sums.items()):
        n, sae, sse, sx, sy, sxx, syy, sxy = s
        require(n > 0, "empty reporting subset")
        vx, vy = sxx - sx*sx/n, syy - sy*sy/n
        r = (sxy - sx*sy/n)/math.sqrt(vx*vy) if vx > 0 and vy > 0 else None
        rows.append(dict(mode=key[0], interpolation=key[1], subset=key[2],
                         n=int(n), mae=float(sae/n), rmse=math.sqrt(sse/n),
                         normalized_mae=float(sae/n/65535), pearson_r=r))
    return dict(transform=m.tolist(), translation_fine_voxels=t.tolist(),
                support=counts, comparison=rows)


def validate(directory):
    require(sum(p[1] for p in PINS) < LIMIT, "acquisition exceeds limit")
    ref, a, lo = read_pin(directory, PINS[0])
    fine, b, hi = read_pin(directory, PINS[1])
    result = compare(ref, a, fine, b)
    for name, length, sha, _, _ in PINS:
        f = directory / name
        require(f.stat().st_size == length and
                hashlib.sha256(f.read_bytes()).hexdigest() == sha, "source changed")
    result.update(source_files=[lo, hi], source_hashes_unchanged=True,
                  scope="same-specimen histological intensity comparison only")
    return result


def fixture():
    v = np.arange(8, dtype=np.uint8).reshape((2, 2, 2), order="F")
    h = bytearray(352)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, 2, 2, 2, 1, 1, 1, 1)
    struct.pack_into("<2h", h, 70, 2, 8)
    struct.pack_into("<8f", h, 76, 0, 1, 1, 1, 0, 0, 0, 0)
    struct.pack_into("<3f", h, 108, 352, 257, 0)
    h[123] = 2
    struct.pack_into("<2h", h, 252, 0, 1)
    for off, row in zip((280, 296, 312),
                        ([1,0,0,0],[0,1,0,0],[0,0,1,0])):
        struct.pack_into("<4f", h, off, *row)
    h[344:348] = b"n+1\0"
    return bytes(h) + v.ravel(order="F").tobytes()


class SyntheticTests(unittest.TestCase):
    def test_axis_and_header(self):
        v, _, meta = parse_volume(fixture(), (2,2,2), 1)
        self.assertEqual(v[1,0,0], 1)
        self.assertEqual(v[0,0,1], 4)
        self.assertEqual(meta["finite_decoded_count"], 8)

    def test_bad_header_and_payload(self):
        for data in (fixture()[:-1], fixture()+b"\0"):
            with self.assertRaises(ValueError):
                parse_volume(data, (2,2,2), 1)
        for offset, bad in ((123, 1), (252, 1)):
            data = bytearray(fixture())
            data[offset] = bad
            with self.assertRaises(ValueError):
                parse_volume(bytes(data), (2,2,2), 1)
        data = bytearray(fixture())
        struct.pack_into("<f", data, 280, 0)
        with self.assertRaises(ValueError):
            parse_volume(bytes(data), (2,2,2), 1)

    def test_interpolation(self):
        i = np.indices((3,4,5))
        v = 2 + 3*i[0] + 5*i[1] + 7*i[2]
        q = np.array([[0,.5,1.2,2],[0,1.4,2.3,3],[0,2.2,3.5,4]])
        np.testing.assert_allclose(trilinear(v,q), 2+3*q[0]+5*q[1]+7*q[2],
                                   rtol=0, atol=1e-12)
        np.testing.assert_array_equal(nearest(v,q), [2,24,43,51])
        with self.assertRaises(ValueError):
            trilinear(v, np.array([[2.1],[0],[0]]))

    def test_overlap_and_translation(self):
        # Same physical linear field, shifted fine-grid origin by -0.5 mm.
        i = np.indices((4,4,4))
        ref = (10+i[0]*4+i[1]*4+i[2]*4).astype(np.uint8)
        j = np.indices((8,9,8))
        fine = (8+j[0]*2+j[1]*2+j[2]*2).astype(np.uint8)
        a = np.column_stack((np.eye(3), [0,0,0]))
        b = np.column_stack((np.eye(3)*.5, [0,-.5,0]))
        res = compare(ref,a,fine,b)
        self.assertEqual(res["support"]["common"],64)
        rows = {(r["mode"],r["interpolation"],r["subset"]):r
                for r in res["comparison"]}
        self.assertAlmostEqual(rows["affine","trilinear","all"]["mae"],0)
        self.assertAlmostEqual(rows["origin_naive","trilinear","all"]["mae"],514)

    def test_no_overlap(self):
        v = np.ones((2,2,2), dtype=np.uint8)
        a = np.column_stack((np.eye(3),[0,0,0]))
        b = np.column_stack((np.eye(3),[100,100,100]))
        with self.assertRaises(ValueError):
            compare(v,a,v,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--self-test", action="store_true")
    opts = parser.parse_args()
    if opts.self_test:
        require(opts.directory is None, "self-test takes no directory")
        unittest.main(argv=["validate_bigbrain_atlas"], exit=True)
    else:
        require(opts.directory is not None, "authorized source directory required")
        print(json.dumps(validate(opts.directory), indent=2, allow_nan=False))
