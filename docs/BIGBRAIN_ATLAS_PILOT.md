# BigBrain low-resolution histological atlas pilot

## Scope and provenance

This pilot evaluates two authorized public, same-specimen anatomical reference volumes from
[BigBrainRelease.2015, Histological_Space, NIfTI](https://ftp.bigbrainproject.org/bigbrain-ftp/BigBrainRelease.2015/3D_Volumes/Histological_Space/nii/).
The project is described by [Amunts et al., Science 2013](https://doi.org/10.1126/science.1235381).
The source [license](https://ftp.bigbrainproject.org/bigbrain-ftp/License.txt) is CC BY-NC-SA 4.0.
Use is confined here to noncommercial research with attribution. Original and derived image
data are not redistributed in this packet or stored in the project repository. The source
license remains applicable to any separately shared adapted data. The metadata and aggregate
results here do not include individual source identifiers, images, spatial intensity arrays,
or derived images.

Repository baseline: verified main after PR #534, commit
`1ab10a1e60abcc3ce4b4a3d39d4d6e2439e95528`, tree
`5c8ae41739bc087041b50196c89423333836086c`.

The two original acquisition candidates were fixed before retrieval. Both official HTTPS HEAD
and GET returned HTTP 200 in the successful acquisition; the returned content lengths,
ETags and Last-Modified dates matched the prospective pins. A separate direct HEAD attempt
timed out without an HTTP result; the successful retrieval was independently performed by
the authorized acquisition worker. No alternative endpoint or account was used. The local SHA-256
fingerprints are computed from the original compressed bytes, not claimed as provider-published
cryptographic digests.

| Public original filename | Bytes | Provider ETag | Last-Modified (UTC) | Local SHA-256 |
|---|---:|---|---|---|
| full8_1000um_optbal.nii.gz | 726447 | `"11d44bd-b15af-53aadb4863200"` | 2016-08-22 19:03:36 | `02e9c7455ff0991f47563401da569fc83fc3ff371e6bf61081aae17ad26cef6f` |
| full8_400um_optbal.nii.gz | 10294542 | `"11d44c1-9d150e-53aadb9c4f800"` | 2016-08-22 19:05:04 | `69942d807e14bdfca8c6dddc300076b35fa8c63f94f2485374383ccd7a573c95` |

Total compressed acquisition: **11,020,989 bytes**, below the predeclared 16 MiB cap.
No high-resolution data were acquired.

## Integrity and coordinate semantics

Independent offline checks verified acquisition receipts, exact byte lengths and SHA-256,
gzip integrity, the single-file NIfTI-1 magic and the complete decompressed payload.
Both images store unsigned eight-bit values with slope 257 and intercept 0; observed stored
range 0–255 corresponds to decoded arbitrary intensity 0–65,535. All intensity samples are
finite. These are histological image intensities, not calibrated cell densities. Both files
declare millimetre spatial units; there is no temporal dimension. Each has qform code 0
(unset) and sform code 1, with a finite, nonsingular diagonal spatial affine.

| Nominal resolution | Shape (x,y,z) | Complete finite intensity samples | Decoded volume bytes including header | Sform origin (mm) |
|---|---|---:|---:|---|
| 1 mm | 140 × 154 × 121 | 2,608,760 | 2,609,112 | (-70.666603, -72.510002, -58.777699) |
| 0.4 mm | 348 × 386 × 303 | 40,701,384 | 40,701,736 | (-70.666603, -73.010002, -58.777699) |

The two volumes therefore do not share an equal voxel grid. The y-origin shift is −0.5 mm
for the finer grid. The sform determinants are 1 and approximately 0.064 mm³.
The 43,310,144 sample count sums two versions of one anatomical reference and is not an
independent observation count. The Histological_Space coordinate frame is not an MNI
reference. In particular, separately published BigBrain 2009b symmetric and Jülich-Brain
2009c nonlinear asymmetric frames cannot be treated as interchangeable.

## Prespecified within-source spatial QA

Use the original sforms, not a guessed translation. Map every coarse voxel center to fine
voxel coordinates with the inverse fine affine. The header-derived mapping has diagonal
2.4999999627470975 and offset [0, 1.2499999813735487, 0] fine voxels. Compare fixed nearest
neighbor (half-up index rounding) and separable trilinear interpolation on the full original
fine image. The no-origin-alignment control preserves the same index-scale transform but
sets its origin offset to zero. No registration parameters are estimated or adjusted.

Only voxel centers inside the fine-image center domain are valid. Evaluate the intersection
of both support masks; do not extrapolate beyond centers. Each mode covers
**2,590,126 / 2,608,760 (99.285714%)** coarse centers; 18,634 are excluded.
Report whole common support and a fixed reference stored-intensity subset 1–254
(779,920 centers) to disclose the influence of endpoint intensities. This is not a tissue mask.

All values below are mean absolute error (MAE), root mean square error (RMSE) in decoded
arbitrary intensity units and Pearson correlation, using identical support in each comparison.

| Support | Mode | Interpolation | MAE | RMSE | r |
|---|---|---|---:|---:|---:|
| All | Affine | Nearest | 735.286180 | 3076.507597 | 0.942284309 |
| All | Origin-naive | Nearest | 1420.906201 | 5363.318273 | 0.823092340 |
| All | Affine | Trilinear | 436.478682 | 1703.081428 | 0.981609582 |
| All | Origin-naive | Trilinear | 1119.681399 | 4156.958364 | 0.888988238 |
| Nonendpoint | Affine | Nearest | 2342.126030 | 5347.909714 | 0.816626068 |
| Nonendpoint | Origin-naive | Nearest | 4251.172855 | 9012.111514 | 0.496910746 |
| Nonendpoint | Affine | Trilinear | 1329.221295 | 2864.610441 | 0.936589545 |
| Nonendpoint | Origin-naive | Trilinear | 3358.816547 | 7083.384303 | 0.633627440 |

All-voxel affine trilinear MAE is 0.6660% of the decoded dynamic range, versus 1.7085% for
the origin-naive control; the nonendpoint results are 2.0283% and 5.1252%. This shows
the practical significance of preserving the provider's spatial affine. It does not establish
an anatomical registration accuracy, and does not show the vendor used either tested kernel
when generating its lower-resolution image. Saturated reference intensities can dominate
all-voxel metrics. No independence, population inference, neuronal segmentation,
connectivity, or external template registration is established.

## Reproducibility

The companion `validate_bigbrain_atlas.py` consumes only local, separately acquired,
hash-pinned originals. It does not download or modify files and emits only scalar aggregates
and header metadata. Run with Python 3.12 and NumPy (verified 2.3.5):

```text
python validate_bigbrain_atlas.py --self-test
python validate_bigbrain_atlas.py DIRECTORY_CONTAINING_AUTHORIZED_FILES
```

Five synthetic test groups passed (axis/header semantics, malformed inputs, interpolation
and boundary behavior, affine translation/overlap, and no-overlap rejection).
The complete real-file replay reproduced the reported metrics within floating-point rounding;
source hashes matched before and after. These checks demonstrate technical consistency only.
This packet does not implement atlas-to-atlas registration, map neuron identities, build
synapses, establish biological dynamics, or authorize model promotion.

Next scientific step: separately obtain a version-pinned, licensed anatomical segmentation
and independently verified transform to a chosen reference space; preserve spatial uncertainty
and missing data. Region/lamina priors must remain distinct from neuron-level connectome edges.
