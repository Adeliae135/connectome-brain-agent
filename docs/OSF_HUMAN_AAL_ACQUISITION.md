# OSF human AAL acquisition: bounded first source verification

Source: Škoch et al. (2022), DOI 10.1038/s41597-022-01596-9; data DOI 10.17605/OSF.IO/YW5VF, official OSF project yw5vf, CC BY 4.0. This is an independent human regional probabilistic-tractography cohort, not HCP, measured individual synapses, or a complete human microconnectome.

The separately frozen metadata manifest selected the first five matched normalized and raw-count matrices and the AAL atlas labels. Following a temporary download timeout, one normal official version-pinned acquisition on a writable cloud workspace obtained all 11 original files, exactly 721,570 bytes. Every size, SHA-256 and MD5 matched the prespecified source pin before parsing. No raw matrix or individual demographic/clinical records are committed. Historical manifest fields describe the earlier metadata-only stage and are intentionally unchanged.

The original validator rejected the source label CSV: the literal header is `ROI number;ROI name`, with rows numbered 1–90. The separate label-schema candidate `osf_aal_qc_actual.py` adds only that exact semicolon-header path and strict consecutive indices, two fields and unique names. Ten synthetic tests pass (original nine plus semicolon cases). All source labels pass the corrected schema. The original raw-count gate still fails: source values are finite and nonnegative but 29,043 of 40,500 entries are not integers. Maximum deviations from nearest integers by matrix are 0.000202, 0.0002165, 0.000267, 0.0002455 and 0.0003255; none exceed 0.01. This is a descriptive diagnosis, not authority to round or repair counts. The article specifies raw streamline numbers and no symmetrization but does not establish export rounding precision. Exact-count agreement is **not established**.

Separately, all five normalized matrices preserve source AAL order, 90×90 shape, finite values in [0,1], and zero diagonals. Their asymmetry remains visible; row sums need not equal one. These are seed-to-visited-region tractography estimates, not axonal direction or physiological weights, and no raw count/probability equivalence or biological validation is claimed. The descriptive replay reproduces the independently captured aggregate exactly.

Reproduction from the private, source-verified acquisition folder:
```sh
python scripts/osf_aal_qc_actual.py --test
python scripts/osf_aal_qc_actual.py --manifest data/empirical/osf_human_aal/frozen_manifest.json --root <verified-source-root>
python scripts/osf_aal_descriptive_qc.py --manifest data/empirical/osf_human_aal/frozen_manifest.json --root <verified-source-root>
```
The second command must retain the negative raw-count result. No change to production network, default model, or data-use permissions.
