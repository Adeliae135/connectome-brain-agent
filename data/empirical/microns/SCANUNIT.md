# MICrONS ScanUnit acquisition

This workflow queries the MICrONS DataJoint `microns_phase3_nda.ScanUnit`
relation for one explicitly selected recording. The restriction is applied
server-side using both `session` and `scan_idx`. It never fetches the global
table or downloads the full SQL database dump.

## Run

From GitHub Actions, select **MICrONS ScanUnit Mapping Acquisition**, enter
the session and scan index, and keep the default 50,000-row cap unless the
specific scan is known to require more. The hard ceiling is 100,000 rows.

The workflow uploads a CSV and manifest for 30 days. The manifest records
the exact restriction, row cap, returned count, file size, SHA-256, and the
fact that no full database dump or global ScanUnit table was fetched.

## Connection

The workflow uses the publicly announced MICrONS read-only DataJoint
instance as its default. The announcement is from a MICrONS database
maintainer in the public MICrONS community discussion. Publicly posted
connection defaults are not guaranteed to remain available. If they rotate,
set repository Actions secrets:

- `MICRONS_DJ_HOST`
- `MICRONS_DJ_USER`
- `MICRONS_DJ_PASS`
- `MICRONS_DJ_PORT` (optional; defaults to 3306)

The credentials are used only as process environment variables and are not
written to the artifact. Never put private credentials in source control.

## Data integrity

The exporter verifies the returned rows belong to the requested session and
scan, checks required columns, rejects duplicate functional-unit keys
`(session, scan_idx, unit_id, field)` and duplicate ROI keys
`(session, scan_idx, field, mask_id)`, and aborts on over-cap results rather
than emitting a truncated mapping.

The resulting CSV can be passed to `roi_mapping.py`. Manual and automated
CAVE coregistration records must remain separate.
