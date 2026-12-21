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

## Connection configuration

No public endpoint, username, or password is hardcoded. Before running the
workflow, configure these repository Actions secrets using connection details
obtained through an authorized MICrONS/DataJoint access channel:

- `MICRONS_DJ_HOST`
- `MICRONS_DJ_USER`
- `MICRONS_DJ_PASS`
- `MICRONS_DJ_PORT` (optional; defaults to 3306)

If the required host, username, or password is missing, the workflow stops
before attempting a database connection. Credentials are passed only as
environment variables and are not written to artifacts or logs. Never paste
credentials into source code, issues, pull requests, or chat.

## Data integrity

The exporter verifies the returned rows belong to the requested session and
scan, checks required columns, rejects duplicate functional-unit keys
`(session, scan_idx, unit_id, field)` and duplicate ROI keys
`(session, scan_idx, field, mask_id)`, and aborts on over-cap results rather
than emitting a truncated mapping.

The resulting CSV can be passed to `roi_mapping.py`. Manual and automated
CAVE coregistration records must remain separate.
