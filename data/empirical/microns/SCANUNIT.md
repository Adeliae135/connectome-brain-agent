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

The workflow uses the free, read-only MICrONS release database instance
announced by a DataJoint maintainer in the MICrONS community discussion:

- Host: `db.datajoint.com`
- User: `microns`
- Password: public read-only release-database credential published in the discussion
- Port: `3306`

Source: https://github.com/AllenNeuralDynamics/openscope-community-predictive-processing/discussions/113

No user-specific credential issuance or GitHub secret setup is required for
the published read-only instance. If the service changes or an authorized
replacement endpoint is supplied, repository Actions secrets can override
the defaults: `MICRONS_DJ_HOST`, `MICRONS_DJ_USER`, `MICRONS_DJ_PASS`,
and optionally `MICRONS_DJ_PORT`. Credentials are passed only as environment
variables and are not written to artifacts or logs. Never paste private
credentials into source code, issues, pull requests, or chat.

The public endpoint and credential were announced on 2025-09-29; successful
connectivity is not assumed until a live workflow run completes.

## Data integrity

The exporter verifies the returned rows belong to the requested session and
scan, checks required columns, rejects duplicate functional-unit keys
`(session, scan_idx, unit_id, field)` and duplicate ROI keys
`(session, scan_idx, field, mask_id)`, and aborts on over-cap results rather
than emitting a truncated mapping.

The resulting CSV can be passed to `roi_mapping.py`. Manual and automated
CAVE coregistration records must remain separate.
