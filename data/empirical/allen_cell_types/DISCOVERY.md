# Metadata-only Allen Cell Types pilot discovery

Inspect a bounded, reproducible sample of mouse specimens using sweep metadata
only:

\`\`\`bash
python -m data.empirical.allen_cell_types.discover \\
  --limit 25 \\
  --min-sweeps 5 \\
  --seed 20261219 \\
  --output ./allen-pilot-candidates.json
\`\`\`

The selector ranks specimen IDs by a SHA-256 hash of the explicit seed and ID.
This avoids systematically inspecting only the lowest IDs and makes the same
sample reproducible when the input metadata order changes. Change \`--seed\` to
inspect another bounded sample.

This is a reproducible hash-ranked sample, **not** a probability sample. It
does not guarantee coverage of cortical regions, donors, transcriptomic types,
or electrophysiological classes, and it must not be described as biologically
representative. It is a practical discovery aid for choosing exact specimen
IDs after reviewing source metadata.

The command queries the mouse-only Cell Types specimen list and requests sweep
metadata for at most \`--limit\` selected specimen IDs. It does **not** fetch NWB
files, download voltage/current arrays, or write derived electrophysiology data.

The report records the selection method, seed, sampled IDs, sweep counts, and
stimulus-protocol coverage (for example, Long Square, Short Square, and Ramp).
The sweep-count filter is a convenience filter, not a data-quality assessment.

After selecting exact IDs and reviewing the Allen Institute terms, use the
separate acquisition command and its explicit noncommercial-terms
acknowledgement flag. Discovery is metadata inspection, not a license
acknowledgement or permission for NWB acquisition.
