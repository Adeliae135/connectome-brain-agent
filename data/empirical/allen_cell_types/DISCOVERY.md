# Metadata-only Allen Cell Types pilot discovery

Before selecting specimen IDs for the acquisition command, inspect a bounded
set of mouse specimens using sweep metadata only:

\`\`\`bash
python -m data.empirical.allen_cell_types.discover \\
  --limit 25 \\
  --min-sweeps 5 \\
  --output ./allen-pilot-candidates.json
\`\`\`

This operation queries the mouse-only Cell Types specimen list and requests
sweep metadata for at most the first limit specimen IDs in ascending ID
order. It does **not** fetch NWB files, download voltage/current arrays, or
write derived electrophysiology data.

The report includes sweep counts and stimulus-protocol coverage (for example,
Long Square, Short Square, and Ramp). Use it to choose a small, explicit pilot
subset. A high sweep count or protocol mix does not establish that a specimen
is representative of a neuron class or brain region. Review the source metadata
and primary dataset documentation before acquisition.

After selecting exact IDs and reviewing the Allen Institute terms, use the
separate acquire command and its explicit noncommercial-terms acknowledgement
flag. Discovery is metadata inspection, not a license acknowledgement.
