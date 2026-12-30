# Checked shader recipe (host-only additive candidate)

This helper is for new opt-in evaluation variants. It does not rewrite
the historical Metal fixed SELL modules, dispatch classes, native engines,
source-pin tables, benchmark results, test evidence, or defaults.

## Scope

A recipe consists of an ordered tuple of nonempty literal anchors, their
replacement strings, and positive exact occurrence counts. Check each count
against the intermediate string, then replace all its non-overlapping
occurrences. Preserve all other bytes and whitespace; no regex, case
normalization, line-ending normalization, compilation, GPU calls or
automatic ABI changes. The caller selects the anchor error reason. Invalid
recipe domains raise ValueError; a count mismatch raises RuntimeError.
A failed call publishes no output.

## Host parity evidence

The frozen references are the original shader-generation functions for
Metal activity-flag fixed SELL and packed-bitset delay-flag fixed SELL.
The nine original source dependencies are Git-blob pinned. Host fixtures
execute only the selected original string constants, string-builder
function definitions, and original group-end anchor loop, after verifying
exact source bytes. No Torch or native imports. The optional uniform CRLF
checkout representation must map exactly to the pinned LF source;
partial conversion and any other source changes are rejected. This
checkout handling is confined to the independent reference fixture. The
new helper itself never normalizes shader line endings.

The two complete generated output strings are compared byte-for-byte to
the original builders and to independently recorded SHA-256 hashes:

| Reference | Source bytes | Result bytes | Result SHA-256 |
| --- | ---: | ---: | --- |
| Activity flag | 4,477 | 4,762 | `c90cf18ea4b17db3c40edb980be91666c1e2f56a106d279b8110ff9290fd16e5` |
| Packed bitset | 4,873 | 5,326 | `9eda2fe5b61b2f65d18b7fa884e2253b2e4548efdb705357739921352db5e904` |

Synthetic cases cover dependent replacements, order mismatch, expected
counts of two and three, exact line-ending preservation, missing and extra
anchors at later steps, literal non-overlap, deletion, original variant
diagnostics, source-pin refusal, and invalid types/counts.

This is only source-generation equivalence. No GPU shader compilation,
kernel execution, checkpoint/learning execution or performance measurement
was performed. Old native qualification and artifact integrity remain
necessary, and a future variant must qualify its runtime ABI and behavior
separately before promotion.

Run the candidate tests in a source checkout:
`python -B -m unittest discover -s tests -p test_shader_recipe.py`
