# Actual HMI output-only induced topology

The source is the same verified static Fish1 HMI archive and exact prior QC report recorded in the output-only topology protocol. Root executed the pinned adapter locally with the private original, without reacquisition or execution of source archive code. Ten synthetic tests passed; actual workbook and output-only counters exactly reproduced the earlier verified aggregates. No raw identifiers, adjacency, or contact list is published here; the report includes only aggregate statistics and a private topology digest.

Observed output-only graph: 841 exact workbook-referenced identifier vertices, 1,212 positive directed pairs and 1,509 identified contact entries; 799 vertices have missing output records, and unobserved pairs are not proof of absence. The deterministic directed FIFO selection retained a 64-vertex induced subset, 65 positive directed pairs and 77 observed identified contacts. Boundary accounting: inside 65/77, from inside to outside 165/211, from outside to inside 66/83, outside 916/1,138 (pairs / contact multiplicities); these add to the full graph. Only four selected vertices have parsed output rows, remaining 60 missing; graph completeness is not asserted.

The separate eight-step engineering binary transport reached 63 distinct downstream vertices at step one; dense/sparse transport matched exactly. The all-edge-removed control reached no other vertex. Contact multiplicity was preserved in the structural graph but not used as a measured physiological weight. No E/I sign, delay or efficacy is inferred. This is a bounded structural graph and engineering control, **not neuronal spiking, biological validation or production simulator integration**.

```sh
python -m pytest tests/test_fish1_hmi_output_topology.py -q
python -m scripts.fish1_hmi_output_topology --hmi <private-HMI_analysis.zip>
```
The actual report was reproduced from source-pinned bytes. Retain original source-use terms, no raw public release or unverified cross-archive join.
