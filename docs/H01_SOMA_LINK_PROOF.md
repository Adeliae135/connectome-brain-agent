# Human H01: conservative soma-linked structural cell classes

Independent public C3 files from [H01 Released Data](https://h01-release.storage.googleapis.com/data.html)
(CC BY 4.0): the prior pinned synapse export 20210729 and the C3 20210601
soma table, generation 1634603773378964, 6,258,384 bytes, SHA256
cc38c8670bbeb3d61f58af44a529392111a59196ca0b9e0f74849b0afe1ffaff.
Soma table available at the pinned GCS URL in the aggregate report.
The dates differ; use exact same C3 representative ID only when strict
and manual representative fields agree **and** the ID is unique in both.
No nearest-neighbor spatial inference and no ambiguous assignments.

Table: 49,379 soma rows, 45,079 equal unique representatives (15,238
source-neuron-class rows). Exact ID intersection on the original synapse
shard produced 19,355 soma-linked segment vertices; 4,582 have an edge
to another matched vertex. 2,775 source directed pairs and 2,822 synapse
annotations between matched vertices. Filter the neuronal-class subset
(includes source-labeled spiny and unclassified neurons, excludes
C_SHAPED, which the official [gallery](https://h01-release.storage.googleapis.com/gallery.html)
associates with glial cells): 13,693 vertices, 1,230 edge-participating,
680 directed pairs, 690 synapse annotations. Restricted to source labels
PYRAMIDAL and INTERNEURON only: 11,785 vertices, 1,005 participating,
549 directed pairs, 557 synapse records.

This is a structural cross-file identity match, not proof of whole
cell reconstruction, verified neurotransmitter identity or synaptic
efficacy. Non-neuronal source annotations are kept in the aggregate
and are not asserted to be physiological synapses. Source taxonomy is
retained, no E/I mapping applied. The graph is one sparse arbitrary
shard, and absence of an edge is not evidence of absence of biological
connectivity. No raw IDs, coordinates, or rows are published. Reproduce
from both exact pinned inputs:
`python -m data.microconnectome.h01_soma_link_proof --synapses <shard> --somas <csv> --output <new-summary.json>`.
