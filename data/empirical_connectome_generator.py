"""Generate explicitly synthetic HCP-style and H01-style demo fixtures."""
import json
import os

import numpy as np


def generate_synthetic_example_datasets(out_dir: str = "data/empirical"):
    """Write deterministic synthetic examples to the caller-selected directory."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    # HCP-style synthetic macro connectivity; this is not measured HCP data.
    hcp = np.full((16, 16), 0.05, dtype=np.float32)
    hcp[0:4, 0:4] = 0.85
    hcp[8:12, 4:8] = 0.55
    hcp[4:8, 0:4] = 0.65
    hcp[12:16, 0:4] = 0.70
    for i in range(16):
        for j in range(16):
            if i == j:
                hcp[i, j] = 1.0
            elif abs(i - j) == 1:
                hcp[i, j] = max(hcp[i, j], 0.45)
    np.save(os.path.join(out_dir, "hcp_empirical_16.npy"), hcp)

    # H01-style synthetic laminar graph; not measured H01 connectivity.
    layer_bounds = [(0, 2), (2, 12), (12, 18), (18, 26), (26, 32)]
    canonical_prob = {
        (2, 1): 0.78, (1, 3): 0.72, (3, 4): 0.64, (4, 2): 0.42,
        (1, 1): 0.68, (3, 3): 0.60, (1, 0): 0.35,
    }
    edges = []
    block_size = 32
    for source_layer, (source_start, source_end) in enumerate(layer_bounds):
        for target_layer, (target_start, target_end) in enumerate(layer_bounds):
            probability = canonical_prob.get((source_layer, target_layer), 0.08)
            for source_block in range(source_start, source_end):
                for target_block in range(target_start, target_end):
                    if rng.random() < probability:
                        count = (
                            int(rng.integers(20, 50))
                            if rng.random() < 0.02
                            else int(rng.integers(1, 4))
                        )
                        edges.append({
                            "pre": int(source_block * block_size),
                            "post": int(target_block * block_size),
                            "synapses": count,
                            "e_i_type": (
                                "inhibitory" if rng.random() < 0.20 else "excitatory"
                            ),
                        })
    with open(
        os.path.join(out_dir, "h01_layered_synapses.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(edges, file)


if __name__ == "__main__":
    generate_synthetic_example_datasets("synthetic-demo")
    print("Synthetic demo datasets written to synthetic-demo/; not empirical data.")
