import json

import numpy as np
import torch


class RealConnectomeImporter:
    """Load externally supplied connectome matrices and signed edge lists.

    The importer does not establish data provenance. Callers must verify that
    input files are genuine measurements rather than generated examples.
    """

    @staticmethod
    def load_hcp_matrix(filepath: str, target_regions: int = 16) -> torch.Tensor:
        matrix = (
            np.load(filepath)
            if filepath.endswith(".npy")
            else np.loadtxt(filepath, delimiter=",")
        )
        if matrix.ndim != 2 or matrix.shape[0] < target_regions or matrix.shape[1] < target_regions:
            raise ValueError(
                f"Connectome matrix must be at least {target_regions}x{target_regions}; "
                f"got {matrix.shape}"
            )
        matrix = np.asarray(matrix[:target_regions, :target_regions], dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("Connectome matrix contains NaN or infinite values.")
        return torch.softmax(torch.from_numpy(matrix), dim=-1)

    @staticmethod
    def load_h01_synapse_edges(
        filepath: str,
        hidden_dim: int = 1024,
        block_size: int = 32,
    ) -> torch.Tensor:
        if hidden_dim <= 0 or block_size <= 0 or hidden_dim % block_size:
            raise ValueError("hidden_dim must be positive and divisible by block_size.")

        with open(filepath, "r", encoding="utf-8") as file:
            edges = json.load(file)
        if not isinstance(edges, list):
            raise ValueError("H01 edge data must be a JSON list.")

        block_count = hidden_dim // block_size
        signed_blocks = torch.zeros(block_count, block_count, dtype=torch.float32)
        for edge in edges:
            if not isinstance(edge, dict):
                raise ValueError("Each edge must be a JSON object.")
            pre, post = int(edge["pre"]), int(edge["post"])
            if not (0 <= pre < hidden_dim and 0 <= post < hidden_dim):
                raise ValueError(
                    f"Edge index out of range: pre={pre}, post={post}, hidden_dim={hidden_dim}"
                )
            synapses = float(edge.get("synapses", 1))
            if not np.isfinite(synapses) or synapses < 0:
                raise ValueError(f"Invalid synapse count: {synapses}")
            polarity = edge.get("e_i_type")
            if polarity not in {"excitatory", "inhibitory"}:
                raise ValueError(f"Unknown E/I polarity: {polarity!r}")
            sign = -1.0 if polarity == "inhibitory" else 1.0
            signed_blocks[pre // block_size, post // block_size] += sign * synapses

        block_sign = torch.sign(signed_blocks)
        return (
            block_sign
            .repeat_interleave(block_size, dim=0)
            .repeat_interleave(block_size, dim=1)
        )
