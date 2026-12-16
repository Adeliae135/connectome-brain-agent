import os, json, torch
import numpy as np

class RealConnectomeImporter:
    @staticmethod
    def load_hcp_matrix(filepath: str, target_regions: int = 16) -> torch.Tensor:
        mat = np.load(filepath) if filepath.endswith(".npy") else np.loadtxt(filepath, delimiter=",")
        return torch.softmax(torch.tensor(mat[:target_regions, :target_regions], dtype=torch.float32), dim=-1)

    @staticmethod
    def load_h01_synapse_edges(filepath: str, hidden_dim: int = 1024, block_size: int = 32) -> torch.Tensor:
        with open(filepath, "r", encoding="utf-8") as f:
            edges = json.load(f)
        nb = hidden_dim // block_size
        sb = torch.zeros(nb, nb)
        for e in edges:
            bi, bj = (e["pre"] % hidden_dim) // block_size, (e["post"] % hidden_dim) // block_size
            sign = -1.0 if e.get("e_i_type") == "inhibitory" else 1.0
            sb[bi, bj] += sign * float(e.get("synapses", 1))
        return torch.sign(sb).repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
