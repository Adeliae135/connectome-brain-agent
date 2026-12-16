import os
import json
import torch
import numpy as np

class RealConnectomeImporter:
    """외부 HCP 연결 행렬(.npy/.csv) 또는 H01 시냅스 그래프(.json)를 로드해 텐서 마스크로 변환"""
    @staticmethod
    def load_hcp_matrix(filepath: str, target_regions: int = 16) -> torch.Tensor:
        if os.path.exists(filepath):
            mat = np.load(filepath) if filepath.endswith(".npy") else np.loadtxt(filepath, delimiter=",")
            mat = mat[:target_regions, :target_regions]
            return torch.softmax(torch.tensor(mat, dtype=torch.float32), dim=-1)
        raise FileNotFoundError(f"HCP matrix not found at {filepath}")

    @staticmethod
    def load_h01_synapse_edges(filepath: str, hidden_dim: int = 1024, block_size: int = 32) -> torch.Tensor:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"H01 edge file not found at {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            edges = json.load(f)  # [{"pre": int, "post": int, "synapses": int}, ...]
        num_blocks = hidden_dim // block_size
        block_counts = torch.zeros(num_blocks, num_blocks)
        for e in edges:
            bi = (e["pre"] % hidden_dim) // block_size
            bj = (e["post"] % hidden_dim) // block_size
            block_counts[bi, bj] += e.get("synapses", 1)
        mask = (block_counts > 0).float()
        return mask.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
