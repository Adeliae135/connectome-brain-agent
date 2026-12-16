import torch
import numpy as np

class ConnectomeGraphBuilder:
    def __init__(self, num_regions=64, hub_count=8, hidden_dim=1024, block_size=32, sparsity=0.75):
        self.num_regions = num_regions
        self.hub_count = hub_count
        self.hidden_dim = hidden_dim
        self.block_size = block_size
        self.sparsity = sparsity

    def build_hcp_macro_adjacency(self) -> torch.Tensor:
        adj = torch.rand(self.num_regions, self.num_regions) * 0.2
        adj[:self.hub_count, :self.hub_count] += 0.8
        adj[:self.hub_count, :] += 0.4
        adj[:, :self.hub_count] += 0.4
        adj.fill_diagonal_(1.0)
        return torch.softmax(adj, dim=-1)

    def build_h01_block_sparse_mask(self) -> torch.Tensor:
        num_blocks = self.hidden_dim // self.block_size
        block_probs = torch.rand(num_blocks, num_blocks)
        for i in range(num_blocks):
            for j in range(num_blocks):
                if abs(i - j) <= 1:
                    block_probs[i, j] += 0.5
                elif np.random.rand() < 0.03:
                    block_probs[i, j] += 0.9
        threshold = torch.quantile(block_probs, self.sparsity)
        block_mask = (block_probs >= threshold).float()
        return block_mask.repeat_interleave(self.block_size, dim=0).repeat_interleave(self.block_size, dim=1)
