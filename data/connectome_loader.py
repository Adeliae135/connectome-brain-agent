import os
import torch
from data.empirical_connectome_generator import generate_synthetic_example_datasets
from data.real_connectome_importer import RealConnectomeImporter

class ConnectomeGraphBuilder:
    def __init__(self, num_regions=16, hub_count=4, hidden_dim=1024, block_size=32, sparsity=0.75):
        self.num_regions = num_regions
        self.hidden_dim = hidden_dim
        self.block_size = block_size
        self.hcp_path = "data/empirical/hcp_empirical_16.npy"
        self.h01_path = "data/empirical/h01_layered_synapses.json"

        if not (os.path.exists(self.hcp_path) and os.path.exists(self.h01_path)):
            generate_synthetic_example_datasets("data/empirical")

    def build_hcp_macro_adjacency(self) -> torch.Tensor:
        return RealConnectomeImporter.load_hcp_matrix(self.hcp_path, target_regions=self.num_regions)

    def build_h01_block_sparse_mask(self) -> torch.Tensor:
        return RealConnectomeImporter.load_h01_synapse_edges(
            self.h01_path, hidden_dim=self.hidden_dim, block_size=self.block_size
        )
