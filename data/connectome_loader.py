import os
import shutil
import tempfile

import torch

from data.empirical_connectome_generator import generate_synthetic_example_datasets
from data.real_connectome_importer import RealConnectomeImporter


class ConnectomeGraphBuilder:
    def __init__(
        self,
        num_regions: int = 16,
        hub_count: int = 4,
        hidden_dim: int = 1024,
        block_size: int = 32,
        sparsity: float = 0.75,
    ):
        del hub_count, sparsity  # Retained for backward-compatible constructor calls.
        self.num_regions = int(num_regions)
        self.hidden_dim = int(hidden_dim)
        self.block_size = int(block_size)
        self.hcp_path = "data/empirical/hcp_empirical_16.npy"
        self.h01_path = "data/empirical/h01_layered_synapses.json"

        if not (os.path.exists(self.hcp_path) and os.path.exists(self.h01_path)):
            # Generate into a temporary directory and fill only missing files;
            # never overwrite a user-supplied real dataset when its companion
            # file is absent.
            os.makedirs(os.path.dirname(self.hcp_path), exist_ok=True)
            with tempfile.TemporaryDirectory() as temp_dir:
                generate_synthetic_example_datasets(temp_dir)
                generated_hcp = os.path.join(temp_dir, "hcp_empirical_16.npy")
                generated_h01 = os.path.join(temp_dir, "h01_layered_synapses.json")
                if not os.path.exists(self.hcp_path):
                    shutil.copy2(generated_hcp, self.hcp_path)
                if not os.path.exists(self.h01_path):
                    shutil.copy2(generated_h01, self.h01_path)

    def build_hcp_macro_adjacency(self) -> torch.Tensor:
        return RealConnectomeImporter.load_hcp_matrix(
            self.hcp_path,
            target_regions=self.num_regions,
        )

    def build_h01_block_sparse_mask(self) -> torch.Tensor:
        return RealConnectomeImporter.load_h01_synapse_edges(
            self.h01_path,
            hidden_dim=self.hidden_dim,
            block_size=self.block_size,
        )
