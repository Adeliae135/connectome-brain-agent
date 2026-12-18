"""Strict, provenance-checked connectome loading.

Empirical datasets are never synthesized or silently substituted. Synthetic
examples are available only through the explicit synthetic_demo mode.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import torch

from data.empirical_connectome_generator import generate_synthetic_example_datasets
from data.real_connectome_importer import RealConnectomeImporter


class ConnectomeGraphBuilder:
    """Load distinct macro/micro connectome inputs with explicit provenance."""

    def __init__(
        self,
        num_regions: int = 16,
        hub_count: int = 4,
        hidden_dim: int = 1024,
        block_size: int = 32,
        sparsity: float = 0.75,
        *,
        data_mode: str = "empirical",
        data_dir: str | Path = "data/empirical",
        manifest_path: str | Path | None = None,
    ):
        # Keep legacy constructor arguments accepted; they do not alter source data.
        del hub_count, sparsity
        if data_mode not in {"empirical", "synthetic_demo"}:
            raise ValueError("data_mode must be 'empirical' or 'synthetic_demo'")
        if num_regions <= 0 or hidden_dim <= 0 or block_size <= 0:
            raise ValueError("num_regions, hidden_dim, and block_size must be positive")
        if hidden_dim % block_size:
            raise ValueError("hidden_dim must be divisible by block_size")

        self.num_regions = int(num_regions)
        self.hidden_dim = int(hidden_dim)
        self.block_size = int(block_size)
        self.data_mode = data_mode
        self.data_dir = Path(data_dir)
        self.hcp_path = self.data_dir / "hcp_empirical_16.npy"
        self.h01_path = self.data_dir / "h01_layered_synapses.json"
        self.manifest_path = (
            Path(manifest_path) if manifest_path
            else self.data_dir / "connectome_manifest.json"
        )
        self._temporary_directory = None

        if self.data_mode == "synthetic_demo":
            self._temporary_directory = tempfile.TemporaryDirectory(
                prefix="connectome-demo-"
            )
            demo_dir = Path(self._temporary_directory.name)
            generate_synthetic_example_datasets(str(demo_dir))
            self.hcp_path = demo_dir / "hcp_empirical_16.npy"
            self.h01_path = demo_dir / "h01_layered_synapses.json"
        else:
            self._validate_empirical_sources()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _validate_empirical_sources(self) -> None:
        required_files = (self.hcp_path, self.h01_path, self.manifest_path)
        missing = [str(path) for path in required_files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Empirical connectome mode requires source files and a verified "
                "connectome_manifest.json. Missing: " + ", ".join(missing)
                + ". Use data_mode='synthetic_demo' only for tests/demos."
            )

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != "1.0":
            raise ValueError("Unsupported connectome manifest schema_version")
        datasets = manifest.get("datasets")
        if not isinstance(datasets, dict):
            raise ValueError("Connectome manifest must contain a datasets object")

        expected = {
            "hcp_macro": (self.hcp_path, "hcp-young-adult"),
            "h01_micro": (self.h01_path, "h01-c3-human-cortex"),
        }
        for key, (path, dataset_id) in expected.items():
            entry = datasets.get(key)
            if not isinstance(entry, dict):
                raise ValueError(f"Manifest is missing datasets.{key}")
            if entry.get("source_type") != "empirical":
                raise ValueError(
                    f"datasets.{key} must declare source_type='empirical'"
                )
            if entry.get("dataset_id") != dataset_id:
                raise ValueError(
                    f"datasets.{key} must identify dataset_id={dataset_id!r}"
                )
            actual_hash = self._sha256(path)
            if entry.get("sha256") != actual_hash:
                raise ValueError(
                    f"SHA-256 mismatch for {path}; refusing unverified empirical data"
                )

    def build_hcp_macro_adjacency(self) -> torch.Tensor:
        return RealConnectomeImporter.load_hcp_matrix(
            str(self.hcp_path),
            target_regions=self.num_regions,
        )

    def build_h01_block_sparse_mask(self) -> torch.Tensor:
        return RealConnectomeImporter.load_h01_synapse_edges(
            str(self.h01_path),
            hidden_dim=self.hidden_dim,
            block_size=self.block_size,
        )
