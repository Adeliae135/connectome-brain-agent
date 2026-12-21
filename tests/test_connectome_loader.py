import hashlib
import json

import pytest

from data.connectome_loader import ConnectomeGraphBuilder
from data.empirical_connectome_generator import generate_synthetic_example_datasets


def _write_manifest(data_dir):
    hcp = data_dir / "hcp_empirical_16.npy"
    h01 = data_dir / "h01_layered_synapses.json"

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (data_dir / "connectome_manifest.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "datasets": {
                "hcp_macro": {
                    "source_type": "empirical",
                    "dataset_id": "hcp-young-adult",
                    "sha256": digest(hcp),
                },
                "h01_micro": {
                    "source_type": "empirical",
                    "dataset_id": "h01-c3-human-cortex",
                    "sha256": digest(h01),
                },
            },
        }),
        encoding="utf-8",
    )


def test_empirical_mode_fails_closed_when_sources_are_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="connectome_manifest"):
        ConnectomeGraphBuilder(data_dir=tmp_path)


def test_synthetic_demo_is_explicit_and_does_not_write_to_empirical_dir(tmp_path):
    builder = ConnectomeGraphBuilder(
        hidden_dim=1024, block_size=32, data_mode="synthetic_demo", data_dir=tmp_path
    )
    assert builder.hcp_path.is_file()
    assert builder.h01_path.is_file()
    assert builder.hcp_path.parent != tmp_path
    assert not list(tmp_path.iterdir())
    assert builder.build_hcp_macro_adjacency().shape == (16, 16)
    assert builder.build_h01_block_sparse_mask().shape == (1024, 1024)


def test_empirical_mode_accepts_only_manifest_verified_sources(tmp_path):
    generate_synthetic_example_datasets(str(tmp_path))
    _write_manifest(tmp_path)
    builder = ConnectomeGraphBuilder(
        hidden_dim=1024, block_size=32, data_mode="empirical", data_dir=tmp_path
    )
    assert builder.build_hcp_macro_adjacency().shape == (16, 16)
    assert builder.build_h01_block_sparse_mask().shape == (1024, 1024)


def test_empirical_mode_rejects_synthetic_provenance(tmp_path):
    generate_synthetic_example_datasets(str(tmp_path))
    _write_manifest(tmp_path)
    manifest_path = tmp_path / "connectome_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["datasets"]["hcp_macro"]["source_type"] = "synthetic_demo"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="source_type"):
        ConnectomeGraphBuilder(
            hidden_dim=1024, block_size=32, data_mode="empirical", data_dir=tmp_path
        )


def test_empirical_mode_rejects_checksum_mismatch(tmp_path):
    generate_synthetic_example_datasets(str(tmp_path))
    _write_manifest(tmp_path)
    with (tmp_path / "hcp_empirical_16.npy").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ConnectomeGraphBuilder(
            hidden_dim=1024, block_size=32, data_mode="empirical", data_dir=tmp_path
        )


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="data_mode"):
        ConnectomeGraphBuilder(data_mode="automatic")
