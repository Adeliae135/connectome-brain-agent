"""Verify separately archived mock v1 and hardened v2 evidence; no actual storage."""
import hashlib
import json
from pathlib import Path
import unittest

from scripts import human_noise_binary_checkpoint as checkpoint

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "evaluation/fixtures/binary_checkpoint_v1/human_noise_binary_checkpoint.py.txt": "df49048fcb145ed3cce07c627ad0af931586f240b57f0235446391e20b532699",
    "evaluation/fixtures/binary_checkpoint_v1/test_human_noise_binary_checkpoint.py.txt": "048f25273e33da2fe4b51f821f16edb21136b757fde17c0df0c17551e52415b6",
    "docs/HUMAN_NOISE_BINARY_CHECKPOINT_PROSPECTIVE.md": "2e2030307002123ee93f115f84a88c2bba99e8dec5058f81dcf8f4558107b494",
    "evaluation/results/human_noise_binary_checkpoint_synthetic.json": "9c4c94694a6dc2cb0efae16dce827b5fecb720a1ebabb1b13b6b31273f7e873c",
    "scripts/human_noise_binary_checkpoint.py": "e8412f625cbd5c76798d984e74629567641af336528785c281b2344002e631d4",
    "tests/test_human_noise_binary_checkpoint.py": "6f22e06b13de48a4446645f5d486d1b834b94ea8796514dd66df14c98ef4802b",
    "docs/HUMAN_NOISE_BINARY_CHECKPOINT_HARDENING.md": "ae019e9f4c4041c7a718aa51de6321b1935d605dc06ada7485ffc8ecf0e5c468",
    "evaluation/results/human_noise_binary_checkpoint_hardened_synthetic.json": "c40c8f6c07fc15c5010354092c96a7e2b08458bfbd91c4c34eeca3a387818834"
}


class BinaryCheckpointEvidenceArchive(unittest.TestCase):
    def test_immutable_receipts_and_historical_source(self):
        for path, expected in PINS.items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)
        old = json.loads((ROOT / "evaluation/results/human_noise_binary_checkpoint_synthetic.json").read_bytes())
        new = json.loads((ROOT / "evaluation/results/human_noise_binary_checkpoint_hardened_synthetic.json").read_bytes())
        self.assertEqual(old["actual_test"]["passed"], 7)
        self.assertEqual(new["actual_test"]["passed"], 11)
        self.assertIs(old["no_model_promotion"], True)
        for flag in ("actual_long_or_real_run", "backend_upload", "provider_persistence_verified"):
            self.assertIs(old["scope"][flag], False)
        for flag in ("provider_durability_proven", "actual_external_witness", "raw_or_human_access",
                     "long_run", "model_promotion"):
            self.assertIs(new["limits"][flag], False)
        self.assertIs(new["prior"]["result_preserved_exact"], True)
        self.assertFalse(checkpoint.InMemoryWitness.production_durable)
        with self.assertRaisesRegex(ValueError, "no_independent_authorized_durable_backend"):
            checkpoint.production_continuation()


if __name__ == "__main__":
    unittest.main()
