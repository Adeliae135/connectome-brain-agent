"""Tests for bounded MICrONS ScanUnit acquisition."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from data.empirical.microns.scanunit_acquisition import (
    HARD_MAX_ROWS,
    REQUIRED_COLUMNS,
    _normalize_rows,
    acquire,
    query_scanunit_rows,
)


def make_row(**overrides):
    row = {
        "session": 7, "scan_idx": 4, "unit_id": 9291, "field": 2,
        "mask_id": 13, "um_x": 10, "um_y": 20, "um_z": 30,
        "px_x": 4, "px_y": 5, "ms_delay": 0,
    }
    row.update(overrides)
    return row


class FakeRelation:
    def __init__(self, rows):
        self.rows = rows
        self.heading = SimpleNamespace(names=list(REQUIRED_COLUMNS))
        self.restriction = None
        self.limit_value = None

    def __and__(self, restriction):
        self.restriction = restriction
        return self

    def fetch(self, as_dict=False, limit=None):
        self.limit_value = limit
        assert as_dict is True
        rows = [
            row for row in self.rows
            if row["session"] == self.restriction["session"]
            and row["scan_idx"] == self.restriction["scan_idx"]
        ]
        return rows[:self.limit_value]


class FakeConnection:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeDataJoint:
    def __init__(self, rows):
        self.config = {}
        self.relation = FakeRelation(rows)
        self.connection = FakeConnection()
        self.relation_seen = None

    def conn(self):
        return self.connection

    def VirtualModule(self, module_name, schema_name):
        assert module_name == "microns_nda"
        assert schema_name == "microns_phase3_nda"
        return SimpleNamespace(ScanUnit=self.relation)


class ScanUnitAcquisitionTests(unittest.TestCase):
    def test_normalizes_one_scan(self):
        rows = _normalize_rows([make_row()], 7, 4)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["mask_id"], 13)

    def test_rejects_rows_from_another_scan(self):
        with self.assertRaisesRegex(ValueError, "escaped requested scan"):
            _normalize_rows([make_row(session=8)], 7, 4)

    def test_rejects_duplicate_functional_key(self):
        with self.assertRaisesRegex(ValueError, "Duplicate ScanUnit functional-unit key"):
            _normalize_rows([make_row(), make_row(mask_id=14)], 7, 4)

    def test_rejects_duplicate_roi_mask_key(self):
        with self.assertRaisesRegex(ValueError, "Duplicate ScanUnit ROI-mask key"):
            _normalize_rows([make_row(), make_row(unit_id=9292)], 7, 4)

    def test_missing_connection_secrets_fail_before_connecting(self):
        fake = FakeDataJoint([make_row()])
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "DJ_HOST, DJ_USER and DJ_PASS"):
                query_scanunit_rows(
                    session=7, scan_idx=4, max_rows=20, datajoint_module=fake
                )
        self.assertFalse(fake.connection.closed)
        self.assertEqual(fake.relation.limit_value, None)

    def test_server_side_scan_restriction_and_limit(self):
        rows = [make_row(), make_row(session=8, unit_id=2)]
        fake = FakeDataJoint(rows)
        with patch.dict(os.environ, {"DJ_HOST": "db.example", "DJ_USER": "reader", "DJ_PASS": "not-logged"}):
            result = query_scanunit_rows(
                session=7, scan_idx=4, max_rows=20, datajoint_module=fake
            )
        self.assertEqual(len(result), 1)
        self.assertEqual(fake.relation.limit_value, 21)
        self.assertEqual(fake.relation.restriction, {"session": 7, "scan_idx": 4})
        self.assertTrue(fake.connection.closed)

    def test_aborts_when_over_cap_without_writing_partial_csv(self):
        def over_cap_query(**kwargs):
            return [make_row() for _ in range(kwargs["max_rows"] + 1)]

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                acquire(
                    session=7, scan_idx=4, max_rows=1,
                    output_dir=Path(directory), query_fn=over_cap_query,
                )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_hard_ceiling_is_bounded(self):
        self.assertEqual(HARD_MAX_ROWS, 100_000)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "hard safety ceiling"):
                acquire(
                    session=7, scan_idx=4, max_rows=HARD_MAX_ROWS + 1,
                    output_dir=Path(directory), query_fn=lambda **_: [],
                )


if __name__ == "__main__":
    unittest.main()
