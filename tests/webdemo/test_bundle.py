"""Dựng KGBundle từ đối tượng kg của fuselinker_plus."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np

from webdemo.bundle import bundle_from_kg


class _StubInner:
    index2entity = {0: "A", 1: "B"}
    index2relation = {0: ("head", "TREATS", "tail")}


class _StubKG:
    def __init__(self, data_dir: str):
        self.kg = _StubInner()
        self.data_dir = data_dir
        self.num_nodes = 2
        self.num_rels = 1
        self.train_data = np.array([[0, 0, 1]], dtype=np.int64)
        self.valid_data = np.zeros((0, 3), dtype=np.int64)
        self.test_data = np.zeros((0, 3), dtype=np.int64)
        self.train_degree = np.array([1, 1], dtype=np.int64)


class TestBundleFromKG(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_fp_names_json(self):
        (self.dir / "fp_names.json").write_text(json.dumps({"A": {"name": "Aspirin"}}))
        b = bundle_from_kg(_StubKG(str(self.dir)), "toy")
        self.assertEqual(b.raw_names["A"]["name"], "Aspirin")

    def test_falls_back_to_fp_names_rich_json(self):
        """PrimeKG chỉ có bản `_rich`; thiếu fallback thì cả dataset mất tên."""
        (self.dir / "fp_names_rich.json").write_text(json.dumps({"A": {"name": "Aspirin"}}))
        b = bundle_from_kg(_StubKG(str(self.dir)), "toy")
        self.assertEqual(b.raw_names["A"]["name"], "Aspirin")

    def test_raw_names_is_empty_when_no_name_file(self):
        self.assertEqual(bundle_from_kg(_StubKG(str(self.dir)), "toy").raw_names, {})

    def test_relation_names_come_from_index2relation(self):
        self.assertEqual(bundle_from_kg(_StubKG(str(self.dir)), "toy").relation_names, ["TREATS"])


if __name__ == "__main__":
    unittest.main()
