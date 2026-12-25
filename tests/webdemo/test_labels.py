"""Nhãn hiển thị node: tên người đọc được, loại node, tìm kiếm."""
from __future__ import annotations

import unittest

import numpy as np

from webdemo.bundle import KGBundle
from webdemo.labels import NodeLabels


def _bundle() -> KGBundle:
    return KGBundle(
        name="toy",
        num_nodes=3,
        num_rels=1,
        entity_ids=["D001", "HSA:5139", "X999"],
        relation_names=["DRUG_TARGET_GENE"],
        train=np.array([[0, 0, 1]], dtype=np.int64),
        valid=np.zeros((0, 3), dtype=np.int64),
        test=np.zeros((0, 3), dtype=np.int64),
        train_degree=np.array([1, 1, 0], dtype=np.int64),
        raw_names={
            "D001": {"name": "Aspirin", "type": "Drug"},
            "HSA:5139": {"name": "PDE3A (phosphodiesterase 3A)", "type": "Gene"},
        },
    )


class TestNodeLabels(unittest.TestCase):
    def test_display_uses_name_when_present(self):
        self.assertEqual(NodeLabels(_bundle()).display(0), "Aspirin")

    def test_display_falls_back_to_raw_id_when_name_missing(self):
        self.assertEqual(NodeLabels(_bundle()).display(2), "X999")

    def test_node_type_is_unknown_when_missing(self):
        self.assertEqual(NodeLabels(_bundle()).node_type(2), "unknown")

    def test_search_matches_name_case_insensitively(self):
        self.assertEqual(NodeLabels(_bundle()).search("aspir"), [0])

    def test_search_matches_raw_id(self):
        self.assertEqual(NodeLabels(_bundle()).search("X999"), [2])

    def test_search_puts_exact_entity_id_first(self):
        """Gõ đúng một entity id mà node khác chỉ *chứa* id đó: node đúng phải
        đứng đầu, nếu không click vào đồ thị sẽ chọn nhầm node."""
        b = _bundle()
        b.entity_ids = ["14959", "4959", "X999"]
        b.raw_names = {"14959": {"name": "Nicardipine"}, "4959": {"name": "SOD2"}}
        self.assertEqual(NodeLabels(b).search("4959")[0], 1)

    def test_search_puts_exact_name_before_substring_match(self):
        b = _bundle()
        b.entity_ids = ["A", "B", "C"]
        b.raw_names = {
            "A": {"name": "Vitamin D receptor"},
            "B": {"name": "Vitamin D"},
            "C": {"name": "Pro-vitamin D analogue"},
        }
        self.assertEqual(NodeLabels(b).search("Vitamin D")[0], 1)

    def test_search_respects_limit(self):
        self.assertEqual(len(NodeLabels(_bundle()).search("", limit=2)), 2)


if __name__ == "__main__":
    unittest.main()
