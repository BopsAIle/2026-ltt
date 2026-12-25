"""Đường đi ngắn nhất trong đồ thị train, dùng để giải thích một dự đoán."""
from __future__ import annotations

import unittest

from tests.webdemo.toy import chain
from webdemo.graphindex import GraphIndex
from webdemo.paths import shortest_path


def _chain() -> GraphIndex:
    return GraphIndex(chain())


class TestShortestPath(unittest.TestCase):
    def test_direct_edge_is_one_hop(self):
        self.assertEqual(len(shortest_path(_chain(), 0, 1)), 1)

    def test_two_hop_path_is_found_in_order(self):
        p = shortest_path(_chain(), 0, 2)
        self.assertEqual([(e["h"], e["t"]) for e in p], [(0, 1), (1, 2)])

    def test_returns_none_beyond_max_hops(self):
        self.assertIsNone(shortest_path(_chain(), 0, 3, max_hops=2))

    def test_returns_none_for_isolated_node(self):
        self.assertIsNone(shortest_path(_chain(), 0, 4))

    def test_src_equals_dst_is_empty_path(self):
        self.assertEqual(shortest_path(_chain(), 0, 0), [])


if __name__ == "__main__":
    unittest.main()
