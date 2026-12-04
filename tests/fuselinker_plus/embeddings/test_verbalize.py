import unittest

from fuselinker_plus.embeddings import verbalize as V

PHRASES = {"T": {"out": "treats", "in": "is treated by"}, "I": {"sym": "interacts with"}}


def table(ids, typ="Thing"):
    return {n: {"name": f"name_{n}", "type": typ} for n in ids}


class TestVerbalize(unittest.TestCase):
    def test_top5_by_degree_ties_by_node_index(self):
        # x treats a..g; give b and f extra degree; a,c,d,e,g tie at degree 1
        edges = [("x", "T", n) for n in "abcdefg"] + [("y", "T", "b"), ("y", "T", "f"), ("z", "T", "f")]
        order = list("xabcdefgyz")
        out = V.verbalize(edges, order, table(order), PHRASES)
        self.assertEqual(out["x"], [("Thing. treats: name_f, name_b, name_a, name_c, name_d.", 7)])

    def test_tie_uses_node_order_not_alphabet(self):
        edges = [("x", "T", "b"), ("x", "T", "a")]
        out = V.verbalize(edges, ["x", "b", "a"], table("xba"), PHRASES)
        self.assertEqual(out["x"][0][0], "Thing. treats: name_b, name_a.")

    def test_in_direction_and_separate_groups(self):
        edges = [("x", "T", "y"), ("z", "T", "x")]
        out = V.verbalize(edges, list("xyz"), table("xyz"), PHRASES)
        self.assertEqual(sorted(out["x"]), [("Thing. is treated by: name_z.", 1), ("Thing. treats: name_y.", 1)])
        self.assertEqual(out["y"], [("Thing. is treated by: name_x.", 1)])

    def test_symmetric_single_group_no_double_listing(self):
        edges = [("a", "I", "b"), ("b", "I", "a"), ("a", "I", "c")]
        out = V.verbalize(edges, list("abc"), table("abc"), PHRASES)
        self.assertEqual(out["a"], [("Thing. interacts with: name_b, name_c.", 2)])
        self.assertEqual(out["b"], [("Thing. interacts with: name_a.", 1)])

    def test_duplicates_removed_before_degree(self):
        edges = [("x", "T", "a"), ("x", "T", "a"), ("x", "T", "a"), ("y", "T", "b"), ("z", "T", "b"), ("x", "T", "b")]
        out = V.verbalize(edges, list("xabyz"), table("xabyz"), PHRASES)
        self.assertEqual(out["x"], [("Thing. treats: name_b, name_a.", 2)])

    def test_no_edges_and_unseen_nodes(self):
        out = V.verbalize([("x", "T", "y")], list("xyq"), table("xyq", "Gene"), PHRASES)
        self.assertEqual(out["q"], [("Gene. No known connections.", 0)])

    def test_self_loop_ignored_and_own_name_absent(self):
        edges = [("x", "T", "x"), ("x", "I", "y")]
        out = V.verbalize(edges, list("xy"), table("xy"), PHRASES)
        self.assertEqual(out["x"], [("Thing. interacts with: name_y.", 1)])
        for n, segs in out.items():
            self.assertTrue(all(f"name_{n}," not in s and f"name_{n}." not in s for s, _ in segs))

    def test_homonym_neighbour_not_listed(self):
        # review finding 2: a neighbour carrying the node's own name (case-insensitive) would leak the name
        t = table("xyz")
        t["y"]["name"] = "NAME_X"
        edges = [("x", "T", "y"), ("x", "T", "z"), ("w", "T", "y")]
        t["w"] = {"name": "name_w", "type": "Thing"}
        out = V.verbalize(edges, list("xyzw"), t, PHRASES)
        self.assertEqual(out["x"], [("Thing. treats: name_z.", 2)])

    def test_group_with_only_homonym_is_dropped(self):
        t = table("xy")
        t["y"]["name"] = "name_x"
        out = V.verbalize([("x", "T", "y")], list("xy"), t, PHRASES)
        self.assertEqual(out["x"], [("Thing. No known connections.", 0)])

    def test_segments_sorted_by_group_size(self):
        edges = [("x", "T", "a"), ("x", "I", "b"), ("x", "I", "c")]
        out = V.verbalize(edges, list("xabc"), table("xabc"), PHRASES)
        self.assertEqual([k for _, k in out["x"]], [2, 1])

    def test_unknown_relation_raises(self):
        with self.assertRaises(KeyError):
            V.verbalize([("x", "Q", "y")], list("xy"), table("xy"), PHRASES)


if __name__ == "__main__":
    unittest.main()
