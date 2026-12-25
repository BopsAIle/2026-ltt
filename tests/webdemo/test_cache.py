"""Cache SQLite cho kết quả dự đoán."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from webdemo.cache import PredictionCache

KEY = ("kegg50k", 5, 1, 1, 20, 1700000000.0)
VALUE = [{"node": 7, "name": "PDE3A", "score": 1.5}]


class TestPredictionCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.tmp.name) / "cache.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def test_get_returns_none_before_put(self):
        self.assertIsNone(PredictionCache(self.path).get(KEY))

    def test_put_then_get_roundtrips_the_value(self):
        c = PredictionCache(self.path)
        c.put(KEY, VALUE)
        self.assertEqual(c.get(KEY), VALUE)

    def test_different_checkpoint_mtime_is_a_different_key(self):
        c = PredictionCache(self.path)
        c.put(KEY, VALUE)
        other = KEY[:-1] + (1800000000.0,)
        self.assertIsNone(c.get(other))

    def test_clear_empties_the_cache(self):
        c = PredictionCache(self.path)
        c.put(KEY, VALUE)
        c.clear()
        self.assertIsNone(c.get(KEY))

    def test_reopening_the_same_file_keeps_entries(self):
        PredictionCache(self.path).put(KEY, VALUE)
        self.assertEqual(PredictionCache(self.path).get(KEY), VALUE)


if __name__ == "__main__":
    unittest.main()
