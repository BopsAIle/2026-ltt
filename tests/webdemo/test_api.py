"""API của web demo, chạy với registry giả nên không chạm GPU."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
from fastapi.testclient import TestClient

from tests.webdemo.toy import chain
from webdemo.api import create_app
from webdemo.cache import PredictionCache
from webdemo.graphindex import GraphIndex
from webdemo.labels import NodeLabels
from webdemo.registry import LoadedDataset


class FakeRegistry:
    """Trả đồ thị chuỗi 0-1-2-3 (node 4 cô lập); điểm giảm dần theo chỉ số."""

    def __init__(self):
        bundle = chain()
        self.loaded = LoadedDataset(
            name="toy",
            model=None,
            bundle=bundle,
            index=GraphIndex(bundle),
            labels=NodeLabels(bundle),
            ctx={},
            blend=0.4,
            device="cpu",
            checkpoint_mtime=1700000000.0,
        )
        self.score_calls = 0

    @property
    def loaded_name(self):
        return self.loaded.name

    def get(self, dataset: str) -> LoadedDataset:
        if dataset != "toy":
            raise KeyError(dataset)
        return self.loaded

    def score(self, loaded, q, r, side):
        self.score_calls += 1
        return np.arange(loaded.bundle.num_nodes, 0, -1, dtype=np.float64)


def _datasets():
    return [{"name": "toy", "available": True, "checkpoint": "/tmp/best.pt"}]


class ApiTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.registry = FakeRegistry()
        self.cache = PredictionCache(pathlib.Path(self.tmp.name) / "c.sqlite")
        app = create_app(
            registry=self.registry, cache=self.cache, dataset_lister=_datasets
        )
        self.client = TestClient(app)

    def tearDown(self):
        self.tmp.cleanup()


class TestApi(ApiTestCase):
    def test_datasets_endpoint_lists_datasets(self):
        body = self.client.get("/api/datasets").json()
        self.assertEqual(body["datasets"][0]["name"], "toy")
        self.assertEqual(body["loaded"], "toy")

    def test_relations_endpoint_returns_names(self):
        body = self.client.get("/api/toy/relations").json()
        self.assertEqual(body, [{"index": 0, "name": "LINK"}])

    def test_nodes_endpoint_searches_and_reports_degree(self):
        body = self.client.get("/api/toy/nodes", params={"q": "N1"}).json()
        self.assertEqual(body[0]["node"], 1)
        self.assertEqual(body[0]["entity_id"], "N1")
        self.assertEqual(body[0]["degree"], 2)

    def test_predict_returns_ranked_candidates_with_status(self):
        body = self.client.post(
            "/api/toy/predict", json={"head": 0, "relation": 0, "side": 1, "k": 3}
        ).json()
        self.assertEqual(body["candidates"][0]["rank"], 1)
        self.assertEqual(body["candidates"][0]["node"], 2)  # node 1 bị ẩn vì ở train
        self.assertEqual(body["candidates"][0]["status"], "new")
        self.assertFalse(body["cached"])

    def test_predict_includes_baseline_ranks_when_requested(self):
        body = self.client.post(
            "/api/toy/predict",
            json={"head": 0, "relation": 0, "side": 1, "k": 2, "baselines": True},
        ).json()
        self.assertIn("ppr", body["candidates"][0]["baseline_ranks"])
        self.assertIn("popularity", body["candidates"][0]["baseline_ranks"])

    def test_predict_omits_baseline_ranks_by_default(self):
        body = self.client.post(
            "/api/toy/predict", json={"head": 0, "relation": 0, "side": 1, "k": 2}
        ).json()
        self.assertEqual(body["candidates"][0]["baseline_ranks"], {})

    def test_predict_second_call_is_served_from_cache(self):
        payload = {"head": 0, "relation": 0, "side": 1, "k": 2}
        self.client.post("/api/toy/predict", json=payload)
        calls_after_first = self.registry.score_calls
        body = self.client.post("/api/toy/predict", json=payload).json()
        self.assertTrue(body["cached"])
        self.assertEqual(self.registry.score_calls, calls_after_first)

    def test_predict_with_huge_k_is_clamped_not_an_error(self):
        r = self.client.post(
            "/api/toy/predict", json={"head": 0, "relation": 0, "side": 1, "k": 10**6}
        )
        self.assertEqual(r.status_code, 200)
        self.assertLessEqual(len(r.json()["candidates"]), 5)

    def test_unknown_dataset_returns_404(self):
        self.assertEqual(self.client.get("/api/nosuch/relations").status_code, 404)

    def test_relation_out_of_range_returns_422(self):
        r = self.client.post(
            "/api/toy/predict", json={"head": 0, "relation": 99, "side": 1}
        )
        self.assertEqual(r.status_code, 422)

    def test_head_out_of_range_returns_422(self):
        r = self.client.post(
            "/api/toy/predict", json={"head": 99999, "relation": 0, "side": 1}
        )
        self.assertEqual(r.status_code, 422)

    def test_path_endpoint_returns_edges_with_names(self):
        body = self.client.get("/api/toy/path", params={"src": 0, "dst": 2}).json()
        self.assertEqual(len(body["path"]), 2)
        self.assertEqual(body["path"][0]["relation"], "LINK")
        self.assertEqual(body["path"][0]["head_name"], "N0")

    def test_path_endpoint_returns_null_when_no_path(self):
        body = self.client.get("/api/toy/path", params={"src": 0, "dst": 4}).json()
        self.assertIsNone(body["path"])

    def test_neighborhood_endpoint_returns_nodes_and_edges(self):
        body = self.client.get("/api/toy/neighborhood", params={"node": 1}).json()
        self.assertEqual({n["node"] for n in body["nodes"]}, {0, 1, 2})
        self.assertEqual(len(body["edges"]), 2)
        self.assertEqual(body["edges"][0]["split"], "train")

    def test_examples_endpoint_resolves_entity_ids_to_indices(self):
        body = self.client.get("/api/toy/examples").json()
        self.assertTrue(all(e["head"] is not None for e in body))


class TestExamplesData(unittest.TestCase):
    def test_every_dataset_has_examples(self):
        from webdemo.examples import EXAMPLES
        from webdemo.registry import DATASETS

        for name in DATASETS:
            with self.subTest(dataset=name):
                self.assertTrue(EXAMPLES[name])
                for ex in EXAMPLES[name]:
                    self.assertEqual(
                        set(ex), {"label", "head_id", "relation", "side"}
                    )

    def test_every_example_resolves_against_the_real_dataset(self):
        """Gõ sai một `head_id` thì API lặng lẽ bỏ nút mẫu đó (`continue`), nên
        phải đối chiếu thẳng với entity2index/index2relation trên đĩa.
        Không cần GPU: chỉ đọc hai file pickle."""
        import pickle

        from webdemo.examples import EXAMPLES
        from webdemo.registry import DATASETS, REPO_ROOT

        for name in DATASETS:
            d = REPO_ROOT / "FuseLinker2026" / "fuselinker" / name
            if not (d / "entity2index.pkl").is_file():
                self.skipTest(f"thiếu dataset {name}")
            with open(d / "entity2index.pkl", "rb") as f:
                entities = set(map(str, pickle.load(f).keys()))
            with open(d / "index2relation.pkl", "rb") as f:
                relations = {str(v[1]) for v in pickle.load(f).values()}
            for ex in EXAMPLES[name]:
                with self.subTest(dataset=name, label=ex["label"]):
                    self.assertIn(ex["head_id"], entities)
                    self.assertIn(ex["relation"], relations)


if __name__ == "__main__":
    unittest.main()
