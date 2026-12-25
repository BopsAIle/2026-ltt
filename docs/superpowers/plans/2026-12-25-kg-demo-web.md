# Web demo BioTriMoE Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Một web demo local cho phép chọn head + relation trên 4 KG của dự án và xem model BioTriMoE xếp hạng tail, kèm đồ thị lân cận, đường đi giải thích và cột baseline đối chứng.

**Architecture:** Backend FastAPI nạp checkpoint BioTriMoE qua `MoEScorer` đã có sẵn, giữ một dataset trong VRAM, chấm điểm bằng `model.score_all` (đã đo: 2–4 ms/truy vấn). Lõi nghiệp vụ (nhãn, chỉ mục đồ thị, đường đi, baseline, xếp hạng) tách khỏi model và nhận một `KGBundle` dữ liệu thuần, nên test được bằng đồ thị đồ chơi mà không cần GPU. Frontend là file tĩnh, không có bước build.

**Tech Stack:** Python 3.11 trong `FuseLinker2026/.venv` (torch 2.1.2+cu121, numpy, scipy, networkx), FastAPI 0.162.5 + Uvicorn 0.54.0, SQLite (stdlib), Cytoscape.js nhúng sẵn trong repo, `unittest` cho test.

**Spec:** `docs/superpowers/specs/2026-12-25-kg-demo-web-design.md`

## Global Constraints

- Mọi lệnh Python chạy bằng `FuseLinker2026/.venv/bin/python`, cwd là gốc repo `/home/anhlq/Documents/2026-ltt`.
- Test dùng `unittest` (dự án không có pytest), đặt dưới `tests/webdemo/`, mỗi thư mục test có `__init__.py` theo đúng lối `tests/prismlink_lite/`.
- Model phải được dựng qua `fuselinker_moe/case_studies/moe_scorer.py:MoEScorer` (lo `set_path_active(blend > 0, blend=summary["path_blend"])`, `set_graphtext_embeddings` và `prepare(drop_edge=0)`); dựng bằng đường khác thì model chạy sai so với số liệu đã công bố.
- Dự đoán tail là `(h, r, ?)`; dự đoán head là `(t, r + num_rels, ?)`.
- Chỉ giữ **một** dataset trong bộ nhớ tại một thời điểm.
- Frontend không được tải tài nguyên từ CDN; mọi thư viện nằm trong `webdemo/static/vendor/`.
- Tên dataset hợp lệ: `kegg50k`, `hetionet_aligned`, `suppkg_v1`, `primekg`.

## Review Focus

- **Node có bậc 0 trong train** (PrimeKG và SuppKG có nhiều): PPR và Adamic-Adar suy biến về toàn 0. Người dùng chờ một bảng trống có chú thích, không phải chia cho 0 hay 500. → test ở Task 4.
- **Tên dataset hoặc chỉ số relation không hợp lệ** từ URL gõ tay: phải ra 404/422 với thông báo đọc được, không phải traceback 500. → test ở Task 8.
- **Node không có tên trong `fp_names.json`** (kegg50k thiếu 47 node): phải hiện entity id thô, không phải chữ "None" hay rỗng. → test ở Task 1.
- **Không có đường đi ≤ 3 hop** giữa head và tail được đề xuất — trường hợp rất thường gặp vì tail "mới" hay nằm xa: phải trả `null` nhanh, không duyệt hết đồ thị. → test ở Task 3.
- **`k` lớn hơn số node, hoặc `k <= 0`**: phải kẹp về khoảng hợp lệ chứ không ném IndexError. → test ở Task 5.

---

### Task 1: KGBundle và nhãn hiển thị

**Files:**
- Create: `webdemo/__init__.py`
- Create: `webdemo/bundle.py`
- Create: `webdemo/labels.py`
- Test: `tests/webdemo/__init__.py`, `tests/webdemo/test_labels.py`

**Interfaces:**
- Consumes: `fuselinker_plus.data.load_kg(name)` → đối tượng có `.kg.entity2index`, `.kg.index2relation`, `.train_data`, `.valid_data`, `.test_data`, `.train_degree`, `.num_nodes`, `.num_rels`, `.data_dir`.
- Produces:
  - `webdemo.bundle.KGBundle` — dataclass với các trường `name: str`, `num_nodes: int`, `num_rels: int`, `entity_ids: list[str]`, `relation_names: list[str]`, `train: np.ndarray`, `valid: np.ndarray`, `test: np.ndarray`, `train_degree: np.ndarray`, `raw_names: dict[str, dict]`.
  - `webdemo.bundle.bundle_from_kg(kg, name: str) -> KGBundle` — đọc `fp_names.json` trong `kg.data_dir` (thiếu file thì `raw_names = {}`), lấy `relation_names` từ phần tử giữa của `kg.kg.index2relation[i]`.
  - `webdemo.labels.NodeLabels(bundle)` với `.display(i: int) -> str`, `.node_type(i: int) -> str`, `.search(query: str, limit: int = 20) -> list[int]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/webdemo/test_labels.py
import numpy as np
from webdemo.bundle import KGBundle
from webdemo.labels import NodeLabels

def _bundle():
    return KGBundle(
        name="toy", num_nodes=3, num_rels=1,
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

    def test_search_respects_limit(self):
        self.assertEqual(len(NodeLabels(_bundle()).search("", limit=2)), 2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_labels -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'webdemo'`

- [ ] **Step 3: Implement `KGBundle`, `bundle_from_kg` trong `webdemo/bundle.py` và `NodeLabels` trong `webdemo/labels.py`**

`display` trả `raw_names[entity_id]["name"]` nếu có và khác rỗng, ngược lại trả chính `entity_id`. `search` so khớp không phân biệt hoa thường trên cả tên hiển thị lẫn entity id, trả về danh sách chỉ số theo thứ tự tăng dần.

- [ ] **Step 4: Run test to verify it passes**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_labels -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add webdemo/__init__.py webdemo/bundle.py webdemo/labels.py tests/webdemo/
git commit -m "webdemo: KGBundle và nhãn hiển thị node"
```

---

### Task 2: Chỉ mục đồ thị — trạng thái cạnh và lân cận

**Files:**
- Create: `webdemo/graphindex.py`
- Test: `tests/webdemo/test_graphindex.py`

**Interfaces:**
- Consumes: `webdemo.bundle.KGBundle` (Task 1).
- Produces: `webdemo.graphindex.GraphIndex(bundle)` với
  - `.status(h: int, r: int, t: int) -> str` — một trong `"train"`, `"valid"`, `"test"`, `"new"`.
  - `.known_answers(q: int, r: int, side: int) -> np.ndarray` — mọi đáp án đã biết trong train+valid+test; `side=1` nghĩa là hỏi tail, `side=0` hỏi head.
  - `.neighbors(node: int, limit: int = 50) -> list[dict]` — mỗi mục `{"h","r","t","split"}`, cạnh của `node` ở cả hai chiều, train trước rồi valid rồi test.
  - `.adjacency` — thuộc tính `scipy.sparse.csr_matrix` `[N,N]` nhị phân, vô hướng, **chỉ từ train**.
  - `.degree` — `np.ndarray [N]`, bậc trong `adjacency`.

- [ ] **Step 1: Write the failing test**

```python
# tests/webdemo/test_graphindex.py — dùng cùng đồ thị đồ chơi mở rộng:
# train [[0,0,1]], valid [[1,0,2]], test [[0,0,2]], 4 node, 1 relation
class TestGraphIndex(unittest.TestCase):
    def test_status_train_valid_test_new(self):
        gi = GraphIndex(_bundle4())
        self.assertEqual(gi.status(0, 0, 1), "train")
        self.assertEqual(gi.status(1, 0, 2), "valid")
        self.assertEqual(gi.status(0, 0, 2), "test")
        self.assertEqual(gi.status(0, 0, 3), "new")

    def test_known_answers_tail_side_spans_all_splits(self):
        self.assertEqual(sorted(GraphIndex(_bundle4()).known_answers(0, 0, 1).tolist()), [1, 2])

    def test_known_answers_head_side(self):
        self.assertEqual(GraphIndex(_bundle4()).known_answers(1, 0, 0).tolist(), [0])

    def test_neighbors_tags_split_and_covers_both_directions(self):
        got = {(n["h"], n["t"], n["split"]) for n in GraphIndex(_bundle4()).neighbors(1)}
        self.assertEqual(got, {(0, 1, "train"), (1, 2, "valid")})

    def test_neighbors_respects_limit(self):
        self.assertEqual(len(GraphIndex(_bundle4()).neighbors(0, limit=1)), 1)

    def test_adjacency_is_symmetric_and_train_only(self):
        A = GraphIndex(_bundle4()).adjacency
        self.assertEqual(A[0, 1], 1)
        self.assertEqual(A[1, 0], 1)
        self.assertEqual(A[1, 2], 0)   # valid không vào adjacency

    def test_degree_is_zero_for_isolated_node(self):
        self.assertEqual(int(GraphIndex(_bundle4()).degree[3]), 0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_graphindex -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'webdemo.graphindex'`

- [ ] **Step 3: Implement `GraphIndex` trong `webdemo/graphindex.py`**

Dựng `dict` tra cứu `(h,r,t) -> split` một lần trong `__init__`; `adjacency` và `degree` tính lười (lazy) rồi nhớ lại, vì PrimeKG có 3,2 triệu cạnh.

- [ ] **Step 4: Run test to verify it passes**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_graphindex -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add webdemo/graphindex.py tests/webdemo/test_graphindex.py
git commit -m "webdemo: chỉ mục trạng thái cạnh và lân cận"
```

---

### Task 3: Đường đi giải thích

**Files:**
- Create: `webdemo/paths.py`
- Test: `tests/webdemo/test_paths.py`

**Interfaces:**
- Consumes: `webdemo.graphindex.GraphIndex` (Task 2).
- Produces: `webdemo.paths.shortest_path(index, src: int, dst: int, max_hops: int = 3) -> list[dict] | None` — danh sách cạnh `{"h","r","t"}` nối `src` tới `dst` theo đúng chiều cạnh gốc trong train; `None` nếu không có đường đi trong `max_hops`.

- [ ] **Step 1: Write the failing test**

```python
# Đồ thị: 0-1 (r0), 1-2 (r0), 2-3 (r0), node 4 cô lập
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_paths -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'webdemo.paths'`

- [ ] **Step 3: Implement `shortest_path` trong `webdemo/paths.py`**

BFS hai chiều trên `index.adjacency`, mỗi phía đi tối đa `ceil(max_hops/2)` lớp, dừng ngay khi hai phía gặp nhau. Khi đã có dãy node, tra lại relation của từng cạnh từ train (chiều nào có thì lấy chiều đó).

- [ ] **Step 4: Run test to verify it passes**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_paths -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add webdemo/paths.py tests/webdemo/test_paths.py
git commit -m "webdemo: đường đi ngắn nhất giải thích dự đoán"
```

---

### Task 4: Baseline đối chứng

**Files:**
- Create: `webdemo/baselines.py`
- Test: `tests/webdemo/test_baselines.py`

**Interfaces:**
- Consumes: `webdemo.graphindex.GraphIndex` (Task 2).
- Produces, mỗi hàm trả `np.ndarray [N]` kiểu `float64` là điểm cho mọi node:
  - `webdemo.baselines.popularity_scores(index, q: int, r: int, side: int) -> np.ndarray` — số lần mỗi node xuất hiện làm đáp án của relation `r` ở chiều `side` trong train.
  - `webdemo.baselines.adamic_adar_scores(index, q: int, r: int, side: int) -> np.ndarray` — tổng `1/log(deg)` trên các lân cận chung với `q` trong `index.adjacency`.
  - `webdemo.baselines.ppr_scores(index, q: int, r: int, side: int) -> np.ndarray` — personalized PageRank random-walk từ `q`, `alpha=0.15`, 20 vòng lặp, trên ma trận chuyển `A / deg`.
  - `webdemo.baselines.BASELINES: dict[str, Callable]` — khoá `"popularity"`, `"adamic_adar"`, `"ppr"`.

- [ ] **Step 1: Write the failing test**

```python
class TestBaselines(unittest.TestCase):
    def test_popularity_counts_answers_per_relation(self): ...      # node xuất hiện 2 lần > node 1 lần
    def test_popularity_is_zero_for_unseen_relation_slot(self): ...
    def test_adamic_adar_prefers_shared_neighbour_of_low_degree(self): ...
    def test_adamic_adar_all_zero_for_degree_zero_query(self):
        s = adamic_adar_scores(_chain(), 4, 0, 1)
        self.assertEqual(float(s.sum()), 0.0)                        # Review Focus: node bậc 0
    def test_ppr_all_zero_for_degree_zero_query(self):
        s = ppr_scores(_chain(), 4, 0, 1)
        self.assertTrue(np.isfinite(s).all())
        self.assertEqual(float(s[:4].sum()), 0.0)                    # Review Focus: không chia cho 0
    def test_ppr_decays_with_distance(self):
        s = ppr_scores(_chain(), 0, 0, 1)
        self.assertGreater(s[1], s[2]); self.assertGreater(s[2], s[3])
    def test_every_baseline_returns_vector_of_length_n(self): ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_baselines -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'webdemo.baselines'`

- [ ] **Step 3: Implement ba hàm và `BASELINES` trong `webdemo/baselines.py`**

Dùng `scipy.sparse` cho cả ba. Chia cho bậc phải qua `np.maximum(deg, 1)`, và `1/log(deg)` chỉ tính trên node có `deg >= 2` (node bậc 1 cho 0), nếu không Adamic-Adar sẽ ra vô cực.

- [ ] **Step 4: Run test to verify it passes**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_baselines -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add webdemo/baselines.py tests/webdemo/test_baselines.py
git commit -m "webdemo: baseline Popularity, Adamic-Adar, PPR"
```

---

### Task 5: Xếp hạng ứng viên

**Files:**
- Create: `webdemo/predict.py`
- Test: `tests/webdemo/test_predict.py`

**Interfaces:**
- Consumes: `NodeLabels` (Task 1), `GraphIndex` (Task 2).
- Produces:
  - `webdemo.predict.Candidate` — dataclass `node: int`, `entity_id: str`, `name: str`, `node_type: str`, `score: float`, `rank: int`, `status: str`, `baseline_ranks: dict[str, int]` (mặc định rỗng).
  - `webdemo.predict.rank_candidates(scores: np.ndarray, index, labels, q: int, r: int, side: int, k: int = 20, hide_train: bool = True) -> list[Candidate]` — bỏ chính `q`, bỏ các đáp án đã có trong **train** khi `hide_train=True` (giữ nguyên valid/test để người xem thấy model đoán trúng), lấy `k` điểm cao nhất, `rank` đánh số từ 1.
  - `webdemo.predict.attach_baseline_ranks(cands: list[Candidate], baseline_scores: dict[str, np.ndarray]) -> None` — gán thứ hạng của từng node theo từng baseline (hạng 1 = điểm cao nhất trên toàn bộ N node), sửa tại chỗ.

- [ ] **Step 1: Write the failing test**

```python
class TestRankCandidates(unittest.TestCase):
    def test_returns_k_candidates_sorted_by_score(self): ...
    def test_excludes_the_query_node_itself(self): ...
    def test_hides_train_answers_but_keeps_test_answers(self): ...
    def test_status_is_filled_from_graph_index(self): ...
    def test_k_larger_than_num_nodes_is_clamped(self):
        self.assertEqual(len(rank_candidates(s, gi, lb, 0, 0, 1, k=999)), 2)   # Review Focus
    def test_k_zero_or_negative_returns_empty_list(self):
        self.assertEqual(rank_candidates(s, gi, lb, 0, 0, 1, k=0), [])         # Review Focus
    def test_attach_baseline_ranks_sets_rank_per_baseline(self): ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_predict -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'webdemo.predict'`

- [ ] **Step 3: Implement `Candidate`, `rank_candidates`, `attach_baseline_ranks` trong `webdemo/predict.py`**

Loại trừ bằng cách gán `-inf` vào bản sao của `scores` rồi `np.argsort` giảm dần; `k` kẹp vào `[0, số node còn lại]`.

- [ ] **Step 4: Run test to verify it passes**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_predict -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add webdemo/predict.py tests/webdemo/test_predict.py
git commit -m "webdemo: xếp hạng ứng viên và gắn hạng baseline"
```

---

### Task 6: Nạp model và registry

**Files:**
- Create: `webdemo/registry.py`
- Test: `tests/webdemo/test_registry.py`

**Interfaces:**
- Consumes: `fuselinker_moe.case_studies.moe_scorer.MoEScorer(ckpt_path, kg, device)` → `.model`, `.summary["path_blend"]`, `.ctx`; Task 1 và 2.
- Produces:
  - `webdemo.registry.DATASETS: tuple[str, ...]` = `("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg")`.
  - `webdemo.registry.checkpoint_path(dataset: str, seed: int = 42) -> pathlib.Path` — `fuselinker_moe/out/ckpts/<stem>_pubmedbert_s<seed>.pt`, stem theo `CKPT_STEM`.
  - `webdemo.registry.available_datasets() -> list[dict]` — mỗi mục `{"name", "available": bool, "checkpoint": str}`; không nạp model.
  - `webdemo.registry.LoadedDataset` — dataclass `name`, `model`, `bundle`, `index`, `labels`, `ctx`, `blend`, `device`, `checkpoint_mtime: float`.
  - `webdemo.registry.Registry(device: str = "cuda:0")` với `.get(dataset: str) -> LoadedDataset` (nạp lười, chỉ giữ một dataset, giải phóng cái cũ rồi `torch.cuda.empty_cache()`), `.loaded_name -> str | None`, và `.score(loaded, q, r, side) -> np.ndarray [N]` gọi `model.score_all` dưới `torch.no_grad()`.
  - `.get` ném `KeyError` nếu dataset không nằm trong `DATASETS`, `FileNotFoundError` nếu thiếu checkpoint.

- [ ] **Step 1: Write the failing test**

```python
class TestRegistryMetadata(unittest.TestCase):
    def test_available_datasets_lists_all_four(self): ...
    def test_checkpoint_path_matches_runs_layout(self): ...
    def test_unknown_dataset_raises_key_error(self): ...

@unittest.skipUnless(torch.cuda.is_available(), "cần GPU")
class TestRegistryLoadsKegg50k(unittest.TestCase):
    def test_loads_and_scores_all_nodes(self):
        reg = Registry(); ld = reg.get("kegg50k")
        self.assertEqual(ld.bundle.num_nodes, 16201)
        self.assertEqual(ld.bundle.num_rels, 9)
        self.assertTrue(ld.model.path_active)          # Global Constraint
        self.assertAlmostEqual(ld.blend, 0.9, places=3)
        s = reg.score(ld, 5, 1, 1)
        self.assertEqual(s.shape, (16201,))
        self.assertTrue(np.isfinite(s).all())

    def test_switching_dataset_frees_the_previous_one(self): ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_registry -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'webdemo.registry'`

- [ ] **Step 3: Implement `webdemo/registry.py`**

Trong `.get`: `MoEScorer` (đã lo `set_path_active`, `eval()`, `ctx = prepare(drop_edge=0)`) → dựng `KGBundle`, `GraphIndex`, `NodeLabels`. `score_all` nhận tensor 1 phần tử trên `device`, trả `.cpu().numpy()` chiều `[N]`. Với `side=0` truyền `r + bundle.num_rels`.

- [ ] **Step 4: Run test to verify it passes**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_registry -v`
Expected: PASS (mất khoảng 30 giây vì nạp model thật)

- [ ] **Step 5: Commit**

```bash
git add webdemo/registry.py tests/webdemo/test_registry.py
git commit -m "webdemo: registry nạp lười checkpoint PrismLink-Lite"
```

---

### Task 7: Cache SQLite

**Files:**
- Create: `webdemo/cache.py`
- Test: `tests/webdemo/test_cache.py`

**Interfaces:**
- Produces: `webdemo.cache.PredictionCache(path: str | pathlib.Path)` với
  - `.get(key: tuple) -> list[dict] | None`
  - `.put(key: tuple, value: list[dict]) -> None`
  - `.clear() -> None`
  - Khoá là `(dataset, q, r, side, k, checkpoint_mtime)`; giá trị lưu dạng JSON. Mở file lần đầu thì tự tạo bảng.

- [ ] **Step 1: Write the failing test**

```python
class TestPredictionCache(unittest.TestCase):
    def test_get_returns_none_before_put(self): ...
    def test_put_then_get_roundtrips_the_value(self): ...
    def test_different_checkpoint_mtime_is_a_different_key(self): ...   # ckpt đổi thì cache cũ không dùng lại
    def test_clear_empties_the_cache(self): ...
    def test_reopening_the_same_file_keeps_entries(self): ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_cache -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'webdemo.cache'`

- [ ] **Step 3: Implement `PredictionCache` trong `webdemo/cache.py`**

Một bảng `predictions(key TEXT PRIMARY KEY, value TEXT)`, khoá là chuỗi nối từ tuple. Test dùng `tempfile`.

- [ ] **Step 4: Run test to verify it passes**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_cache -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add webdemo/cache.py tests/webdemo/test_cache.py
git commit -m "webdemo: cache SQLite cho kết quả dự đoán"
```

---

### Task 8: API FastAPI

**Files:**
- Create: `webdemo/examples.py`
- Create: `webdemo/api.py`
- Test: `tests/webdemo/test_api.py`

**Interfaces:**
- Consumes: mọi thứ từ Task 1–7.
- Produces:
  - `webdemo.examples.EXAMPLES: dict[str, list[dict]]` — mỗi dataset vài truy vấn mẫu `{"label", "head", "relation", "side"}`, dùng entity id thô để không phụ thuộc chỉ số.
  - `webdemo.api.create_app(registry=None, cache=None) -> fastapi.FastAPI` — tiêm được registry giả để test không cần GPU.
  - Các endpoint:
    - `GET /api/datasets` → `available_datasets()` kèm `loaded`.
    - `GET /api/{dataset}/relations` → `[{"index", "name"}]`.
    - `GET /api/{dataset}/nodes?q=&limit=` → `[{"node","entity_id","name","type","degree"}]`.
    - `POST /api/{dataset}/predict` body `{"head": int, "relation": int, "side": 1, "k": 20, "hide_train": true, "baselines": true}` → `{"query": {...}, "candidates": [...], "elapsed_ms": float, "cached": bool}`.
    - `GET /api/{dataset}/neighborhood?node=&limit=` → `{"nodes": [...], "edges": [...]}` đã gắn nhãn hiển thị.
    - `GET /api/{dataset}/path?src=&dst=&max_hops=3` → `{"path": [...] | null}` kèm tên node trên đường đi.
    - `GET /api/{dataset}/examples` → `EXAMPLES[dataset]` đã đổi entity id sang chỉ số.
  - Dataset lạ → 404; `relation`/`head` ngoài phạm vi → 422; `k` tự kẹp chứ không lỗi.
  - Mount `webdemo/static/` tại `/`.

- [ ] **Step 1: Write the failing test**

```python
# Dùng fastapi.testclient.TestClient với một FakeRegistry trả đồ thị đồ chơi,
# score = np.arange(N) đảo ngược. Không chạm GPU.
class TestApi(unittest.TestCase):
    def test_datasets_endpoint_lists_datasets(self): ...
    def test_relations_endpoint_returns_names(self): ...
    def test_predict_returns_ranked_candidates_with_status(self): ...
    def test_predict_includes_baseline_ranks_when_requested(self): ...
    def test_predict_second_call_is_served_from_cache(self): ...
    def test_unknown_dataset_returns_404(self):
        self.assertEqual(client.get("/api/nosuch/relations").status_code, 404)   # Review Focus
    def test_relation_out_of_range_returns_422(self):
        r = client.post("/api/toy/predict", json={"head": 0, "relation": 99, "side": 1})
        self.assertEqual(r.status_code, 422)                                      # Review Focus
    def test_head_out_of_range_returns_422(self): ...
    def test_path_endpoint_returns_null_when_no_path(self):
        self.assertIsNone(client.get("/api/toy/path?src=0&dst=4").json()["path"]) # Review Focus
    def test_neighborhood_endpoint_returns_nodes_and_edges(self): ...
    def test_examples_endpoint_resolves_entity_ids_to_indices(self): ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_api -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'webdemo.api'`

- [ ] **Step 3: Implement `webdemo/examples.py` và `webdemo/api.py`**

Mỗi handler lấy `LoadedDataset` qua `registry.get(dataset)`, bắt `KeyError`/`FileNotFoundError` → `HTTPException(404)`, kiểm tra phạm vi `head`/`relation` → `HTTPException(422)`. `/predict` tra cache trước, chỉ tính baseline khi `baselines=true` và không lấy từ cache phần baseline nếu cờ khác nhau (cờ nằm trong khoá cache).

Truy vấn mẫu: lấy từ các case study đã có — kegg50k `DRUG_TARGET_GENE` và `DISEASE_GENE`, hetionet `CtD`/`CbG`, suppkg quan hệ chất bổ sung, primekg bệnh→gene.

- [ ] **Step 4: Run test to verify it passes**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_api -v`
Expected: PASS (11 tests)

- [ ] **Step 5: Commit**

```bash
git add webdemo/api.py webdemo/examples.py tests/webdemo/test_api.py
git commit -m "webdemo: API FastAPI cho dự đoán, lân cận, đường đi"
```

---

### Task 9: Frontend và lệnh chạy

**Files:**
- Create: `webdemo/static/index.html`, `webdemo/static/app.js`, `webdemo/static/style.css`
- Create: `webdemo/static/vendor/cytoscape.min.js` (tải về, không dùng CDN)
- Create: `webdemo/__main__.py`
- Create: `webdemo/README.md`
- Test: `tests/webdemo/test_static.py`

**Interfaces:**
- Consumes: các endpoint ở Task 8.
- Produces: `python -m webdemo --host 127.0.0.1 --port 8000 --device cuda:0` chạy Uvicorn với `create_app()`.

- [ ] **Step 1: Write the failing test**

```python
class TestStaticAssets(unittest.TestCase):
    def test_index_html_is_served_at_root(self):
        self.assertEqual(client.get("/").status_code, 200)
    def test_vendor_cytoscape_is_bundled_not_cdn(self):
        self.assertTrue((STATIC / "vendor" / "cytoscape.min.js").exists())
        html = (STATIC / "index.html").read_text()
        self.assertNotIn("//cdn", html)            # Global Constraint: không CDN
        self.assertNotIn("http://", html)
    def test_app_js_is_served(self): ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_static -v`
Expected: FAIL vì chưa có `webdemo/static/`

- [ ] **Step 3: Tải Cytoscape.js về `webdemo/static/vendor/` rồi viết `index.html`, `app.js`, `style.css`, `__main__.py`, `README.md`**

Giao diện: cột trái là bộ chọn dataset, ô tìm head (gợi ý theo tên), bộ chọn relation, nút đổi chiều head↔tail, ô `k`, nút chạy và hàng nút truy vấn mẫu. Giữa là bảng ứng viên (hạng, tên, loại, điểm, trạng thái, hạng của từng baseline), bấm vào một dòng thì gọi `/path` và tô đường đi. Phải là khung Cytoscape vẽ lân cận của head bằng nét liền, các tail dự đoán bằng nét đứt, màu theo trạng thái; click node thì nạp lân cận của node đó.

- [ ] **Step 4: Run test to verify it passes, then start the server and check it by hand**

Run: `FuseLinker2026/.venv/bin/python -m unittest tests.webdemo.test_static -v` → PASS
Run: `FuseLinker2026/.venv/bin/python -m webdemo` rồi `curl -s localhost:8000/api/datasets` → JSON bốn dataset; `curl -s -X POST localhost:8000/api/kegg50k/predict -H 'content-type: application/json' -d '{"head":5,"relation":1,"side":1,"k":5,"baselines":true}'` → năm ứng viên có `status` và `baseline_ranks`.

- [ ] **Step 5: Commit**

```bash
git add webdemo/static webdemo/__main__.py webdemo/README.md tests/webdemo/test_static.py
git commit -m "webdemo: giao diện Cytoscape và lệnh chạy server"
```

---

### Task 10: Chạy thử toàn bộ và ghi chú

**Files:**
- Modify: `webdemo/README.md`

- [ ] **Step 1: Chạy toàn bộ test**

Run: `FuseLinker2026/.venv/bin/python -m unittest discover -s tests/webdemo -t . -v`
Expected: toàn bộ PASS

- [ ] **Step 2: Kiểm tra bằng tay cả bốn dataset**

Với mỗi dataset: gọi `/api/<ds>/predict` một lần, ghi lại thời gian lần đầu (gồm nạp model) và lần thứ hai. Xác nhận đổi dataset không làm hết VRAM (`nvidia-smi`).

- [ ] **Step 3: Viết vào `webdemo/README.md`** cách chạy, thời gian nạp từng dataset đo được, và một đoạn ngắn nói rõ cột baseline để làm gì.

- [ ] **Step 4: Commit**

```bash
git add webdemo/README.md
git commit -m "webdemo: README và kết quả chạy thử bốn dataset"
```
