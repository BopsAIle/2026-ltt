# Web demo BioTriMoE

Chọn một node và một relation trên knowledge graph của dự án, BioTriMoE xếp hạng
toàn bộ node còn lại và trả về danh sách ứng viên, kèm đồ thị lân cận, đường đi
giải thích và cột baseline đối chứng.

Chạy local trên máy có GPU. Không có auth, không HTTPS, không dành để deploy.

## Chạy

```bash
cd /home/anhlq/Documents/2026-ltt
FuseLinker2026/.venv/bin/python -m webdemo              # http://127.0.0.1:8000
FuseLinker2026/.venv/bin/python -m webdemo --port 8077  # cổng khác
FuseLinker2026/.venv/bin/python -m webdemo --device cpu # không dùng GPU (chậm)
FuseLinker2026/.venv/bin/python -m webdemo --seed 43    # checkpoint seed khác
```

Cần có sẵn checkpoint BioTriMoE `fuselinker_moe/out/ckpts/<stem>_pubmedbert_s42.pt`
(stem: `kegg50k`, `hetionet`, `suppkg`, `primekg`) và thư mục dataset trong
`FuseLinker2026/fuselinker/`. Thiếu checkpoint thì dataset đó hiện trong danh sách
nhưng không chọn được. PrimeKG chỉ có seed 42; ba bộ còn lại có cả 42/43/44.

## Thời gian đo được trên máy này (RTX 4090, 2026-12-25)

| dataset | N | nạp lần đầu | truy vấn (không baseline) | truy vấn (có baseline) | VRAM |
|---|---|---|---|---|---|
| kegg50k | 16.201 | 6 s | 6 ms | 13 ms | 0,9 GiB |
| hetionet_aligned | 19.930 | 4 s | 7 ms | 40 ms | 1,0 GiB |
| suppkg_v1 | 38.915 | 3 s | 6 ms | 28 ms | 1,4 GiB |
| primekg | 129.375 | 25 s | 24 ms | 315 ms | 3,7 GiB |

Mỗi lúc chỉ giữ **một** dataset trong VRAM; đổi dataset thì nạp lại. Phần lớn
thời gian của một truy vấn PrimeKG là baseline PPR trên 3,2 triệu cạnh, không
phải model. Tắt ô "so sánh baseline" thì nhanh hơn nhiều.

Kết quả đã tính được lưu vào `webdemo/cache.sqlite`, nên bấm lại một truy vấn cũ
trả về trong ~0,3 ms. Khoá cache có `mtime` của checkpoint: thay checkpoint thì
cache cũ tự hết hiệu lực. Xoá file đó là xoá cache.

## Cột baseline để làm gì

Popularity, Adamic-Adar và PPR không học gì cả: Popularity chỉ đếm node nào hay
làm đáp án của relation đó, Adamic-Adar và PPR chỉ nhìn cấu trúc đồ thị train.
Bảng hiện thứ hạng mà mỗi baseline gán cho cùng ứng viên đó, và **tô đỏ khi
baseline xếp nó cao hơn model**.

Hai chi tiết về cách tính hạng, vì chúng quyết định cột này có trung thực hay
không:

- Điểm baseline rất thưa, nên hầu hết ứng viên nằm chung một khối hoà ở mức 0.
  Hạng hiển thị là **hạng giữa** của khối hoà (`1 + số node hơn + số node hoà / 2`),
  không phải hạng tốt nhất trong khối. Lấy hạng tốt nhất làm baseline trông giỏi
  hơn thực tế tới hàng chục lần — trên PrimeKG từng ra "hạng 1.280" cho một node
  mà Popularity thật ra xếp quanh 65.000.
- Nếu cả vector điểm bằng 0 thì baseline đó **không có tín hiệu nào** (hay gặp
  nhất: node truy vấn bậc 0 trong train — PrimeKG có 7.268 node như vậy). Cột
  hiện `n/a` kèm ghi chú, chứ không hiện hạng. Nếu hiện hạng thì mọi ứng viên
  đều là hạng 1 và màn hình sẽ khẳng định "baseline thắng model ở mọi dòng"
  trong khi baseline không biết gì cả.

Đây là chủ ý, không phải thiếu sót. Nhiều case study của dự án cho thấy baseline
ngang hoặc thắng model trên một số dataset và một số loại truy vấn. Một web demo
chỉ khoe cột của model sẽ sụp ngay khi bị hỏi câu đầu tiên; để cả hai cột cạnh
nhau thì người xem tự thấy chỗ nào model thật sự có đóng góp.

Ví dụ `Topiramate -[DRUG_TARGET_GENE]-> ?` trên kegg50k: hai ứng viên đầu của
model là GABRA2 và GABRA3 — tiểu đơn vị thụ thể GABA-A nằm trong tập test/valid,
tức model chưa từng được huấn luyện trên hai cạnh này — trong khi Popularity xếp
chúng hạng 28/35, PPR hạng 29/32 và Adamic-Adar hạng 462 cho cả hai.

## Nhãn trạng thái

Mỗi ứng viên gắn một nhãn:

- `train` — cạnh này đã có trong tập huấn luyện (mặc định bị ẩn; bỏ tick "ẩn cạnh
  đã có trong train" để thấy, dùng khi muốn kiểm tra model có nhớ bài không).
- `valid` / `test` — cạnh có thật nhưng bị giữ lại, model **không** được học.
  Đây là lúc đáng xem nhất: model đoán trúng một liên kết nó chưa từng thấy.
- `new` — không có trong cả ba tập. Có thể là đề xuất mới, cũng có thể là sai.

## Cấu trúc

| File | Việc |
|---|---|
| `bundle.py` | dữ liệu thuần của một KG (triple, tên, bậc) |
| `labels.py` | tên hiển thị, loại node, tìm kiếm |
| `graphindex.py` | cạnh thuộc split nào, đáp án đã biết, lân cận, adjacency |
| `paths.py` | BFS hai chiều tìm đường đi ≤ 3 hop |
| `baselines.py` | Popularity, Adamic-Adar, PPR |
| `predict.py` | xếp hạng ứng viên, gắn hạng baseline |
| `registry.py` | nạp checkpoint BioTriMoE, giữ một dataset, gọi `score_all` |
| `cache.py` | cache SQLite |
| `api.py` | endpoint FastAPI |
| `examples.py` | truy vấn mẫu |
| `static/` | giao diện (không có bước build; Cytoscape.js nhúng kèm trong `vendor/`) |

Lõi nghiệp vụ không chạm tới model, nên test được bằng đồ thị đồ chơi:

```bash
FuseLinker2026/.venv/bin/python -m unittest discover -s tests/webdemo -t .
```

Phần cần GPU (`test_registry.py`) tự bỏ qua khi không có CUDA.

## Một chỗ cần biết khi sửa code

`registry.py` dựng model qua `fuselinker_moe/case_studies/moe_scorer.py:MoEScorer`,
đúng đường mà các case study trong bài báo dùng. `MoEScorer` lo ba việc dễ quên:
`set_path_active(blend > 0, blend=summary["path_blend"])` (kegg50k 0,9 — ba bộ còn
lại 2,15), `set_graphtext_embeddings` trên bảng văn bản đầy đủ, và
`prepare(drop_edge=0)`. Thiếu bất kỳ bước nào model vẫn chạy nhưng cho ra số khác
hẳn kết quả đã công bố — đừng dựng model bằng đường khác.
