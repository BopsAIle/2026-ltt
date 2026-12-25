# Web demo BioTriMoE — thiết kế

**Ngày:** 2026-12-25

## Ý định và lý do

Một web demo chạy trên chính máy này để trình bày model BioTriMoE đang làm
gì trên các knowledge graph của dự án: người xem chọn một node **head** và một
**relation**, model xếp hạng toàn bộ node trong KG và trả về danh sách **tail**
ứng viên. Mục đích là trình bày (bảo vệ đồ án, demo cho người khác xem), không
phải sản phẩm triển khai.

## Mục tiêu

1. Truy vấn chính: dataset → head → relation → bảng top-k tail kèm điểm số.
2. Đồ thị lân cận: vẽ các cạnh thật của head, chồng lên các tail model dự đoán
   (nét đứt), click node để đi tiếp.
3. Nhãn trạng thái mỗi tail: `train` / `valid` / `test` / `new`.
4. Đường đi giải thích: đường đi ngắn nhất trong đồ thị train giữa head và tail.
5. So sánh với baseline tầm thường (Popularity, Adamic-Adar, PPR-rw) cạnh cột
   của model.
6. Dự đoán ngược: chọn tail + relation → ra head.
7. Truy vấn mẫu bấm-là-chạy.

## Không phải mục tiêu

- Không deploy public, không auth, không multi-user, không HTTPS.
- Không huấn luyện lại, không fine-tune, không thêm node mới vào KG qua web.
- Không tái lập số liệu trong bài báo; web không phải công cụ đánh giá.

## Phản mục tiêu

- **Che giấu điểm yếu của model.** Memory dự án ghi nhận nhiều case study
  không đạt tiêu chí và vài chỗ rò rỉ dữ liệu. Một web chỉ khoe kết quả đẹp sẽ
  phản tác dụng khi bị hỏi. Vì vậy cột baseline (mục tiêu 5) là bắt buộc, không
  phải tuỳ chọn, và khi baseline thắng thì web hiển thị đúng như thế.
- Web chậm tới mức không dám bấm lúc đang trình bày.

## Ràng buộc

- Chạy local trên máy này: RTX 4090 24 GB, RAM 94 GB, venv
  `FuseLinker2026/.venv` (torch 2.1.2+cu121, dgl 2.1.0, numpy 1.26.4,
  scipy 1.15.3, networkx 3.4.2; vừa thêm fastapi 0.162.5 + uvicorn 0.54.0).
- Test theo đúng lối dự án đang dùng: `unittest`, chạy bằng
  `FuseLinker2026/.venv/bin/python -m unittest`. Dự án **không** có pytest.
- Checkpoint BioTriMoE có sẵn, không huấn luyện gì thêm:
  `fuselinker_moe/out/ckpts/{kegg50k,hetionet,suppkg,primekg}_pubmedbert_s4{2,3,4}.pt`
  (primekg chỉ có seed 42). Tên file dùng stem rút gọn `hetionet`/`suppkg`, còn
  API và `load_kg` dùng tên thư mục dataset `hetionet_aligned`/`suppkg_v1`.
- Frontend **không có bước build**. Thư viện đồ thị phải nhúng kèm trong repo,
  không phụ thuộc CDN, vì không chắc có mạng lúc trình bày.

## Các cách đã cân nhắc

- **A. FastAPI + model chạy thật trên GPU, frontend tĩnh (đã chọn).** Hỗ trợ
  đủ 7 chức năng, kể cả truy vấn tuỳ ý. Đổi lại: buộc vào máy này.
- **B. Precompute top-k ra SQLite, không cần GPU.** Loại vì PrimeKG cần
  129.375 × 30 × 2 ≈ 7,8 triệu truy vấn, và vì mất chức năng 5 lẫn truy vấn
  ngẫu hứng.
- **C. Gradio/Streamlit một file.** Loại vì đồ thị tương tác yếu, chức năng 2
  và 4 sẽ nghèo nàn.

Chọn A, kèm một lớp cache SQLite ghi lại kết quả đã tính, để bấm lại là ra ngay.

## Những gì đã đo, không phải phỏng đoán

| dataset | N | R | cạnh train | thời gian nạp | VRAM | `score_all` 1 truy vấn |
|---|---|---|---|---|---|---|
| kegg50k | 16.201 | 9 | 57.080 | 5,8 s | 1,7 GiB | 2 ms |
| primekg | 129.375 | 30 | 3.240.037 | 12,8 s | 7,9 GiB | 4 ms |
| hetionet_aligned | 19.930 | 13 | 449.520 | — | — | — |
| suppkg_v1 | 38.915 | 15 | 268.692 | — | — | — |

Suy luận rẻ tới mức không cần precompute. Nạp model mới là chỗ tốn thời gian,
nên backend giữ model trong bộ nhớ và chỉ nạp lại khi đổi dataset.

## Các quyết định về cách làm

- **Nạp model:** dùng lại `fuselinker_moe/case_studies/moe_scorer.py:MoEScorer`,
  đã có sẵn và đúng đường mà các case study trong bài báo dùng (dựng lại
  `RelationGraph` + `CompactPathEngine` từ `args` trong checkpoint, gọi
  `set_path_active(blend > 0, blend=summary["path_blend"])`,
  `set_graphtext_embeddings` trên bảng văn bản đầy đủ và `prepare(drop_edge=0)`).
  Thiếu bất kỳ bước nào thì model chạy sai so với số liệu đã công bố.
- **Chấm điểm:** `ctx` do `MoEScorer` tính một lần rồi giữ lại;
  `model.score_all(q_e, q_r, ctx)` cho mỗi truy vấn.
- **Quy ước chiều:** dự đoán tail là `(h, r, ?)`; dự đoán head là
  `(t, r + R, ?)` — đúng quy ước reciprocal mà `evaluate.py` dùng.
- **Giữ bao nhiêu dataset cùng lúc:** một. Đổi dataset thì giải phóng cái cũ.
  PrimeKG một mình đã 7,9 GiB nên giữ nhiều là rủi ro không cần thiết.
- **Tên hiển thị:** `fp_names.json` trong thư mục dataset, khoá theo entity id
  thô, mỗi mục có `name` và `type`; ánh xạ id → chỉ số lấy từ
  `kg.kg.entity2index`.
- **Baseline:** viết mới, gọn, trong `webdemo/baselines.py` (Popularity theo
  (relation, chiều), Adamic-Adar, PPR random-walk). Không import từ
  `case-study/*` vì thư mục có dấu gạch ngang nên không import được như module.
- **Đường đi:** BFS hai chiều trên đồ thị train vô hướng, giới hạn 3 hop.
- **Cache:** SQLite, khoá theo (dataset, head, relation, chiều, k, tên
  checkpoint).

## Những gì để người cài đặt tự quyết

- Bố cục CSS cụ thể, bảng màu, cách sắp xếp node trong Cytoscape.
- Cấu trúc thư mục bên trong `webdemo/static/`.
- Chi tiết xử lý lỗi HTTP ngoài những mã đã nêu trong plan.
