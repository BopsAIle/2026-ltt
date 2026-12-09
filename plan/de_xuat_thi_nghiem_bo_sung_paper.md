# Đề xuất thí nghiệm bổ sung cho bài báo FuseLinker++ (bản 2 cột)

Ngày lập: 2026-12-07. Bài báo: `paper/fuselinker_plus_vi/main.tex`.

## Trạng thái phê duyệt

| Mã | Nội dung | Trạng thái |
|---|---|---|
| E1 | Baseline KGE/GNN cổ điển trên dữ liệu sạch (KEGG50k, Hetionet, SuppKG, **PrimeKG**) | **Đã phê duyệt (2026-12-07)**, đang chạy; mã: `baselines_kge/` |
| E2 | FL++ không dùng văn bản | Chờ quyết định |
| E3 | Tách c2 theo chiều + kiểm định ý nghĩa | Chờ quyết định |
| E4 | PrimeKG chạy đến hội tụ | Chờ quyết định |
| E5 | Đo bộ nhớ / thời gian | Chờ quyết định |
| E6 | So với NBFNet / BioPathNet, lát "không đường ngắn" | Chờ quyết định (sau khi có E1) |
| E7 | Lặp lại case study 7 trên Hetionet | Tùy chọn |
| E1b | Đưa ComplEx/DistMult vào case study 3A (bộ lai S1/S2) và case study 7 (lát không đường) | Chờ quyết định — sau khi E1 chạy xong các bộ dữ liệu |
| E1c | FL++ ghép nhúng tự do kiểu ComplEx cho nút đã biết + nhánh lạnh cho nút mới (thử ghép điểm trước, huấn luyện chung sau) | Chờ quyết định — sau khi E1 chạy xong |

Nguyên tắc báo cáo (đề xuất): E1, E2, E4, E6 đưa vào bài dù kết quả tốt hay xấu; chỉ phần diễn giải thay đổi theo kết quả. E3, E5 luôn đưa vào. E6 ghi nhãn "phân tích bổ sung, không thuộc đăng ký trước".

---

## Nhóm 1 — nên làm (phản biện gần như chắc chắn hỏi)

### E1. Baseline KGE / GNN cổ điển trên cùng dữ liệu sạch
- **Câu hỏi:** bước tăng lớn nhất của FL++ (+0,129 trên KEGG50k) đến từ việc chuyển sang 1-vs-All. Một mô hình KG cổ điển, huấn luyện tốt trên cùng dữ liệu, đạt bao nhiêu? Văn bản và kiến trúc thực sự đóng góp bao nhiêu?
- **Danh sách mô hình:** lấy từ hai nhóm baseline "Structural KGE" và "Neural KGE / GNN" trong bài KLaR (README `klar/`): TransE, DistMult, ComplEx, RESCAL, RotatE, Analogy, TransR, ProjE, ConvE, ConvKB, R-GCN, HittER, STaR. Bảng kết quả của KLaR chỉ báo cáo TransE, DistMult, ComplEx, RotatE, ConvE, R-GCN.
- **Chạy:** cùng phân chia, cùng chỉ số thực thể, cùng giao thức xếp hạng toàn bộ có lọc (`fuselinker_plus/evaluate.py`), KEGG50k / Hetionet_aligned / SuppKG v1, 3 hạt giống; chọn checkpoint theo MRR valid.
- **Chi phí ước tính:** 4–6 giờ GPU.

### E2. FL++ không dùng văn bản
- **Câu hỏi:** hai góc nhìn văn bản đóng góp bao nhiêu? Hiện chỉ có cấu hình chỉ-văn-bản trên KEGG50k.
- **Chạy:** thay hai bảng nhúng bằng vector ngẫu nhiên cố định, giữ nguyên phần còn lại; 3 bộ dữ liệu × 3 hạt giống.
- **Chi phí:** khoảng 3 giờ.

### E3. Tách lát c2 theo chiều + kiểm định ý nghĩa cho bảng chính
- **Chạy:** (a) c2 tách hai chiều (cho nút mới tìm nút đã biết / ngược lại) cho FL++, KLaR, Pop trên Hetionet và SuppKG; (b) kiểm định ghép cặp theo truy vấn (bootstrap / Wilcoxon) FL++ vs KLaR và FL++ vs Pop.
- **Chi phí:** dưới 1 giờ. SuppKG đã có `case-study/suppkg/out/ranks_*.npz`; Hetionet cần trích thứ hạng lại từ checkpoint.

## Nhóm 2 — tăng sức nặng, chi phí vừa

### E4. PrimeKG chạy đến hội tụ
- **Câu hỏi:** Pop (0,212) đang cao hơn cả hai mô hình; 600 bước chỉ khoảng 38% của epoch đầu.
- **Chạy:** FL++ PubMedBERT 3 epoch × 3 hạt giống; KLaR 1 hạt giống, cùng số bước.
- **Chi phí:** khoảng 7 giờ (FL++, ~1,1 s/bước) + 4–5 giờ (KLaR, ~1,6 s/bước).

### E5. Đo thực tế bộ nhớ và thời gian
- **Câu hỏi:** bài khẳng định 13,2 GB → 350 MB và nhanh khoảng 20 lần nhưng chưa có bảng đo.
- **Chạy:** DGL `TypedLinear` vs `CompactRelationGraph` vs KLaR trên Hetionet và SuppKG.
- **Chi phí:** khoảng 1 giờ.

## Nhóm 3 — quan trọng về khoa học nhưng rủi ro

### E6. So với mô hình học trên đường đi (NBFNet / BioPathNet)
- **Câu hỏi:** case study 7 mới so FL++ với heuristic; mô hình đường đi có học (nhìn được ~6 bước) là đối thủ tự nhiên nhất.
- **Rủi ro:** cài đặt (torchdrug); không thuộc đăng ký trước; nếu NBFNet thắng thì kết luận case study 7 yếu đi.
- **Chi phí:** nửa ngày – 1 ngày.

### E7 (tùy chọn). Lặp lại case study 7 trên Hetionet
- Cần đăng ký trước mới và huấn luyện lại cấu hình best có lưu checkpoint. Rủi ro thất bại cao (trên Hetionet PPR yếu, nncopy mạnh nhất).

Không đề xuất: LukePi (chưa xác minh mã nguồn; bài toán đích khác).

---

## Kết quả E1 sơ bộ (2026-12-07)

- **KEGG50k (3 hạt giống):** ComplEx 0,579, DistMult 0,577, Analogy 0,576, TransE 0,565, RotatE 0,561, RESCAL 0,554, ConvE 0,532, ProjE 0,484 — FL++ 0,491, KLaR 0,319. ComplEx − FL++ = +0,089, CI95 [+0,079; +0,098]; thắng ở mọi nhóm bậc và cả 9 quan hệ. Bộ đánh giá trùng khít với `fuselinker_plus/evaluate.py`.
- **PrimeKG, cùng ngân sách 600 bước (ngân sách A):** ComplEx 0,262 > Pop 0,212 > FL++ 0,196 về c4. Tách theo chiều: c1 FL++ 0,196 / ComplEx 0,264; c2 "truy vấn là nút mới" FL++ **0,271** / ComplEx 0,076 / Pop 0,072; c2 "đáp án là nút mới" 0,010 / 0 / 0; c3 FL++ **0,089** / 0. (Ghi chú cũ: nncopy đạt 0,411 ở nhóm "truy vấn là nút mới".)
- **Diễn giải:** mô hình cổ điển có vector tự do cho từng nút nên mạnh ở bài toán thuần truyền dẫn; FL++ đổi khả năng ghi nhớ đó lấy khả năng xử lý nút mới.
- Người dùng (2026-12-07): chờ chạy xong SuppKG, Hetionet, PrimeKG rồi mới quyết E1b/E1c và cách định vị lại bài báo.
