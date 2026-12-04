# Các vấn đề và hạn chế của việc tạo embedding `graph-text`

Tài liệu này tổng hợp các vấn đề đã phát hiện khi dựng và sử dụng bảng embedding `graph-text` (`fp_graphtext_<encoder>_768_*.npy`), dựa trên số liệu thực đo trong `plan/fuselinker_plus_embeddings_bao_cao.md` và tác động lên quá trình huấn luyện ở `plan/fuselinker_plus_prompt.md`.

---

## 1. Trùng lặp text-đồ thị hàng loạt & node cô lập

Do text-đồ thị được tạo từ loại node và tối đa 5 hàng xóm bậc cao nhất theo mỗi `(quan hệ, chiều)`, nhiều node khác nhau cho ra chuỗi văn bản (và vector embedding) **giống hệt nhau**:

| Bộ dữ liệu | Số node có text giống hệt node khác (trước khi bỏ hàng xóm trùng tên) | Số hàng thừa trong bảng embedding `full` ($N - \text{số hàng khác nhau}$) | Node `"No known connections"` (không có cạnh train) |
|---|---|---|---|
| **Hetionet** | 1,101 / 19,930 | 943 | 287 (chỉ có ở valid/test) |
| **Kegg50k** | **8,245 / 16,201 (51%)** | 6,650 | 3 (do bỏ hàng xóm trùng tên) |
| **`suppkg_v1`** | 5,677 / 38,915 | 4,650 | **2,877** (2,831 node trùng text này) |

- **Nguyên nhân:** Ở Kegg50k phần lớn là cấu trúc thật của đồ thị (ví dụ 409 gen cùng chỉ có đúng một đoạn: `"Gene. is part of pathways: Olfactory transduction."`), chỉ có 647 node trùng do cắt còn top-5. Ở SuppKG chủ yếu do 2,877 node chỉ xuất hiện ở valid/test nên không có cạnh nào trong train.
- **Hệ quả lên quá trình train:**
  1. **Gây *False Negatives* trong Contrastive Learning (InfoNCE):** Khi hai node khác nhau $u \neq v$ nằm cùng batch `uniq_v` nhưng có cùng vector `graph-text` ($g_u = g_v$), InfoNCE vẫn coi $(\tilde{g}_u, \tilde{t}_v)$ là cặp âm và đẩy ra xa, gây nhiễu loạn gradient và làm mờ sự phân biệt giữa các node cùng pathway/cùng loại.
  2. **Với node cô lập (unseen nodes):** Embedding `graph-text` chỉ chứa tên loại node, không mang thông tin riêng nào của thực thể đó, nên việc đánh giá/suy luận inductive (nhóm `c2`, `c3`) gần như phải dựa hoàn toàn vào embedding `name`.

---

## 2. Thiên lệch Hub chung chung do quy tắc chọn Top-5 theo bậc

Quy tắc ưu tiên chọn **tối đa 5 hàng xóm có bậc cao nhất** khiến các node hub mang nghĩa rất chung chung chiếm tỷ lệ áp đảo trong text-đồ thị:

- **Tỷ lệ ô hàng xóm bị chiếm bởi nhóm hub top 1%:**
  - Hetionet: **36%**
  - Kegg50k: **42%**
  - `suppkg_v1`: **49%**
- Ở `suppkg_v1` (do SemRep sinh ra), các hub đứng đầu như `"extract"` (bậc 3,611), `"disease"`, `"*^patient"`, `"drug"`, `"cell"`, `"growth"` lặp đi lặp lại trong text của rất nhiều node bậc cao.
- **Hệ quả:** Văn bản mô tả bị pha loãng bởi các hàng xóm chung chung thay vì các hàng xóm đặc thù giúp phân biệt thực thể.

---

## 3. Lỗi tên node `DC...` (iDISK) ở `suppkg_v1`

- `suppkg_v1` có **2,729 node** mang mã `DC...` (khái niệm của iDISK). Các node này chiếm tới **26% số ô hàng xóm** trong text-đồ thị của SuppKG.
- Nhiều node trong số này mang một từ đồng nghĩa lạ thay vì tên thông dụng (lỗi từ dữ liệu gốc ở cả `terms` của SuppKG v1 lẫn `cui2name.json` của ADInt). Ví dụ đối chiếu từ `fp_provenance.tsv`:

  | Node | Bậc | Tên hiện tại trong text | Nghĩa thật |
  |---|---|---|---|
  | `DC0012155` | 2,104 | `bill henderson protocol` | Diet |
  | `DC0525033` | 1,189 | `blis k12` | Probiotics |
  | `DC0012854` | 1,063 | `adn` | DNA |
  | `DC0033684` | 1,063 | `beef protein isolate` | Proteins |
  | `DC0242726` | 999 | `abscess root` | Plant Roots |

- Dữ liệu hiện có trên máy mới sửa được 30 / 2,729 node.
- **Hệ quả:** 26% ô hàng xóm trong text-đồ thị của `suppkg_v1` mang chuỗi tên sai lệch ngữ nghĩa, có thể kéo nhiễu sang cả embedding `name` nếu ép căn chỉnh mạnh qua Contrastive Learning.

---

## 4. Tín hiệu bổ sung thực chất của `graph-text` còn khiêm tốn khi loại bỏ thiên lệch bậc & loại

Khi đo AUC của $\cos(h, t)$ với mẫu âm được kiểm soát **cùng loại và cùng nhóm bậc** với đuôi (bảng mục 5.2 của báo cáo, dùng PubMedBERT):

| Bộ dữ liệu | AUC `name` | AUC `graph-text` | Mức tăng |
|---|---|---|---|
| **Hetionet** | 0.521 | 0.561 | `+0.040` |
| **Kegg50k** | 0.576 | 0.639 | `+0.063` |
| **`suppkg_v1`** | 0.538 | 0.539 | `+0.001` (gần như bằng 0) |

- Ở `suppkg_v1`, `graph-text` gần như không bổ sung thêm tín hiệu phân biệt nào so với `name` khi mẫu âm đã cùng loại và cùng bậc.

---

## 5. Rò rỉ cạnh khi dùng bản `full` trong lúc train (Bẫy 6)

- Bảng `fp_graphtext_<encoder>_768_full.npy` được dựng từ **toàn bộ tập `train`**.
- Trong mỗi iteration train, mô hình chia batch thành `keep_ids` (đưa vào `g_sub`) và `mask_ids` (che đi để mô hình tự đoán lại). Tuy nhiên, vector `graph-text` bản `full` vẫn liệt kê sẵn các hàng xóm tương ứng với chính những cạnh bị che trong `mask_ids`.
- **Mức ảnh hưởng đã đo được** (AUC trên cạnh của fold $k$ ở nhóm node bậc 1–2, PubMedBERT, bản `fold` $\to$ bản `full`):
  - Hetionet: `0.546 → 0.664`
  - Kegg50k: `0.648 → 0.751`
  - `suppkg_v1`: `0.538 → 0.617`
- **Hệ quả:** `L_DM` và `L_mask` trên tập train trở nên dễ hơn thực tế (đặc biệt ở node bậc thấp), dễ làm mô hình phụ thuộc quá mức vào `graph-text` (cổng fusion $\gamma$ bị kéo lệch về phía `graph-text`). *(Lưu ý: tập valid/test vẫn sạch vì bản `full` chỉ dựng từ `train`; cách khắc phục triệt để ở giai đoạn sau là dùng 3 bảng `fold0/1/2` theo cơ chế out-of-fold).*

---

## 6. Các hạn chế kỹ thuật và xử lý chuỗi khác

- **Dấu phân cách `", "` dễ nhầm với tên có sẵn dấu phẩy:** Các hàng xóm trong một đoạn được nối bằng `", "`, trong khi nhiều tên gốc đã chứa dấu phẩy (Hetionet: **928 tên**, Kegg50k: **644 tên**, SuppKG: **2,176 tên**).
- **Cắt bớt chuỗi ở `max_len = 128` token:**
  - `PubMedBERT`: `0 / 0 / 0` đoạn bị cắt.
  - `BERT-base`: `37` (Hetionet) / `52` (Kegg50k) / `2` (SuppKG) đoạn bị cắt.
  - `Flan-T5-base`: `361` (Hetionet) / `313` (Kegg50k) / `1` (SuppKG) đoạn bị cắt (~0.2% ở Hetionet và Kegg50k).
- **47 node không có tên ở Kegg50k:** Do đã bị gỡ khỏi KEGG hiện tại nên phải dùng tên thay thế `"an unnamed <loại>"`.
- **Cụm từ quan hệ còn gượng (2 cụm trong `relation_phrases.yaml`):** `ASSOCIATED_WITH` chiều vào (`"has as associated factor"`) và `PREDISPOSES` chiều vào (`"is predisposed to by"`).
- **Rủi ro của cơ chế cache & manifest:** Khóa cache hiện chỉ là `md5` của chuỗi văn bản — nếu đổi revision model hoặc `max_len` mà giữ nguyên thư mục cache thì vector cũ sẽ bị dùng lại; ghi `keys.txt` chưa an toàn nếu tiến trình bị ngắt giữa chừng; `fp_manifest.json` chưa lưu hash của code và MD5 của `raw/MD5SUMS`.
