# Đề xuất xử lý SuppKG: 5 bước

*Ngày 2026-11-02.*

Tài liệu này tổng hợp 5 bước đề xuất để train và đánh giá trên SuppKG cho đáng tin hơn. Bước 1 có tài liệu chi tiết riêng: [buoc1_sua_cach_do.md](buoc1_sua_cach_do.md).

Số liệu tính trực tiếp từ `FuseLinker2026/fuselinker/suppkg/{train,valid,test}.tsv` và các file embedding đi kèm.

Tên thuốc và bệnh trong ví dụ được suy từ mã UMLS theo trí nhớ, vì máy chưa có file tên. Các tên này khớp với cạnh TREATS tương ứng nên khá chắc, nhưng cần UMLS để xác nhận.

Trạng thái: **mới là đề xuất**. Ngoài script gắn nhãn của bước 1, chưa có code nào được viết.

---

## 0. Vì sao cần xử lý: các hạn chế chính của SuppKG

| Hạn chế | Số liệu |
|---|---|
| **Rò rỉ train → test** | 39.3% cạnh test có cạnh ngược trong train; 5.0% cùng cặp node khác quan hệ; 3.1% qua node anh em. Chỉ 48.1% test là sạch |
| **Lệch quan hệ** | COEXISTS_WITH chiếm 29.9% cạnh, MANIFESTATION_OF 0.06% (chênh khoảng 500 lần). Hai quan hệ hai chiều chiếm 49% tập test |
| **Lệch bậc node** | Bậc trung bình 14, trung vị 3. 45% cạnh test chạm một hub (top 1%, bậc ≥ 175) |
| **Nhiễu do máy rút từ bài báo** | 21.6% cạnh TREATS có đuôi là sinh vật hoặc nhóm người, chủ yếu là chuột. Khoảng 1–2% cặp node mang quan hệ mâu thuẫn |
| **Node bị tách theo loại** | 6,127 khái niệm bị tách thành 13,229 node. Vector văn bản của các node anh em trùng 100% |
| **Embedding Poincaré chỉ mang thông tin loại** | Chỉ có 89 vector khác nhau, đúng bằng 89 loại node |
| **Quá ít cạnh để đánh giá Alzheimer** | Test chỉ có 14 cạnh TREATS→AD và 2 cạnh PREVENTS→AD |
| **Giao thức gốc quá dễ** | Với 20 ứng viên âm, luật không học (đúng loại + chép ngược) đạt MRR 0.657, H@10 0.90. Log FuseLinker gốc báo MRR khoảng 0.73 |

### Tổng quan 5 bước

| Nhóm | Bước | Sửa cái gì | Train lại? |
|---|---|---|---|
| A. Sửa cách đo | 1 | Tách điểm "chép" khỏi điểm "suy luận" | Không |
| B. Sửa dữ liệu | 2 | Chia lại theo bó để hết rò rỉ | Có |
| B. Sửa dữ liệu | 3 | Tách nhiễu "điều trị chuột" | Có |
| C. Sửa cách train | 4 | Bớt thiên lệch về quan hệ dễ và node phổ biến | Có |
| D. Riêng Alzheimer | 5 | Cách đo đáng tin cho bài toán tìm thuốc AD | 5b có |

Thứ tự đề xuất: **A → B → C → D**. Nếu cách đo còn sai thì không biết các cải tiến ở B và C có thật hay không.

---

## Bước 1. Sửa cách đo

**Chi tiết đầy đủ:** [buoc1_sua_cach_do.md](buoc1_sua_cach_do.md).

### Vấn đề

Cả tập test chỉ cho ra một con số MRR. Hai mô hình, một giỏi chép và một giỏi suy luận, có thể ra cùng một con số. Thêm nữa, checkpoint đang được chọn theo MRR tổng trên valid, nên quá trình chọn tự nghiêng về mô hình chép giỏi.

### Cách làm

1. **Gắn nhãn** cho từng cạnh valid và test, chỉ so với train. Xét theo thứ tự `reverse` → `same_pair` → `alias` → `unseen` → `clean`; cạnh khớp điều kiện nào trước thì nhận nhãn đó. Sau đó tách thêm theo hướng: quan hệ có hướng hay hai chiều.
2. **Tính MRR riêng cho từng nhóm**, xếp hạng filtered trên toàn bộ 43,474 node. **Chỉ số chính là `clean` có hướng**: 12,264 cạnh test, tức 40.1%.
3. **MRR macro**, trung bình đều theo quan hệ. Báo hai phiên bản: đủ 13 quan hệ có hướng, và 11 quan hệ (bỏ COMPLICATES, MANIFESTATION_OF vì quá ít mẫu).
4. **Vạch baseline không học**: `degree`, `type`, `relpop`, `rev_relpop`.
5. **Chọn checkpoint theo MRR `clean` có hướng trên valid.**

### Số liệu chính

| Nhóm (test) | Số cạnh | Baseline tốt nhất, MRR |
|---|---|---|
| Toàn bộ | 30,599 | 0.414 (chép ngược) |
| `reverse` | 12,022 | 0.999 (chép ngược) |
| **`clean` có hướng** | **12,264** | **0.040** (phổ biến theo quan hệ) |

### Đã có

- Script: [scripts/step1_tags_baselines.py](scripts/step1_tags_baselines.py)
- File nhãn: [outputs/valid_tags.tsv](outputs/valid_tags.tsv), [outputs/test_tags.tsv](outputs/test_tags.tsv)
- Hạng của các baseline: [outputs/test_baseline_ranks.tsv](outputs/test_baseline_ranks.tsv)

---

## Bước 2. Chia lại dữ liệu theo "bó cặp khái niệm"

### Vấn đề

File gốc chia ngẫu nhiên **từng dòng**, nhưng một sự thật thường nằm trên nhiều dòng:

| Cách một sự thật bị tách | Ví dụ |
|---|---|
| Hai chiều | A COEXISTS_WITH B, và B COEXISTS_WITH A |
| Nhiều quan hệ trên cùng cặp | X TREATS Y, và X PREVENTS Y |
| Node anh em (cùng khái niệm, khác loại) | `C0025242_orch` (memantine) TREATS AD nằm trong train, `C0025242_phsu` (memantine) TREATS AD nằm trong valid |

Với quan hệ hai chiều, nếu một dòng rơi vào test thì dòng kia có 80% khả năng nằm trong train. Đo được đúng như vậy: khoảng 80% cạnh test hai chiều có cạnh ngược trong train.

| Thông số | Giá trị |
|---|---|
| Số dòng | 305,986 |
| Số cặp khái niệm (bó) | 212,774 |
| Bó có 1 dòng / 2 dòng / ≥ 3 dòng | 61.6% / 34.8% / 3.5% (lớn nhất 10 dòng) |
| Dòng nằm trong bó có ≥ 2 dòng | 57.1% |
| Bó ≥ 2 dòng có chứa quan hệ hai chiều | 88.6% |

Ví dụ thật: cặp khái niệm C0009630 và C0023206 có 10 dòng trên 6 node anh em (`_aapp`, `_bacs`, `_gngm` mỗi bên).

### Về node anh em: vector văn bản trùng nhau

Đã kiểm tra trực tiếp. Với memantine, `C0025242_orch` (hàng 2779) và `C0025242_phsu` (hàng 32213):

| File | Hai hàng có giống nhau không |
|---|---|
| PubMedBERT, BERT, FlanT5 (768 chiều) | **giống hệt**, chênh lệch lớn nhất = 0.0 |
| LLaMA-2, MedLLaMA (4096 chiều) | **giống hệt**, trùng từng byte |
| Poincaré (200 chiều) | khác nhau, chênh lệch lớn nhất 0.20 |

Trên toàn bộ 8,183 cặp node anh em: vector văn bản trùng **100%** ở cả 5 file, vector Poincaré không cặp nào trùng.

**Vector Poincaré khác nhau nhưng không mang thông tin riêng về chất.** SuppKG chỉ có 89 vector Poincaré, mỗi vector ứng với một loại node. Mọi node `orch` dùng chung một vector, mọi node `phsu` dùng chung một vector khác. Bằng chứng: memantine, metformin, donepezil, aspirin đều cho cùng cos(`_orch`, `_phsu`) = 0.5459.

**Trên đồ thị, hai node anh em cũng giống nhau:** 28.8% cặp anh em có ít nhất 1 hàng xóm chung, so với 5.7% ở cặp ngẫu nhiên cùng bậc.

Script kiểm tra: [scripts/alias_check.py](scripts/alias_check.py). Các mô phỏng chia lại: [scripts/suppkg_resplit_sim.py](scripts/suppkg_resplit_sim.py), [scripts/suppkg_resplit_sim2.py](scripts/suppkg_resplit_sim2.py), [scripts/step2_details.py](scripts/step2_details.py).

### Cách làm

1. Gộp train + valid + test gốc thành một bảng.
2. **Khóa bó** của mỗi dòng (h, r, t) = cặp **không thứ tự** {CUI của h, CUI của t}, tức là bỏ hậu tố loại node.
3. Xáo trộn danh sách bó bằng một seed cố định.
4. Chia **cả bó** vào train/valid/test, tỷ lệ 80/10/10 **tính theo số dòng**.
5. Trong valid/test, với COEXISTS_WITH và INTERACTS_WITH, **chỉ giữ một chiều** cho mỗi sự thật. Train giữ nguyên; lọc train là bước 4.0.
6. **Giữ đúng thứ tự node và quan hệ** (xem "Điểm kỹ thuật bắt buộc" bên dưới).

Không xóa hay thêm dòng nào ở bước 1–4. Chỉ đổi dòng nào nằm ở tập nào.

### Kết quả mô phỏng

| | Bản gốc | Chia theo bó | Chia theo bó + ràng buộc |
|---|---|---|---|
| Cạnh ngược có trong train | 39.3% | **0%** | **0%** |
| Cùng cặp node có trong train | 44.3% | **0%** | **0%** |
| Cùng cặp khái niệm có trong train | 47.4% | **0%** | **0%** |
| Cạnh test có node chưa thấy | 4.6% | 8.1–8.6% (3 seed) | 0% |
| Cạnh test có một đầu bậc ≤ 2 | 15.0% | 17.9% | 10.3% |

- **"Ràng buộc"** nghĩa là chỉ cho bó vào valid/test nếu mọi node trong bó còn ít nhất một bó khác trong train.
- **Tỷ lệ quan hệ giữ gần như nguyên.** Ví dụ test mới / test gốc: TREATS 3,242 / 3,204; PREVENTS 647 / 621; MANIFESTATION_OF 21 / 22.
- **Sau khi giữ một chiều cho quan hệ hai chiều**, test giảm từ khoảng 30.7k xuống khoảng **23.2k dòng** (seed 0: 14,960 dòng hai chiều = 7,480 sự thật).

**Đề xuất: chia theo bó, không ràng buộc.** Ba lý do:

1. Phân bố bậc gần bản gốc nhất.
2. Giữ lại nhóm node chưa thấy, nơi đo được lợi thế embedding văn bản của FuseLinker.
3. Giống thực tế: thuốc hoặc thực phẩm chức năng mới thường là node ít cạnh.

Nhóm `unseen` được báo riêng.

### Phương án thay thế cho khóa bó

| Khóa bó | Xóa được | Còn lại |
|---|---|---|
| A. Cặp **node** (giữ hậu tố loại) | `reverse` + `same_pair` = 44.3% | `alias` 3.1%, báo riêng |
| B. Cặp **khái niệm** (bỏ hậu tố loại), đề xuất chính | 47.4% | không còn |

Đề xuất B vì vector văn bản của node anh em trùng 100%. Trong 936 cạnh `alias`, 336 cạnh (35.9%) có đúng cùng quan hệ qua node anh em trong train. Hai cách chỉ chênh khoảng 3% tập test.

### Điểm kỹ thuật bắt buộc: giữ đúng thứ tự node

`Data` trong `common/data_loader.py` **tự đánh số node theo thứ tự xuất hiện lần đầu** khi duyệt train → valid → test. Quan hệ cũng được đánh số như vậy. Chia lại thì thứ tự đổi, và hàng i của file embedding không còn thuộc về node i.

Lỗi này **không gây crash**: mô hình vẫn chạy, chỉ là kết quả sai mà không ai biết.

| Cách sửa | Làm gì | Ghi chú |
|---|---|---|
| A. Nạp từ điển cũ (đề xuất) | Code FuseLinker+ đọc `entity2index.pkl` và `relation2index.pkl` gốc | Gọn, không nhân bản file embedding |
| B. Sắp lại embedding | Sắp lại hàng các file `.npy` theo thứ tự mới, như đã làm với `hetionet_aligned` | Code cũ chạy được ngay; tốn thêm vài GB |

### Kiểm tra

1. Tổng số dòng đúng 305,986 trước khi lọc trùng chiều.
2. Không bó nào xuất hiện ở hai tập.
3. Script nhãn của bước 1 cho `reverse` = `same_pair` = `alias` = 0.
4. Tỷ lệ dòng xấp xỉ 80/10/10.
5. Cả 15 quan hệ có mặt ở cả 3 tập.
6. Valid/test: mỗi sự thật hai chiều còn đúng 1 dòng.
7. Căn hàng embedding: cặp node có cạnh phải gần nhau hơn cặp ngẫu nhiên; bản xáo phải trông như ngẫu nhiên.
8. Chạy lại cùng seed ra file giống hệt từng byte.

### Đánh đổi

| Được | Mất |
|---|---|
| Không còn rò rỉ | Không so trực tiếp với paper được |
| Tập test dùng được tăng từ 40% lên khoảng 92% | Node chưa thấy tăng từ 4.6% lên khoảng 8%, nên test khó hơn |
| Train và chọn checkpoint không còn đường tắt "chép" | Mất bài toán "đoán thêm quan hệ cho cặp đã biết" |

Để so được với paper, **chạy cả hai bản**: bản gốc + cách đo bước 1 để so với paper, và bản chia theo bó làm kết quả chính.

### Sẽ tạo ra

- Script chia trong `scripts/`.
- Thư mục dữ liệu mới, đề xuất `solve_suppKG/data/suppkg_grouped/`: 3 file tsv, bản sao 4 file pkl gốc, file ánh xạ bó → tập.
- `FuseLinker2026/fuselinker/suppkg/` giữ nguyên, không sửa.

---

## Bước 3. Tách nhiễu "điều trị chuột"

### Vấn đề

Có **6,835 cạnh TREATS mà đuôi là sinh vật hoặc nhóm người** (train 5,477 / valid 668 / test 690):

| Loại đuôi | Số cạnh | Câu gốc có lẽ là |
|---|---|---|
| `mamm` (chuột nhắt, chuột cống…) | 4,136 | "thuốc X được cho chuột uống" |
| `aggp` (nhóm tuổi) | 981 | "X dùng cho người cao tuổi" |
| `popg` (nhóm dân cư) | 621 | |
| `humn` (người) | 450 | |
| `podg` (bệnh nhân) | 285 | "X điều trị bệnh nhân bị Y" |
| `bact` (vi khuẩn) | 274 | "kháng sinh X diệt vi khuẩn" |

Mô hình học rằng "chuột" là thứ được điều trị, giống một bệnh. Hai node chuột lại có bậc cao nhất đồ thị (hơn 1,000 cạnh), nên dễ chen vào top dự đoán của (thuốc, TREATS, ?).

### Cách làm

1. **Luật:** cạnh TREATS có đuôi thuộc nhóm sinh vật hoặc nhóm người → đổi quan hệ thành `ADMINISTERED_TO` ("được dùng cho / thử trên").
2. **Trong train:** giữ các cạnh này dưới tên mới, vì chúng vẫn là thông tin hữu ích cho đồ thị.
3. **Trong valid/test:** bỏ khỏi phép đo chính.
4. **Kỹ thuật:** số quan hệ tăng từ 15 lên 16. Các file `*_relation_embeddings_768.npy` cần thêm hàng thứ 16. Có hai cách:
   - tạo bằng `common/gen_relation_embeddings.py` từ tên quan hệ mới;
   - hoặc chép hàng của TREATS.

   Phải giữ đúng thứ tự 15 quan hệ cũ, như bước 2.

### Kiểm tra

- Không còn cạnh TREATS nào có đuôi thuộc nhóm trên.
- **Đo hiệu quả:** tỷ lệ sinh vật/nhóm người trong top-10 dự đoán của các câu (X, TREATS, ?), trước và sau khi sửa. Tỷ lệ này phải giảm rõ.

### Đánh đổi và việc để sau

- Thêm một quan hệ.
- Các node "chung chung" (ví dụ `C1515075_topp`, bậc 720) cũng là nhiễu, nhưng lọc chúng cần tên khái niệm từ UMLS. Để sau khi có licence.
- Các cặp quan hệ mâu thuẫn (1–2%): đề xuất để nguyên.

---

## Bước 4. Sửa cách train

Có 4 phần độc lập. Mỗi phần thử riêng như một ablation, **trên bản chia theo bó**.

### 4.0. Bỏ đếm đôi các sự thật hai chiều

- **Vấn đề.** Trong train, A COEXISTS_WITH B và B COEXISTS_WITH A là 2 positive riêng. Code dựng đồ thị (`build_graph_from_triples`) lại tự thêm cạnh ngược, nên mỗi sự thật hai chiều thành 4 cạnh trong đồ thị lan truyền.
- **Làm gì.** Trong train, với COEXISTS_WITH và INTERACTS_WITH, chỉ giữ chiều có `h < t` theo tên node. Code vẫn tự thêm cạnh ngược khi dựng đồ thị.
- **Hiệu quả.** Tỷ lệ positive thuộc quan hệ hai chiều giảm từ 48.9% xuống **36.5%**. Không mất thông tin, vì DistMult cho điểm hai chiều như nhau.

### 4a. Lấy mẫu positive cân bằng theo quan hệ

- **Vấn đề.** Quan hệ đông cạnh nhưng ít giá trị (COEXISTS_WITH) chiếm phần lớn số positive.
- **Làm gì.** Khi lấy mẫu con `dm_batch` positive từ `E_mask`, mỗi cạnh e thuộc quan hệ r có trọng số **w_e = n_r^(α−1)**, với n_r là số cạnh train của r.
  - Tổng trọng số của quan hệ r là n_r × n_r^(α−1) = n_r^α.
  - α = 1 là như hiện tại, α = 0 là chia đều các quan hệ.
  - Thử α ∈ {1, 0.75, 0.5}.
  - Việc chọn `E_mask` vẫn giữ ngẫu nhiên đều.

Tỷ lệ positive theo quan hệ trong train:

| Quan hệ | Số cạnh train | α = 1 (hiện tại) | α = 0.5 |
|---|---|---|---|
| COEXISTS_WITH | 73,241 | 29.9% | 16.7% |
| INTERACTS_WITH | 46,453 | 19.0% | 13.3% |
| AFFECTS | 25,748 | 10.5% | 9.9% |
| TREATS | 25,682 | 10.5% | 9.9% |
| CAUSES | 16,403 | 6.7% | 7.9% |
| ASSOCIATED_WITH | 10,186 | 4.2% | 6.2% |
| INHIBITS | 10,151 | 4.2% | 6.2% |
| AUGMENTS | 8,503 | 3.5% | 5.7% |
| STIMULATES | 8,330 | 3.4% | 5.6% |
| DISRUPTS | 7,645 | 3.1% | 5.4% |
| PREVENTS | 5,220 | 2.1% | 4.5% |
| PRODUCES | 4,112 | 1.7% | 4.0% |
| PREDISPOSES | 2,720 | 1.1% | 3.2% |
| COMPLICATES | 265 | 0.11% | 1.0% |
| MANIFESTATION_OF | 129 | 0.05% | 0.7% |

**Vì sao không dùng α = 0:** khi đó 129 cạnh MANIFESTATION_OF bị lặp lại hàng nghìn lần và mô hình học thuộc lòng.

**Kiểm tra:** số positive mỗi quan hệ trong một epoch phải khớp tỷ lệ n_r^α. Mong đợi MRR macro tăng, còn MRR `clean` có hướng không giảm quá mức dao động giữa các seed.

### 4b. Lấy mẫu âm có tính đến độ phổ biến

**Vấn đề.** Cạnh giả được tạo bằng cách thay đầu hoặc đuôi bằng node chọn ngẫu nhiên đều. Mẫu âm và đáp án thật rơi vào những node rất khác nhau:

| | Hub (top 1%, bậc ≥ 175) | Node bậc ≤ 2 |
|---|---|---|
| Đáp án thật trong test | **25.0%** | 7.9% |
| Mẫu âm, lấy đều | 0.9% | **50.9%** |
| Mẫu âm, lấy theo (bậc+1)^0.75 | 12.8% | 17.7% |
| Mẫu âm, trộn 50% đều + 50% theo bậc | 6.9% | 34.3% |

Với cách lấy đều, mô hình chỉ cần học mẹo "node phổ biến thì đúng". Trên giao thức gốc, riêng luật "chọn node bậc cao" đã đạt MRR 0.470.

**Làm gì.** Chọn node thay thế với xác suất tỷ lệ với **(bậc + 1)^0.75**, bậc tính trên train. Nếu mạnh quá thì dùng bản trộn 50/50.

**Rủi ro.** Hub được chọn làm mẫu âm dễ trùng một sự thật có thật, nên phải loại các cạnh giả trùng với cạnh train.

**Kiểm tra.** MRR theo nhóm bậc của đáp án (≤ 2, 3–10, > 10): mong đợi nhóm ≤ 2 và 3–10 tăng, nhóm > 10 giảm nhẹ. Tương quan giữa điểm mô hình và bậc node phải giảm.

### 4c. Nối các node anh em

- **Vấn đề.** 13,229 node anh em (6,127 khái niệm) không có cạnh nào nối với nhau trên đồ thị.
- **Làm gì.** Thêm **8,183 cạnh `SAME_CUI`**, **chỉ để R-GCN lan truyền thông tin**. Cạnh này không làm positive, không bị che, không nằm trong valid/test, không có trong DistMult. R-GCN thêm một loại cạnh, còn DistMult giữ nguyên số quan hệ.
- **Điều kiện bắt buộc:** chỉ làm **sau bước 2** (khóa bó theo cặp khái niệm). Làm trên bản gốc thì mở thêm đường rò rỉ cho nhóm `alias`.
- **Liên quan tới contrastive learning trong FuseLinker+:** node anh em có vector văn bản trùng hệt nhau, nên không được coi là mẫu âm của nhau.
- **Kiểm tra:** MRR trên các cạnh test có ít nhất một đầu có node anh em phải tăng.

---

## Bước 5. Đánh giá riêng cho Alzheimer

### Vấn đề

Test gốc chỉ có 16 cạnh điều trị/phòng ngừa AD. Đoán đúng thêm 1 cạnh là MRR nhảy vài điểm phần trăm.

### 5a. Chỉ số "tìm thuốc" chung

Dùng toàn bộ cạnh TREATS + PREVENTS trong tập `clean`. Bản gốc có 2,629 + 453 = 3,082 cạnh có hướng; trên bản chia theo bó thì tính lại.

### 5b. Bản chia "giấu Alzheimer"

1. Chuyển **toàn bộ** cạnh TREATS/PREVENTS → `C0002395_dsyn` sang tập test riêng: 193 + 43 = 236 cạnh.
2. Xử lý cả các dạng AD khác có trong dữ liệu:
   - `C0276496_dsyn`: AD gia đình
   - `C0494463_mobd`: AD khởi phát muộn
   - `C0750901_dsyn`: AD khởi phát sớm

   Chúng chỉ có 1 cạnh TREATS trong train; chuyển cạnh này ra để mô hình không "nhìn trộm" qua bệnh gần giống.
3. Giữ nguyên các cạnh khác của AD (gen, triệu chứng, bệnh đi kèm).
4. Phần còn lại chia như bước 2.
5. **Cách đo:** một câu hỏi (?, TREATS, AD) có nhiều đáp án, nên dùng **Recall@50/100** và **AP**. Mỗi khái niệm chỉ đếm một lần, ví dụ gộp `memantine_orch` và `memantine_phsu`.
6. **Baseline bắt buộc:** xếp thuốc theo số bệnh mà thuốc đó TREATS.
7. **Định tính:** trong top-20, bao nhiêu là thực phẩm chức năng (node DC).

### Lưu ý khi đọc kết quả

"Đúng" chỉ có nghĩa là **đã có bài báo nói X điều trị AD**, không có nghĩa X chữa được AD.

---

## Kế hoạch thí nghiệm

| Lần chạy | Dữ liệu | Thay đổi so với dòng trên | Câu hỏi cần trả lời |
|---|---|---|---|
| R0 | gốc | mô hình gốc + cách đo bước 1 | So với paper; mô hình có hơn vạch 0.040 trên `clean` có hướng không? |
| R1 | chia theo bó | đổi dữ liệu | Bỏ rò rỉ thì điểm còn bao nhiêu? |
| R2 | chia theo bó | + `ADMINISTERED_TO` | Bỏ nhiễu chuột có giúp TREATS không? |
| R3 | chia theo bó | + 4.0 + 4a (α = 0.5) | Cân bằng quan hệ có giúp quan hệ hiếm không? |
| R4 | chia theo bó | + 4b | Có bớt phụ thuộc độ phổ biến không? |
| R5 | chia theo bó | + 4c | Nối node anh em có giúp không? |
| AD | giấu Alzheimer | cấu hình tốt nhất | Có tìm lại được thuốc AD không? |

- Mỗi lần chạy ít nhất **3 seed khác nhau**.
- **Giữ một thay đổi** khi MRR `clean` có hướng (hoặc macro 11) tăng nhiều hơn độ lệch chuẩn giữa các seed.
- Các thành phần FuseLinker+ (contrastive learning, PPR…) chạy trên dữ liệu đã sửa, độc lập với 5 bước này.
- SuppKG lớn gấp khoảng 4 lần Kegg50k. Theo Task 6 của kế hoạch FuseLinker+, cần gửi ước lượng thời gian trước khi chạy.

---

## Các quyết định còn mở

1. **Bước 2, biến thể chia:** không ràng buộc (đề xuất) hay có ràng buộc.
2. **Bước 2, khóa bó:** cặp khái niệm (đề xuất) hay cặp node.
3. **Bước 2, nơi để dữ liệu mới:** `solve_suppKG/data/` (đề xuất).
4. **Bước 3:** đổi tên thành `ADMINISTERED_TO` (đề xuất) hay xóa hẳn các cạnh TREATS→sinh vật.
5. **Bước 2, thứ tự node:** nạp từ điển cũ (đề xuất) hay sắp lại file embedding.
