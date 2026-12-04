# SuppKG v1

Cập nhật 2026-11-15. Các con số được tính trực tiếp từ file dữ liệu.

Trang này mô tả hai thứ:
- **SuppKG v1 gốc**: file `supp_kg.json` do nhóm tác giả SuppKG công bố.
- **`suppkg_v1`**: bản ta tự build lại từ file gốc để làm bài toán dự đoán liên kết, đã chia train/valid/test.

---

## 1. SuppKG v1 gốc

### Nguồn gốc

- Nguồn: GitHub `zhang-informatics/SemRep_DS`, file `SuppKG/supp_kg.json.tar.bz2` (đóng gói ngày 2021-06-15). md5 của `supp_kg.json`: `fb782902a8ff43e26d02db35ffe60413`.
- Đây là đồ thị tri thức về **thực phẩm chức năng**, trích tự động từ abstract PubMed:
  - Công cụ SemRep rút ra bộ ba (chủ thể, quan hệ, đối tượng) từ từng câu.
  - Một mô hình BERT chấm độ tin cậy, và chỉ giữ những câu có `conf ≥ 0.5` (trung vị 0.84).
- Vì trích tự động nên dữ liệu có nhiễu (xem mục 3).

### Cấu trúc file

File có dạng JSON "node-link" của networkx, với `directed: true` và `multigraph: true`.

```
{ "nodes": [ {"id": "C0001734", "terms": ["aflatoxin"], "semtypes": ["bacs","hops"]}, ... ],
  "links": [ {"source": "C0001734", "target": "C0151763", "key": "CAUSES",
              "relations": [ {"pmid": 1394115, "sentence": "...", "conf": 0.93, "tuid": 0}, ... ]}, ... ] }
```

- **Node** gồm 3 trường:
  - `id`: mã UMLS CUI (`C…`) hoặc mã iDISK (`DC…`, thành phần thực phẩm chức năng).
  - `terms`: luôn đúng 1 tên.
  - `semtypes`: từ 1 đến 6 loại ngữ nghĩa UMLS.
- **Link** gồm head (`source`), tail (`target`), quan hệ (`key`), và `relations` là danh sách câu bằng chứng (PMID, câu gốc, độ tin cậy).

### Số lượng

| Chỉ số | Giá trị |
|---|---|
| Node | **56,635**: 53,707 CUI + 2,928 DC |
| Bộ ba (h, r, t) | **595,222**, không có bộ trùng |
| Quan hệ | **31** |
| Câu bằng chứng | 1,238,286 câu, từ 326,297 bài PubMed (trung bình 2.1 câu/bộ ba) |
| Self-loop | 1,205 |
| Thành phần liên thông | 286; thành phần lớn nhất có 56,034 node (98.9%) |

### Loại node

Có 121 semtype. Trong đó 119 loại thuộc UMLS, còn 2 loại do iDISK đặt thêm: `dsp` (dietary supplement product, 808 node) và `sdsi` (1 node).

Một node có thể mang nhiều loại: 64.5% có 1 loại, 21.7% có 2 loại, 13.8% có từ 3 loại trở lên.

**Theo nhóm lớn (UMLS Semantic Group).** Một node có thể thuộc nhiều nhóm nên tổng vượt 100%.

| Nhóm | Node | % |
|---|---|---|
| CHEM: hoá chất, thuốc | 24,203 | 42.7 |
| DISO: bệnh, rối loạn | 10,940 | 19.3 |
| GENE: gene | 8,846 | 15.6 |
| LIVB: sinh vật | 7,948 | 14.0 |
| ANAT: giải phẫu | 4,569 | 8.1 |
| PROC: thủ thuật, xét nghiệm | 4,062 | 7.2 |
| PHYS: sinh lý | 3,496 | 6.2 |
| 8 nhóm còn lại | mỗi nhóm < 1.5% | |

- Gene hầu như luôn ghi kép với protein: 8,778 node có dạng CHEM+GENE.
- Node DC chỉ chiếm 5.2% số node nhưng có mặt ở **39.5% số cạnh**.

**Top semtype:**

| Semtype | Ý nghĩa | Node |
|---|---|---|
| phsu | Pharmacologic Substance | 9,735 |
| orch | Organic Chemical | 9,281 |
| aapp | Amino Acid, Peptide, or Protein | 8,777 |
| gngm | Gene or Genome | 8,777 |
| dsyn | Disease or Syndrome | 4,948 |
| bacs | Biologically Active Substance | 3,315 |
| plnt | Plant | 3,123 |
| enzy | Enzyme | 2,637 |
| bpoc | Body Part, Organ | 2,335 |
| topp | Therapeutic Procedure | 2,058 |

### Quan hệ

| Quan hệ | Cạnh | % | Cặp nhóm điển hình |
|---|---|---|---|
| LOCATION_OF | 77,989 | 13.1 | ANAT→CHEM 45%, ANAT→DISO 24% |
| COEXISTS_WITH | 73,720 | 12.4 | CHEM–CHEM 76% |
| PROCESS_OF | 54,557 | 9.2 | DISO→LIVB 54% |
| AFFECTS | 49,248 | 8.3 | CHEM→PHYS 37% |
| TREATS | 43,353 | 7.3 | CHEM→DISO 49%, PROC→DISO 21%, CHEM→LIVB 18% |
| INTERACTS_WITH | 43,273 | 7.3 | CHEM–CHEM 89% |
| PART_OF | 40,920 | 6.9 | ANAT→LIVB / ANAT |
| CAUSES | 28,792 | 4.8 | CHEM→DISO 54% |
| USES | 25,120 | 4.2 | PROC→CHEM 67% |
| 22 quan hệ còn lại | | 21 | |

### Bậc (degree)

- Phân bố lệch rất mạnh: trung vị 3, trung bình 21, tối đa 12,646.
  - 31.5% node chỉ có 1 cạnh.
  - 89 node có từ 1,000 cạnh trở lên.
- Các hub lớn nhất là khái niệm chung chung: "patient" (12,646 cạnh), "extract", "disease", "brown rat", "mice", "cell", "drug".
- Bệnh Alzheimer (C0002395) có bậc 773, trong đó 190 cạnh TREATS→AD.
- Quan hệ đối xứng COEXISTS_WITH / INTERACTS_WITH chỉ lưu đủ hai chiều cho khoảng 10.6% số cặp.

---

## 2. Bản đã xử lý `suppkg_v1`

- Thư mục: `FuseLinker2026/fuselinker/suppkg_v1/`
- Script build: `fuselinker_plus/embeddings/build_suppkg_v1.py`

### Quy tắc xử lý

1. Giữ 15 quan hệ giống bản `suppkg/` của FuseLinker: AFFECTS, ASSOCIATED_WITH, AUGMENTS, CAUSES, COEXISTS_WITH, COMPLICATES, DISRUPTS, INHIBITS, INTERACTS_WITH, MANIFESTATION_OF, PREDISPOSES, PREVENTS, PRODUCES, STIMULATES, TREATS.
2. Mỗi CUI là một node, không tách thành `CUI_semtype` như bản `suppkg/`.
3. Bỏ 89 self-loop.
4. Với COEXISTS_WITH và INTERACTS_WITH, mỗi cặp chỉ giữ 1 bộ ba (CUI xếp theo thứ tự), không sinh thêm chiều ngược.
5. Chia 80/10/10 theo **cặp node không thứ tự** (seed 42): mọi bộ ba của cùng một cặp nằm chung một tập.
6. Giữ lại các bộ ba valid/test có node không xuất hiện trong train (xem mục 3).

### Số lượng

| | train | valid | test | tổng |
|---|---|---|---|---|
| Bộ ba | 268,692 | 33,579 | 33,612 | 335,883 |
| Node xuất hiện | 36,038 | 14,804 | 14,641 | 38,915 |

### Kiểm tra lặp và rò rỉ: sạch

| Kiểm tra | train | valid | test |
|---|---|---|---|
| Dòng lặp y hệt | 0 | 0 | 0 |
| Self-loop | 0 | 0 | 0 |
| Bộ ba có y hệt trong train | – | 0 | 0 |
| Bộ ba có chiều ngược (t, r, h) trong train | – | 0 | 0 |
| Cặp node đã có trong train (quan hệ bất kỳ) | – | 0 | 0 |

- Giữa valid và test cũng không trùng bộ ba hay cặp node nào.
- So với bản `suppkg/` cũ: ở đó 39.3% tập test có chiều ngược nằm sẵn trong train.

---

## 3. Node trong valid/test không có trong train

Tổng cộng có **2,877 node** (7.4% số node) chỉ xuất hiện ở valid và/hoặc test.

| | valid | test |
|---|---|---|
| Node xuất hiện | 14,804 | 14,641 |
| Node **không có trong train** | 1,519 (10.3%) | 1,478 (10.1%) |
| Bộ ba chứa node đó | 1,575 (4.69%) | 1,554 (4.62%) |
| Node unseen ở đầu head / đầu tail | 865 / 732 | 888 / 700 |
| Bộ ba có cả hai đầu unseen | 22 | 34 |
| Trong đó là node DC (iDISK) | 33 | 44 |

**Vì sao có các node này.** Ta chia theo cặp node, nên một node hiếm sẽ rơi hẳn vào valid hoặc test. Hầu hết chỉ có 1 cạnh: trong test, 1,379/1,478 node unseen có đúng 1 cạnh, 88 node có 2 cạnh, 11 node có 3 cạnh. Khi build, ta cố ý giữ các bộ ba này và đánh dấu là tập con `unseen`.

**Phân bố theo nhóm.** Các node unseen phân bố gần giống toàn bộ đồ thị, không lệch về loại nào:

| Nhóm | Unseen trong test | Toàn bộ node |
|---|---|---|
| CHEM | 52.6% | 55.4% |
| DISO | 22.2% | 20.9% |
| PHYS | 7.2% | 7.2% |
| LIVB | 5.7% | 5.0% |
| PROC | 5.5% | 4.9% |
| ANAT | 3.4% | 3.8% |

**Phân bố theo quan hệ** (1,554 bộ ba unseen trong test):

| Quan hệ | Trong nhóm unseen | Trong toàn bộ test |
|---|---|---|
| COEXISTS_WITH | 25.1% | 20.8% |
| TREATS | 14.7% | 13.3% |
| AFFECTS | 12.4% | 14.5% |
| INTERACTS_WITH | 11.9% | 12.3% |
| CAUSES | 11.2% | 8.5% |
| ASSOCIATED_WITH | 4.9% | 5.2% |

- Ví dụ: "albendazole 400 mg" TREATS patient, "alternaria panax" CAUSES blight, "aif1 gene" INTERACTS_WITH bacillus coli.
- Liên quan đến Alzheimer, chỉ có 1 bộ ba unseen trong test: colostrinine TREATS AD.

**Hệ quả khi chạy mô hình**

- Code không bị lỗi, vì `entity2index.pkl` có đủ 38,915 node.
- Tuy vậy, GNN không có hàng xóm nào trong train cho các node này. Mô hình chỉ còn dựa vào embedding văn bản (tên) và embedding Poincaré (theo semtype).
- Ngoài ra có 1,342 bộ ba test mà một đầu chỉ có đúng 1 cạnh trong train, tức là rất ít thông tin.
- **Đề xuất:** báo kết quả tách riêng cho phần **seen** (95.4% test) và phần **unseen** (4.6%), không gộp chung.

---

## 4. Các vấn đề còn lại của `suppkg_v1`

1. **Nhiều node khác ID nhưng cùng tên.** Có 115 tên dùng chung cho 289 node, phần lớn là mã DC.
   - "root" có 47 ID: đây là rễ của 47 loài cây khác nhau nhưng tên đã mất phần tên cây. "plum" có 4 ID.
   - Nếu so theo tên, **1,204 bộ ba test (3.6%) giống hệt một bộ ba trong train**. Riêng "root" góp 501 bộ ba, tiếp theo là fiber, alcohol, rice, atp.
   - Mô hình dựa trên văn bản sẽ coi các node này là một.
2. **Đồ thị bị hub chi phối.** 56% bộ ba test chạm vào nhóm 1% node có bậc cao nhất (bậc ≥ 225 trong train): "extract", "disease", "patient", "drug", "growth"…
3. **Nhiễu do SemRep.** 24.9% số cạnh TREATS trong test có đuôi là sinh vật hoặc người ("X TREATS chuột", "X TREATS patient"). Đây là lỗi đọc câu, không phải kiến thức điều trị thật.
4. **Không phải lỗi, nhưng nên biết:**
   - 26,637 cặp node có từ 2 quan hệ trở lên (60,014 bộ ba).
   - 1,114 cạnh có hướng xuất hiện cả hai chiều (A CAUSES B và B CAUSES A).
   - Cả hai trường hợp trên đều nằm cùng một tập nên không gây rò rỉ.
5. **Alzheimer có ít dữ liệu:** 553 cạnh trong train, 57 cạnh trong valid và 57 cạnh trong test. Chỉ có 15 cạnh TREATS→AD trong test, quá ít để đánh giá riêng cho AD một cách tin cậy.
6. **Vấn đề nằm ở code đánh giá, không phải dữ liệu.** Trên bản `suppkg/` cũ, cách đánh giá mặc định của FuseLinker lấy 20 mẫu âm từ chính các node của test. Khi đó, chỉ cần xét "cặp node có kề nhau trong đồ thị test không" đã đạt MRR 0.998. Kiểm tra này **chưa chạy lại** trên `suppkg_v1`.
