# Hetionet

Phân tích bộ dữ liệu Hetionet dùng trong FuseLinker (ngày 2026-11-01). Số liệu tính trực tiếp từ `FuseLinker2026/fuselinker/hetionet/{train,valid,test}.tsv`, các file `.pkl` và `.npy` trong cùng thư mục.

> ⚠️ **Hai vấn đề cần xử lý trước khi chạy thí nghiệm trên Hetionet**
>
> 1. **File `.tsv` trong repo là Hetionet đầy đủ, chưa lọc** (24 quan hệ, 45,158 node), trong khi `entity2index.pkl` và mọi file embedding ứng với **bản đã lọc** mà FuseLinker dùng (13 quan hệ, 19,930 node). Phải chạy `common/filter_hetionet.py` trước khi huấn luyện. Script này ghi đè file tại chỗ, nên dùng `--backup` hoặc `--out_dir`.
> 2. **Các hàng embedding (PubMedBERT, BERT, FlanT5, Poincaré) không khớp thứ tự node** của bản đã lọc. Từ embedding không đoán được loại node, và các cặp node có cạnh nối không gần nhau hơn các cặp ngẫu nhiên. Kết quả này giống hệt khi xáo trộn hàng ngẫu nhiên (chi tiết ở mục 7). Kết quả FuseLinker trên Hetionet với các file này thực chất dùng embedding của node khác.

## 1. Bộ dữ liệu nói về gì

Hetionet (Himmelstein và cộng sự, eLife 2017) là một **đồ thị tri thức y sinh tổng hợp từ 29 cơ sở dữ liệu công khai**, gồm gen, thuốc, bệnh, mô cơ thể, tác dụng phụ… Nó được xây dựng cho dự án tìm thuốc mới (drug repurposing), với mục tiêu chính là dự đoán cạnh "thuốc chữa bệnh".

Các cạnh lấy từ cơ sở dữ liệu đã kiểm duyệt và từ thí nghiệm, không phải máy đọc bài báo. Vì vậy chất lượng gần với Kegg50k hơn là SuppKG.

FuseLinker **chỉ dùng một phần**: 3 loại node (gen, thuốc, bệnh) và 13 quan hệ giữa chúng.

| Thông số | Hetionet đầy đủ (file `.tsv` hiện tại) | Bản FuseLinker dùng (sau lọc) |
|---|---|---|
| Số node | 45,158 | **19,930** |
| Số cạnh | 2,250,197 | **562,106** (25%) |
| Loại node | 11 | **3** |
| Loại cạnh | 24 | **13** |
| Chia tập | 1,800,157 / 225,020 / 225,020 | **449,520 / 56,208 / 56,378** (80/10/10) |

Bản sau lọc (chạy lại đúng hàm lọc của project) cho ra 19,930 node, có **cùng thứ tự với `entity2index.pkl`**. Thứ tự quan hệ cũng khớp `relation2index.pkl`. Không có bộ ba trùng lặp và không có cạnh tự nối.

**Từ đây trở đi, mọi số liệu nói về bản đã lọc**, trừ mục 1b.

### 1b. Phần bị loại bỏ

| Loại node bị bỏ | Số node | Loại cạnh bị bỏ (số cạnh) |
|---|---|---|
| Quá trình sinh học (GO) | 11,381 | Gen tham gia quá trình sinh học (559,504) |
| Tác dụng phụ | 5,701 | Thuốc gây tác dụng phụ (138,944) |
| Chức năng phân tử (GO) | 2,884 | Gen tham gia chức năng phân tử (97,222) |
| Con đường sinh học | 1,822 | Gen tham gia con đường (84,372) |
| Thành phần tế bào (GO) | 1,391 | Gen tham gia thành phần tế bào (73,566) |
| Triệu chứng | 415 | Bệnh biểu hiện triệu chứng (3,357) |
| Mô / cơ quan | 400 | Mô biểu hiện / tăng / giảm gen (526,407 + 97,848 + 102,240); bệnh khu trú ở mô (3,602) |
| Nhóm dược lý | 345 | Nhóm dược lý bao gồm thuốc (1,029) |

Ngoài ra có 875 gen và 14 thuốc bị rơi ra, vì chúng chỉ nối với các loại node đã bỏ.

## 2. Các loại node

Mỗi node có dạng `Loại::mã`.

| Loại | Dạng mã | Ví dụ | Số node | % | Ý nghĩa |
|---|---|---|---|---|---|
| Gen | `Gene::<số>` | `Gene::351` | 18,270 | 91.7% | gen người, con số là mã gen NCBI (351 = APP) |
| Thuốc | `Compound::DB#####` | `Compound::DB00843` | 1,524 | 7.6% | thuốc trong DrugBank (DB00843 = donepezil) |
| Bệnh | `Disease::DOID:#####` | `Disease::DOID:10652` | 136 | 0.7% | bệnh trong Disease Ontology (DOID:10652 = Alzheimer) |

Đồ thị **gần như toàn là gen**: chỉ có 136 bệnh và 1,524 thuốc. Thư mục có `entity_mapping.txt`, nhưng file này chỉ ánh xạ chỉ số sang mã (cho 45,158 node của bản đầy đủ), không có tên.

## 3. Các loại cạnh

Mỗi quan hệ nối đúng một cặp loại node (lược đồ chặt). Tên quan hệ là chữ viết tắt kiểu Hetionet: chữ cái đầu là loại node đầu, chữ cái cuối là loại node cuối, chữ ở giữa là động từ.

| Quan hệ | Tên đầy đủ | % cạnh | Ý nghĩa | Số đầu / số cuối khác nhau |
|---|---|---|---|---|
| Gr>G | Gene regulates Gene | 47.3% | gen này bật/tắt gen kia | 4,634 / 7,048 |
| GiG | Gene interacts Gene | 26.2% | protein của hai gen gắn với nhau | 9,526 / 14,084 |
| GcG | Gene covaries Gene | 11.0% | hai gen "tiến hóa cùng nhau" | 9,043 / 9,532 |
| CdG | Compound downregulates Gene | 3.8% | thuốc làm giảm hoạt động của gen | 734 / 2,880 |
| CuG | Compound upregulates Gene | 3.3% | thuốc làm tăng hoạt động của gen | 703 / 3,247 |
| DaG | Disease associates Gene | 2.2% | gen liên quan tới bệnh | 134 / 5,392 |
| CbG | Compound binds Gene | 2.1% | thuốc gắn vào protein của gen (đích thuốc) | 1,389 / 1,689 |
| DuG | Disease upregulates Gene | 1.4% | trong bệnh, gen hoạt động mạnh lên | 44 / 5,630 |
| DdG | Disease downregulates Gene | 1.4% | trong bệnh, gen hoạt động yếu đi | 44 / 5,745 |
| CrC | Compound resembles Compound | 1.2% | hai thuốc có cấu trúc hóa học giống nhau | 1,042 / 1,054 |
| **CtD** | Compound treats Disease | 0.13% (755) | thuốc **chữa** bệnh | 387 / 77 |
| DrD | Disease resembles Disease | 0.10% | hai bệnh giống nhau | 112 / 106 |
| CpD | Compound palliates Disease | 0.07% (390) | thuốc chỉ **làm dịu triệu chứng** | 221 / 50 |

- **84.4% số cạnh là gen–gen** (Gr>G, GiG, GcG). Cạnh thuốc–bệnh (CtD + CpD), thứ quan trọng nhất cho bài toán tìm thuốc mới, chỉ có 1,145 cạnh (0.2%).
- **Quan hệ vô hướng được lưu một lần.** GiG, GcG, CrC và DrD vốn là quan hệ hai chiều nhưng chỉ lưu một chiều, nên 0% cạnh có bản ngược. Khác SuppKG, ở đây không có rò rỉ do cạnh ngược.
- Gr>G có hướng: 1.3% cạnh có cạnh ngược, tức hai gen điều hòa lẫn nhau.
- 3,807 cặp node được nối bởi nhiều quan hệ, phổ biến nhất là Gr>G hai chiều (1,674), GiG + Gr>G (1,577) và DaG + DuG (162).

## 4. Cấu trúc đồ thị

Hetionet **dày hơn hẳn** hai bộ kia.

- Trung bình 56.4 cạnh/node, trung vị 18.
- Chỉ 5.7% node có 1 cạnh, 14.8% có từ 3 cạnh trở xuống.
- 1% node bậc cao nhất chiếm 13.8% số đầu mút cạnh.

| Loại | Số node | Bậc trung bình | Trung vị | Lớn nhất |
|---|---|---|---|---|
| Bệnh | 136 | 222.1 | 90.5 | 1,104 |
| Gen | 18,270 | 56.3 | 18 | 8,791 |
| Thuốc | 1,524 | 43.0 | 18 | 586 |

- **Hub lớn nhất** là `Gene::7316` (UBC, ubiquitin) với 8,791 cạnh, phần lớn là tương tác protein. Thứ hai là `Gene::351` (APP, gen liên quan Alzheimer) với 1,989 cạnh.
- **Liên thông:** thành phần lớn nhất chứa 99.92% số node. Chỉ có 7 cụm nhỏ, mỗi cụm 2–3 node.

## 5. Chia tập train/valid/test

- Tỉ lệ 80/10/10 **được giữ cho từng quan hệ** (chia theo tầng).
- Không có bộ ba nào của valid/test trùng với train.
- Chỉ 0.5% có cạnh ngược trong train, toàn bộ thuộc Gr>G.
- Chỉ khoảng 1% có cùng cặp node trong train với quan hệ khác, chủ yếu DaG/DuG (bệnh vừa "liên quan" vừa "làm tăng" cùng một gen).
- 287 node chỉ xuất hiện trong valid/test, chạm tới 160 bộ ba valid và 186 bộ ba test (0.3%).
- Chỉ 1.4% bộ ba test có một đầu là node rất ít cạnh (bậc trong train ≤ 2).

Nhìn chung **tập chia sạch**, gần như không rò rỉ. Tập test lớn (56,378 bộ ba), nhưng bị chi phối bởi cạnh gen–gen.

## 6. Alzheimer trong Hetionet

Node `Disease::DOID:10652` có **708 cạnh** (train 571 / valid 74 / test 63).

| Quan hệ | Số cạnh | Ghi chú |
|---|---|---|
| DuG | 250 | gen hoạt động mạnh lên trong Alzheimer |
| DdG | 250 | gen hoạt động yếu đi |
| DaG | 196 | gen liên quan, gồm APP, APOE, PSEN1, MAPT |
| CpD | 5 | thuốc làm dịu triệu chứng (4 train, 1 valid) |
| CtD | 4 | donepezil `DB00843` (train), memantine `DB01043` (valid), galantamine `DB00674` (valid), rivastigmine `DB00989` (**test**) |
| DrD | 3 | bệnh giống Alzheimer, gồm Parkinson `DOID:14330` |

Bốn thuốc chữa Alzheimer kinh điển đều có mặt, nhưng **3/4 nằm ngoài train** (2 valid, 1 test).

Với bài toán tìm thuốc mới, cạnh đích là `? –CtD→ DOID:10652`. Mô hình chỉ thấy donepezil khi huấn luyện, nên thông tin chủ yếu phải đi qua gen. Alzheimer có nhiều gen liên quan (DaG/DuG/DdG, 696 cạnh), còn thuốc nối với gen qua CbG/CuG/CdG.

## 7. Embedding

| File | Kích thước | Số hàng khác nhau |
|---|---|---|
| `pubmedbert_pretrained_embeddings_768.npy` | 19,930 × 768 | 19,930 |
| `bert_pretrained_embeddings_768.npy`, `flant5_pretrained_embeddings_768.npy` | 19,930 × 768 | 19,930 |
| `llama2` / `pmcllama_pretrained_embeddings_4096.npy` | 19,930 × 4096 | (chưa kiểm) |
| `poincare_embeddings.npy` | 19,930 × 200 (float64) | **38** |
| `bert` / `pubmedbert` / `flant5_relation_embeddings_768.npy` | 13 × 768 | |

Số hàng khớp 19,930, nhưng **thứ tự hàng không khớp node**:

| Kiểm tra | Kegg50k (đối chứng, đã biết khớp) | Hetionet hiện tại |
|---|---|---|
| Đoán loại node từ PubMedBERT (gen / thuốc / bệnh), đúng bao nhiêu | 89–99% (xáo trộn hàng: 7–43%) | gen 31–57%, **thuốc 6–7%**, bệnh 51–68%, tức ngang mức xáo trộn |
| Cặp có cạnh có gần nhau hơn cặp ngẫu nhiên? | có | **không**, với cả DrD, CrC, CtD, GiG và cả 3 mô hình văn bản |
| Poincaré: các nhóm có phụ thuộc loại node không? | có: nhóm lớn nhất chứa 73% số gen nhưng không có thuốc nào | **không**: nhóm lớn nhất chứa 91% gen, 89% thuốc và 90% bệnh, đúng như chia ngẫu nhiên |

Tên thuốc ("aspirin"), tên gen ("TP53") và tên bệnh ("breast cancer") rất khác nhau, nên embedding văn bản đúng thứ tự phải tách được ba loại dễ dàng. Tôi đã thử thêm hai thứ tự khác: sắp theo tên mã, và thứ tự xuất hiện trong file `.tsv` chưa lọc. Cả hai đều không khớp.

Nhiều khả năng các file `.npy` (ngày 2024-05) được tạo theo **một bản chia train/valid/test khác** của tác giả FuseLinker, nên thứ tự node khác. Bản chia đó có thể nằm trong thư mục `hetionet` trên Google Drive của FuseLinker.

Ngay cả nếu khớp thứ tự, embedding Poincaré cũng gần như không mang thông tin: **91% số node (18,107) dùng chung một vector**, cả bảng chỉ có 38 vector khác nhau.

## 8. So sánh ba bộ dữ liệu

| | Hetionet (bản lọc) | Kegg50k | SuppKG |
|---|---|---|---|
| Nguồn | 29 cơ sở dữ liệu kiểm duyệt | KEGG, kiểm duyệt | máy đọc PubMed, nhiễu |
| Số node / cạnh | 19,930 / 562,106 | 16,201 / 63,080 | 43,474 / 305,986 |
| Loại node / loại cạnh | 3 / 13 | 5 / 9 | 89 / 15 |
| Bậc trung bình (trung vị) | 56.4 (18) | 7.8 (3) | 14.1 (3) |
| Cạnh chiếm ưu thế | gen–gen 84% | con đường–gen 45% | hóa chất–hóa chất ~35% |
| Rò rỉ train → test | ~0.5% (cạnh ngược Gr>G) | 0 (nhưng có lối tắt hai bước) | 39.3% (cạnh ngược) |
| Node chỉ có trong valid/test | 287 | 0 | 2,390 |
| Alzheimer | 708 cạnh, 4 thuốc chữa (3 ngoài train) | 9 cạnh, 4 thuốc (đều ở train) | 758 cạnh |
| Hàng Poincaré khác nhau | 38 (91% node chung 1 vector) | 41 | 89 |
| Embedding khớp thứ tự node | **không** | có | có |
