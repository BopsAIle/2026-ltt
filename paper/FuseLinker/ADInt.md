# ADInt

Phân tích bộ dữ liệu ADInt dùng trong FuseLinker (ngày 2026-11-01). Số liệu tính trực tiếp từ `FuseLinker2026/fuselinker/adint/{train,valid,test}.tsv`, các file `.pkl` và `.npy` trong cùng thư mục. Phần bối cảnh nguồn gốc là trí nhớ, chưa kiểm lại.

> ⚠️ **Ba vấn đề cần biết trước khi dùng ADInt**
>
> 1. **Bộ ba lặp lại và rò rỉ train → test.** 26.6% số dòng là bộ ba xuất hiện nhiều lần. **34.3% bộ ba valid/test có y hệt trong train**, và 52.8% có trong train ở dạng y hệt hoặc đảo chiều. 14.4% bộ ba test cũng nằm trong valid.
> 2. **Embedding không khớp node.** Các file embedding có **196,617 hàng**, trong khi đồ thị chỉ có **162,212 node**. Từ embedding không đoán được loại node, đúng bằng mức xáo trộn hàng ngẫu nhiên. Đối chứng: SuppKG, cùng phép thử, đúng 53–57%. Các nhóm Poincaré cũng không liên quan tới loại node.
> 3. **Không có thông tin loại node** (mã không có hậu tố semantic type) và **không có file tên**.

## 1. Bộ dữ liệu nói về gì

ADInt là một **đồ thị tri thức tập trung vào bệnh Alzheimer (AD)**, xây dựng giống SuppKG: máy tự rút quan hệ từ tóm tắt bài báo PubMed bằng SemRep, nên dùng cùng 15 loại quan hệ. Theo tôi nhớ, nó do cùng nhóm tác giả với SuppKG/FuseLinker xây dựng, nhằm tìm **can thiệp không dùng thuốc và thực phẩm chức năng** cho Alzheimer. Phần này chưa kiểm lại.

Dữ liệu xác nhận rõ trọng tâm Alzheimer:
- Node Alzheimer `C0002395` có **15,153 bộ ba khác nhau**, gấp 15 lần node đứng thứ hai.
- Nó xuất hiện trong **8.1% tổng số dòng** dữ liệu.

**ADInt chứa SuppKG:**
- Toàn bộ 36,372 khái niệm của SuppKG đều có trong ADInt.
- 77.6% bộ ba SuppKG (sau khi bỏ hậu tố loại) có mặt trong ADInt. Chúng chiếm 24.7% số bộ ba của ADInt.

| Thông số | Giá trị |
|---|---|
| Số node | 162,212 (cùng thứ tự với `entity2index.pkl`) |
| Số dòng (bộ ba, kể cả lặp) | 1,294,814 |
| Số bộ ba khác nhau | **949,787** |
| Chia tập (số dòng) | train 1,035,851 / valid 129,481 / test 129,482 (80/10/10) |
| Loại cạnh | 15 (giống SuppKG) |
| Cạnh tự nối | 26 |

## 2. Các loại node

Khác SuppKG, mã node **không có hậu tố loại**: mỗi khái niệm UMLS chỉ là một node, không bị tách theo loại. Đổi lại, không biết node thuộc loại gì. Chỉ phân biệt được theo dạng mã:

| Dạng mã | Ví dụ | Số node | % | Ý nghĩa |
|---|---|---|---|---|
| `C#######` | `C0002395` | 147,046 | 90.7% | khái niệm UMLS (bệnh, hóa chất, protein, quá trình…) |
| số thuần | `9882` | 12,641 | 7.8% | gần như chắc là **mã gen NCBI**: chủ yếu nối INTERACTS_WITH với protein/gen |
| `DC#######` | `DC0002521` | 2,525 | 1.6% | thực phẩm chức năng trong iDISK (như SuppKG) |

**Mượn loại node từ SuppKG:** 36,372 node (22.4%) cũng có trong SuppKG, nơi chúng mang hậu tố loại. Trong số đó, các loại phổ biến nhất (chỉ tính node có đúng một loại):

| Loại | Số node | Ý nghĩa |
|---|---|---|
| `orch` | 4,618 | hợp chất hữu cơ |
| `dsyn` | 3,630 | bệnh |
| `aapp` | 2,970 | protein/peptide |
| `phsu` | 2,732 | chất dược lý (thuốc) |
| `topp` | 1,413 | biện pháp điều trị/phòng ngừa |
| `gngm` | 1,212 | gen |
| `fndg` | 1,058 | dấu hiệu lâm sàng |

Ngoài ra có 6,127 node mang nhiều loại. 77.6% còn lại của ADInt (khoảng 126 nghìn node) **không xác định được loại**.

## 3. Các loại cạnh

Cùng 15 quan hệ như SuppKG (xem `SuppKG.md` để biết ý nghĩa từng quan hệ).

| Quan hệ | Bộ ba khác nhau | % | Số dòng (kể cả lặp) | Có cạnh ngược |
|---|---|---|---|---|
| COEXISTS_WITH | 290,495 | 30.6% | 393,954 | 67.7% |
| INTERACTS_WITH | 183,884 | 19.4% | 227,710 | 70.3% |
| AFFECTS | 96,803 | 10.2% | 119,155 | 1.0% |
| TREATS | 90,812 | 9.6% | 149,701 | 0% |
| CAUSES | 76,235 | 8.0% | 118,098 | 0.6% |
| ASSOCIATED_WITH | 46,126 | 4.9% | 78,693 | 0.7% |
| INHIBITS | 39,155 | 4.1% | 47,333 | 0.3% |
| STIMULATES | 28,090 | 3.0% | 35,407 | 0.4% |
| DISRUPTS | 23,238 | 2.4% | 27,223 | 0% |
| AUGMENTS | 21,912 | 2.3% | 26,091 | 0% |
| PRODUCES | 21,825 | 2.3% | 27,164 | 0.1% |
| PREDISPOSES | 13,509 | 1.4% | 20,635 | 1.3% |
| PREVENTS | 12,258 | 1.3% | 16,059 | 0% |
| COMPLICATES | 3,519 | 0.4% | 4,031 | 2.6% |
| MANIFESTATION_OF | 1,926 | 0.2% | 3,560 | 0.4% |

- **Hai quan hệ hai chiều** (COEXISTS_WITH, INTERACTS_WITH) chiếm 50% bộ ba. Khoảng 70% có cạnh ngược, không phải 100% như SuppKG.
- 37,659 cặp node được nối bởi nhiều quan hệ.

### Bộ ba lặp lại

Cùng một bộ ba có thể xuất hiện nhiều dòng. Rất có thể mỗi dòng là một lần câu đó được rút ra từ một bài báo khác nhau.

| Số lần xuất hiện | 1 | 2 | 3 | 4 | 5 | 6+ |
|---|---|---|---|---|---|---|
| Số bộ ba | 810,911 | 90,873 | 23,631 | 9,307 | 4,571 | ~10,500 |

Dữ liệu được **chia theo dòng chứ không theo bộ ba**, nên cùng một bộ ba rơi vào nhiều tập:
- 25,442 bộ ba nằm ở cả train và test.
- 25,226 nằm ở cả train và valid.
- 7,033 nằm ở cả ba tập.

Đây là nguồn rò rỉ chính (mục 5).

## 4. Cấu trúc đồ thị

Tính trên bộ ba khác nhau:
- Trung bình 11.7 cạnh/node, trung vị 4.
- 21.0% node chỉ có 1 cạnh, 45.2% có từ 3 cạnh trở xuống.
- 1% node bậc cao nhất chiếm 15.0% số đầu mút cạnh.

Các hub lớn nhất, kèm loại mượn từ SuppKG:

| Node | Loại | Bậc |
|---|---|---|
| `C0002395` (Alzheimer) | dsyn | **15,153** |
| `C0025914` (chuột nhắt) | mamm | 999 |
| `C0034693` (chuột cống) | mamm | 978 |
| `C1515075` | topp | 913 |
| `C0007587` | celf | 672 |

Giống SuppKG, chuột nằm trong top hub: đây là nhiễu do máy hiểu "thử thuốc trên chuột" thành "thuốc chữa chuột".

**Liên thông:** thành phần lớn nhất chứa 98.7% số node. 988 cụm nhỏ còn lại, mỗi cụm tối đa 7 node.

## 5. Chia tập train/valid/test

| Kiểm tra | valid | test |
|---|---|---|
| Có **y hệt** trong train | 34.3% | 34.3% |
| Có **đảo chiều** trong train | 29.9% | 29.9% |
| Y hệt hoặc đảo chiều | **52.8%** | **52.8%** |
| Cùng cặp node trong train (quan hệ bất kỳ) | 56.5% | 56.6% |
| Chạm tới node không có trong train | 3.2% | 3.3% |

- Rò rỉ "y hệt" cao nhất ở **TREATS** (50%), ASSOCIATED_WITH (49–50%), CAUSES và MANIFESTATION_OF (khoảng 45%).
- Rò rỉ "y hệt hoặc đảo chiều" cao nhất ở COEXISTS_WITH và INTERACTS_WITH (khoảng 70%).
- 14.4% bộ ba test cũng có trong valid.
- 7,349 node chỉ xuất hiện trong valid/test.

Hệ quả: **một nửa tập test là câu hỏi mô hình đã thấy đáp án khi huấn luyện**, và riêng TREATS (thứ quan trọng nhất cho tìm thuốc) bị lộ một nửa. Kết quả trên ADInt sẽ cao giả tạo. Nên **bỏ trùng lặp rồi chia lại**, hoặc ít nhất báo cáo riêng phần test không rò rỉ.

## 6. Alzheimer trong ADInt

Node `C0002395` có **15,153 bộ ba khác nhau** nhưng **104,363 dòng**, tức 85.5% số dòng chạm tới Alzheimer là lặp lại.

| Hướng | Quan hệ | Bộ ba |
|---|---|---|
| ? → AD | ASSOCIATED_WITH | 3,583 |
| ? → AD | COEXISTS_WITH | 1,682 |
| AD → ? | COEXISTS_WITH | 1,677 |
| ? → AD | AFFECTS | 1,671 |
| ? → AD | **TREATS** | 1,629 |
| ? → AD | PREDISPOSES | 1,512 |
| ? → AD | CAUSES | 1,274 |
| ? → AD | **PREVENTS** | 564 |
| AD → ? | AFFECTS | 462 |
| ? → AD | AUGMENTS | 266 |

- Có **2,193 thứ "chữa" hoặc "phòng" Alzheimer** (TREATS/PREVENTS), trong đó 326 là thực phẩm chức năng (mã DC). Theo lần xuất hiện đầu, train 1,950 / valid 125 / test 118.
- So với SuppKG (758 cạnh, 193 TREATS), ADInt cho Alzheimer **dữ liệu nhiều gấp khoảng 20 lần**.
- Đầu bên kia của các bộ ba Alzheimer: 5,719 bộ ba có đầu kia không rõ loại. Trong số biết loại, nhiều nhất là protein/gen (`aapp/gngm` 1,239), bệnh (`dsyn` 1,040) và hóa chất/thuốc (`orch/phsu` 649).

## 7. Embedding

| File | Kích thước | Ghi chú |
|---|---|---|
| `bert_pretrained_embeddings_768.npy` | 196,617 × 768 | |
| `flant5_pretrained_embeddings_768.npy` | 196,617 × 768 | |
| `pubmedbert_embeddings_768.npy` | 196,617 × **200** | tên ghi 768 nhưng chỉ có 200 chiều |
| `llama2_pretrained_embeddings_4096-001.npy`, `pmcllama_…-002.npy` | 196,617 × 4096 | tên có hậu tố `-001` / `-002` |
| `poincare_embeddings.npy` | 196,617 × 200 (float64) | **112** hàng khác nhau |
| `bert` / `pubmedbert` / `flant5_relation_embeddings_768.npy` | 15 × 768 | |

**Các embedding thực thể không khớp node:**
- Số hàng (196,617) nhiều hơn số node (162,212). Mã huấn luyện lấy hàng thứ *i* cho node thứ *i*, nên dùng 162,212 hàng đầu.
- Đoán loại node (6 loại phổ biến, mượn từ SuppKG) từ embedding BERT/FlanT5:

| | Đúng bao nhiêu |
|---|---|
| SuppKG (đối chứng, đã biết khớp) | 53–57% (xáo trộn hàng: 15%) |
| ADInt, thứ tự `entity2index` | 18–20% |
| ADInt, thứ tự sắp theo mã | 20–21% |
| ADInt, xáo trộn hàng | 10–21% |

- Cặp node có cạnh nối gần như không gần nhau hơn cặp ngẫu nhiên: chênh lệch cosine dưới 0.011, ở mọi khoảng chỉ số node.
- Poincaré: các nhóm không liên quan tới loại node. Độ thuần loại là 15.8%, so với 15.6% khi xáo trộn. Ở SuppKG, mỗi nhóm Poincaré ứng đúng với một loại node.

Nhiều khả năng embedding được tạo cho **một phiên bản ADInt khác**, có 196,617 node, có thể là bản trước khi lọc hoặc chia lại. Không có danh sách node của phiên bản đó nên không ghép lại được. Bản gốc có thể nằm trong thư mục `adint2` trên Google Drive của FuseLinker.

## 8. So sánh bốn bộ dữ liệu

| | ADInt | SuppKG | Hetionet (bản lọc) | Kegg50k |
|---|---|---|---|---|
| Nguồn | máy đọc PubMed, tập trung Alzheimer | máy đọc PubMed, thực phẩm chức năng | 29 cơ sở dữ liệu kiểm duyệt | KEGG, kiểm duyệt |
| Số node | 162,212 | 43,474 | 19,930 | 16,201 |
| Số bộ ba khác nhau | 949,787 (1.29 triệu dòng) | 305,986 | 562,106 | 63,080 |
| Loại node / loại cạnh | không rõ / 15 | 89 / 15 | 3 / 13 | 5 / 9 |
| Bậc trung bình (trung vị) | 11.7 (4) | 14.1 (3) | 56.4 (18) | 7.8 (3) |
| Bộ ba lặp lại | **26.6% dòng** | 0 | 0 | 0 |
| Rò rỉ train → test | **52.8%** (34.3% y hệt) | 39.3% (cạnh ngược) | ~0.5% | 0 (có lối tắt hai bước) |
| Node chỉ có trong valid/test | 7,349 | 2,390 | 287 | 0 |
| Alzheimer | **15,153** bộ ba, 2,193 TREATS/PREVENTS | 758 | 708, 4 CtD | 9 |
| Hàng Poincaré khác nhau | 112 | 89 | 38 | 41 |
| Embedding khớp thứ tự node | **không** (196,617 hàng ≠ 162,212 node) | có | **không** | có |
