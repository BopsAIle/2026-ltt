# Kegg50k

Phân tích bộ dữ liệu Kegg50k dùng trong FuseLinker (ngày 2026-11-01). Số liệu tính trực tiếp từ `FuseLinker2026/fuselinker/kegg50k/{train,valid,test}.txt`. Embedding thực thể (Poincaré, PubMedBERT) lấy từ thư mục Google Drive của FuseLinker, vì repo chỉ có embedding quan hệ.

## 1. Bộ dữ liệu nói về gì

Kegg50k là một **đồ thị tri thức trích từ KEGG** (Kyoto Encyclopedia of Genes and Genomes). KEGG là cơ sở dữ liệu sinh học do chuyên gia biên soạn thủ công, mô tả gen người, con đường sinh học, bệnh và thuốc liên kết với nhau thế nào.

Khác với SuppKG (máy tự đọc bài báo), **mỗi cạnh ở đây là một mục trong cơ sở dữ liệu đã được kiểm duyệt**, nên dữ liệu sạch và có cấu trúc chặt hơn nhiều. Trong FuseLinker, Kegg50k là một bộ dữ liệu chuẩn cho bài toán dự đoán cạnh.

| Thông số | Giá trị |
|---|---|
| Số node | 16,201 |
| Số cạnh (bộ ba) | 63,080 |
| Chia tập | train 57,080 / valid 3,000 / test 3,000 (≈ 90.5 / 4.75 / 4.75) |
| Loại cạnh | 9 |
| Loại node | 5 |
| Bộ ba trùng lặp, cạnh tự nối, cạnh ngược chiều | 0 |

## 2. Các loại node

Không có cột loại node: loại được nhận ra từ **dạng mã ID** theo quy ước của KEGG. Không có file ánh xạ mã sang tên.

| Loại | Dạng mã | Ví dụ | Số node | % | Ý nghĩa |
|---|---|---|---|---|---|
| Gen | `HSA:<số>` | `HSA:351` | 8,881 | 54.8% | gen người; con số là mã gen NCBI (ví dụ 351 = APP) |
| Thuốc | `D#####` | `D02042` | 4,670 | 28.8% | thuốc trong KEGG DRUG |
| Bệnh | `H#####` | `H00056` | 1,873 | 11.6% | bệnh trong KEGG DISEASE (H00056 = Alzheimer) |
| Mạng | `N#####` | `N00399` | 448 | 2.8% | "mạng" trong KEGG NETWORK: một đoạn nhỏ của con đường sinh học, mô tả chỗ bị rối loạn trong một bệnh |
| Con đường | `hsa#####` | `hsa05010` | 329 | 2.0% | con đường sinh học (pathway) ở người: nhóm gen phối hợp làm một việc, ví dụ truyền tín hiệu; hsa05010 = con đường bệnh Alzheimer |

Chú ý `HSA:` (gen, chữ hoa có dấu hai chấm) khác với `hsa` (con đường, chữ thường).

## 3. Các loại cạnh

Mỗi quan hệ **luôn nối đúng một cặp loại node**: lược đồ chặt, không như SuppKG. Mọi quan hệ đều có hướng, không có quan hệ hai chiều.

| Quan hệ | % cạnh | Ý nghĩa | Đầu → cuối | Số đầu / số cuối khác nhau |
|---|---|---|---|---|
| PATHWAY_GENE | 44.6% | con đường chứa gen | con đường → gen | 321 / 7,454 |
| DRUG_TARGET_GENE | 19.0% | thuốc tác động lên gen (đích của thuốc) | thuốc → gen | 4,260 / 951 |
| DRUG_TARGET_PATHWAY | 12.5% | thuốc tác động lên con đường | thuốc → con đường | 3,766 / 204 |
| DISEASE_GENE | 8.9% | gen liên quan tới bệnh | bệnh → gen | 1,698 / 3,413 |
| NETWORK_GENE | 7.2% | mạng chứa gen | mạng → gen | 447 / 898 |
| DRUG_EFFICACY_DISEASE | 3.4% | thuốc có tác dụng chữa bệnh | thuốc → bệnh | 1,054 / 390 |
| DISEASE_PATHWAY | 2.9% | bệnh liên quan tới con đường | bệnh → con đường | 972 / 285 |
| NETWORK_PATHWAY | 0.8% | mạng thuộc con đường | mạng → con đường | 405 / 62 |
| DISEASE_NETWORK | 0.7% | bệnh liên quan tới mạng | bệnh → mạng | 60 / 330 |

- Mỗi cặp node có **tối đa một cạnh**: không có cặp nào được nối bởi hai quan hệ.
- Đồ thị xoay quanh **gen** (4 quan hệ trỏ vào gen, chiếm khoảng 80% số cạnh) và **con đường**.
- Cạnh "thuốc chữa bệnh" (DRUG_EFFICACY_DISEASE), loại quan trọng nhất cho bài toán tìm thuốc mới, chỉ có 2,160 cạnh (3.4%).

### Lối tắt hai bước

Ba quan hệ nối tới con đường gần như suy ra được từ các cạnh khác. Nếu thuốc X tác động lên gen G, và con đường P chứa gen G, thì gần như chắc chắn có cạnh "X tác động lên P".

| Quan hệ | Cạnh valid+test có đường X → gen ← P trong train | Một con đường ngẫu nhiên có đường như vậy |
|---|---|---|
| DRUG_TARGET_PATHWAY | 86.5% | 4.1% |
| DISEASE_PATHWAY | 87.7% | 5.0% |
| NETWORK_PATHWAY | 100% | 17.3% |

Ba quan hệ này chiếm **17.5% tập test**. Một quy tắc đơn giản "đi qua gen chung" thu hẹp 321 con đường xuống còn khoảng 13–16 ứng viên (khoảng 59 với NETWORK_PATHWAY). Đây không phải rò rỉ dữ liệu, nhưng là phần "dễ" của tập test. Mô hình GNN học được lối tắt này, nên nên báo cáo riêng kết quả cho các quan hệ khó hơn.

## 4. Cấu trúc đồ thị

- **Bậc rất lệch:** trung bình 7.8 cạnh/node, trung vị 3. 30.5% node chỉ có 1 cạnh, 60.7% có từ 3 cạnh trở xuống. 1% node bậc cao nhất chiếm 25.9% số đầu mút cạnh.
- **Hub đều là con đường.** 20 node bậc cao nhất đều là con đường. Lớn nhất là `hsa04080` (tương tác thụ thể – chất dẫn truyền thần kinh) với 2,169 cạnh, tiếp theo là `hsa05200` (các con đường trong ung thư) với 737 và `hsa04020` (truyền tín hiệu canxi) với 717.

| Loại | Số node | Bậc trung bình | Trung vị | Lớn nhất |
|---|---|---|---|---|
| Con đường | 329 | 116.6 | 84 | 2,169 |
| Mạng | 448 | 12.3 | 10 | 47 |
| Gen | 8,881 | 5.7 | 2 | 209 |
| Bệnh | 1,873 | 5.3 | 3 | 100 |
| Thuốc | 4,670 | 4.7 | 3 | 45 |

- **Một con đường hút phần lớn cạnh thuốc:** 23.6% cạnh DRUG_TARGET_PATHWAY trong train (và 22.4% trong valid+test) trỏ vào `hsa04080`. Chỉ cần luôn đoán `hsa04080` là đúng khoảng 1/5 câu hỏi của quan hệ này.
- **Liên thông:** thành phần lớn nhất chứa 97.1% số node. 197 cụm nhỏ còn lại có tối đa 11 node.

## 5. Chia tập train/valid/test

Tập chia **rất sạch**:
- Mọi node trong valid/test đều có mặt trong train.
- Không có bộ ba nào của valid/test trùng với train, kể cả khi đảo chiều hay chỉ xét cặp node.
- valid và test không trùng nhau.
- Tỉ lệ các quan hệ trong valid/test gần như giống train.

Những điểm cần lưu ý:
- 20.1% bộ ba test có một đầu là node rất ít cạnh (bậc trong train ≤ 2). Với các node này, mô hình chủ yếu phải dựa vào embedding văn bản.
- Lối tắt hai bước ở mục 3.
- Tập valid/test nhỏ (3,000 bộ ba), nên kết quả giữa các lần chạy dao động nhiều hơn SuppKG.

## 6. Alzheimer trong Kegg50k

Node bệnh `H00056` (Alzheimer) **rất thưa: chỉ 9 cạnh** (SuppKG có 758).

| Quan hệ | Nối tới | Tập |
|---|---|---|
| DRUG_EFFICACY_DISEASE (thuốc → AD) | 4 thuốc: `D02173`, `D04905`, `D03822`, `D00670` | train |
| DISEASE_GENE | `HSA:348` (APOE), `HSA:5663` (PSEN1), `HSA:5664` (PSEN2) | train |
| DISEASE_GENE | `HSA:351` (APP) | **test** |
| DISEASE_PATHWAY | `hsa05010` (con đường bệnh Alzheimer) | train |

Con đường `hsa05010` dày hơn nhiều, với 179 cạnh: chứa 171 gen, và có 7 thuốc tác động lên nó.

Với bài toán tìm thuốc mới cho Alzheimer, cạnh đích tự nhiên là `? –DRUG_EFFICACY_DISEASE→ H00056`, nhưng chỉ có 4 ví dụ đã biết và cả 4 đều nằm trong train. Thông tin hữu ích chủ yếu đến gián tiếp qua gen (APP, APOE, PSEN1/2) và con đường `hsa05010`.

## 7. Embedding

| File | Kích thước | Ở đâu |
|---|---|---|
| `bert` / `pubmedbert` / `flant5_relation_embeddings_768.npy` | 9 × 768 | repo |
| `poincare_embeddings.npy` | 16,201 × 200 (float64) | Google Drive FuseLinker, thư mục `kegg50k` |
| `pubmedbert_pretrained_embeddings_768.npy` | 16,201 × 768 (float32) | Google Drive |
| `bert` / `flant5` (768), `llama2` / `pmcllama` (4096) | 16,201 hàng | Google Drive |

**Embedding Poincaré chỉ có 41 hàng khác nhau cho 16,201 node.** Nói cách khác, nó mô tả **nhóm** của node chứ không phải từng node: mọi node trong cùng một nhóm có vector giống hệt nhau. Các nhóm lớn nhất:

| Nhóm | Số node | Thành phần |
|---|---|---|
| 1 | 6,476 | gần như toàn gen |
| 2 | 3,564 | gần như toàn thuốc |
| 3 | 2,527 | 1,962 gen + 563 thuốc |
| 4 | 1,598 | gần như toàn bệnh |
| 5 | 871 | 328 con đường + 435 mạng + 103 gen |

Embedding PubMedBERT có 16,152 hàng khác nhau. Một số node (chủ yếu là các mã thuốc khác nhau có cùng văn bản mô tả) dùng chung vector.

## 8. So sánh nhanh với SuppKG

| | Kegg50k | SuppKG |
|---|---|---|
| Nguồn | cơ sở dữ liệu KEGG, chuyên gia biên soạn | máy đọc tóm tắt PubMed, nhiễu |
| Số node / cạnh | 16,201 / 63,080 | 43,474 / 305,986 |
| Loại node / loại cạnh | 5 / 9 | 89 / 15 |
| Lược đồ | chặt: mỗi quan hệ nối đúng một cặp loại | lỏng: một quan hệ nối hàng trăm cặp loại |
| Quan hệ hai chiều | không | 2 quan hệ, chiếm 49% cạnh |
| Rò rỉ train → test | không | 39.3% valid/test có cạnh ngược trong train |
| Node chỉ có trong valid/test | 0 | 2,390 |
| Hub lớn nhất | con đường `hsa04080` (2,169) | chuột nhắt (1,044) |
| Alzheimer | 9 cạnh | 758 cạnh |
| Số hàng Poincaré khác nhau | 41 | 89 (đúng bằng số semantic type) |
