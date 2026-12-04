# SuppKG

Phân tích bộ dữ liệu SuppKG dùng trong FuseLinker (ngày 2026-10-31). Số liệu tính trực tiếp từ `FuseLinker2026/fuselinker/suppkg/{train,valid,test}.tsv`. Phần bối cảnh nguồn gốc lấy từ bài báo gốc, chưa kiểm lại.

## 1. Bộ dữ liệu nói về gì

SuppKG là một **đồ thị tri thức về thực phẩm chức năng**, gồm vitamin, khoáng chất, thảo dược và men vi sinh. Đồ thị nối các chất này với thuốc, bệnh, gen/protein và quá trình sinh học. Mục đích ban đầu (Schutte và cộng sự, J. Biomed. Inform. 2022) là **phát hiện tương tác giữa thuốc và thực phẩm chức năng**. Trong FuseLinker, SuppKG là một bộ dữ liệu chuẩn cho bài toán dự đoán cạnh (link prediction).

**Các cạnh do máy tự rút ra từ tóm tắt bài báo PubMed** (công cụ SemRep), không do chuyên gia xác nhận. Mỗi cạnh chỉ có nghĩa là "một câu trong một bài báo nói X có quan hệ R với Y", nên dữ liệu khá nhiễu.

| Thông số | Giá trị |
|---|---|
| Số node | 43,474 (36,372 khái niệm khác nhau) |
| Số cạnh (bộ ba) | 305,986 |
| Chia tập | train 244,788 / valid 30,599 / test 30,599 (80/10/10) |
| Loại cạnh | 15 |
| Loại node (semantic type) | 89 |
| Bộ ba trùng lặp, cạnh tự nối | 0 |

## 2. Các loại node

Tên node có dạng `C0002395_dsyn` = **mã khái niệm** + `_` + **loại node**.

- `C…` là mã CUI trong UMLS, từ điển y sinh lớn, mỗi khái niệm có một mã. Ví dụ: C0002395 là bệnh Alzheimer.
- `DC…` là mã trong iDISK, cơ sở dữ liệu riêng về thực phẩm chức năng. Có **3,826 node DC** (2,456 mã), đây là phần "thực phẩm chức năng" của đồ thị. Chúng xuất hiện trong **38.2% số cạnh**.
- Hậu tố 4 chữ (`dsyn`, `phsu`…) là semantic type của UMLS, đóng vai trò loại node.
- Không có file ánh xạ mã sang tên, nên không đọc được tên node.

89 loại node gộp theo semantic group của UMLS:

| Nhóm | % node | Các loại chính |
|---|---|---|
| Hóa chất & thuốc | 53.6% | `orch` hợp chất hữu cơ 15.8%, `aapp` protein/peptide 13.6%, `phsu` chất dược lý (thuốc) 12.5%, `bacs` chất có hoạt tính sinh học 3.2%, `inch` chất vô cơ/khoáng chất, `hops` chất độc, `vita` vitamin, `horm` hormone |
| Bệnh & triệu chứng | 18.2% | `dsyn` bệnh 8.5%, `neop` ung thư/khối u, `patf` trạng thái bệnh lý, `sosy` triệu chứng, `fndg` dấu hiệu lâm sàng, `mobd` rối loạn tâm thần |
| Gen | 9.2% | `gngm` gen 9.1% |
| Quá trình sinh học | 6.2% | `celf` chức năng tế bào, `moft` chức năng phân tử, `orgf` chức năng cơ quan |
| Sinh vật | 4.0% | `bact` vi khuẩn, `virs` virus, `mamm` động vật có vú, `plnt` thực vật, `humn` người |
| Thủ thuật điều trị | 3.8% | `topp` biện pháp điều trị/phòng ngừa, `diap` chẩn đoán |
| Giải phẫu | 3.2% | `bpoc` bộ phận cơ thể, `cell` tế bào, `tisu` mô |
| Còn lại | ~2% | `food` thực phẩm, `medd` thiết bị y tế… |

Phân bố rất lệch: 5 loại đầu chiếm khoảng 60% số node, còn 30 loại có dưới 50 node.

**Một khái niệm bị tách thành nhiều node:** 6,127 mã CUI xuất hiện với nhiều loại khác nhau, sinh ra 13,229 node. Ví dụ `C0003250` có 3 node là `_aapp`, `_gngm` và `_imft`. Đồ thị không có cạnh nào cho biết các node này là cùng một thứ, nên thông tin về một khái niệm bị phân tán.

## 3. Các loại cạnh

| Quan hệ | % cạnh | Ý nghĩa | Kiểu nối điển hình |
|---|---|---|---|
| COEXISTS_WITH ↔ | 29.9% | được nhắc cùng nhau (cùng chế phẩm, bệnh đi kèm) | chất–chất, bệnh–bệnh |
| INTERACTS_WITH ↔ | 19.0% | tương tác với nhau | protein–protein, protein–chất |
| AFFECTS | 10.5% | ảnh hưởng (không rõ tăng hay giảm) | chất/protein → chức năng tế bào |
| TREATS | 10.4% | điều trị | thuốc → bệnh, thủ thuật → bệnh |
| CAUSES | 6.7% | gây ra | bệnh → bệnh, chất → bệnh |
| ASSOCIATED_WITH | 4.2% | có liên quan | protein → bệnh/ung thư |
| INHIBITS | 4.1% | ức chế | chất → gen |
| AUGMENTS | 3.5% | tăng cường | thuốc → chức năng phân tử |
| STIMULATES | 3.5% | kích thích | chất/protein → gen |
| DISRUPTS | 3.1% | phá vỡ, làm rối loạn | chất → chức năng tế bào |
| PREVENTS | 2.1% | phòng ngừa | thuốc/chất → bệnh |
| PRODUCES | 1.7% | tạo ra | tế bào → protein |
| PREDISPOSES | 1.1% | làm tăng nguy cơ mắc | bệnh → bệnh |
| COMPLICATES | 0.12% | làm biến chứng | bệnh → bệnh |
| MANIFESTATION_OF | 0.06% | là biểu hiện của | triệu chứng → bệnh |

- **Hai quan hệ hai chiều** (↔): COEXISTS_WITH và INTERACTS_WITH. 100% cạnh của chúng được lưu cả chiều thuận lẫn chiều ngược, chiếm **49% toàn bộ đồ thị**. 13 quan hệ còn lại có hướng, dưới 3% cạnh có chiều ngược.
- **Loại cạnh không ràng buộc loại node.** Ví dụ AFFECTS nối 732 cặp loại node khác nhau. Khác với Hetionet, không có lược đồ cố định kiểu "TREATS chỉ nối thuốc với bệnh".
- **Bốn mẫu chiếm phần lớn đồ thị:** hóa chất–hóa chất (cùng xuất hiện hoặc tương tác, khoảng 35%), hóa chất → bệnh (TREATS/CAUSES/ASSOCIATED_WITH), hóa chất → quá trình sinh học (AFFECTS/AUGMENTS/DISRUPTS), hóa chất → gen (INHIBITS/STIMULATES).
- 10,783 cặp node được nối bởi nhiều loại quan hệ cùng lúc.

## 4. Cấu trúc đồ thị

- **Bậc rất lệch:** trung bình 14 cạnh/node, trung vị 3. 23.5% node chỉ có 1 cạnh, 53% có từ 3 cạnh trở xuống, bậc lớn nhất là 1,044. 1% node bậc cao nhất chiếm 25.9% số đầu mút cạnh.
- **Liên thông:** thành phần lớn nhất chứa 98.2% số node. 374 cụm nhỏ còn lại chỉ vài node mỗi cụm.
- **Ví dụ về nhiễu:** hai node bậc cao nhất là `C0025914_mamm` (1,044) và `C0034693_mamm` (1,024), có lẽ là chuột nhắt và chuột cống. Câu kiểu "thuốc X được dùng điều trị cho chuột" bị máy hiểu thành "X TREATS chuột". Mẫu `phsu TREATS mamm` có 2,846 cạnh.

## 5. Chia tập train/valid/test

- **2,390 node chỉ xuất hiện trong valid/test.** Khoảng 4.5% số cạnh valid/test chạm tới các node này. Mô hình đồ thị thuần không học được gì về chúng, chỉ embedding văn bản/miền mới giúp được. Đây là chỗ FuseLinker có lợi thế.
- **Rò rỉ dữ liệu:** 39.3% cạnh valid/test có cạnh ngược `(t, r, h)` nằm trong train. Gần như toàn bộ thuộc hai quan hệ hai chiều (khoảng 80% số cạnh test của chúng). Mô hình chỉ cần "lật lại" cạnh đã thấy là đoán đúng. DistMult là mô hình đối xứng nên được lợi trực tiếp. Khi báo cáo kết quả trên SuppKG, nên tách riêng phần này.

## 6. Alzheimer trong SuppKG

`C0002395_dsyn` là node bậc cao thứ 4 (758 cạnh; train 607 / valid 77 / test 74).

| Hướng | Quan hệ | Số cạnh |
|---|---|---|
| ? → AD | TREATS | 193 |
| ? → AD | ASSOCIATED_WITH | 135 |
| ? → AD | COEXISTS_WITH | 74 |
| AD → ? | COEXISTS_WITH | 74 |
| ? → AD | AFFECTS | 72 |
| ? → AD | CAUSES | 61 |
| ? → AD | PREDISPOSES | 44 |
| ? → AD | PREVENTS | 43 |
| AD → ? | AFFECTS | 29 |

Hàng xóm chủ yếu là thuốc (`phsu` 156), protein (`aapp` 103) và hợp chất hữu cơ (`orch` 59). Với bài toán tìm thuốc mới cho Alzheimer, các cạnh đích tự nhiên là `? –TREATS→ AD` và `? –PREVENTS→ AD`.

## 7. Embedding có sẵn

| File | Kích thước |
|---|---|
| `poincare_embeddings.npy` | 43,474 × 200 |
| `bert` / `pubmedbert` / `flant5_pretrained_embeddings_768.npy` | 43,474 × 768 |
| `llama2` / `medllama_pretrained_embeddings_4096.npy` | 43,474 × 4096 |
| `bert` / `pubmedbert` / `flant5_relation_embeddings_768.npy` | 15 × 768 |

Hàng của các file embedding khớp với thứ tự node trong `entity2index.pkl`. Đã kiểm tra: các cặp node có cạnh nối gần nhau hơn các cặp ngẫu nhiên.
