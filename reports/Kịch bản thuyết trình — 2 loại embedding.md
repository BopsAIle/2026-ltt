# Kịch bản thuyết trình — Hai loại embedding đầu vào của FuseLinker++

Gồm 6 slide thuộc phần **02 · Text embedding** và **03 · Graph-text embedding** trong `FuseLinker++_slides`.
Mỗi slide có hai phần:
- **Mô tả slide:** trên slide có gì, để bạn biết mình đang chỉ vào đâu.
- **Lời đọc:** đọc thành tiếng. Dòng in nghiêng trong ngoặc vuông là gợi ý hành động, không đọc.

Tổng thời lượng: khoảng 9–10 phút.

---

## Slide 1 — Thay Poincaré bằng hai góc nhìn văn bản cho mỗi node
**Thời lượng:** khoảng 1 phút 30

### Mô tả slide
- Tiêu đề: "Thay Poincaré bằng hai góc nhìn văn bản cho mỗi node".
- Hai khối đặt cạnh nhau:
  - **Bên 1 · Text embedding — Hồ sơ nội tại:** tên, đồng nghĩa, họ gen, phân loại bệnh… lấy từ nguồn ngoài; không chứa cạnh nào, nên không rò rỉ nhãn và phủ 100% node, kể cả node mới.
  - **Bên 2 · Graph-text embedding — Ngữ cảnh đồ thị bằng lời:** các cạnh train của node viết thành câu, gồm một câu "mỏ neo" và các đoạn theo quan hệ; có 3 bản out-of-fold.
- Dải thông số phía dưới: 3 encoder (PubMedBERT, BERT base, Flan-T5 base) · 768 chiều · masked mean-pooling, chuẩn hoá L2 · max_len 256, không đoạn nào bị cắt.
- **Ý chính:** Bên 1 nói node là gì, Bên 2 nói node nối với ai.

### Lời đọc
Phần tiếp theo trình bày đầu vào của mô hình.

Ở phần kiểm toán, chúng ta đã thấy embedding Poincaré của FuseLinker gốc trên Kegg50k chỉ có 41 vector khác nhau cho hơn mười sáu nghìn node. Nói cách khác, nó chỉ mang nhãn loại node. Vì vậy chúng tôi bỏ hẳn Poincaré và thay bằng hai loại embedding mới, cả hai đều được tạo từ văn bản.

*[Chỉ vào khối bên trái]*

Loại thứ nhất là text embedding. Nó trả lời câu hỏi: "bản thân node này là gì?". Chúng tôi dựng cho mỗi node một hồ sơ gồm tên, tên đồng nghĩa, họ gen hoặc phân loại bệnh, lấy từ các cơ sở dữ liệu bên ngoài. Điểm quan trọng nhất là hồ sơ này không chứa bất kỳ cạnh nào của đồ thị. Nhờ vậy nó không thể làm lộ đáp án, và node nào cũng có hồ sơ, kể cả node mới chưa có cạnh nào.

*[Chỉ vào khối bên phải]*

Loại thứ hai là graph-text embedding. Nó trả lời câu hỏi: "node này nối với ai?". Chúng tôi lấy các cạnh của node trong tập train rồi viết chúng thành câu tiếng Anh. Vì loại này có chứa cạnh, chúng tôi phải dựng thêm ba phiên bản out-of-fold để tránh rò rỉ khi huấn luyện. Phần này tôi sẽ nói kỹ ở slide sau.

*[Chỉ vào dải thông số]*

Hai loại dùng chung một cách mã hoá: ba encoder là PubMedBERT, BERT và Flan-T5, mỗi node ra một vector 768 chiều. Văn bản dài tối đa 256 token, và chúng tôi đã kiểm tra là không có đoạn nào bị cắt.

Tóm lại: Bên 1 cho biết node là gì, Bên 2 cho biết node nối với ai.

---

## Slide 2 — Mỗi loại node có một mẫu câu hồ sơ riêng
**Thời lượng:** khoảng 1 phút 30

### Mô tả slide
- Tiêu đề: "Mỗi loại node có một mẫu câu hồ sơ riêng".
- Bốn ô ví dụ, chép nguyên văn từ dữ liệu đã dựng:
  - **Gen** (Kegg50k / Hetionet; nguồn NCBI, HGNC, UniProt): `Gene: PLCE1 (phospholipase C epsilon 1). Synonyms: NPHS3, PLCE, PPLC. Gene family: Phospholipases; C2 domain containing phospholipases.`
  - **Thuốc** (Kegg50k; bỏ tên thương mại, cắt thẻ dược điển): `Drug: Imatinib mesylate. Other names: Imatinib mesilate.`
  - **Bệnh** (Hetionet; Disease Ontology): `Disease: hypertension. Synonyms: HTN; hyperpiesia; vascular hypertensive disorder. Definition: An artery disease characterized by chronic elevated blood pressure in the arteries.`
  - **Thực thể SuppKG** (tên UMLS + đồng nghĩa NCIt): `Entity: Curcumin. Also called: C.I. Natural Yellow 3; Diferuloylmethane; Turmeric Yellow.`
- Chú thích cuối slide: trường nào trống thì bỏ cả cụm; pathway/network và hợp chất Hetionet chỉ có tên; 47 node Kegg50k đã bị KEGG gỡ được ghi là "an unnamed …", không bịa tên.

### Lời đọc
Bây giờ ta xem cụ thể hồ sơ của Bên 1. Mỗi loại node có một mẫu câu riêng, và các ví dụ trên slide được chép nguyên văn từ dữ liệu.

*[Chỉ vào ô Gen]*

Với gen, ví dụ PLCE1, hồ sơ gồm ký hiệu gen và mô tả từ NCBI, sau đó là các tên đồng nghĩa, rồi nhóm gen từ HGNC và họ protein từ UniProt.

*[Chỉ vào ô Thuốc]*

Với thuốc trong Kegg50k, ví dụ Imatinib mesylate, chúng tôi giữ tên chuẩn và các tên gốc khác. Các tên thương mại như Gleevec hay Glivec bị bỏ, vì khi đo thì chúng làm kết quả kém đi.

*[Chỉ vào ô Bệnh]*

Với bệnh trong Hetionet, ví dụ tăng huyết áp, hồ sơ gồm tên, tên đồng nghĩa và định nghĩa lấy từ Disease Ontology.

*[Chỉ vào ô SuppKG]*

Với SuppKG, ví dụ Curcumin, hồ sơ gồm tên UMLS và các tên đồng nghĩa lấy từ NCIt.

*[Chỉ vào dòng chú thích]*

Có ba quy tắc chung. Thứ nhất, trường nào không có dữ liệu thì bỏ hẳn, không để nhãn trống. Thứ hai, pathway, network và hợp chất của Hetionet không có nguồn bổ sung an toàn, nên hồ sơ chỉ có tên. Thứ ba, có 47 node của Kegg50k đã bị KEGG gỡ khỏi cơ sở dữ liệu. Chúng tôi ghi chúng là "an unnamed", tức là không rõ tên, chứ không đoán tên, vì khi đối chiếu với hàng xóm thật thì các tên đoán ra đều sai.

---

## Slide 3 — Chọn trường hồ sơ: cấm trường rò rỉ, giữ trường có ích
**Thời lượng:** khoảng 1 phút 30

### Mô tả slide
- Tiêu đề: "Chọn trường hồ sơ: cấm trường rò rỉ, giữ trường có ích".
- Ba dòng phân loại:
  - **Cấm:** GENE / TARGET / PATHWAY của KEGG (25–71% liệt kê thẳng tên hàng xóm); DrugBank TARGET (chứa 40% cạnh valid/test); EFFICACY của thuốc (chính là quan hệ cần đoán).
  - **Tránh:** định nghĩa NCIt cho hoá chất (là lớp cơ chế); câu giống hệt nhau trong cùng loại node.
  - **Dùng:** đồng nghĩa, nhóm gen HGNC, họ protein UniProt, SUPERGRP/SUBGROUP và ICD-11 của bệnh KEGG, định nghĩa DO, đồng nghĩa NCIt.
- Bảng **Probe AUC** (âm cùng kiểu, cùng bậc):

  | Bộ | Chỉ tên | Mọi trường | Rút gọn |
  |---|---|---|---|
  | Kegg50k | 0.936 | 0.938 | 0.942 |
  | Hetionet | 0.766 | 0.774 | 0.770 |
  | SuppKG v1 | 0.670 | 0.661 | 0.672 |

- Chú thích: nhiễu giữa các seed ±0.008; câu hằng theo loại làm giảm AUC (định nghĩa semtype trên SuppKG: −0.025).

### Lời đọc
Câu hỏi tiếp theo là nên đưa trường thông tin nào vào hồ sơ. Với mỗi nguồn dữ liệu, chúng tôi đo hai thứ: trường đó phủ được bao nhiêu node, và trường đó có chứa sẵn tên hàng xóm của node trong đồ thị hay không.

*[Chỉ vào dòng Cấm]*

Một số trường bị cấm hoàn toàn. Các trường GENE, TARGET và PATHWAY của KEGG liệt kê thẳng tên hàng xóm trong 25 đến 71 phần trăm trường hợp. Trường TARGET của DrugBank chứa 40 phần trăm số cạnh valid và test. Còn trường EFFICACY của thuốc chính là quan hệ mà mô hình cần dự đoán. Nếu đưa các trường này vào, mô hình chỉ cần chép đáp án.

*[Chỉ vào dòng Tránh]*

Một số trường chúng tôi tránh. Định nghĩa NCIt của hoá chất thực chất mô tả cơ chế tác dụng, gần với quan hệ cần đoán. Các câu giống hệt nhau cho mọi node cùng loại cũng bị bỏ.

*[Chỉ vào dòng Dùng]*

Những trường được giữ là tên đồng nghĩa, nhóm gen, họ protein, phân loại bệnh và định nghĩa bệnh.

*[Chỉ vào bảng]*

Để quyết định, chúng tôi chạy một phép thử nhỏ. Bảng này so sánh ba cách: chỉ dùng tên, dùng mọi trường, và dùng bộ rút gọn. Bộ rút gọn cho kết quả ngang hoặc nhỉnh hơn, ví dụ trên Kegg50k là 0.942 so với 0.938, nhưng ít rủi ro rò rỉ hơn. Khác biệt giữa các seed khoảng 0.008, nên đây là những khác biệt nhỏ. Kết luận rõ hơn là các câu giống nhau cho cả một loại node làm kết quả giảm: thêm định nghĩa semantic type trên SuppKG làm AUC giảm 0.025.

Tôi cũng xin lưu ý: việc chọn trường có nhìn vào tập valid và test, nên các con số này hơi lạc quan.

---

## Slide 4 — Viết ngữ cảnh đồ thị thành câu: mỏ neo + một đoạn mỗi quan hệ
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "Viết ngữ cảnh đồ thị thành câu: mỏ neo + một đoạn mỗi quan hệ".
- Hộp ví dụ thật: gen PLCE1 trong Kegg50k (bậc 9), gồm 3 đoạn:
  - **[Mỏ neo]** `Graph Context: Node 'PLCE1 (phospholipase C epsilon 1)' (Gene) has 9 connections (in: 9, out: 0, role: moderate-degree bridge).`
  - **[Pathway]** `is part of pathways (8 connections): Inositol phosphate metabolism; AGE-RAGE signaling pathway in diabetic complications; Phosphatidylinositol signaling system; general hubs: Calcium signaling pathway; cAMP signaling pathway.`
  - **[Bệnh]** `is associated with diseases (1 connection): Nephrotic syndrome.`
- Khối **Quy tắc:** mỏ neo có tên, loại, bậc, vai trò (leaf, sparse, bridge, hub); quá 5 hàng xóm thì lấy 3 node bậc thấp nhất + 2 hub; ngăn cách bằng "; "; không thêm 2-hop.
- Chú thích: bản đầu không có mỏ neo thì 51% node Kegg50k trùng text; top-5 theo bậc thì hub chiếm 36–49% số ô.

### Lời đọc
Bây giờ chuyển sang Bên 2, graph-text embedding. Ý tưởng là kể lại các mối nối của node bằng lời. Ví dụ trên slide là gen PLCE1 trong Kegg50k, có 9 cạnh trong tập train.

*[Chỉ vào đoạn Mỏ neo]*

Đoạn đầu tiên gọi là mỏ neo. Nó nêu tên node, loại node, số cạnh, số cạnh đi vào và đi ra, và vai trò của node. Vai trò có bốn mức theo số cạnh: một cạnh là "leaf", từ hai đến năm là "sparse", từ sáu đến năm mươi là "bridge", trên năm mươi là "hub". PLCE1 có 9 cạnh nên là bridge.

*[Chỉ vào đoạn Pathway]*

Tiếp theo, mỗi loại quan hệ được viết thành một đoạn riêng. PLCE1 nằm trong 8 pathway. Khi có nhiều hơn 5 hàng xóm, chúng tôi chọn 3 hàng xóm ít kết nối nhất, vì đó là những pathway đặc trưng cho node này, cộng thêm 2 hàng xóm kết nối nhiều nhất và ghi rõ là "general hubs". Ở đây hai hub là Calcium signaling và cAMP signaling.

*[Chỉ vào đoạn Bệnh]*

Đoạn cuối là quan hệ với bệnh: PLCE1 liên quan đến hội chứng thận hư.

*[Chỉ vào chú thích]*

Thiết kế này dựa trên hai con số. Thứ nhất, phiên bản đầu không có mỏ neo, và 51 phần trăm node của Kegg50k có văn bản trùng hệt node khác. Ví dụ hàng trăm gen khứu giác đều chỉ có đúng một câu: "thuộc pathway Olfactory transduction". Khi mỏ neo chứa tên riêng của node, hai node khác nhau không bao giờ ra cùng một đoạn văn. Thứ hai, nếu chỉ lấy 5 hàng xóm nhiều kết nối nhất, thì các hub chung chung chiếm từ 36 đến 49 phần trăm số chỗ, khiến các node trông giống nhau. Cách chọn 3 đặc thù cộng 2 hub giữ lại thông tin riêng của node mà vẫn cho biết node nối vào các hub lớn.

Ngoài ra, chúng tôi dùng dấu chấm phẩy để ngăn cách tên, vì nhiều tên y sinh có sẵn dấu phẩy, và chúng tôi không thêm hàng xóm cấp hai.

---

## Slide 5 — Gộp đoạn có trọng số, và dựng 3 bản out-of-fold
**Thời lượng:** khoảng 1 phút 45

### Mô tả slide
- Tiêu đề: "Gộp đoạn có trọng số, và dựng 3 bản out-of-fold".
- **Nửa trái, "Gộp các đoạn thành một vector":** mỗi đoạn mã hoá riêng thành vᵢ (768 chiều), lấy trung bình có trọng số rồi chuẩn hoá L2.
  - g = Σ wᵢ·vᵢ / Σ wᵢ
  - w₀ = log(1 + max(1, d)) cho mỏ neo; w_r = log(1 + n_r) cho quan hệ r.
- **Nửa phải, "Vì sao cần out-of-fold":** bảng 2 dòng:

  | Bảng | Dựng từ | Dùng khi |
  |---|---|---|
  | fold k (k = 0, 1, 2) | train trừ fold k | Stage 1: cạnh đích lấy từ fold k |
  | full | toàn bộ train | Stage 2 và khi đánh giá |

- Bằng chứng: trên cạnh của fold, text full thổi phồng AUC ở node bậc 1–2 (Kegg50k 0.752 so với 0.648 của text out-of-fold).
- Giới hạn: số bậc trong text fold thấp hơn khoảng 1/3 so với bản full.

### Lời đọc
*[Chỉ vào nửa trái]*

Sau khi có các đoạn văn, chúng tôi mã hoá từng đoạn thành một vector, rồi gộp chúng thành một vector duy nhất cho node bằng trung bình có trọng số. Trọng số của mỗi quan hệ là log của một cộng số hàng xóm theo quan hệ đó. Như vậy quan hệ có nhiều hàng xóm sẽ quan trọng hơn, nhưng vì dùng hàm log nên một quan hệ có hàng trăm cạnh không lấn át các quan hệ còn lại.

*[Chỉ vào nửa phải]*

Bây giờ đến vấn đề quan trọng nhất của Bên 2: rò rỉ khi huấn luyện. Hãy hình dung mô hình đang học dự đoán cạnh giữa A và B, mà văn bản của A đã ghi sẵn "A nối với B". Khi đó mô hình chỉ cần học mẹo "tên có trong văn bản thì có cạnh", chứ không học được gì thật.

Để tránh điều này, chúng tôi chia tập train thành 3 phần. Với mỗi phần k, chúng tôi dựng một bảng embedding chỉ từ hai phần còn lại. Khi huấn luyện trên các cạnh của phần k, mô hình dùng bảng này, nên nó hoàn toàn không thấy trước các cạnh cần đoán. Bảng full dựng từ toàn bộ train chỉ dùng ở giai đoạn sau và khi đánh giá. Lúc đó cạnh cần đoán nằm trong valid và test, vốn không có trong train, nên cũng không rò rỉ.

*[Chỉ vào dòng bằng chứng]*

Hiệu ứng này đo được rõ ràng. Nếu dùng bảng full để chấm các cạnh của chính fold, AUC ở các node chỉ có một hai cạnh trên Kegg50k bị thổi phồng lên 0.752. Bảng out-of-fold chỉ cho 0.648. Phần chênh lệch đó là điểm "ăn gian".

Cách này có một giới hạn: bảng fold chỉ dựng từ khoảng hai phần ba số cạnh, nên số cạnh ghi trong văn bản lúc huấn luyện thấp hơn lúc đánh giá khoảng một phần ba. Chúng tôi ghi nhận độ lệch này khi phân tích kết quả.

---

## Slide 6 — Các lựa chọn thiết kế đã sửa qua từng vòng
**Thời lượng:** khoảng 1 phút

### Mô tả slide
- Tiêu đề: "Các lựa chọn thiết kế đã sửa qua từng vòng".
- Bảng 3 cột (Điểm · Bản cũ · Vấn đề đo được → bản chuẩn):

  | Điểm | Bản cũ | Vấn đề đo được → bản chuẩn |
  |---|---|---|
  | Tên node | Giấu tên, chỉ ghi loại | 51% node Kegg50k trùng text → thêm mỏ neo có tên |
  | Chọn hàng xóm | Top-5 bậc cao nhất | Hub chiếm 36–49% số ô → 2 hub + 3 đặc thù |
  | Ngữ cảnh 2-hop | Đề xuất cho node bậc 1 | 83% node bậc 1 Kegg50k dùng chung hàng xóm → không làm |
  | Tiền tố loại | "Gene. " ở mỗi đoạn | Câu lặp làm loãng trung bình → bỏ |
  | Dấu phân cách | ", " | 1,031 / 740 / 2,493 tên có dấu phẩy → "; " |
  | Cờ node bậc 0 | Lấy từ train đầy đủ | Lộ cạnh fold k → tính trên chính đồ thị của bản đó |

- Dòng kiểm toán cuối: 3 bộ × 3 encoder; rò rỉ = 0 ở bản full và từng fold; dựng lại cho ra đúng file cũ; 0 đoạn bị cắt ở 256 token; 86 unit test đều qua.

### Lời đọc
Slide cuối của phần này tóm tắt các vòng chỉnh sửa. Mỗi thay đổi đều xuất phát từ một con số đo được. Tôi chỉ nói nhanh vài dòng.

*[Đi theo bảng từ trên xuống]*

Hai dòng đầu là hai thay đổi vừa trình bày: thêm mỏ neo có tên, và chọn 2 hub cộng 3 hàng xóm đặc thù.

Dòng thứ ba: chúng tôi từng định thêm hàng xóm cấp hai cho các node chỉ có một cạnh. Nhưng 83 phần trăm các node này trên Kegg50k dùng chung hàng xóm duy nhất với các node khác, nên thêm cấp hai cũng không giúp phân biệt chúng. Chúng tôi quyết định không làm.

Hai dòng tiếp theo là sửa về câu chữ: bỏ chữ "Gene." lặp lại ở đầu mỗi đoạn, và đổi dấu phẩy thành dấu chấm phẩy.

*[Nhấn mạnh dòng cuối]*

Dòng cuối là quan trọng nhất. Ban đầu, cờ đánh dấu "node không có cạnh" được tính trên toàn bộ tập train, nên nó âm thầm tiết lộ cạnh của fold đang huấn luyện. Lỗi này được phát hiện ở vòng review cuối và đã được sửa trước khi huấn luyện mô hình.

*[Chỉ vào dòng kiểm toán]*

Cuối cùng, toàn bộ quy trình được kiểm tra tự động trên cả ba bộ dữ liệu và ba encoder. Kết quả: không có rò rỉ ở bản full cũng như ở từng fold, dựng lại cho ra đúng file cũ, không đoạn nào bị cắt, và toàn bộ 86 unit test đều qua.

**Câu chuyển sang phần 04:**
Như vậy, mỗi node giờ có hai vector: một cho biết nó là gì, một cho biết nó nối với ai. Phần tiếp theo trình bày cách FuseLinker++ kết hợp hai vector này để dự đoán liên kết.
