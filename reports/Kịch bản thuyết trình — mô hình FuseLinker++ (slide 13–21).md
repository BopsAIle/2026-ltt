# Kịch bản thuyết trình — Cải tiến mô hình FuseLinker++ (slide 13–21)

Gồm 9 slide thuộc phần **04 · Mô hình** và **04 · Đánh giá** trong `FuseLinker++_slides.pptx` (đánh số theo file pptx).
Mỗi slide có hai phần:
- **Mô tả slide:** trên slide có gì, để bạn biết mình đang chỉ vào đâu.
- **Lời đọc:** đọc thành tiếng. Dòng in nghiêng trong ngoặc vuông là gợi ý hành động, không đọc.
- Một số slide có thêm **Nếu bị hỏi:** câu trả lời chuẩn bị sẵn, lấy từ speaker notes, không đọc khi trình bày.

Tổng thời lượng: khoảng 14–16 phút.

---

## Slide 13 — Kiến trúc FuseLinker++
**Thời lượng:** khoảng 1 phút 45

### Mô tả slide
- Tiêu đề: "Kiến trúc FuseLinker++".
- Sơ đồ đi từ trên xuống:
  - Hai đầu vào: **Text** (hồ sơ nội tại, 768d, đóng băng) và **Graph-text** (bản OOF hoặc full, 768d, đóng băng).
  - **Funnel projector:** 768 → 512 → 384, BatchNorm, ReLU, dropout 0.2, chuẩn hoá L2.
  - **Cổng theo bậc:** γ = σ(W[g; t]); γ = 0 khi node chưa có cạnh train.
  - **struct_emb:** vector riêng cho node đã thấy, cộng phần dư.
  - Hai nhánh song song: **PPR / APPNP** (toàn cục, K = 10, α = 0.15) và **R-GCN** (đa quan hệ, toàn bộ đồ thị train).
  - **Cổng nhánh β:** ghép hai nhánh, cộng phần dư, LayerNorm.
  - **DistMult:** chấm điểm mọi node ứng viên.
- Chú thích dưới: nhánh cold-start chạy song song, chỉ dùng text, đi qua self-loop thay cho truyền tin, giả lập node mới chưa có cạnh nào.

### Lời đọc
Bây giờ tôi chuyển sang phần mô hình. Slide này là toàn cảnh kiến trúc FuseLinker++. Tôi sẽ đi từ trên xuống một lượt, rồi các slide sau sẽ nói kỹ từng khối.

*[Chỉ vào hai ô đầu vào]*

Ở trên cùng là hai bảng embedding vừa trình bày ở phần trước: bảng text và bảng graph-text, mỗi node một vector 768 chiều. Hai bảng này được đóng băng, mô hình không sửa chúng.

*[Chỉ vào Funnel projector]*

Mỗi bảng đi qua một bộ chiếu riêng, gọi là funnel projector, thu từ 768 chiều xuống 384 chiều.

*[Chỉ vào Cổng theo bậc và struct_emb]*

Sau đó, một cổng gọi là gamma quyết định nên lấy bao nhiêu từ graph-text và bao nhiêu từ text. Node chưa có cạnh nào trong train thì bị ép dùng hoàn toàn text, vì graph-text của nó gần như rỗng. Node đã có cạnh thì được cộng thêm một vector riêng, gọi là struct_emb, đóng vai trò bộ nhớ riêng của node đó.

*[Chỉ vào hai nhánh PPR và R-GCN]*

Tiếp theo là hai nhánh truyền tin trên đồ thị train. Nhánh PPR lan truyền thông tin đi xa. Nhánh R-GCN phân biệt các kiểu quan hệ khác nhau. Một cổng thứ hai, gọi là beta, trộn kết quả của hai nhánh.

*[Chỉ vào DistMult]*

Cuối cùng, DistMult chấm điểm cho mọi node trong đồ thị để xếp hạng đáp án.

*[Chỉ vào chú thích dưới]*

Song song với đường chính còn có một nhánh cold-start. Nhánh này chạy lại cùng mô hình nhưng chỉ dùng text, như thể node chưa có cạnh nào, để dạy mô hình cách đoán cho node mới.

---

## Slide 14 — Một node đi qua mô hình: sáu phép tính
**Thời lượng:** khoảng 1 phút 30

### Mô tả slide
- Tiêu đề: "Một node đi qua mô hình: sáu phép tính".
- Bảng 4 cột (Bước · Phép tính · Chiều · Ghi chú):

  | Bước | Phép tính | Chiều | Ghi chú |
  |---|---|---|---|
  | 1 · Tra bảng | e_g = bảng graph-text[v], e_t = bảng text[v] | 768 | Min-max, đóng băng; 16,201 node (Kegg50k) |
  | 2 · Funnel | g = Funnel_g(e_g), t = Funnel_t(e_t); chuẩn hoá L2 → u_g, u_t | 384 | Hai projector riêng, cùng kiến trúc |
  | 3 · Trộn γ | z = √384 · (γ ⊙ u_g + (1 − γ) ⊙ u_t) + s_v | 384 | γ = σ(W[g; t] + b) · 1[bậc > 0]; s_v: struct_emb |
  | 4 · Truyền tin | h_PPR = APPNP(z), h_RGCN = R-GCN(z) | 384 | Chỉ trên đồ thị train |
  | 5 · Trộn β | h = LayerNorm(β ⊙ h_PPR + (1 − β) ⊙ h_RGCN + z) | 384 | β = σ(W_β[h_PPR; h_RGCN] + b_β) |
  | 6 · Chấm điểm | score(h, r, t) = Σᵢ h_h[i] · w_r[i] · h_t[i] | 1 số | DistMult; mọi node đều là ứng viên |

- Hai hàng "Trộn γ" và "Trộn β" được tô màu: đó là hai cổng học được.
- Chú thích: ⊙ là nhân từng phần tử; hệ số √384 ≈ 19.6 đưa vector đơn vị về độ lớn khoảng 1 ở mỗi chiều, cùng thang với struct_emb.

### Lời đọc
Slide này viết lại sơ đồ vừa rồi thành sáu phép tính, theo đường đi của một node. Đây cũng là bản đồ cho các slide tiếp theo.

*[Đi theo bảng từ trên xuống]*

Bước một, tra hai bảng để lấy vector graph-text và vector text của node, mỗi vector 768 chiều.

Bước hai, mỗi vector đi qua funnel của riêng nó, xuống 384 chiều, rồi chuẩn hoá về độ dài một.

Bước ba, cổng gamma trộn hai vector này, rồi cộng thêm struct_emb. Hệ số căn của 384, khoảng 19.6, chỉ để đưa vector về cùng thang độ lớn với struct_emb.

Bước bốn, vector đã trộn đi vào hai nhánh truyền tin, PPR và R-GCN, chỉ trên đồ thị train.

Bước năm, cổng beta trộn đầu ra của hai nhánh, cộng lại vector ban đầu z, rồi chuẩn hoá bằng LayerNorm.

Bước sáu, DistMult chấm điểm: nhân từng chiều của đầu, quan hệ và đuôi rồi cộng lại.

*[Chỉ vào hai hàng tô màu]*

Hai hàng tô màu là hai cổng mà mô hình tự học. Tôi sẽ nói kỹ về chúng ở hai slide tiếp theo.

### Nếu bị hỏi
- Công thức lấy đúng từ code `fuselinker_plus/model.py` (hàm `forward_full_1vsall`) và cấu hình checkpoint tốt nhất trên Kegg50k (best_full1vsall, PubMedBERT).
- Hai bảng embedding đóng băng; mọi thứ từ bước 2 trở đi đều được học.

---

## Slide 15 — Cổng γ: mỗi node tự chọn tỷ lệ graph-text và text
**Thời lượng:** khoảng 1 phút 45

### Mô tả slide
- Tiêu đề: "Cổng γ: mỗi node tự chọn tỷ lệ graph-text và text".
- Ba công thức:
  - γ = σ(W[g; t] + b) · 1[bậc train(v) > 0]
  - z = √384 · (γ ⊙ u_g + (1 − γ) ⊙ u_t) + s_v
  - s_v = dropout(struct_emb[v], 0.2) · 1[bậc train(v) > 0]
- Hai thẻ:
  - **Khởi tạo — γ bắt đầu ở 0.5:** W và b khởi tạo bằng 0, nên lúc đầu hai góc nhìn được trộn đều; mô hình tự dịch dần trong lúc học.
  - **struct_emb — Bộ nhớ riêng cho node đã thấy:** khởi tạo 0, chỉ cho node có cạnh train; chiếm 6.2 triệu trong 8.3 triệu tham số học ở Kegg50k.
- Kết luận dưới: γ > 0.5 ở mọi nhóm, tức mô hình dựa vào graph-text nhiều hơn text. Node càng nhiều cạnh thì γ càng thấp. Node bậc 0 bị ép γ = 0.

### Lời đọc
Bắt đầu với cổng gamma.

*[Chỉ vào công thức đầu]*

Gamma là một vector 384 chiều, mỗi chiều có giá trị từ 0 đến 1. Nó được tính từ chính hai vector graph-text và text của node. Gamma gần 1 nghĩa là lấy chủ yếu graph-text, gần 0 nghĩa là lấy chủ yếu text. Vì có một giá trị cho mỗi chiều, mỗi đặc trưng có thể tự chọn tỷ lệ riêng.

Thừa số cuối của công thức bằng 0 khi node chưa có cạnh nào trong train. Khi đó gamma bằng 0, và node dùng hoàn toàn text.

*[Chỉ vào thẻ Khởi tạo]*

Lúc bắt đầu huấn luyện, các trọng số của cổng đều bằng 0, nên gamma bằng 0.5: hai góc nhìn được trộn đều, rồi mô hình tự điều chỉnh trong lúc học.

*[Chỉ vào thẻ struct_emb]*

Thành phần thứ hai là struct_emb, một vector riêng cho mỗi node đã có cạnh trong train. Nó bắt đầu từ 0 và được học dần. Đây là phần lớn nhất của mô hình: 6.2 triệu trên tổng số 8.3 triệu tham số trên Kegg50k.

*[Chỉ vào kết luận dưới]*

Sau khi học xong, chúng tôi đo gamma trên tập valid. Có hai quan sát. Thứ nhất, gamma lớn hơn 0.5 ở mọi nhóm node, tức là mô hình dựa vào graph-text nhiều hơn text. Thứ hai, node càng nhiều cạnh thì gamma càng thấp: khoảng 0.68 ở node có tối đa hai cạnh, 0.63 ở node có từ ba đến mười cạnh, và 0.54 ở node có trên mười cạnh. Nói cách khác, các hub dựa vào hồ sơ text nhiều hơn.

### Nếu bị hỏi
- Số γ là trung bình theo node và theo chiều, đo trên valid ở epoch cuối, trung bình 3 seed (42/43/44). Từng seed: bậc ≤2 là 0.682/0.681/0.670; bậc 3–10 là 0.628/0.634/0.620; bậc >10 là 0.540/0.552/0.540.
- Vì sao γ giảm theo bậc? Đây là giả thuyết, **chưa kiểm chứng**: graph-text của hub bị cắt còn 2 hub + 3 hàng xóm đặc thù mỗi quan hệ nên mô tả hub kém đầy đủ hơn, còn thông tin cấu trúc của hub đã có qua struct_emb và truyền tin.
- Ablation Kegg50k: bỏ γ (trộn cố định 0.5) chỉ thay đổi +0.001, tức γ gần như không giúp về MRR; bỏ struct_emb làm giảm 0.008.

---

## Slide 16 — Hai nhánh truyền tin bổ sung cho nhau, cổng β trộn kết quả
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "Hai nhánh truyền tin bổ sung cho nhau, cổng β trộn kết quả".
- Hai cột:
  - **Nhánh 1 · PPR / APPNP — Lan truyền xa, không tham số:** Z⁰ = z; Zᵏ⁺¹ = (1 − α) Â Zᵏ + α z, lặp K = 10 lần, α = 0.15. Â = D^−½ (A + I) D^−½ trên đồ thị train vô hướng, bỏ kiểu quan hệ. Giữ lại 15% đặc trưng gốc ở mỗi bước nên không bị làm mượt quá mức.
  - **Nhánh 2 · R-GCN — Phân biệt kiểu quan hệ:** 1 tầng, 18 kiểu cạnh (9 quan hệ + 9 chiều ngược), ma trận khối chéo 24 khối, có self-loop. Chuẩn hoá cân bằng ½ · 1/(k(v)·d_r(v)) + ½ · 1/d(v) để quan hệ hiếm không bị chìm. DropEdge 0.15 khi huấn luyện; khoảng 0.26 triệu tham số.
- Công thức trộn: h = LayerNorm(β ⊙ h_PPR + (1 − β) ⊙ h_RGCN + z), β = σ(W_β[h_PPR; h_RGCN] + b_β).
- Ghi chú: phần dư "+ z" giữ lại thông tin của chính node; ablation bỏ cổng β và phần dư: −0.048, lớn nhất trong mọi module.
- Ô số nổi bật: **β ≈ 0.83** trên Kegg50k: 83% đầu ra lấy từ PPR; hub thấp hơn một chút (≈ 0.80).

### Lời đọc
Tiếp theo là hai nhánh truyền tin.

*[Chỉ vào cột trái]*

Nhánh thứ nhất là PPR, cụ thể là thuật toán APPNP. Mỗi node nhận thông tin từ hàng xóm, rồi từ hàng xóm của hàng xóm, lặp lại mười lần, nên thông tin lan đi khá xa trong đồ thị. Ở mỗi bước, node giữ lại 15 phần trăm đặc trưng gốc của chính nó, nhờ vậy các node không bị hoà lẫn thành giống hệt nhau. Nhánh này không có tham số nào để học, và nó bỏ qua kiểu quan hệ: mọi cạnh đều được coi như nhau.

*[Chỉ vào cột phải]*

Nhánh thứ hai là R-GCN, bù lại đúng điểm yếu đó. R-GCN có một ma trận trọng số riêng cho mỗi kiểu cạnh. Trên Kegg50k có 9 quan hệ, tính cả chiều ngược là 18 kiểu cạnh. Chúng tôi dùng cách chuẩn hoá cân bằng để các quan hệ hiếm không bị các quan hệ phổ biến lấn át.

*[Chỉ vào công thức trộn]*

Cổng beta trộn hai nhánh theo cùng cách với cổng gamma. Sau đó chúng tôi cộng lại vector ban đầu z của node. Phần cộng thêm này rất quan trọng: khi bỏ cổng beta và phần cộng thêm, MRR giảm 0.048, mức giảm lớn nhất trong mọi module.

*[Chỉ vào ô β ≈ 0.83]*

Sau khi học, beta trên Kegg50k vào khoảng 0.83, tức 83 phần trăm đầu ra lấy từ PPR. Tuy vậy, phần 17 phần trăm còn lại từ R-GCN vẫn có ích: bỏ R-GCN làm MRR giảm 0.015, gần bằng mức giảm khi bỏ PPR là 0.017. Hai nhánh thực sự bổ sung cho nhau.

### Nếu bị hỏi
- β đo trên valid ở epoch cuối, trung bình 3 seed: toàn bộ 0.820/0.831/0.828; bậc ≤2 ≈ 0.83; bậc >10 là 0.789/0.810/0.813.
- Ký hiệu chuẩn hoá: k(v) là số kiểu quan hệ có ở node v, d_r(v) là số cạnh kiểu r của v, d(v) là bậc tổng.

---

## Slide 17 — DistMult và 1-vs-All: chấm điểm mọi node, tối ưu thẳng thứ hạng
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "DistMult và 1-vs-All: chấm điểm mọi node, tối ưu thẳng thứ hạng".
- Công thức:
  - Điểm: score(h, r, t) = Σᵢ h_h[i] · w_r[i] · h_t[i]
  - Đuôi: p(t | h, r) = softmax_N((h_h ⊙ w_r) · Hᵀ)
  - Đầu: p(h | r, t) = softmax_N((h_t ⊙ w_r) · Hᵀ)
  - L_main = ½ (CE_đuôi + CE_đầu), label smoothing 0.05.
- Chú thích: w_r là một vector 384 chiều cho mỗi quan hệ (9 × 384 ở Kegg50k); H là biểu diễn của cả N = 16,201 node, tính một lần mỗi bước.
- Bảng so sánh:

  | | Negative sampling + BCE (bản trước) | 1-vs-All (FL++) |
  |---|---|---|
  | Ứng viên mỗi truy vấn | vài node ngẫu nhiên | cả 16,201 node |
  | Khớp với cách đánh giá | không | có: xếp hạng toàn bộ |
  | Đồ thị truyền tin | đồ thị con 250 cạnh | toàn bộ đồ thị train |
  | MRR Kegg50k | 0.362 | 0.491 |

- Chú thích dưới: bước 0.362 → 0.491 là bước nhảy lớn nhất của cả nghiên cứu, gồm ba thay đổi cùng lúc (1-vs-All, truyền tin trên toàn đồ thị, nhánh cold-start) nên không tách riêng được phần của từng thay đổi.

### Lời đọc
Sau khi có biểu diễn của mọi node, mô hình cần chấm điểm.

*[Chỉ vào công thức điểm]*

Chúng tôi dùng DistMult: mỗi quan hệ có một vector 384 chiều. Điểm của một bộ ba là tích từng chiều của đầu, quan hệ và đuôi, rồi cộng lại.

*[Chỉ vào hai công thức đầu và đuôi]*

Điểm thay đổi quan trọng nằm ở cách huấn luyện. Với mỗi câu hỏi, ví dụ "thuốc này trị bệnh gì?", mô hình chấm điểm cho cả mười sáu nghìn node, rồi dùng softmax để đẩy đáp án đúng lên trên tất cả các node còn lại. Cách này gọi là 1-vs-All. Chúng tôi làm cho cả hai chiều: đoán đuôi khi biết đầu, và đoán đầu khi biết đuôi.

*[Chỉ vào bảng so sánh]*

Bảng này so sánh với cách cũ. Cách cũ chỉ so đáp án đúng với vài node ngẫu nhiên, và đa số các node đó rất dễ loại. Trong khi đó, phép đánh giá lại xếp hạng đáp án trên toàn bộ node. Nói cách khác, cách cũ huấn luyện cho một bài thi khác với bài thi thật. 1-vs-All huấn luyện đúng cho bài thi thật. Ngoài ra, cách cũ chỉ truyền tin trên một đồ thị con 250 cạnh, còn bây giờ truyền tin trên toàn bộ đồ thị train.

*[Chỉ vào dòng MRR]*

Kết quả là MRR trên Kegg50k tăng từ 0.362 lên 0.491, bước nhảy lớn nhất của cả nghiên cứu. Tôi cần nói rõ: bước này gồm ba thay đổi cùng lúc, là 1-vs-All, truyền tin toàn đồ thị và nhánh cold-start, nên chúng tôi không tách được phần đóng góp của riêng từng thay đổi.

### Nếu bị hỏi
- DistMult đối xứng: score(h, r, t) = score(t, r, h), nên mô hình không tự phân biệt chiều quan hệ. Trên các bộ này mỗi quan hệ nối hai kiểu node khác nhau (thuốc → bệnh, gen → pathway), nên ảnh hưởng nhỏ.

---

## Slide 18 — Nhánh cold-start: dạy mô hình đoán khi node chỉ có text
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "Nhánh cold-start: dạy mô hình đoán khi node chỉ có text".
- Bốn công thức:
  - z_cold = √384 · u_t (không γ, không struct_emb)
  - PPR: giữ nguyên z_cold (không có hàng xóm)
  - R-GCN: W_self · z_cold (chỉ self-loop)
  - h_cold = LayerNorm(β ⊙ PPR + (1 − β) ⊙ R-GCN + z_cold)
- Ba thẻ:
  - **Không thêm tham số:** dùng chung trọng số với nhánh chính; nhánh cold chỉ là cách chạy lại cùng mô hình như thể node chưa có cạnh nào.
  - **L_cold · trọng số 0.35 — Giả lập node mới:** mỗi bước, node truy vấn dùng h_cold; trong tập ứng viên, 20% node ngẫu nhiên và mọi node bậc 0 bị thay bằng bản cold; CE 1-vs-All hai chiều.
  - **L_align · trọng số 0.5 — Kéo bản cold về bản đầy đủ:** MSE giữa h_cold và h đầy đủ (dừng gradient ở h) trên node của batch.
- Kết luận dưới: trên Hetionet, bỏ L_cold làm MRR lát c2 rơi từ 0.095 xuống 0.066. Kegg50k không có node mới (c2 = 0) nên bỏ L_cold và L_align chỉ −0.005.

### Lời đọc
Như đã nói, một mục tiêu của FuseLinker++ là dự đoán được cho node mới, tức node chưa có cạnh nào trong train. Nhánh cold-start phục vụ đúng mục tiêu này.

*[Chỉ vào bốn công thức]*

Ý tưởng là chạy lại chính mô hình đó trên một node, nhưng giả vờ node ấy chưa có cạnh nào. Cụ thể: chỉ dùng vector text, không có gamma, không có struct_emb. Nhánh PPR không có hàng xóm để lan truyền nên giữ nguyên vector. Nhánh R-GCN chỉ còn phép biến đổi lên chính node. Rồi mọi thứ được trộn như bình thường.

*[Chỉ vào thẻ Không thêm tham số]*

Điểm đáng chú ý là nhánh này không thêm tham số nào, vì nó dùng chung toàn bộ trọng số với nhánh chính.

*[Chỉ vào thẻ L_cold]*

Nhánh cold được huấn luyện bằng hàm mất mát L_cold. Ở mỗi bước, node truy vấn được thay bằng bản cold của nó, và mô hình vẫn phải tìm đúng đáp án. Đồng thời, 20 phần trăm ứng viên ngẫu nhiên và mọi node chưa có cạnh cũng được thay bằng bản cold, để mô hình quen với việc đáp án là một node mới.

*[Chỉ vào thẻ L_align]*

Hàm mất mát thứ hai, L_align, kéo biểu diễn chỉ-có-text về gần biểu diễn đầy đủ của cùng node. Chúng tôi chỉ cho nhánh cold đuổi theo nhánh chính, không cho chiều ngược lại, để nhánh chính không bị kéo xuống.

*[Chỉ vào kết luận dưới]*

Tác dụng thấy rõ ở nơi thực sự có node mới. Trên Hetionet, nếu bỏ L_cold, MRR trên lát có một đầu là node mới giảm từ 0.095 xuống 0.066. Trên Kegg50k, mọi node đều có trong train, nên bỏ hai hàm này chỉ làm giảm 0.005, đúng như dự đoán.

### Nếu bị hỏi
- Hai trường hợp được giả lập: c2 (một đầu mới, một đầu đã thấy) qua node truy vấn dạng cold với ứng viên đầy đủ; c3 (cả hai mới) qua 20% ứng viên bị thay bằng bản cold.

---

## Slide 19 — Huấn luyện ba giai đoạn
**Thời lượng:** khoảng 1 phút 30

### Mô tả slide
- Tiêu đề: "Huấn luyện ba giai đoạn".
- Ba thẻ theo thứ tự:
  - **Stage 1A — Căn hai góc nhìn:** InfoNCE đối xứng giữa graph-text và text của cùng node (τ = 0.1), dùng bảng out-of-fold.
  - **Stage 1B — Giữ nguyên căn chỉnh:** cấu hình cuối không học thêm ở bước này, giữ nguyên trạng thái 1A; cổng γ bắt đầu ở 0.5.
  - **Stage 2 — Học xếp hạng:** softmax 1-vs-All trên mọi node, hai chiều, label smoothing 0.05, bảng graph-text full.
- Công thức: L_Stage2 = L_main (1-vs-All CE) + 0.35 · L_cold + 0.5 · L_align.
- Chú thích: checkpoint chọn theo MRR trên valid; toàn bộ chạy 3 encoder × 3 seed (42, 43, 44).

### Lời đọc
Mô hình được huấn luyện qua ba giai đoạn.

*[Chỉ vào Stage 1A]*

Giai đoạn 1A căn chỉnh hai góc nhìn. Chúng tôi dùng học tương phản InfoNCE: với mỗi node, vector graph-text và vector text của chính nó phải gần nhau hơn so với của các node khác. Ở giai đoạn này chúng tôi dùng các bảng out-of-fold, để tránh rò rỉ như đã trình bày ở phần embedding.

*[Chỉ vào Stage 1B]*

Giai đoạn 1B, trong cấu hình cuối cùng, không học gì thêm, chỉ giữ nguyên kết quả của 1A. Tôi giữ nó trên slide vì nó có trong pipeline cũ.

*[Chỉ vào Stage 2]*

Giai đoạn 2 là giai đoạn chính: học xếp hạng bằng 1-vs-All, dùng bảng graph-text full. Hàm mất mát gồm ba phần: L_main là xếp hạng chính, cộng 0.35 lần L_cold và 0.5 lần L_align của nhánh cold-start.

Vì sao phải tách giai đoạn? Chúng tôi đã thử gộp cả ba hàm mất mát vào một vòng huấn luyện duy nhất, và MRR trên Kegg50k giảm 0.043. Vì vậy phải tách ra.

*[Chỉ vào chú thích]*

Checkpoint được chọn theo MRR trên tập valid, và mọi thí nghiệm chạy với ba encoder và ba seed.

### Nếu bị hỏi
- Stage 1B trong pipeline cũ (đồ thị con) che một phần cạnh và học đoán quan hệ; ở cấu hình full 1-vs-All cuối cùng nó chỉ giữ nguyên trạng thái 1A.

---

## Slide 20 — Lịch huấn luyện thực tế của cấu hình tốt nhất
**Thời lượng:** khoảng 1 phút 30

### Mô tả slide
- Tiêu đề: "Lịch huấn luyện thực tế của cấu hình tốt nhất".
- Bảng 5 cột (Giai đoạn · Học gì · Bảng graph-text · Hàm mất mát · Lịch):

  | Giai đoạn | Học gì | Bảng graph-text | Hàm mất mát | Lịch |
  |---|---|---|---|---|
  | 1A | Chỉ hai funnel projector | 3 bảng OOF, đổi fold mỗi bước | InfoNCE đối xứng, τ = 0.1, batch 1,024 node | 500 bước, AdamW, lr 1e-3 |
  | 1B | Không học thêm: giữ nguyên trạng thái 1A | — | — | Bản cũ: che cạnh và đoán quan hệ |
  | 2 | Mọi tham số trừ hai bảng đóng băng | Bảng full | L_main + 0.35 L_cold + 0.5 L_align | 12 epoch, batch 4,096 bộ ba, AdamW lr 2e-3 → 1e-4 (cosine), wd 1e-4, DropEdge 0.15 |

- Ba con số lớn: **8.26 triệu** tham số học (Kegg50k) · **75%** trong số đó là struct_emb · **2 × 12.4 triệu** số trong hai bảng đóng băng.
- Chú thích: đánh giá valid mỗi 3 epoch, giữ checkpoint có MRR valid cao nhất (seed 42: 0.478 ở epoch 12); cắt gradient ở chuẩn 1.0; còn lại: 2 projector 1.19 triệu, cổng γ 0.30 triệu, cổng β 0.30 triệu, R-GCN 0.26 triệu.

### Lời đọc
Slide này cho thấy lịch huấn luyện thực tế của cấu hình tốt nhất trên Kegg50k, lấy từ chính checkpoint và log huấn luyện.

*[Chỉ vào hàng 1A]*

Ở giai đoạn 1A, mô hình chỉ học hai funnel projector, trong 500 bước. Ở mỗi bước, mô hình dùng một trong ba bảng out-of-fold, luân phiên nhau.

*[Chỉ vào hàng 1B]*

Giai đoạn 1B không huấn luyện gì, như tôi vừa nói.

*[Chỉ vào hàng 2]*

Giai đoạn 2 học mọi tham số, trừ hai bảng embedding đóng băng, trong 12 epoch. Learning rate giảm dần từ 2e-3 xuống 1e-4 theo đường cosine, và chúng tôi dùng DropEdge 15 phần trăm, tức là che ngẫu nhiên một phần cạnh ở mỗi bước.

*[Chỉ vào ba con số lớn]*

Về kích thước, mô hình có 8.26 triệu tham số học. Ba phần tư trong số đó là struct_emb, tức bộ nhớ riêng của từng node. Phần còn lại, gồm projector, hai cổng và R-GCN, chỉ khoảng hai triệu tham số. Hai bảng embedding đóng băng lớn hơn nhiều, mỗi bảng 12.4 triệu số, nhưng không được học.

*[Chỉ vào chú thích]*

Mô hình được đánh giá trên valid mỗi ba epoch, và giữ checkpoint tốt nhất. Với seed 42, checkpoint tốt nhất ở epoch cuối, MRR valid là 0.478.

### Nếu bị hỏi
- Nguồn: args lưu trong `runs/kegg50k/best_pubmedbert_rich/seed42_full1vsall/best.pt` và `train.log`.
- Khi huấn luyện Stage 2, PPR và R-GCN chạy trên toàn bộ đồ thị train, gồm cả cạnh đang được dự đoán trong batch; DropEdge 0.15 chỉ che ngẫu nhiên một phần. Khi đánh giá, cạnh test không bao giờ có trong đồ thị.

---

## Slide 21 — Giao thức đánh giá mới: khó hơn, nhưng đo đúng
**Thời lượng:** khoảng 1 phút 30

### Mô tả slide
- Tiêu đề: "Giao thức đánh giá mới: khó hơn, nhưng đo đúng".
- Bốn nguyên tắc:
  - Xếp hạng đáp án trên toàn bộ node, lọc các đáp án đúng khác, hai chiều đầu và đuôi.
  - Truyền tin chỉ trên đồ thị train, không bao giờ trên cạnh test.
  - Mỗi bảng luôn có baseline không học (độ phổ biến theo quan hệ).
  - Case study thêm nncopy, PPR, DWPC và đối chứng cùng bậc.
- Bảng "Lát cắt theo node đã thấy trong train" (số triple test):

  | Bộ | c1 · cả hai | c2 · một | c3 · không |
  |---|---|---|---|
  | Kegg50k | 3,000 | 0 | 0 |
  | Hetionet | 56,192 | 185 | 1 |
  | SuppKG v1 | 32,058 | 1,520 | 34 |

- Chú thích: c4 = toàn bộ; lát c2 phải tách theo chiều (đáp án là node đã thấy hay node mới). MRR ở đây thấp hơn nhiều so với bài FuseLinker gốc (vd. SuppKG 0.73 cũ), nhưng không còn lối tắt.

### Lời đọc
Trước khi xem kết quả, tôi cần nói rõ cách chúng tôi đánh giá, vì nó khác hẳn bài FuseLinker gốc.

*[Chỉ vào bốn nguyên tắc]*

Có bốn nguyên tắc. Thứ nhất, đáp án đúng được xếp hạng trên toàn bộ node trong đồ thị, chứ không phải chọn một trong 21 ứng viên như bản gốc. Các đáp án đúng khác được loại ra khỏi danh sách, và chúng tôi đánh giá cả hai chiều. Thứ hai, mô hình chỉ truyền tin trên đồ thị train, không bao giờ thấy cạnh test. Thứ ba, mỗi bảng kết quả luôn có một baseline không học, là đoán theo độ phổ biến của node trong từng quan hệ. Mô hình phải vượt được baseline này thì mới có ý nghĩa. Thứ tư, trong các case study, chúng tôi còn so với các baseline mạnh hơn như nncopy, PPR và DWPC.

*[Chỉ vào bảng lát cắt]*

Chúng tôi cũng chia tập test theo số đầu của bộ ba đã xuất hiện trong train. c1 là cả hai đầu đã thấy, c2 là chỉ một đầu đã thấy, c3 là cả hai đầu đều mới. Có thể thấy Kegg50k hoàn toàn không có node mới, Hetionet gần như không có, còn SuppKG có khoảng 1,500 bộ ba ở lát c2. Lát c2 còn phải tách theo chiều: đáp án là node đã thấy, hay đáp án chính là node mới, vì hai trường hợp này khó dễ rất khác nhau.

*[Chỉ vào chú thích dưới]*

Vì giao thức này khó hơn nhiều, các con số MRR sẽ thấp hơn nhiều so với bài gốc. Ví dụ, bài gốc báo cáo SuppKG khoảng 0.73. Con số thấp là bình thường. Điều quan trọng là so với baseline trên cùng một giao thức, và không còn lối tắt nào.

**Câu chuyển sang phần 05:**
Với giao thức này, phần tiếp theo trình bày tiến trình cải tiến trên Kegg50k, từ MRR 0.271 lên 0.491, cùng kết quả chính trên cả ba bộ dữ liệu.
