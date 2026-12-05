# Kịch bản thuyết trình — Case study (slide 26–34)

Gồm 9 slide thuộc phần **06 · Case study** trong `FuseLinker++_slides.pptx` (đánh số theo file pptx): một slide tổng hợp sáu case study, rồi tám slide về case study chính 3A.
Mỗi slide có:
- **Mô tả slide:** trên slide có gì, để bạn biết mình đang chỉ vào đâu.
- **Lời đọc:** đọc thành tiếng. Dòng in nghiêng trong ngoặc vuông là gợi ý hành động, không đọc.
- **Nếu bị hỏi** (một số slide): câu trả lời chuẩn bị sẵn, lấy từ speaker notes, không đọc khi trình bày.

Tổng thời lượng: khoảng 15–17 phút.

**Từ viết tắt dùng trong phần này** (để giải thích nếu khán giả hỏi):
- **FL++:** FuseLinker++. **KLaR:** mô hình so sánh chính (mô hình học).
- **Pop:** đoán theo độ phổ biến của node. **CN, PC, AA:** các chỉ số đếm hàng xóm chung trên đồ thị (AA = Adamic–Adar).
- **PPR / PPR-rw:** lan truyền kiểu PageRank cá nhân hoá từ node câu hỏi (rw = biến thể random-walk).
- **nncopy:** tìm node có tên/hồ sơ text giống nhất rồi chép các cạnh của nó.
- **DWPC:** đếm đường đi theo metapath, có trọng số theo bậc.
- **MRR:** trung bình nghịch đảo thứ hạng của đáp án đúng; càng cao càng tốt.

---

## Slide 26 — Sáu case study, mỗi cái đều có baseline mạnh đi kèm
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "Sáu case study, mỗi cái đều có baseline mạnh đi kèm".
- Bảng 4 cột (# · Câu hỏi · Kết quả chính · Kết luận):

  | # | Câu hỏi | Kết quả chính | Kết luận |
  |---|---|---|---|
  | 1 | PrimeKG: thuốc mới làm câu hỏi | FL++ 0.271 hơn Pop 0.074, nhưng nncopy đạt 0.411 | Bác bỏ |
  | 2 | SuppKG: colostrinin → Alzheimer | FL++ xếp Alzheimer hạng 163, Pop hạng 19 | Bác bỏ ví dụ; còn bằng chứng c2 |
  | 3A | Kegg50k: cạnh KEGG thêm sau 2020 | Thắng KLaR mọi ô; bộ lai có FL++ tăng 14–16% | Kết quả chính |
  | 4 | Hetionet: gen → hợp chất | DWPC 3 bước 0.30–0.35 hơn FL++ 0.23–0.27 | Không đạt |
  | 5 | PrimeKG: bệnh hiếm mới → gen | PPR 0.011 hơn FL++ 0.0026 | Dừng ở cổng DEV |
  | 6 | IPF: tái định vị thuốc | Adamic–Adar 0.154 hơn FL++ 0.136 (Hetionet) | Dừng ở bước 0 |

- Bài học dưới bảng: so với KLaR thì FL++ thường thắng, nhưng các baseline không học (chép theo tên, PPR, metapath) thường ngang hoặc hơn. Chỉ case study 3A giữ được kết luận sau khi đối chứng đủ.

### Lời đọc
Phần cuối là các case study. Câu hỏi ở đây không còn là "MRR trung bình bao nhiêu", mà là: trong một tình huống cụ thể, có ý nghĩa thực tế, mô hình có thực sự hữu ích không?

Chúng tôi đã làm sáu case study. Với mỗi case study, tiêu chí thành công và điều kiện dừng được ghi lại trước khi chạy, và luôn có baseline mạnh đi kèm.

*[Chỉ vào từng dòng, đọc nhanh]*

Case study một, trên PrimeKG: đặt thuốc mới làm câu hỏi. FL++ hơn hẳn baseline độ phổ biến, nhưng một baseline đơn giản là chép cạnh từ node có tên giống nhất, gọi là nncopy, đạt 0.411, cao hơn FL++. Vì vậy chúng tôi bác bỏ.

Case study hai, trên SuppKG: ví dụ colostrinin và bệnh Alzheimer. FL++ xếp Alzheimer ở hạng 163, trong khi chỉ đoán theo độ phổ biến đã ra hạng 19. Ví dụ này bị bác bỏ, dù vẫn còn bằng chứng thống kê ở lát node mới.

Case study bốn, trên Hetionet: dự đoán quan hệ gen với hợp chất. Một phương pháp đếm đường đi ba bước, không cần học, thắng FL++.

Case study năm, trên PrimeKG: bệnh hiếm mới và gen. PPR thắng FL++ ngay ở bước kiểm tra trên tập phát triển, nên chúng tôi dừng và không chạy tập test.

Case study sáu, tái định vị thuốc cho bệnh xơ phổi vô căn: ngay ở bước kiểm tra đầu, chỉ số Adamic–Adar đã hơn FL++, nên chúng tôi dừng.

*[Chỉ vào dòng 3A]*

Chỉ còn case study 3A trên Kegg50k là giữ được kết luận sau khi đối chứng đầy đủ. Đây là kết quả chính, và các slide tiếp theo sẽ đi sâu vào nó.

*[Chỉ vào dòng bài học]*

Bài học chung: so với KLaR, FL++ thường thắng. Nhưng các phương pháp đơn giản, không cần học, như chép theo tên, PPR hay đếm đường đi, thường ngang hoặc hơn. Chúng tôi giữ lại các case study thất bại trong báo cáo, vì chúng cho thấy giới hạn thật của mô hình.

---

## Slide 27 — Học từ KEGG năm 2018, có đoán ra cạnh KEGG thêm về sau không?
**Thời lượng:** khoảng 1 phút 45

### Mô tả slide
- Tiêu đề: "Học từ KEGG năm 2018, có đoán ra cạnh KEGG thêm về sau không?".
- Dòng thời gian 3 mốc:
  - **≈ 2018 · Kegg50k:** bản chụp dựng giữa 12/2017 và 08/2020; mô hình chỉ học phần train.
  - **04/08/2020 · Snapshot đối chiếu:** cạnh có ở đây bị loại, để chắc chắn là cạnh thêm sau.
  - **02/12/2026 · KEGG hiện tại:** cạnh mới giữa hai node đều đã có trong Kegg50k.
- Ba con số:
  - **1,103 · Thuốc → bệnh:** tập sạch, đã bỏ 541 cạnh có lối tắt (thuốc cùng đích hoặc dạng muối đã có chỉ định).
  - **1,016 · Bệnh → gen:** toàn bộ cạnh mới; 275 cạnh có bài báo từ 2019 trở đi.
  - **9 · Đối thủ:** KLaR và 8 baseline không học: Pop, CN, PC, AA, PPR, PPR-rw, nncopy, DWPC.

### Lời đọc
Case study 3A đặt một câu hỏi rất cụ thể: nếu mô hình chỉ học từ KEGG khoảng năm 2018, nó có đoán ra được những cạnh mà KEGG thêm vào về sau không?

*[Chỉ vào dòng thời gian từ trái sang phải]*

Mốc đầu là Kegg50k, một bản chụp của KEGG dựng trong khoảng từ cuối 2017 đến giữa 2020. Mô hình chỉ học trên phần train của bộ này.

Mốc thứ hai là bản chụp KEGG ngày 4 tháng 8 năm 2020. Cạnh nào đã có ở mốc này thì chúng tôi loại, để chắc chắn chỉ giữ cạnh được thêm sau.

Mốc thứ ba là KEGG hiện tại, tải ngày 2 tháng 12 năm 2026. Chúng tôi lấy các cạnh mới, với điều kiện cả hai đầu của cạnh đều đã có trong Kegg50k.

*[Chỉ vào ba con số]*

Kết quả là hai tập cạnh để kiểm tra. Tập thuốc–bệnh có 1,103 cạnh, sau khi bỏ 541 cạnh có thể suy ra ngay, ví dụ dạng muối của một thuốc đã có chỉ định đó. Tập bệnh–gen có 1,016 cạnh, trong đó 275 cạnh có bài báo từ năm 2019 trở đi.

FL++ được so với chín đối thủ: KLaR và tám phương pháp không cần học.

---

## Slide 28 — Bốn chốt chặn để kết quả không đến từ lối tắt
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "Bốn chốt chặn để kết quả không đến từ lối tắt".
- Bốn thẻ:
  - **Cạnh mới là mới thật — Định tuổi Kegg50k:** Kegg50k chứa 99.7% cạnh bệnh–gen và 98.9% cạnh thuốc–bệnh có ở cả snapshot 2017 lẫn 2020. Cạnh KEGG hôm nay mà Kegg50k không có gần như chắc chắn được thêm sau, không phải bị bỏ sót khi lấy mẫu.
  - **Không có lối tắt — Bỏ cạnh suy ra được ngay:** loại 541 cạnh thuốc–bệnh có thuốc cùng tập đích, hoặc là dạng muối của thuốc đã có chỉ định đó. Khi xếp hạng, lọc mọi cạnh KEGG đã biết, trừ chính đáp án.
  - **Cùng điều kiện — Mọi phương pháp chung một đầu vào:** chỉ dùng đồ thị train Kegg50k; chỉ xếp hạng ứng viên đúng kiểu: 1,873 bệnh, 4,670 thuốc, 8,881 gen. Đoán mò cho MRR chỉ khoảng 0.001–0.004.
  - **Không chọn số đẹp — Đăng ký trước, CI theo node câu hỏi:** tiêu chí của bước A4 được ghi vào PLAN_A4.md trước khi chấm cạnh 2026; CI95 bootstrap theo node câu hỏi, 3 seed, báo cáo cả seed tệ nhất.

### Lời đọc
Trước khi xem kết quả, tôi muốn cho thấy vì sao phép thử này công bằng. Chúng tôi đặt bốn chốt chặn.

*[Chỉ vào thẻ 1]*

Chốt thứ nhất: cạnh mới phải là mới thật. Có thể có người hỏi: liệu Kegg50k chỉ lấy mẫu thiếu, và các cạnh "mới" thực ra đã có từ trước? Chúng tôi kiểm tra và thấy Kegg50k chứa gần như toàn bộ cạnh KEGG cũ: 99.7 phần trăm cạnh bệnh–gen và 98.9 phần trăm cạnh thuốc–bệnh. Vậy một cạnh có trong KEGG hôm nay mà vắng trong Kegg50k gần như chắc chắn là cạnh được thêm sau.

*[Chỉ vào thẻ 2]*

Chốt thứ hai: không có lối tắt. Chúng tôi bỏ các cạnh suy ra được ngay, như dạng muối của một thuốc đã có chỉ định, hay thuốc có cùng tập đích với một thuốc đã có chỉ định.

*[Chỉ vào thẻ 3]*

Chốt thứ ba: cùng điều kiện. Mọi phương pháp dùng chung đồ thị train và chung tập ứng viên. Ví dụ, khi hỏi "thuốc này trị bệnh gì", mọi phương pháp đều xếp hạng trên đúng 1,873 bệnh. Đoán mò chỉ cho MRR khoảng 0.001 đến 0.004.

*[Chỉ vào thẻ 4]*

Chốt thứ tư: không chọn số đẹp. Tiêu chí thành công được ghi vào file kế hoạch trước khi chấm trên cạnh 2026. Khoảng tin cậy được tính theo node câu hỏi, chúng tôi chạy ba seed và báo cáo cả seed tệ nhất.

---

## Slide 29 — FL++ đơn lẻ: thắng KLaR rõ ràng, ngang các baseline mạnh nhất
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "FL++ đơn lẻ: thắng KLaR rõ ràng, ngang các baseline mạnh nhất".
- Bảng MRR (trung bình 3 seed, ứng viên đúng kiểu node):

  | Tập · chiều | FL++ | KLaR | Pop | nncopy | PPR | PPR-rw | FL++ − tốt nhất [CI95] |
  |---|---|---|---|---|---|---|---|
  | Thuốc → ?bệnh | 0.150 | 0.099 | 0.030 | 0.076 | 0.115 | 0.147 | +0.003 [−0.012, +0.017] |
  | Bệnh → ?thuốc | 0.067 | 0.038 | 0.036 | 0.051 | 0.045 | 0.055 | +0.012 [+0.001, +0.024] |
  | Bệnh → ?gen | 0.070 | 0.026 | 0.004 | 0.043 | 0.053 | 0.046 | +0.018 [+0.005, +0.030] |
  | Gen → ?bệnh | 0.201 | 0.074 | 0.060 | 0.174 | 0.150 | 0.184 | +0.017 [−0.002, +0.034] |

- Hàng tô màu (Bệnh → ?thuốc, Bệnh → ?gen): khoảng tin cậy không chứa 0. Thuốc–bệnh dùng tập sạch 1,103 cạnh.
- Ba thẻ dưới:
  - **So với KLaR:** thắng ở mọi tập, mọi chiều, mọi seed; CI95 đều trên 0.
  - **So với DWPC:** thắng cả 4 ô chính (+0.014 đến +0.091), khác với Hetionet.
  - **So với PPR-rw, nncopy:** chỉ thắng vững 2/4 ô; hai ô còn lại hoà.

### Lời đọc
Đầu tiên, ta xem FL++ khi đứng một mình.

*[Chỉ vào bảng]*

Bảng có bốn dòng, ứng với hai tập cạnh, mỗi tập hỏi theo hai chiều. Ví dụ dòng đầu là: cho một thuốc, đoán bệnh mà thuốc đó được thêm chỉ định.

*[Chỉ vào cột FL++ và KLaR]*

So với KLaR, FL++ thắng rõ ở mọi dòng. Ví dụ ở chiều gen sang bệnh, FL++ đạt 0.201, KLaR chỉ 0.074. FL++ thắng KLaR ở mọi tập, mọi chiều và mọi seed.

FL++ cũng thắng DWPC, phương pháp đếm đường đi, ở cả bốn ô. Điều này đáng chú ý, vì trên Hetionet ở case study bốn, chính DWPC đã thắng FL++.

*[Chỉ vào cột cuối]*

Nhưng tôi cần nói thật: so với baseline mạnh nhất trong từng dòng, thường là PPR-rw hoặc nncopy, FL++ chỉ thắng chắc chắn ở hai dòng tô màu, nơi khoảng tin cậy không chứa 0. Hai dòng còn lại là hoà.

Vì vậy, câu đúng không phải là "FL++ thắng mọi baseline". Câu đúng là: FL++ thắng KLaR và DWPC rõ ràng, và đứng ngang các baseline mạnh nhất.

---

## Slide 30 — Thêm FL++ vào bộ xếp hạng lai thì tăng; thêm KLaR thì không
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "Thêm FL++ vào bộ xếp hạng lai thì tăng; thêm KLaR thì không".
- Bảng MRR:

  | Chiều | FL++ | S1 | S1 + KLaR | S2 | S2 − S1 | S2 − (S1 + KLaR) |
  |---|---|---|---|---|---|---|
  | Thuốc → ?bệnh | 0.150 | 0.156 | 0.158 | 0.170 | +0.014 | +0.013 |
  | Bệnh → ?thuốc | 0.067 | 0.064 | 0.064 | 0.067 | +0.003 (hoà) | +0.003 (hoà) |
  | Bệnh → ?gen | 0.070 | 0.067 | 0.067 | 0.081 | +0.014 | +0.013 |
  | Gen → ?bệnh | 0.201 | 0.206 | 0.210 | 0.233 | +0.027 | +0.023 |

- Hàng tô màu: CI95 bootstrap theo node câu hỏi không chứa 0.
- Hai thẻ:
  - **S1 · không có FL++:** Pop, bậc, PPR, PPR-rw, 9 metapath DWPC, nncopy.
  - **S2 = S1 + FL++:** hồi quy logit có điều kiện, khớp trên valid+test Kegg50k, không bao giờ trên cạnh KEGG mới.
- Kết luận dưới: S2 tốt nhất ở 7/8 ô (gồm cả các tập phụ), tăng MRR khoảng 14–16% so với FL++ đơn lẻ. Tiêu chí đăng ký trước: C1 đạt 3/4 ô, C3 đạt, C2 chưa đạt chặt (2 rõ + 1 sát biên).

### Lời đọc
Nếu FL++ chỉ ngang các baseline mạnh, câu hỏi tiếp theo là: FL++ có mang thông tin gì mà các baseline đó không có không?

*[Chỉ vào thẻ S1 và S2]*

Để trả lời, chúng tôi dựng hai bộ xếp hạng lai. Bộ S1 gộp tất cả các baseline không học: độ phổ biến, bậc, PPR, chín metapath DWPC và nncopy. Bộ S2 giống hệt S1, chỉ thêm FL++. Cả hai được kết hợp bằng hồi quy logit, và trọng số được khớp trên dữ liệu Kegg50k cũ, không bao giờ trên cạnh KEGG mới.

*[Chỉ vào cột S2 − S1]*

Nếu FL++ chỉ lặp lại thông tin các baseline đã có, thì S2 sẽ không hơn S1. Thực tế, S2 hơn S1 ở ba trên bốn ô, và khoảng tin cậy không chứa 0. Ô còn lại là bệnh sang thuốc, ở đó hai bộ hoà.

*[Chỉ vào cột S1 + KLaR và cột cuối]*

Có thể có người hỏi: liệu chỉ cần thêm bất kỳ mô hình học nào là bộ lai đã tốt lên? Chúng tôi kiểm tra bằng cách thay FL++ bằng KLaR. Thêm KLaR vào S1 gần như không thay đổi gì, còn S2 vẫn hơn S1 cộng KLaR với mức gần như nguyên vẹn. Nghĩa là phần tăng thêm là tín hiệu riêng của FL++.

*[Chỉ vào kết luận dưới]*

Tính cả các tập phụ, S2 là tốt nhất ở bảy trên tám ô, và cao hơn FL++ đơn lẻ khoảng 14 đến 16 phần trăm.

---

## Slide 31 — Đối chiếu tiêu chí đăng ký trước: đạt G, C1, C3; C2 chưa đạt chặt
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "Đối chiếu tiêu chí đăng ký trước: đạt G, C1, C3; C2 chưa đạt chặt".
- Bảng 4 cột (Tiêu chí · Yêu cầu ghi trước khi chạy · Kết quả trên 4 ô chính · Kết luận):

  | Tiêu chí | Yêu cầu | Kết quả | Kết luận |
  |---|---|---|---|
  | G | Báo cáo FL++ − DWPC tốt nhất | FL++ thắng DWPC ở 4/4 ô (+0.014 đến +0.091) | Qua cổng |
  | C1 | S2 − S1 > 0, CI không chứa 0, ở ≥ 3/4 ô; không ô nào âm có ý nghĩa | 3/4 ô; ô bệnh → ?thuốc hoà: +0.003 [−0.003, +0.009] | Đạt |
  | C2 | S2 − max(mọi mô hình đơn, kể cả FL++) > 0 ở ≥ 3/4 ô | 2 ô rõ; bệnh → ?gen sát biên +0.010 [−0.0002, +0.021]; bệnh → ?thuốc hoà | Chưa đạt chặt |
  | C3 | Seed FL++ tệ nhất vẫn cho S2 − S1 > 0 ở các ô đạt C1 | +0.010, +0.012, +0.025 | Đạt |

- Chú thích: 4 ô chính là thuốc–bệnh sạch và bệnh–gen, mỗi tập 2 chiều; chạy thử 2-fold trên valid↔test Kegg50k (DEV) trước đó cho cùng hướng.
- Ba thẻ bằng chứng phụ:
  - **Trọng số trong bộ lai:** FL++ có trọng số lớn nhất, 0.8–1.6 sau chuẩn hoá; mọi đặc trưng khác ≤ 0.66.
  - **Đối chứng cùng bậc:** AUROC ghép cặp cùng decile bậc: FL++ là mô hình đơn tốt nhất ở 7/8 ô.
  - **Bộ lai tối giản:** chỉ FL++ + PPR-rw (2 đặc trưng) đã hơn FL++ đơn lẻ có ý nghĩa ở 4/8 ô.

### Lời đọc
Như đã nói, chúng tôi ghi bốn tiêu chí trước khi chạy trên cạnh 2026. Slide này đối chiếu từng tiêu chí.

*[Chỉ vào dòng G]*

Tiêu chí G là cổng đầu tiên: FL++ phải vượt được DWPC, chính baseline đã thắng FL++ trên Hetionet. FL++ thắng DWPC ở cả bốn ô, nên qua cổng.

*[Chỉ vào dòng C1]*

C1 là tiêu chí chính: bộ lai có FL++ phải hơn bộ lai không có FL++, ở ít nhất ba trên bốn ô. Kết quả đạt đúng ba trên bốn ô, ô còn lại hoà và không có ô nào âm. Vậy C1 đạt.

*[Chỉ vào dòng C2]*

C2 khắt khe hơn: bộ lai phải hơn cả mô hình đơn tốt nhất, kể cả FL++. Ở đây chỉ có hai ô rõ ràng. Ô bệnh sang gen sát biên: khoảng tin cậy chỉ chạm xuống âm 0.0002. Ô bệnh sang thuốc là hoà. Vì vậy chúng tôi phải nói thẳng là C2 chưa đạt theo đúng nghĩa chặt.

*[Chỉ vào dòng C3]*

C3 kiểm tra độ ổn định: ngay cả với seed FL++ tệ nhất, bộ lai vẫn phải tốt lên ở các ô đã đạt C1. Điều này đúng, nên C3 đạt.

*[Chỉ vào ba thẻ dưới]*

Ngoài ra có ba bằng chứng phụ cho thấy FL++ không chỉ đoán node phổ biến. Thứ nhất, trong bộ lai, FL++ có trọng số lớn nhất. Thứ hai, khi so cặp các node có cùng mức bậc, FL++ là mô hình đơn tốt nhất ở bảy trên tám ô. Thứ ba, chỉ cần ghép FL++ với PPR-rw đã hơn FL++ đơn lẻ ở bốn trên tám ô.

---

## Slide 32 — Hai cạnh thật KEGG thêm sau 2020 mà chỉ FL++ đưa lên đầu
**Thời lượng:** khoảng 1 phút 30

### Mô tả slide
- Tiêu đề: "Hai cạnh thật KEGG thêm sau 2020 mà chỉ FL++ đưa lên đầu".
- Hai thẻ ví dụ:
  - **Thuốc → bệnh · Hạng 1–2 · Gatifloxacin → viêm bờ mi:** trong 1,873 bệnh. PPR, DWPC, nncopy: hạng 250–312; KLaR: hạng 8. Năm 2018 thuốc nhỏ mắt này chỉ có chỉ định viêm kết mạc.
  - **Bệnh → thuốc · Hạng 1–2 · Viêm kết mạc do vi khuẩn → levofloxacin:** trong 4,670 thuốc. Baseline không học: hạng 114–124. Gợi ý đến từ gatifloxacin, cùng họ fluoroquinolone.
- Hộp cảnh báo dưới: rò rỉ theo thời gian qua đồng nghĩa gen NCBI 2026 (chứa mã bệnh thêm sau khi phát hiện, vd. CD151 "EBS7"), gắn cờ 45% cạnh bệnh → gen. Trên 563 cạnh sạch, bộ lai vẫn hơn S1 ở cả hai chiều, và FL++ hơn PPR 0.029 ở chiều bệnh → ?gen.

### Lời đọc
Để cụ thể hơn, đây là hai cạnh thật mà KEGG thêm vào sau năm 2020.

*[Chỉ vào thẻ trái]*

Ví dụ thứ nhất: thuốc kháng sinh gatifloxacin. Năm 2018, trong dữ liệu, thuốc nhỏ mắt này chỉ có chỉ định là viêm kết mạc. Về sau KEGG thêm chỉ định viêm bờ mi. Khi được hỏi "gatifloxacin trị bệnh gì", FL++ xếp viêm bờ mi ở hạng một đến hai, trong số 1,873 bệnh. PPR, DWPC và nncopy xếp nó ở khoảng hạng 250 đến 312. KLaR xếp hạng 8.

*[Chỉ vào thẻ phải]*

Ví dụ thứ hai theo chiều ngược lại: cho bệnh viêm kết mạc do vi khuẩn, đoán thuốc. FL++ xếp levofloxacin ở hạng một đến hai trong 4,670 thuốc, còn các baseline không học xếp nó quanh hạng 120. Gợi ý này có lẽ đến từ gatifloxacin, vì hai thuốc cùng họ fluoroquinolone.

Tôi cần nói rõ: đây là tái phát hiện, tức là đoán lại được những cạnh KEGG ghi thêm sau, không phải phát hiện sinh học mới.

*[Chỉ vào hộp cảnh báo]*

Hai ví dụ này đều thuộc phần thuốc–bệnh, nơi chúng tôi đã kiểm tra là hồ sơ text không làm lộ đáp án. Phần bệnh–gen thì có một vấn đề rò rỉ, tôi sẽ trình bày ở slide tiếp theo.

### Nếu bị hỏi
- Cách đọc thẻ 1: "FL++ xếp viêm bờ mi ở hạng 1–2" (khoảng hạng qua các seed).

---

## Slide 33 — Rò rỉ qua đồng nghĩa gen: kết luận vẫn đứng trên 563 cạnh sạch
**Thời lượng:** khoảng 2 phút

### Mô tả slide
- Tiêu đề: "Rò rỉ qua đồng nghĩa gen: kết luận vẫn đứng trên 563 cạnh sạch".
- Ba con số:
  - **45%** cạnh bệnh → gen bị gắn cờ (453/1,016). Kiểm tay 15 cạnh: cả 15 là mã bệnh thật.
  - **73%** ở tập năm ≥ 2019 (201/275). Bỏ đi thì chỉ còn 74 cạnh.
  - **0** cạnh thuốc → bệnh bị ảnh hưởng (0/1,103): hồ sơ thuốc chỉ có tên.
- Thẻ **Cơ chế:** hồ sơ gen lấy từ NCBI bản 2026. Gen được công bố là gây một thể bệnh thường được gắn thêm đồng nghĩa là mã bệnh đó: CD151 "EBS7", FTH1 "NBIA9", KIF1C "SPG58". Rò rỉ giúp mọi phương pháp dùng text như nhau (cạnh bị gắn cờ: nncopy 0.230, FL++ 0.227).
- Bảng kết quả trên phần bệnh–gen sạch:

  | Bệnh–gen sạch | FL++ | Baseline tốt nhất | S2 | S2 − S1 [CI95] | FL++ − baseline [CI95] |
  |---|---|---|---|---|---|
  | bệnh → ?gen | 0.078 | PPR 0.049 | 0.084 | +0.018 [+0.011, +0.026] | +0.029 [+0.010, +0.049] |
  | gen → ?bệnh | 0.180 | PPR-rw 0.179 | 0.198 | +0.023 [+0.012, +0.034] | +0.000 [−0.023, +0.025] |

- Kết luận: trên phần sạch, FL++ vẫn làm bộ lai tốt lên ở cả hai chiều, và đoán gen tốt hơn PPR rõ rệt. Số bệnh–gen trong bài báo nên lấy từ 563 cạnh này.

### Lời đọc
Trong quá trình kiểm tra, chúng tôi phát hiện một dạng rò rỉ theo thời gian ở phần bệnh–gen.

*[Chỉ vào thẻ Cơ chế]*

Cơ chế như sau. Hồ sơ text của gen được lấy từ NCBI bản năm 2026. Khi một gen được công bố là gây ra một thể bệnh, NCBI thường thêm mã của thể bệnh đó vào danh sách tên đồng nghĩa của gen. Ví dụ gen CD151 có thêm đồng nghĩa "EBS7", là mã của một thể bệnh bọng nước thượng bì. Như vậy, text của gen đã "biết trước" đáp án.

*[Chỉ vào ba con số]*

Bộ dò của chúng tôi gắn cờ 45 phần trăm số cạnh bệnh–gen. Chúng tôi kiểm tay 15 cạnh, và cả 15 đều đúng là mã bệnh thật. Ở tập cạnh có bài báo từ 2019 trở đi, tỷ lệ còn cao hơn, 73 phần trăm. Ngược lại, phần thuốc–bệnh hoàn toàn không bị ảnh hưởng, vì hồ sơ thuốc chỉ có tên.

Một điểm quan trọng: rò rỉ này giúp mọi phương pháp dùng text như nhau. Trên các cạnh bị gắn cờ, nncopy đạt 0.230 và FL++ đạt 0.227, gần như bằng nhau.

*[Chỉ vào bảng]*

Vì vậy chúng tôi tính lại trên 563 cạnh sạch. Kết luận vẫn đứng vững. Bộ lai có FL++ vẫn hơn bộ lai không có FL++ ở cả hai chiều, khoảng tin cậy không chứa 0. Ở chiều đoán gen cho một bệnh, FL++ đơn lẻ còn hơn PPR 0.029, cũng có ý nghĩa thống kê. Ở chiều ngược lại, FL++ hoà với PPR-rw.

*[Chỉ vào kết luận]*

Do đó, các con số bệnh–gen trong bài báo nên lấy từ phần sạch này.

---

## Slide 34 — Nên phát biểu kết quả 3A thế nào, và giới hạn của nó
**Thời lượng:** khoảng 1 phút 45

### Mô tả slide
- Tiêu đề: "Nên phát biểu kết quả 3A thế nào, và giới hạn của nó".
- Khối **Nên viết:** "FL++ mang tín hiệu mà phương pháp đồ thị (PPR, DWPC), phương pháp theo tên (nncopy) và KLaR không có: thêm FL++ vào bộ xếp hạng đồ thị + text giúp tái phát hiện tốt hơn các cạnh KEGG ghi thêm sau snapshot; thêm KLaR thì không."
- Khối **Không nên viết:**
  - "FL++ thắng mọi baseline": sai, FL++ đơn lẻ chỉ hoà PPR-rw và nncopy ở 2/4 ô chính.
  - "FL++ phát hiện sinh học mới": đây là tái phát hiện, nhiều cạnh là KEGG bắt kịp chỉ định đã có trên nhãn thuốc.
- Khối **Giới hạn** (4 thẻ):
  - **Mức tăng nhỏ:** +0.01 đến +0.03 MRR, dù ổn định qua seed và có ý nghĩa thống kê.
  - **Bệnh → ?thuốc:** bộ lai không cải thiện được trên tập sạch (S2 = FL++).
  - **"Khoa học mới" còn yếu:** tập năm ≥ 2019: MRR đoán gen 0.018; chỉ 74 cạnh sạch.
  - **Tái lập:** code train đã sửa sau checkpoint 28/11, cần lưu checkpoint cùng bài báo.

### Lời đọc
Slide cuối của phần case study nói về cách phát biểu kết quả cho đúng.

*[Chỉ vào khối Nên viết]*

Câu chúng tôi đề xuất dùng là: FL++ mang tín hiệu mà các phương pháp đồ thị, phương pháp theo tên và KLaR không có. Thêm FL++ vào bộ xếp hạng giúp tái phát hiện tốt hơn các cạnh KEGG ghi thêm sau, còn thêm KLaR thì không. Đây là điều đã được kiểm chứng qua tiêu chí C1, C3 và phép đối chứng với KLaR.

*[Chỉ vào khối Không nên viết]*

Có hai câu chúng tôi tránh. Không nói "FL++ thắng mọi baseline", vì khi đứng một mình FL++ chỉ hoà PPR-rw và nncopy ở hai trên bốn ô. Cũng không nói "FL++ phát hiện sinh học mới", vì đây là tái phát hiện: nhiều cạnh chỉ là KEGG cập nhật theo chỉ định đã có trên nhãn thuốc.

*[Chỉ vào bốn thẻ Giới hạn]*

Cuối cùng là bốn giới hạn. Một, mức tăng nhỏ, chỉ từ 0.01 đến 0.03 MRR, dù ổn định và có ý nghĩa thống kê. Hai, ở chiều bệnh sang thuốc, bộ lai không cải thiện được so với FL++. Ba, nếu xét riêng các kết quả thực sự mới từ 2019 trở đi, tín hiệu còn yếu: MRR đoán gen chỉ 0.018, và chỉ còn 74 cạnh sạch. Bốn, về tái lập: code huấn luyện đã được sửa sau khi lưu checkpoint, nên cần lưu checkpoint đi kèm bài báo.

**Câu chuyển sang Kết luận:**
Từ sáu case study, chỉ case study 3A giữ được kết luận, và chúng tôi đã cố gắng phát biểu nó đúng mức. Slide cuối tóm tắt những gì đã đứng vững và những gì cần nói rõ.
