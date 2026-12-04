# Đoán trước điều KEGG sẽ ghi thêm: case study 3A, giải thích từ số không

Báo cáo này dành cho người **không có nền tảng y sinh hay học máy**. Nó kể lại case study 3A: chúng tôi đã thử gì,
vì sao thử như vậy, kết quả ra sao, và chỗ nào chưa ổn. Bản kỹ thuật đầy đủ nằm ở
`case-study/kegg50k/out_A4/A4_ket_qua.md`.

Tóm tắt một câu: **khi chỉ đứng một mình, FL++ ngang ngửa một mẹo "đi dạo trên bản đồ" không cần học. Nhưng khi
đưa FL++ vào một "hội đồng" cùng các mẹo đó, hội đồng đoán tốt hơn hẳn, và tốt hơn mọi thành viên đứng riêng ở
phần lớn các câu hỏi.** Điều đó cho thấy FL++ biết những điều mà các mẹo kia không biết. Báo cáo cũng nói rõ một
cái bẫy dữ liệu mà chúng tôi phát hiện giữa chừng, và kết luận còn đứng được đến đâu sau khi tránh nó.

---

## 1. Ba khái niệm là đủ

**KEGG** là một thư viện tri thức sinh học do một nhóm ở Nhật Bản biên soạn và cập nhật liên tục. Hãy hình dung nó
như một bản đồ: mỗi **điểm** (node) là một thuốc, một bệnh, một gene, một con đường sinh hoá…, và mỗi **đường nối**
(cạnh) là một quan hệ đã được kiểm chứng. Case study này dùng hai loại cạnh:

- **thuốc → bệnh**: "thuốc này được dùng để chữa bệnh kia" (chỉ định điều trị);
- **bệnh → gene**: "khi gene này bị hỏng, người ta mắc bệnh kia".

**Kegg50k** là một bản chụp của bản đồ đó vào khoảng **năm 2018**: 16.201 điểm và hơn 57.000 đường nối dùng để
huấn luyện.

**FL++** là mô hình của chúng tôi. Nó học từ hai nguồn: **hình dạng bản đồ** (ai nối với ai) và **phần chữ mô tả mỗi
điểm** (tên thuốc, tên bệnh, mô tả gene).

---

## 2. Bài thi: đoán điều tương lai sẽ ghi

Cách kiểm tra công bằng nhất cho một mô hình dự đoán là bắt nó **đoán tương lai**. Chúng tôi lấy KEGG bản hôm nay
(2026), so với bản chụp 2018, rồi giữ lại những đường nối **mới được thêm sau 2020**. Đó là đề thi:

- **1.103** cạnh thuốc→bệnh mới. Đây là bản "sạch": đã bỏ các ca quá dễ, ví dụ một dạng muối khác của cùng thuốc
  đã có sẵn chỉ định đó;
- **1.016** cạnh bệnh→gene mới.

Mô hình chỉ được nhìn bản đồ 2018. Mỗi câu hỏi có dạng:

> "Cho thuốc gatifloxacin. Trong 1.873 bệnh, hãy xếp hạng bệnh nào nó có khả năng chữa nhất."

Chấm điểm bằng **MRR**. Nếu đáp án đúng đứng hạng 1 thì được 1 điểm, hạng 2 được 1/2, hạng 10 được 1/10, hạng 100
được 1/100. Sau đó lấy trung bình trên mọi câu hỏi. Thang điểm này thưởng rất nặng cho việc đưa đáp án lên **đầu**
danh sách, giống như người dùng thật chỉ có tiền thử vài ứng viên đầu tiên.

Để có mốc so sánh: **đoán mò** với 1.873 bệnh chỉ được khoảng **0,004**.

---

## 3. Các thí sinh

| Thí sinh | Cách làm, nói nôm na |
|---|---|
| **FL++** | Mô hình đã học: kết hợp hình dạng bản đồ với nghĩa của chữ |
| **KLaR** | Một mô hình đã học khác, cũng dùng bản đồ + chữ (đối thủ chính trong bài báo) |
| **Phổ biến** | Luôn đoán những bệnh được chữa bởi nhiều thuốc nhất |
| **Đi dạo (PPR)** | Thả một người đi lang thang ngẫu nhiên trên bản đồ, xuất phát từ thuốc được hỏi; bệnh nào hay được ghé thì xếp cao |
| **Bắt chước tên (nncopy)** | Tìm 10 thuốc có tên/mô tả giống nhất, rồi mượn các bệnh mà chúng chữa |
| **Đếm đường đi (DWPC)** | Đếm các "lối tắt" có nghĩa, ví dụ *thuốc A → gene đích ← thuốc B → bệnh B chữa* ("hai thuốc cùng đích thì có thể chữa cùng bệnh") |

Ba mẹo cuối **không học gì cả**; chúng chỉ là quy tắc. Nếu một mô hình phức tạp không thắng nổi chúng, thì không có
lý do gì để dùng mô hình đó.

---

## 4. Vấn đề trước khi cải thiện

Ở vòng trước, FL++ thắng KLaR và mẹo "phổ biến" rất rõ. Nhưng trước mẹo **đi dạo** thì nó chỉ **hoà**. Ví dụ ở câu
hỏi "thuốc → bệnh nào?", FL++ đạt 0,150, còn đi dạo đạt 0,147: chênh lệch nhỏ đến mức có thể chỉ là may rủi.

Câu hỏi đặt ra: **FL++ có biết gì mà mẹo đi dạo không biết không**, hay nó chỉ là một cách đắt tiền để làm điều mẹo
đi dạo đã làm?

---

## 5. Ý tưởng: lập một hội đồng

Hãy nghĩ đến một hội đồng tuyển dụng. Một người xem bằng cấp, một người xem kinh nghiệm, một người phỏng vấn. Mỗi
người nhìn một khía cạnh, và hội đồng ra quyết định bằng cách **cân nhắc ý kiến của từng người theo mức đáng tin**.

Chúng tôi làm đúng như vậy. Với mỗi cặp (thuốc được hỏi, bệnh ứng viên), mỗi "thành viên" cho một con số: phổ biến,
đi dạo, 9 kiểu đếm đường đi, bắt chước tên, và FL++. Một công thức đơn giản (hồi quy logistic) **học xem nên tin mỗi
thành viên bao nhiêu**, rồi cộng các ý kiến lại thành một điểm duy nhất.

Ba hội đồng được lập để so sánh:

| Hội đồng | Thành viên |
|---|---|
| **S1** | mọi mẹo rẻ tiền, **không có FL++** |
| **S2** | S1 **+ FL++** |
| **S1 + KLaR** | S1 + KLaR, ngồi vào đúng chiếc ghế của FL++ |

Logic rất đơn giản:

- Nếu **S2 tốt hơn S1**, thì FL++ mang đến thông tin mà cả hội đồng không có.
- Nếu S1 + KLaR **không** tốt hơn S1, thì phần tăng đó không phải do "cứ thêm một mô hình học nào cũng được", mà là
  **của riêng FL++**.

---

## 6. Luật chơi để không tự lừa mình

1. **Ghi luật trước khi thi.** Tiêu chí thắng thua được viết ra (`case-study/kegg50k/PLAN_A4.md`) trước khi chạy.
   Mọi thay đổi sau đó đều được ghi vào nhật ký.
2. **Hội đồng học từ đề cũ, không nhìn đề thật.** Mức tin cho từng thành viên được học từ các cạnh của chính bản chụp
   2018, những cạnh được để riêng ra và không dùng để huấn luyện FL++. Đề thi thật (cạnh sau 2020) được niêm phong và
   chỉ mở một lần để chấm.
3. **Diễn tập trước.** Trước khi mở đề thật, chúng tôi chạy một vòng thử nội bộ trên dữ liệu 2018. Vòng thử cho cùng
   hướng kết quả, nên giữ nguyên thiết kế.
4. **Lặp lại 3 lần.** FL++ được huấn luyện với 3 hạt giống ngẫu nhiên khác nhau. Kết quả phải đứng được với cả lần
   tệ nhất.
5. **Kiểm tra độ chắc chắn.** Mỗi chênh lệch đi kèm khoảng tin cậy 95%. Nếu khoảng này không chứa 0, ta khá chắc chênh
   lệch không phải do may rủi.

---

## 7. Kết quả

### Thêm FL++ vào hội đồng làm hội đồng mạnh lên

| Câu hỏi | Đoán mò | Mẹo rẻ tốt nhất | FL++ một mình | Hội đồng không FL++ (S1) | **Hội đồng có FL++ (S2)** |
|---|---|---|---|---|---|
| thuốc → bệnh nào? | ≈ 0,004 | 0,147 (đi dạo) | 0,150 | 0,156 | **0,170** |
| bệnh → thuốc nào? | ≈ 0,002 | 0,055 (đi dạo) | 0,067 | 0,064 | 0,067 |
| bệnh → gene nào? \* | ≈ 0,001 | 0,049 (đi dạo) | 0,078 | 0,066 | **0,084** |
| gene → bệnh nào? \* | ≈ 0,004 | 0,179 (đi dạo) | 0,180 | 0,175 | **0,198** |

\* Phần bệnh–gene "sạch" (563 cạnh). Lý do bỏ bớt cạnh được giải thích ở mục 8.

Đọc bảng như sau:

- Ở 3/4 câu hỏi, hội đồng có FL++ là **thí sinh tốt nhất**. So với FL++ đứng một mình, điểm tăng khoảng 8–14%.
  Phép thử so hội đồng có FL++ với hội đồng không có FL++ cho chênh lệch dương, chắc chắn về mặt thống kê, ở các câu
  hỏi thuốc→bệnh, bệnh→gene và gene→bệnh.
- Ở câu "bệnh → thuốc nào?", hội đồng **không cải thiện** được gì so với FL++.
- Khi FL++ đứng một mình, nó thắng mẹo đi dạo rõ ràng ở câu "bệnh → gene nào?" (0,078 so với 0,049). Ở hai câu thuốc→bệnh
  và gene→bệnh thì chỉ hoà.
- **Đối chứng KLaR:** đặt KLaR vào ghế của FL++ thì hội đồng gần như không đổi (chênh lệch tối đa 0,003, không có ý nghĩa).
  Vậy phần tăng là **của riêng FL++**, không phải hiệu ứng "thêm mô hình nào cũng tăng".
- **Hội đồng tin FL++ nhất.** Trong vòng diễn tập, mức tin dành cho FL++ cao gấp khoảng 2 đến 4 lần thành viên được tin
  thứ hai.
- **Đếm đường đi (DWPC)** từng đánh bại FL++ ở một case study khác trên bản đồ Hetionet. Trên bản đồ KEGG này nó yếu
  hơn FL++ ở cả 4 câu hỏi.

### Hai ví dụ cụ thể

Cả hai đều là cạnh **thật** mà KEGG đã thêm sau 2020. Chúng là "tái phát hiện", không phải phát hiện mới.

**Gatifloxacin → viêm bờ mi.** Gatifloxacin là một kháng sinh. Trong bản đồ 2018, nó chỉ có đúng **một** chỉ định:
viêm kết mạc do vi khuẩn (nhiễm trùng mắt). Viêm bờ mi là nhiễm trùng mí mắt, và năm 2018 chỉ có một loại thuốc mỡ
kháng sinh được ghi là chữa nó. Trên bản đồ gần như không có lối nào nối hai điểm này, nên mẹo đi dạo, đếm đường đi
và bắt chước tên đều xếp viêm bờ mi ở khoảng **hạng 250–312**. FL++ xếp nó ở **hạng 1–2** (trong 1.873 bệnh). Cách
giải thích hợp lý: FL++ hiểu rằng "một kháng sinh nhỏ mắt" có khả năng dùng cho "một nhiễm trùng khác ở mắt". KLaR
cũng xếp khá cao (hạng 8), nên đây là sức mạnh chung của các mô hình biết đọc chữ, không riêng FL++.

**Viêm kết mạc do vi khuẩn → levofloxacin.** Năm 2018, levofloxacin chỉ được ghi là chữa các nhiễm trùng toàn thân
(đường tiết niệu, bệnh than, dịch hạch). Viêm kết mạc thì được chữa bởi gatifloxacin, một "người anh em" cùng họ
kháng sinh với levofloxacin. Các mẹo rẻ tiền xếp levofloxacin khoảng **hạng 114–124**. FL++ xếp nó **hạng 1–2** trong
4.670 thuốc.

---

## 8. Cái bẫy phát hiện giữa chừng: gợi ý in sẵn trong tên gene

Khi tìm ví dụ cho báo cáo này, chúng tôi gặp một điều đáng ngờ. Gene **CD151** được đoán trúng là gây bệnh
*epidermolysis bullosa simplex*, nhưng trong danh sách **tên gọi khác** của gene này có sẵn chữ **"EBS7"**, nghĩa là
"*epidermolysis bullosa simplex* thể 7".

Chuyện là thế này. Khi giới khoa học phát hiện một gene gây ra một thể bệnh, gene thường được đặt thêm một tên gọi
khác chính là mã của thể bệnh đó. Phần chữ mô tả gene mà chúng tôi dùng được tải về **năm 2026**, nên nó đã chứa
những tên gọi được đặt **sau** khi phát hiện. Giống như đề thi "đoán ai sẽ đỗ" mà phiếu tên của thí sinh lại ghi sẵn
"đã đỗ khoá 7": đây là **rò rỉ đáp án từ tương lai**.

Chúng tôi viết một bộ dò tự động. Kiểm tra tay 15 trường hợp lấy ngẫu nhiên thì cả 15 đều đúng là mã bệnh. Kết quả:

- **Phần thuốc→bệnh sạch.** Mô tả thuốc chỉ có tên thuốc, và không cặp nào có chữ của bên này lộ sang bên kia.
- **Phần bệnh→gene bị ảnh hưởng nặng: 45%** số cạnh mới có gene mang sẵn mã bệnh trong tên gọi khác. Ở các cạnh mới
  nhất (công bố từ 2019) con số này là 73%.

Rò rỉ này giúp **mọi** thí sinh biết đọc chữ, không riêng FL++. Trên các cạnh bị rò rỉ, mẹo "bắt chước tên" ngang
FL++. Vì vậy bảng ở mục 7 dùng **phần sạch** (563 cạnh) cho bệnh–gene. Trên phần sạch:

- **Vẫn đứng:** thêm FL++ vào hội đồng vẫn làm hội đồng tốt hơn ở cả hai chiều, và FL++ một mình vẫn thắng mẹo đi dạo
  ở câu "bệnh → gene nào?".
- **Yếu đi:** ở câu "gene → bệnh nào?", trên toàn bộ dữ liệu hội đồng thắng mọi thí sinh khá rõ. Trên phần sạch,
  hội đồng chỉ còn hơn mẹo đi dạo một chút (0,198 so với 0,179), và chênh lệch này nằm sát ranh giới may rủi.

---

## 9. Những gì chưa đạt, nói thẳng

- **Tiêu chí khó nhất chưa đạt trọn vẹn.** Luật ghi trước đòi hội đồng thắng **mọi** thí sinh đứng riêng ở ít nhất 3/4
  câu hỏi. Kết quả thực tế là 2 câu thắng rõ, 1 câu sát ranh giới, 1 câu hoà.
- **Mức tăng tuyệt đối nhỏ:** +0,01 đến +0,03 điểm MRR. Kết quả ổn định qua cả 3 lần huấn luyện, nhưng không phải
  bước nhảy vọt.
- **Câu "bệnh → thuốc nào?" không cải thiện.**
- **Các cạnh mới nhất (từ 2019) vẫn khó.** Sau khi bỏ phần rò rỉ, chỉ còn 74 cạnh, quá ít để kết luận.
- Chỉ thử với một bộ đọc chữ (PubMedBERT) và một bản đồ (KEGG).

---

## 10. Vậy điều này có nghĩa gì

Trước đây câu chuyện là "FL++ thắng mọi baseline", và câu đó **không đúng** trên đề thi tương lai này. Câu chuyện mới,
có bằng chứng, là:

> **FL++ nắm được những thông tin mà các phương pháp dựa trên hình dạng bản đồ và trên tên gọi không nắm được. Đưa nó
> vào cùng các phương pháp đó giúp đoán đúng hơn những quan hệ thuốc–bệnh và bệnh–gene mà KEGG ghi thêm về sau. Một
> mô hình đối thủ (KLaR) đặt vào cùng vị trí thì không làm được điều này.**

Đây là một kết luận khiêm tốn hơn, nhưng trung thực, và chịu được các phép kiểm tra đã đặt ra trước.

**Bước tiếp theo đề xuất:**

1. Dựng lại phần mô tả gene, bỏ các tên gọi dạng mã bệnh, rồi chấm lại toàn bộ để có số sạch cho cả 1.016 cạnh.
2. Sửa một lỗi dữ liệu đã biết trong Kegg50k (1.398 cạnh thuốc→gene trỏ sai gene vì mã bị cắt mất chữ số cuối), rồi
   huấn luyện lại FL++.

---

## Phụ lục: thuật ngữ

| Thuật ngữ | Nghĩa trong báo cáo này |
|---|---|
| Cạnh / đường nối | Một quan hệ đã biết giữa hai điểm, ví dụ "thuốc X chữa bệnh Y" |
| MRR | Điểm xếp hạng: hạng 1 = 1 điểm, hạng 2 = 1/2, hạng 10 = 1/10…, rồi lấy trung bình |
| Khoảng tin cậy 95% | Khoảng mà chênh lệch thật nhiều khả năng nằm trong; không chứa 0 thì coi là "chắc chắn có chênh" |
| Hạt giống (seed) | Con số khởi tạo ngẫu nhiên khi huấn luyện; đổi hạt giống để xem kết quả có ổn định không |
| Rò rỉ (leak) | Khi dữ liệu đầu vào vô tình chứa sẵn đáp án, khiến mô hình trông giỏi hơn thực tế |
| PPR / đi dạo | Personalized PageRank: điểm của một node = xác suất một người đi ngẫu nhiên từ node hỏi ghé qua nó |
| DWPC | Đếm các lối đi có nghĩa giữa hai điểm, giảm trọng số cho các điểm quá đông kết nối |
