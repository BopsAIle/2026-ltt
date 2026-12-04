# Hạ một gene xuống: case study #4, giải thích từ số không

Báo cáo này giải thích case study #4 cho người **không có nền tảng y sinh**. Nó được viết quanh
những ví dụ mà FL++ làm tốt, vì đó là cách nhanh nhất để hiểu mô hình đang làm gì và tại sao có
người cần nó. Phần 6 nói thẳng những chỗ nó thua, vì không có phần đó thì các con số ở phần 5 sẽ
bị đọc sai.

Một câu tóm lại trước khi vào chi tiết: **FL++ bỏ xa mọi quy tắc rẻ tiền — thắng từ 1,5 đến 4 lần
tuỳ thước đo — nhưng thua một bộ đếm đường đi không cần học, và trên bộ đáp án lấy từ y văn thì nó
không còn hơn gì.** Cả hai tiêu chí đã đăng ký trước đều không đạt.

---

## 1. Năm phút sinh học, đủ để đọc hết báo cáo

**Gene** là một công thức nấu ăn trong sách công thức của tế bào. Mọi người đều có cùng bộ khoảng
20.000 công thức; chúng không đổi trong suốt đời bạn.

**Biểu hiện gene** (*gene expression*) là *hiện tại nhà bếp đang nấu món đó bao nhiêu phần*. Cùng
một công thức, tế bào gan nấu nhiều, tế bào da nấu ít, và cùng một tế bào thì nấu nhiều hay ít tuỳ
hoàn cảnh. Đo được bằng cách đếm số "phiếu gọi món" (phân tử RNA) đang nằm trên bàn.

**Tăng biểu hiện / giảm biểu hiện** (*up- / down-regulation*) là chuyện một hoá chất làm nhà bếp
nấu món đó **nhiều hơn** hay **ít hơn**. Hoá chất không sửa công thức, nó chỉ đổi số lượng.

Vì sao điều này đáng tiền: rất nhiều bệnh **không** do công thức bị hỏng, mà do **nấu sai số
lượng**. Viêm mạn tính là khi tế bào nấu quá nhiều các tín hiệu gọi bạch cầu. Một số ung thư là khi
tế bào nấu quá nhiều protein thúc đẩy phân chia. Trong những trường hợp đó, hướng điều trị là: tìm
hoá chất kéo con số ấy xuống.

Đó chính là bài toán của case study này, và nó là một ý tưởng cũ, đã có tên: **đảo ngược chữ ký
biểu hiện**. Nếu bệnh làm gene X tăng, hãy tìm chất làm gene X giảm.

**Câu hỏi của người dùng, nguyên văn:**

> "Trong bệnh tôi nghiên cứu, gene X bị nấu quá nhiều. Tôi có khoảng 1.500 hoá chất sẵn trên kệ.
> Tôi chỉ đủ tiền thử 20 cái. Nên thử 20 cái nào?"

Ba nhóm người thật hỏi câu này: phòng thí nghiệm cần chọn một hoá chất công cụ để can thiệp vào
một gene; nhóm độc chất học hỏi "hoá chất nào ảnh hưởng tới gene này"; và nhóm tái định vị thuốc ở
bước sàng lọc sớm.

---

## 2. Dữ liệu: một bảng mà 99,2% là trống

Hình dung một bảng tính khổng lồ:

- **703 dòng** = hợp chất (thuốc đã phê duyệt + hợp chất thực nghiệm)
- **3.247 cột** = gene
- ô (i, j) được tô nếu "hợp chất i làm **tăng** biểu hiện gene j"

Thực tế chỉ có **18.756 ô được tô** trong hơn 2,28 triệu ô → **99,2% bảng trống**. Trung bình một
gene chỉ có 5,8 hợp chất đã biết. Bảng cho chiều "làm **giảm**" cũng tương tự: 734 × 2.880, với
21.102 ô được tô.

**Những ô đã tô đến từ đâu.** Một robot cho tế bào vào khoảng 1.500 giếng nhựa, nhỏ vào mỗi giếng
một hợp chất, rồi vài giờ sau đo RNA của toàn bộ gene và ghi lại gene nào nhảy lên, gene nào tụt
xuống. Đó là dự án LINCS. Cách làm này **máy móc và không thiên vị** — robot không có ý kiến gì về
gene nào thú vị — nhưng **nhiễu**: tế bào trong đĩa nhựa không phải cơ thể người, và một lần đo có
thể trúng hoặc trượt.

**Bài toán, nói theo ngôn ngữ ngoài ngành, đúng là bài toán gợi ý kiểu Netflix:**

| Netflix | Ở đây |
|---|---|
| người dùng | gene |
| phim | hợp chất |
| "đã xem và thích" | ô đã được tô |
| ô trống cần đoán | hợp chất có thể tác động nhưng chưa ai thử |
| danh sách gợi ý | 20 hợp chất đáng thử nhất |

Khác biệt duy nhất: ở Netflix đoán sai thì người dùng bỏ qua một phim; ở đây đoán sai thì một phòng
thí nghiệm mất vài tuần và vài nghìn đô.

---

### 2.1 FL++ đọc những chữ nào, và vì sao hợp chất gần như không có chữ

Mô hình có **hai** đầu vào, và cần phân biệt rõ vì toàn bộ phần sau phụ thuộc vào điều này.

**(1) name-text** — mô tả thực thể, lấy từ cơ sở dữ liệu bên ngoài, **tuyệt đối không dùng cạnh đồ
thị**. Gene lấy từ NCBI gene_info; hợp chất lấy từ `nodes.tsv` của Hetionet.

| Loại node | Độ dài (trung vị) | Nội dung |
|---|---|---|
| Gene (18.270) | **235 ký tự** | ký hiệu, tên đầy đủ, synonym, họ gene, họ protein |
| **Hợp chất (1.524)** | **22 ký tự** | **chỉ cái tên, ở 100% node** |
| Bệnh (136) | 233 ký tự | synonym, bệnh cha/con |

Toàn văn hồ sơ của rosuvastatin là: `Compound: Rosuvastatin.` Còn của CCL2: *"Gene: CCL2 (C-C motif
chemokine ligand 2). Synonyms: GDCF-2, HC11, MCAF, MCP-1… Gene family: Chemokine ligands. Protein
family: Intercrine beta (chemokine CC) family."*

**Vì sao chênh lệch đến thế — và đây là điểm quan trọng: đó là lựa chọn có chủ ý, không phải thiếu
sót.** Dự án **đã** có mô tả thuốc từ DrugBank (lớp dược lý, cơ chế, đích tác dụng) nhưng kiểm toán
thấy trường `TARGET` **lộ nguyên văn 40% số cạnh valid/test**, nên toàn bộ nhóm trường đó bị xếp vào
danh sách CẤM, và thuốc chỉ được giữ lại cái tên. Nói cách khác, dự án đã đánh đổi thông tin để lấy
tính liêm chính của phép đo. Khi đọc mọi con số về text ở phần 5, phải nhớ điều này.

**(2) graph-text** — chính đồ thị được viết lại thành câu. Rosuvastatin nhận được:

> `Compound. downregulates: PCNA, CDC20, MYC, HDAC2, RELB… (20 gene)`
> `Compound. binds: CYP3A4, ALB, CYP2C9… (14)` · `Compound. treats: coronary artery disease,
> atherosclerosis.` · `Compound. resembles: Fluvastatin.`

Mỗi dòng chỉ kể 5 hàng xóm có bậc cao nhất, kèm tổng số trong ngoặc. Bảng này được dựng **chỉ từ tập
train**; khi huấn luyện còn dùng thêm ba bản "out-of-fold" (mỗi bản bỏ 1/3 cạnh train) để mô hình
không học được lối tắt *"tên hàng xóm có trong text → có cạnh"*.

**Đã kiểm rò rỉ, và sạch:** tên gene của các cặp **test** chỉ xuất hiện trong graph-text của hợp
chất ở **0,1%** trường hợp (trùng ngẫu nhiên), so với 14,9% với các cặp train. Với ví dụ trưng bày ở
phần 5.4, `'CCL2'` không hề có trong text của Rosuvastatin và ngược lại.

Hệ quả cần ghi nhớ: ở **phía câu hỏi** (gene) mô hình có mô tả thật từ NCBI; ở **phía đáp án** (hợp
chất) nó chỉ có cái tên cộng với đồ thị-viết-thành-câu. Nên mọi "tri thức về thuốc" mà mô hình có
đều là đồ thị được đóng gói lại, chứ không phải kiến thức dược lý bên ngoài.

## 3. Luật chơi và cách tính điểm

**Số ứng viên mỗi câu hỏi:** trung vị khoảng **1.517–1.519** hợp chất.

**Tỉ lệ nền — mốc "bốc bừa".** Tính trên đúng giao thức đã chạy (ứng viên = **cả 1.524 hợp chất**,
đáp án = các ô bị che trong tập test):

| | Số đáp án đúng / gene | Tỉ lệ nền | Bốc bừa phải thử |
|---|---|---|---|
| Khoá LINCS, CdG | 2,05 | **0,14%** | ~731 hợp chất |
| Khoá LINCS, CuG | 1,76 | **0,12%** | ~855 |
| Khoá y văn, CdG | 4,15 | **0,27%** | ~366 |
| Khoá y văn, CuG | 3,95 | **0,26%** | ~385 |

**Bốn thước đo, dịch sang tiếng Việt thường:**

| Thước đo | Nghĩa thực tế |
|---|---|
| **Trung vị hạng của lần trúng đầu tiên** | "Phải thử bao nhiêu ống nghiệm trước khi gặp cái đúng đầu tiên?" Đây là con số dễ hiểu nhất. |
| **P@10** | Trong 10 gợi ý đầu, trung bình có bao nhiêu cái đúng. P@10 = 0,09 nghĩa là 0,9 cái đúng trong 10 lượt thử. |
| **MRR** | Nghịch đảo hạng của đáp án đầu tiên, lấy trung bình. Hạng 1 → 1,0; hạng 10 → 0,1; hạng 100 → 0,01. Một con số gộp, thiên về việc đáp án có nằm ở ngay đầu danh sách hay không. |
| **AUROC khớp bậc** | Bốc một cặp đúng và một cặp **sai nhưng có cùng độ phổ biến**, hỏi mô hình cái nào đúng. 0,5 = đoán bừa. Thước đo này tồn tại để trả lời đúng một câu buộc tội: *"mô hình của anh chỉ học được rằng vài thuốc nổi tiếng động vào mọi thứ."* |

---

## 4. Các đối thủ, giải thích không dùng thuật ngữ

Điều quan trọng nhất trong case study này là **đối thủ không phải mô hình khác, mà là những quy tắc
vài dòng code**. Bài học của ba case study trước là: nếu không đặt chúng vào bảng, kết luận sẽ sai.

| Đối thủ | Nó làm gì, nói thật đơn giản | Có cần học không |
|---|---|---|
| **Pop** | "Cứ đoán những hợp chất xuất hiện nhiều nhất trong dữ liệu." | không |
| **nncopy** | "Tìm 10 gene có mô tả giống gene của bạn nhất, rồi sao chép đáp án của chúng." Dùng **đúng bảng embedding text mà FL++ dùng**. | không |
| **famcopy** | Giống trên, nhưng "giống" nghĩa là cùng họ gene. | không |
| **PPR / PPR-rw** | Lan truyền trên mạng: đi lang thang từ gene của bạn, hợp chất nào bị ghé thăm nhiều thì điểm cao. | không |
| **ens / ens3** | Trộn điểm của các quy tắc trên lại. | không |
| **text-only** | Chỉ so độ giống nhau giữa mô tả gene và mô tả hợp chất — mà phía hợp chất chỉ có cái tên (phần 2.1). | không |
| **metapath 3 bước** | "Những ai thích phim bạn thích thì còn thích gì nữa": từ gene → các hợp chất đã biết của nó → các gene khác mà chúng cũng tác động → các hợp chất của những gene đó. | không |
| **rephetio_lr** | Hồi quy logistic trên 13 bộ đếm đường đi khác nhau. | học nhẹ |
| **KLaR** | Một mô hình học máy có dùng text, cùng dòng nghiên cứu với FL++. | có |
| **FL++** | Mô hình của dự án: hợp nhất cấu trúc mạng với mô tả text của gene và hợp chất. | có |

---

## 5. Điều FL++ làm được

### 5.1 Nó bỏ xa mọi quy tắc rẻ, và không sát sao

Trên khoá LINCS. CdG = "làm giảm biểu hiện" (1.030 gene, 2.110 cặp đúng); CuG = "làm tăng"
(1.064 gene, 1.874 cặp đúng). FL++ là trung bình 3 lần huấn luyện độc lập.

| Đối thủ | MRR, CdG | MRR, CuG | FL++ hơn bao nhiêu (CdG) |
|---|---|---|---|
| **FL++** | **0,247** | **0,275** | — |
| Pop | 0,068 | 0,069 | **+0,179** [+0,163, +0,197] |
| nncopy | 0,090 | 0,106 | **+0,157** [+0,139, +0,174] |
| famcopy | 0,111 | 0,109 | **+0,136** [+0,119, +0,154] |
| PPR-rw | 0,095 | 0,103 | **+0,153** [+0,137, +0,168] |
| ens3 | 0,095 | 0,108 | **+0,153** [+0,137, +0,169] |
| text-only | 0,004 | 0,005 | **+0,243** [+0,228, +0,258] |
| KLaR (tốt nhất 3 seed) | 0,147 | 0,179 | **+0,100** [+0,085, +0,116] |

Dấu ngoặc vuông là khoảng tin cậy 95%. Không khoảng nào chạm 0, và yêu cầu khắt khe hơn — *lần
huấn luyện tệ nhất cũng phải thắng* — cũng đạt với từng dòng trên. Nói cách khác, khoảng cách này
không phải may mắn của một lần chạy.

Dòng **text-only** cần đọc cẩn thận, vì rất dễ hiểu sai. Nó chỉ đạt 0,004 — nhưng điều đó **không**
chứng minh "text vô dụng". Nó chứng minh rằng *so cosine trực tiếp giữa mô tả gene và mô tả hợp chất
không dùng được*, và lý do thuần kỹ thuật: như phần 2.1 giải thích, **phía hợp chất chỉ có đúng cái
tên**, nên không có gì để so.

Bằng chứng ngược lại nằm ngay trong cùng bảng: `nncopy` dùng **chính xác cùng một bảng embedding
text đó**, chỉ theo cách khác — tìm 10 node có mô tả gần nhất rồi sao chép cạnh của chúng — và đạt
**0,090–0,106**, gấp hơn 20 lần. Vậy text **có** thông tin; nó nằm ở phía gene, và cách khai thác rẻ
nhất đã lấy được một phần đáng kể. Điều FL++ chứng minh được là nó lấy **nhiều hơn** phần đó
(+0,157 so với nncopy), không phải rằng nó là thứ duy nhất dùng được text.

### 5.2 Dịch sang ngôn ngữ phòng thí nghiệm

MRR là con số của người làm mô hình. Đây là con số của người phải mua ống nghiệm:

| | FL++ | Pop | nncopy | PPR-rw | ens3 |
|---|---|---|---|---|---|
| **Phải thử bao nhiêu hợp chất mới gặp cái đúng đầu tiên** (trung vị, CdG) | **6** | 24 | 24 | 21 | 19 |
| Cùng thước đo, CuG | **6** | 24 | 24 | 20 | 19 |
| Số cái đúng trong 10 lượt thử đầu (CdG) | **0,88** | 0,30 | 0,37 | 0,41 | 0,45 |

Đọc ra: **6 ống nghiệm thay vì 24.** Giảm bốn lần công việc trước khi có kết quả dương đầu tiên —
và kết quả dương đầu tiên là thứ quyết định một dự án được cấp tiếp kinh phí hay không.

Và một chi tiết quan trọng về *hình dạng* của lợi thế này: nếu đo ở top-100 thay vì top-10, khoảng
cách gần như biến mất (FL++ 0,0171 so với Pop 0,0163). Nghĩa là **FL++ giúp đúng ở chỗ nó cần
giúp** — sắp xếp phần rất đầu của danh sách, đúng cái ngân sách mà một phòng thí nghiệm thật có.
Nếu bạn đủ tiền thử 100 hợp chất thì mô hình không còn cần thiết.

### 5.3 Nó không chỉ đoán "mấy thuốc nổi tiếng" — hai bằng chứng độc lập

Đây là lời buộc tội nặng nhất với loại mô hình này, nên nó được kiểm hai lần.

Trước hết, vì sao lời buộc tội có cơ sở. 12 hợp chất phổ biến nhất mỗi cái tác động lên khoảng 200
trên 3.247 gene:

> Temsirolimus 212 · Bisacodyl 211 · Vorinostat 210 · Bortezomib 210 · Gemcitabine 207 ·
> Treprostinil 207 · Epirubicin 207 · Mycophenolic acid 207 …

Bortezomib chẳng hạn: nó chặn "máy nghiền rác" của tế bào, làm tế bào loạn toàn diện, nên nó xê
dịch biểu hiện của hàng nghìn gene. Vậy "cứ đoán bortezomib" tự động đúng khá thường xuyên. Một mô
hình học được đúng chừng đó thì vô dụng.

**Bằng chứng thứ nhất — AUROC khớp bậc.** Khi các cặp sai được chọn sao cho *có cùng độ phổ biến*
với cặp đúng, mọi lợi thế từ việc đoán hub bị triệt tiêu:

| | CdG | CuG |
|---|---|---|
| **FL++** | **0,820 – 0,840** | **0,840 – 0,854** |
| Pop | 0,714 | 0,726 |
| famcopy | 0,710 | 0,738 |
| nncopy | 0,717 | 0,725 |

FL++ ở 0,82–0,85 trong khi 0,5 là đoán bừa. Nó học được điều gì đó thật, không phải độ phổ biến.

**Bằng chứng thứ hai — nó dùng hub ít hơn hẳn các đối thủ.** Trong 10 gợi ý đầu, bao nhiêu phần là
12 hub kể trên:

| | CdG | CuG |
|---|---|---|
| *Sự thật (các đáp án đúng)* | *0,144* | *0,154* |
| **FL++** | **0,202** | **0,226** |
| metapath 3 bước | 0,298 | 0,318 |
| PPR-rw | 0,281 | 0,326 |
| Pop | 0,927 | 0,954 |

Pop về cơ bản trả lời "thử 10 thuốc nổi tiếng nhất" — 93–95% danh sách của nó là hub. **FL++ là mô
hình gần sự thật nhất trong cả bảng.** Lời buộc tội "chỉ học được bortezomib" là sai, và đây là số
để bác nó.

### 5.4 Ví dụ 1 — CCL2 và một viên thuốc hạ cholesterol

> **Gene CCL2** là một tín hiệu "gọi quân": tế bào tiết CCL2 để gọi bạch cầu tới chỗ viêm. Nấu quá
> nhiều CCL2 = viêm mạn không tắt được. Đây là gene mà nhiều nhóm nghiên cứu muốn **hạ** xuống.
>
> **Đáp án đúng: Rosuvastatin**, một statin — thuốc hạ cholesterol bán đầy ở hiệu thuốc.

Thứ hạng trong khoảng 1.500 ứng viên (">100" = không nằm trong 100 gợi ý đầu):

| Mô hình | Hạng |
|---|---|
| **FL++** (3 lần huấn luyện) | **9 · 5 · 4** |
| Pop, nncopy, PPR, PPR-rw, ens, ens3, famcopy, text-only | **tất cả >100** |
| metapath 3 bước | 32 |
| rephetio_lr | 89 |
| KLaR | >100 · 53 · >100 |

Nếu bạn chỉ thử được 10 hợp chất, **chỉ FL++ đặt rosuvastatin vào tay bạn**. Và câu trả lời không
vô lý: statin từ lâu được biết có tác dụng chống viêm ngoài chuyện cholesterol, nên đây đúng là loại
gợi ý mà một chuyên gia sẽ thấy đáng thử.

Ví dụ này được chọn theo **một quy tắc cố định trước khi xem dữ liệu**: "gene mà một đáp án đúng nằm
trong top-10 của *cả ba* lần huấn luyện FL++, trong khi *không* mô hình nào khác có đáp án đúng
trong top-30". Đó là điểm quan trọng về phương pháp — nó không phải ví dụ được bới ra sau khi đã
thấy kết quả.

**Cơ chế đằng sau, truy ra được đến từng bước — và nó hợp pháp.** Graph-text của CCL2 nói: *"Gene. is
downregulated by: Dexamethasone, **Simvastatin**, Trametinib, Budesonide, Fluticasone Propionate."*
Simvastatin là một cạnh **train**, hoàn toàn được phép dùng. Và trong không gian name-text,
rosuvastatin nằm sát các statin khác: Lovastatin 0,990 · Pravastatin 0,989 · Fluvastatin 0,987 ·
Simvastatin 0,985. Nên chuỗi suy luận là: *CCL2 đã biết bị simvastatin hạ xuống → rosuvastatin ở rất
gần simvastatin → rosuvastatin cũng hạ CCL2.* Đây đúng là cơ chế mà một mô hình hợp nhất text với
đồ thị **nên** làm.

**Nhưng phải nói ngay một hạn chế chưa được kiểm.** Độ giống nhau đó phần lớn là **từ vựng**, không
phải dược lý: trong cùng danh sách láng giềng, Cilastatin xếp hạng 3 (0,988) dù nó là chất ức chế
enzyme thận chẳng liên quan gì tới statin, và trong dữ liệu còn có Nystatin (kháng nấm) và
Pentostatin (ung thư). Nếu cơ chế thật chỉ là "cùng hậu tố tên", thì có một quy tắc hai dòng làm
được đúng việc đó — **và dự án đã viết nó rồi**, dưới tên `StemCopy` (đếm các thuốc cùng hậu tố
USAN/INN nối tới mỗi ứng viên; trên một dataset khác nó đạt MRR gấp 5–9 lần Pop và đã được dùng để
*loại* một phương án case study).

`StemCopy` **chưa được chạy trên CuG/CdG**, và nó không nằm trong 16 mô hình của bảng. Lưu ý một
biến thể gần nhưng không thay thế được: `mp_q_CrC` (lan truyền qua cạnh "resembles" của Hetionet, tức
*giống nhau về cấu trúc hoá học*) **đã** được thử và yếu (0,054 trên valid) — nhưng giống về cấu trúc
khác giống về chuỗi tên, đúng như trường hợp Cilastatin cho thấy. Nên ví dụ ở phần này phải được đọc
là **chưa được loại trừ**, chứ không phải đã được chứng minh.

### 5.5 Ví dụ 2 — dây chuyền cholesterol, và một cơ chế dễ hiểu

Lần này ở chiều "làm **tăng**" biểu hiện:

| Gene | Nó làm gì | FL++ | nncopy | Pop |
|---|---|---|---|---|
| **HMGCR** | chính là enzyme mà statin nhắm vào | **1 · 1 · 1** | 6 | 24 |
| **DHCR7** | bước gần cuối trong tổng hợp cholesterol | **1 · 1 · 3** | 1 | 61 |
| **FDFT1** | một bước giữa | **1 · 1 · 1** | 1 | 16 |
| **HSD17B7** | cùng tuyến | **1 · 1 · 1** | 60 | 58 |

Cơ chế dễ hiểu một cách thú vị: statin chặn HMGCR → tế bào thiếu cholesterol → nó **bật to toàn bộ
dây chuyền** để bù. Nên "chất nào làm tăng DHCR7" = statin. FL++ đặt đáp án ở hạng 1 trong mọi lần
huấn luyện.

Nhưng để ý cột nncopy: ở DHCR7 và FDFT1 nó **cũng hạng 1**. Vì sao: các enzyme cùng tuyến có tên và
mô tả giống nhau, nên quy tắc "sao chép đáp án của gene giống nhất" tự động trúng. Chỉ ở HSD17B7 —
cùng tuyến nhưng tên khác hẳn — nncopy mới trượt (hạng 60) còn FL++ vẫn hạng 1. Nhóm ví dụ này cho
thấy cả **sức mạnh của FL++** và **lý do phải luôn đặt nncopy vào bảng**.

### 5.6 Ví dụ 3 — những gene chưa ai biết gì, nơi quy tắc đếm đường đi mù hẳn

Có 110–133 gene trong bộ kiểm tra mà trong dữ liệu huấn luyện **chưa có hợp chất nào** được ghi
nhận. Đây là tình huống đáng giá nhất trong thực tế: gene mới, chưa ai nghiên cứu.

| Gene | Đáp án đúng | FL++ | metapath | Pop | nncopy |
|---|---|---|---|---|---|
| GRWD1 | Cyproheptadine | **1 · 1 · 1** | 77 | 77 | 77 |
| SEC61B | Cyclosporine | **1 · 1 · 1** | 33 | 33 | 1 |
| SPAG5 | Albendazole, Treprostinil | **2 · 2 · 4** | 39 | 39 | 39 |
| PSMB6 | Varenicline | **1 · 1 · 4** | 43 | 43 | 5 |
| CDCA8 | Paclitaxel | **10 · 1 · 2** | 66 | 66 | 68 |
| VANGL1 | Quinacrine | **5 · 2 · 1** | 31 | 31 | 35 |

Để ý cột **metapath và Pop luôn trùng khít nhau**. Đó không phải trùng hợp. Metapath cần đi từ gene
qua các hợp chất đã biết của nó; gene không có cạnh nào thì **không có bước đầu tiên để đi**, nên nó
tụt về đúng thứ tự phổ biến. Quy tắc đếm đường đi — thứ đánh bại FL++ ở phần 6.1 — **mù hoàn toàn**
ở đây, trong khi FL++ vẫn đọc được mô tả text của gene.

Tổng hợp trên cả nhóm này: FL++ đạt MRR 0,165 (CdG) và 0,174 (CuG), so với Pop 0,075 và metapath
0,075 — tức **hơn gấp đôi**.

### 5.7 Một ví dụ phản diện, để biết đọc bảng cho đúng

Đây là chỗ FL++ trông *đẹp nhất*, và cũng là chỗ nó *vô dụng nhất*. Các gene mà FL++ làm tốt nhất
trên CdG đều là gene chu kỳ tế bào:

| Gene | Vai trò | FL++ | Trong 10 gợi ý đầu | Pop | metapath |
|---|---|---|---|---|---|
| CDK1 | động cơ chính của phân chia tế bào | 1 · 1 · 1 | **6/10 đúng** | 4 | 1 |
| PLK1 | điều phối phân chia | 1 · 2 · 1 | 5/10 | **1** | 1 |
| CCNA2, CCNB2 | công tắc hẹn giờ từng pha | 1 · 1 · 1 | 5/10 | 2 | 1 |
| BUB1, CDC25A | trạm kiểm soát | 1 · 1 · 1 | 4–5/10 | 5–6 | 1 |

Sáu trong mười gợi ý đầu là đúng — nghe như thắng đậm. Nhưng **Pop cũng hạng 1–6 và metapath hạng
1**. Lý do: mọi thuốc độc tế bào đều làm tế bào ngừng phân chia, nên **bất kỳ** thuốc chemo nào cũng
hạ cả nhóm gene này. Câu hỏi "chất nào hạ CDK1?" gần như không chứa thông tin — đáp án là "cái nào
cũng được".

Bài học để đọc mọi bảng trong báo cáo này: **điểm cao không có nghĩa là có ích; điều có ích là
khoảng cách so với quy tắc rẻ nhất.** Ví dụ CCL2 ở trên có "điểm thấp hơn" (hạng 4–9 thay vì hạng 1)
nhưng giá trị thực tế cao hơn nhiều, vì ở đó không quy tắc rẻ nào làm được.

---

## 6. Và đây là những chỗ nó thua

Ba điều dưới đây là lý do case study #4 **không đạt** cả hai tiêu chí đã đăng ký trước khi chạy.

### 6.1 Một bộ đếm đường đi, không cần học, xếp trên FL++

Quy tắc **metapath 3 bước** (phần 4) — đúng là "ai thích phim bạn thích thì còn thích gì nữa", không
mạng nơ-ron, không text, không huấn luyện:

| | CdG | CuG |
|---|---|---|
| metapath 3 bước | **0,303** | **0,338** |
| rephetio_lr (hồi quy trên 13 bộ đếm) | 0,290 | 0,338 |
| FL++ | 0,247 | 0,275 |
| | Δ **−0,056** [−0,071, −0,040] | Δ **−0,063** [−0,079, −0,047] |

Và nó cũng tìm thấy đáp án nhanh hơn: trung vị **4 ống nghiệm** so với 6 của FL++. Tiêu chí (a) đòi
FL++ phải hơn *mọi* baseline → **không đạt**.

Điều đáng nói là quy tắc này không nằm trong các bảng so sánh trước đó của dự án. Khi thêm nó vào,
kết luận đổi chiều.

### 6.2 Bộ đáp án lấy từ y văn không xác nhận thứ mà robot dạy được

Khoá LINCS do robot tạo ra. Khoá thứ hai, **CTD**, do con người đọc bài báo khoa học rồi ghi nhận
"hợp chất này làm tăng/giảm biểu hiện gene kia" — 64.490 cặp cho CdG, và chỉ **1,4% trùng** với dữ
liệu huấn luyện, nên đây là một bài kiểm tra thực sự độc lập.

Trên khoá này **mọi thứ sụp**, và FL++ sụp nhiều hơn các quy tắc rẻ:

| | P@100 (càng cao càng tốt) | Phải thử bao nhiêu để trúng 1 |
|---|---|---|
| PPR | **0,0192** | **52** |
| nncopy | 0,0188 | 53 |
| Pop | 0,0188 | 53 |
| FL++ | 0,0161 – 0,0164 | 61–62 |

Và trên tập con chỉ gồm các bài báo từ 2018 trở về sau — tức những phát hiện mà mô hình không thể
đã thấy — AUROC khớp bậc của FL++ là **0,503 [0,496, 0,511]**, tức **đúng bằng đoán bừa**. Tiêu chí
(b) → **không đạt**.

Cách đọc trung thực: FL++ học rất tốt **điều robot LINCS đo được trong đĩa tế bào**, nhưng điều đó
không chuyển thành dự đoán được **điều y văn xác nhận ở hệ thống sống**. Hai thứ ấy không giống nhau
như người ta tưởng — và bản thân phát hiện này đáng viết.

### 6.3 Cả nhóm "gene chưa biết gì" cũng có quy tắc rẻ đuổi kịp

Phần 5.6 là ô thắng thuyết phục nhất còn lại, nên nó bị kiểm riêng — và không sống sót. Ở nhóm
rdeg = 0 trên CdG:

| | MRR | H@10 |
|---|---|---|
| famcopy | **0,164** | — |
| FL++ | 0,163 – 0,165 | 0,355 |
| cond_pop | 0,162 | 0,291 |
| nncopy | 0,150 | 0,282 |
| Pop | 0,075 | 0,145 |

(FL++ cho 0,163 hay 0,165 tuỳ quy ước xử lý các đáp án ngoài top-100; cả hai đều không đủ để tách
khỏi famcopy.)

`cond_pop` là một quy tắc năm dòng: *"đếm xem hợp chất nào hay xuất hiện nhất ở các gene **ít được
nghiên cứu**, rồi đề xuất đúng thứ tự đó cho mọi gene mới."* Khoảng tin cậy của FL++ so với cả
famcopy và cond_pop đều **chứa 0**, và ở CdG lần huấn luyện tệ nhất còn âm.

Điều thú vị là *vì sao* cond_pop thắng được Pop thường: hub của toàn bộ dữ liệu (Temsirolimus,
Bisacodyl) **không phải** hub của nhóm gene ít nghiên cứu (Mebendazole, Homoharringtonine,
Varenicline). FL++ học được sự phân biệt đó — nhưng một bộ đếm năm dòng cũng học được.

Lưu ý thống kê: nhóm này chỉ có 110–133 gene, nên khoảng tin cậy rộng và "không có ý nghĩa thống kê"
*không* đồng nghĩa với "chắc chắn hoà". Nhưng tiêu chí đã đăng ký trước đòi khoảng tin cậy không
chứa 0, nên theo đúng luật đã đặt ra: không đạt. Ngoài ra lát cắt này là **hậu nghiệm** — nó được
chọn sau khi thấy kết quả tổng thể phẳng — nên nó chỉ là bằng chứng khám phá.

---

## 7. Kết luận trung thực

**Có thể nói chắc chắn:**

1. FL++ bỏ xa **mọi** quy tắc không học thuộc loại "sao chép theo tên", "đếm độ phổ biến" và "lan
   truyền trên mạng", với biên +0,10 đến +0,24 MRR, khoảng tin cậy không chạm 0, ở cả ba lần huấn
   luyện, trên cả hai chiều quan hệ. Nó cũng hơn KLaR, mô hình học máy cùng dòng, khoảng +0,10.
2. Nó **không** thắng nhờ đoán thuốc phổ biến. Hai thước đo độc lập chứng minh điều này, và nó là
   mô hình dùng hub **ít nhất, gần sự thật nhất** trong toàn bảng.
3. Nó khai thác text **nhiều hơn** cách rẻ nhất: `nncopy` dùng cùng bảng embedding text và đạt
   0,090–0,106, FL++ đạt 0,247 (+0,157). Đây là phát biểu đúng; phát biểu *"text một mình vô dụng"*
   thì **sai** — xem phần 5.1.
4. Dịch sang việc thật: **6 ống nghiệm thay vì 24**, và lợi thế tập trung ở đúng phần đầu danh sách,
   nơi ngân sách thật nằm.
5. Không có rò rỉ cạnh valid/test qua text. Đã kiểm trực tiếp: 0,1% so với 14,9% ở cạnh train.

**Không thể nói:**

1. FL++ là lựa chọn tốt nhất cho bài toán này. Một bộ đếm đường đi 3 bước không cần học xếp trên nó
   (0,303 so với 0,247), và tìm thấy đáp án trong 4 ống nghiệm thay vì 6.
2. Nó dự đoán được những tác động mà y văn xác nhận. Trên các phát hiện từ 2018 trở lại đây, nó ở
   mức đoán bừa.
3. Nó có một ô niche vững chắc. Ô cuối cùng — gene chưa có dữ liệu nào — bị famcopy và một bộ đếm
   năm dòng đuổi kịp.
4. Rằng ví dụ CCL2 → Rosuvastatin là thứ **chỉ** FL++ làm được. Nó chỉ được so với 15 mô hình trong
   bảng; quy tắc "cùng hậu tố tên" (`StemCopy`) chưa được chạy trên dataset này, và cơ chế truy ra
   được của chính ví dụ đó cho thấy nó là đối thủ đáng nghi nhất — xem phần 5.4.

**Bài học phương pháp, và có lẽ là phần đáng công bố nhất.** Ba lần trong dự án này, cùng một chuyện
xảy ra: một baseline rẻ bị bỏ ngoài bảng, thêm vào thì kết luận đổi chiều. Lần đầu là nncopy ở một
case study khác; lần hai là metapath ở chính #4; lần ba là cond_pop ở lát cắt cuối. Trong gần như
toàn bộ văn liệu đã rà, **không bài nào báo cáo baseline sao-chép-theo-tên hoặc baseline khớp bậc**.

Đó là một đóng góp chắc chắn hơn bất kỳ con số MRR nào — và nó chỉ có được vì bảng so sánh ở đây
được thiết kế để mô hình của chính mình có thể thua.

---

## Phụ lục: số liệu lấy từ đâu

| Nội dung | Tệp |
|---|---|
| Bảng kết quả đầy đủ, CdG | [case-study/hetionet_cs4/out/results_CdG.md](../case-study/hetionet_cs4/out/results_CdG.md) |
| Bảng kết quả đầy đủ, CuG | [case-study/hetionet_cs4/out/results_CuG.md](../case-study/hetionet_cs4/out/results_CuG.md) |
| Tập con từ 2018 trở lại | [out/results_post2018_CuG.md](../case-study/hetionet_cs4/out/results_post2018_CuG.md) |
| Phân tầng theo số cạnh đã biết | [out/strata_CuG.md](../case-study/hetionet_cs4/out/strata_CuG.md) · [out/strata_CdG.md](../case-study/hetionet_cs4/out/strata_CdG.md) |
| Các ví dụ chọn theo quy tắc cố định trước | [out/examples.tsv](../case-study/hetionet_cs4/out/examples.tsv) |
| Mã nguồn và thứ tự chạy | [case-study/hetionet_cs4/README.md](../case-study/hetionet_cs4/README.md) |
| Tiêu chí đăng ký trước khi chạy | [case-study/hetionet_cs4/PREREG.md](../case-study/hetionet_cs4/PREREG.md) |
| Báo cáo kết luận (bản cho người trong ngành) | [reports/Case study #4 — kết quả.md](Case%20study%20%234%20—%20k%E1%BA%BFt%20qu%E1%BA%A3.md) |

Dữ liệu gốc: **`hetionet_aligned`** — một tập con của Hetionet (giấy phép CC0) chỉ giữ ba loại node
Gene / Compound / Disease: **19.930 node** (18.270 gene, 1.524 hợp chất, 136 bệnh), **13 quan hệ**,
**562.106 cạnh**, chia 449.520 / 56.208 / 56.378. Hetionet đầy đủ có 47.031 node và 2.250.197 cạnh,
nên bộ dùng ở đây là **25% số cạnh** — đã bỏ toàn bộ node Anatomy, Pathway, Symptom, Side Effect,
Pharmacologic Class, Biological Process. Khi viết bài phải gọi đúng tên bộ này, không viết "trên
Hetionet".

Hai quan hệ trọng tâm được giữ **nguyên vẹn**, khớp chính xác bảng metaedge của Hetionet: CuG
18.756 cạnh (703 hợp chất × 3.247 gene) và CdG 21.102 cạnh (734 × 2.880).

Khoá B: CTD, tệp `CTD_chem_gene_ixns.tsv.gz` và `CTD_chemicals.tsv.gz` (bản 2026-11-24).

**Checkpoint đã sinh ra embedding FL++**: `fuselinker_plus/runs/hetionet_aligned/`
`alt-gate_hybrid_pubmedbert_rich/seed{42,43,44}_iter1b600/best.pt`. Ghi chú gốc chỉ nói embedding
được copy từ scratchpad của một session cũ mà không nêu checkpoint; đường dẫn trên được truy lại bằng
cách so trọng số quan hệ (`max|Δw| = 0`). Cấu hình: `graphtext_version='oof'` ở stage 1,
`stage2_graphtext_version='full'` ở stage 2, `use_ppr=1`.

**Những số chưa nằm trong bộ script của case study**, tính riêng cho báo cáo này — nếu dùng vào bài
báo thì phải đưa vào `scripts/` và chạy lại cùng phần còn lại:

- tỉ lệ hub trong top-10 (phần 5.3)
- `cond_pop` (phần 6.3)
- tỉ lệ nền theo giao thức thật (phần 3)
- kiểm rò rỉ text 0,1% / 14,9% và cơ chế CCL2 (phần 2.1 và 5.4)

**Hai việc chưa làm, đã biết:** chạy `StemCopy` trên CuG/CdG (phần 5.4), và kiểm chéo ánh xạ hoá chất
CTD bằng `CasRN` — cột `InChIKey` mà quy trình đăng ký trước dự định dùng làm đường chính thì rỗng ở
cả 179.669 dòng của `CTD_chemicals.tsv.gz`, nên 100% ánh xạ hiện tại là khớp chuỗi tên.
