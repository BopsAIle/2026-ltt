# Hai case study đủ mạnh cho FuseLinker++

**Kết luận chính: hãy chọn PrimeKG cold-start làm case study số 1 và SuppKG colostrinin + ginkgo/St John's wort làm case study số 2 — và tuyệt đối không làm case study trên Kegg50k.** Lý do rất đơn giản và dựa trên số liệu có thật trong máy: trên PrimeKG, ở lát cắt "một đầu mút chưa từng thấy khi train" (cold-start), FuseLinker++ đạt **MRR 0.141 so với KLaR 0.011** — tức hơn gấp **13 lần**, trong khi ở toàn bộ test thì chỉ 0.196 so với 0.127. Nghĩa là lợi thế của mô hình bạn nằm gần như trọn vẹn ở đúng chỗ mà một case study có thể phơi ra cho người đọc thấy: thực thể mới, không có cạnh nào trong đồ thị huấn luyện, chỉ có cái tên. Đây cũng chính là khuôn mẫu đã làm nên TxGNN (Nature Medicine 2024), nơi lợi thế zero-shot là **+19.0% / +23.9% AUPRC** còn ở split thường chỉ **+4.3%** ([PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)) — cùng một hình dạng kết quả, nên cùng một cách kể chuyện sẽ được reviewer chấp nhận. Toàn bộ hai case study đề xuất **chỉ cần inference, không cần train lại**: `best.pt` đã nằm trên đĩa cho Kegg50k, PrimeKG, SuppKG và (ở config tương đương `alt-gate_hybrid_iter1b600`) cho Hetionet, còn KLaR có `best_model.pt` cho cả 4 dataset. Việc cần làm là viết một script top-k khoảng 40–60 dòng mà hiện **chưa tồn tại** trong repo. Rủi ro lớn nhất không phải kỹ thuật mà là diễn giải: lợi thế cold-start trên PrimeKG phần lớn đến từ các node ontology (giải phẫu, GO, HPO) có tên chứa tên cha, nên có thể là so trùng từ vựng hơn là suy luận sinh học — bạn phải nói thẳng điều này trong bài.

---

## Vì sao chỉ còn PrimeKG và SuppKG trên bàn: ba dataset kia tự loại mình

Trước khi nói nên làm gì, cần thấy rõ vì sao những lựa chọn "hiển nhiên" đều đã chết.

**Kegg50k phải loại vì lý do liêm chính học thuật, không phải vì yếu.** Số liệu của nó đẹp nhất trong cả bốn dataset — FL++ 0.491 so với KLaR 0.319 và popularity 0.071 — nhưng audit của chính bạn (memory `kegg50k-pipeline-audit`) đã phát hiện một **test-graph leak**: một baseline chỉ dựa vào ma trận kề đạt **MRR 0.997**, cùng với 74% negative sai kiểu khi eval. Cần nói rất rõ một điều quan trọng cho bài báo: lỗi này nằm trong **code FuseLinker gốc**, còn FuseLinker++ dùng `evaluate.py` riêng với xếp hạng full filtered. Tuy nhiên đây là điều **cần kiểm chứng lại bằng tay**, chưa phải điều đã xác nhận — đừng viết trong bài rằng pipeline FL++ "không có leak" cho tới khi bạn chạy lại chính baseline adjacency đó trên pipeline mới và thấy nó sụp. Dù vậy, với một node Alzheimer, Kegg50k còn một vấn đề không thể cứu: node `H00056` "Alzheimer disease" có **0 cạnh thuốc nào bị giữ lại trong test**; triple test duy nhất là `H00056 DISEASE_GENE APP`. Bốn thuốc AD (galantamine, memantine, rivastigmine, donepezil) đều nằm trong train. Không có gì để "khôi phục".

**Hetionet phải loại vì biên độ quá mỏng.** FL++ 0.053 so với KLaR 0.049 và popularity 0.037. Khoảng cách giữa mô hình bạn và một baseline đếm tần suất quan hệ là 0.016 MRR. Một bảng top-10 thuốc cho Alzheimer trên Hetionet sẽ trông thuyết phục, nhưng reviewer có quyền nói rằng những thuốc "được xác nhận" chỉ là những thuốc phổ biến. Thêm nữa, node AD trên Hetionet có đúng **1 cạnh thuốc trong test**: rivastigmine (DB00989). Một hit đơn lẻ là mẩu chuyện, không phải bằng chứng. Hetionet cũng là dataset duy nhất **không có `best.pt`** cho config tốt nhất (`best_*_rich` chỉ còn log), chỉ có checkpoint của `alt-gate_hybrid_iter1b600` với c4 MRR 0.0527–0.0573 — tức bạn sẽ phải báo cáo case study từ một config không phải config chính.

Có một phương án Hetionet đáng nhắc tới để sau: **chạy lại đúng hai query của FuseLinker gốc** — Sorafenib (head = Compound::DB00398, quan hệ {treats, palliates}, xếp hạng mọi Disease) và Parkinson (tail = Disease::DOID:14330) — nơi bài gốc báo cáo **8/10 và 5/10** được hỗ trợ ([PMC12079804](https://pmc.ncbi.nlm.nih.gov/articles/PMC12079804/)). Giá trị của nó là loại bỏ hoàn toàn cáo buộc cherry-picking, vì query do người tiền nhiệm chọn. Nhưng nó là *bổ sung* cho một case study định lượng, không thay thế được.

**PrimeKG AD phải loại ở mức "một bệnh cụ thể", dù PrimeKG là dataset tốt nhất.** Node `28780` "Alzheimer disease" chỉ có **1 indication trong test** (Ipidacrine) cộng 7 contraindication. Và cái indication duy nhất đó gần như chắc chắn là dễ: Ipidacrine → "Alzheimer disease without neurofibrillary tangles" (node 83960, một node gần-trùng-lặp) **đã nằm trong train**. Dự đoán đúng nó chứng minh rò rỉ qua node trùng lặp hơn là chứng minh suy luận. Tệ hơn, kết quả PrimeKG của bạn chạy trên subset 50k test (`RandomState(42).choice(405018, 50000)`), và trong subset đó chỉ còn **5 triple AD**, không có indication nào.

**SuppKG tổng thể phải loại khỏi mọi tuyên bố về độ vượt trội.** FL++ 0.063 so với popularity 0.061 — chênh 0.002. Nếu bạn trình bày một bảng SuppKG như bằng chứng mô hình tốt hơn, đó là điểm yếu chí tử mà reviewer sẽ tìm thấy. Nhưng SuppKG vẫn còn giá trị ở một vai khác hẳn, và đó là lý do nó vào vị trí số 2 bên dưới.

---

## Case study #1: node hoàn toàn mới trên PrimeKG, nơi FL++ hơn KLaR 13 lần

### Nó là gì

Chọn một nhóm thực thể **unseen** (không có cạnh nào trong train, toàn bộ cạnh nằm trong test) trên PrimeKG, và hỏi mô hình: "thực thể này — mà bạn chỉ biết cái tên — nối với cái gì trong đồ thị?". Rồi báo cáo rank của đáp án đúng đã bị giữ lại, dưới bốn mô hình: FuseLinker++, KLaR, popularity baseline, và FuseLinker++ bị tắt kênh text.

Về mặt sinh học cho người đọc không chuyên: hãy hình dung một loại thuốc vừa được phê duyệt. Trong đồ thị kiến thức xây năm 2021, nó chưa có một đường nối nào — không ai biết nó nhắm vào protein gì, chữa bệnh gì. Mô hình thuần cấu trúc như KLaR coi nó như một điểm cô lập và chỉ có thể đoán bừa (MRR 0.011 ≈ gần ngẫu nhiên, đúng như kỳ vọng). FuseLinker++ thì đọc được *tên* của nó qua một mô hình ngôn ngữ, và tên thuốc mang thông tin thật: "Sebelipase alfa" là một enzyme thay thế, "Racecadotril" nghe như thuốc tiêu hoá, "Nifurtoinol" cùng họ với nitrofurantoin — kháng sinh đường tiết niệu.

PrimeKG test có **4,038 triple c2** (một đầu mút unseen) và 39 triple c3 (cả hai unseen), với 3,833 node unseen khác nhau. Trong đó có **12 triple thuốc–bệnh** c2, và đây là danh sách đẹp nhất cho một bảng case study vì người đọc thường kiểm tra được:

| Thuốc unseen | Quan hệ | Đáp án đúng bị giữ lại |
|---|---|---|
| Sebelipase alfa | indication | lysosomal acid lipase deficiency; Wolman disease; lysosomal lipid storage disorder |
| Racecadotril | indication | acute diarrhea |
| Nifurtoinol | indication | nhiễm trùng đường tiết niệu |
| Almitrine | indication | COPD, severe early onset |
| Tetramethrin | indication | Pthirus pubis infestation (nhiễm chấy) |
| Acetarsol | indication | amoebiasis |
| Colestilan chloride | indication | hyperlipidemia |
| Clobutinol | contraindication | long QT syndrome |
| Chlorhexidine | off-label use | denture stomatitis (*bệnh* là unseen) |
| Quinidine | contraindication | obsolete left bundle branch block (*bệnh* là unseen) |

**Sebelipase alfa là ngôi sao của bảng này**: nó có ba đáp án đúng cùng lúc, và cả ba đều là cùng một bệnh dưới ba tên gọi — nên nếu mô hình xếp hạng cao cả ba thì đó là một tín hiệu nhất quán, không phải may mắn. Về sinh học: đây là enzyme lipase acid lysosome tái tổ hợp, dùng thay thế đúng enzyme mà bệnh nhân thiếu. Cái tên đã nói gần hết — "lipase", "alfa" (hậu tố của protein tái tổ hợp).

### Vì sao nó thuyết phục

Thứ nhất, **ground truth là cạnh bị giữ lại, không phải kết quả tra cứu PubMed**. Đây là khác biệt chất lượng lớn nhất so với họ bài báo này. FuseLinker gốc, DrKGC (10/10 cho ung thư vú), LLaDR (≈8/10 cho AD), KG-Predict (9/10 cho AD), TarKG (9/10) — tất cả đều báo cáo "bao nhiêu trong top-10 có bằng chứng", với tiêu chuẩn là "có một NCT ID hoặc một PMID đồng xuất hiện". Ghi chú phương pháp luận kết luận thẳng: với tiêu chí nương tay đó, **8–10 trên 10 là dễ đạt** với bệnh được nghiên cứu nhiều như ung thư hay Alzheimer, và reviewer có thể gạt đi vì đồng xuất hiện là chuyện thường với thuốc hub. Case study của bạn không cần tra cứu để ghi điểm.

Thứ hai, **biên độ là 13 lần, không phải 15%**. 0.141 so với 0.011. Qua các encoder, FL++ dao động 0.108–0.141 còn KLaR 0.004–0.011 ([plan/ket_qua_primekg_fuselinker_plus_vs_klar.md](/home/anhlq/Documents/2026-ltt/plan/ket_qua_primekg_fuselinker_plus_vs_klar.md)). Phân rã theo bậc của đáp án càng rõ hơn: ở c4 full filtered PubMedBERT seed 42, MRR cho đáp án bậc ≤2 là **0.0349 so với 0.0026** (≈13×), bậc 3–10 là **0.0714 so với 0.0071** (≈10×), còn bậc >10 chỉ 0.2017 so với 0.1325. Toàn bộ câu chuyện của FuseLinker++ nằm ở phần đuôi thưa của đồ thị, và case study này chiếu đèn đúng vào đó.

Thứ ba, **nó có tiền lệ xuất bản mạnh**. TxGNN là bài Nature Medicine, và hình dạng kết quả của nó giống hệt bạn: zero-shot +19.0%/+23.9% AUPRC nhưng split thường chỉ +4.3%. Nếu reviewer hỏi "tại sao chỉ khoe cold-start", câu trả lời đã có sẵn tiền lệ.

Thứ tư, **có một counterfactual mà chưa ai làm**. Ghi chú phương pháp luận tìm không ra bài nào trình bày top-k *có text* so với *không text* cho cùng một node unseen. LLaDR chỉ tô sáng đoạn mô tả "có thể giải thích" rank cao (Fig. 4), không có counterfactual cấu trúc. Nếu bạn cho hai danh sách cạnh nhau cho Sebelipase alfa, đó là một đóng góp mới về mặt trình bày.

### Chạy nó ra sao với checkpoint hiện có

Checkpoint PrimeKG nằm ở `FLP/runs/primekg/best_{pubmedbert,bert,flant5}_rich/seed42_iter1b600/best.pt`, mỗi file ~1.0 GB; format là `{"stage","state_dict","iteration","valid_mrr","args"}`, lưu tại iteration valid tốt nhất của Stage 2 full-1vsall và chính state đó được nạp lại để test. KLaR có `best_model.pt` dưới `klar/output/primekg/` (seed 42).

Công thức inference (lấy từ ghi chú khả thi, **chưa được chạy thử** — đánh dấu là cần kiểm chứng):

1. `ckpt = torch.load(best.pt)`; `args = Namespace(**ckpt['args'])`.
2. `kg = fdata.load_kg(data)`, cộng `load_graphtext_embedding(...)` và `load_name_embedding(...)`.
3. `model = build_model(args, kg, graphtext_emb, name_emb)` rồi `load_state_dict(ckpt['state_dict'])`. Hàm này gọi `set_train_degrees`.
4. `ctx = EvalContext(kg, device, need_ppr, full_graphtext_emb, oof_tables=None, need_compact=True, rel_balance_alpha)`. Đặt `oof_tables=None` để tránh việc `embed_all` đổi bảng, vì checkpoint đã chứa sẵn `graphtext_table`.
5. `emb, gamma, beta = embed_all(model, args, ctx, device, N)` → ba tensor `[N, 384]`.
6. Điểm là DistMult: `scores = (emb[q] * w[r]) @ emb.T`.
7. Mask mọi positive trong train/valid/test, và **giới hạn ứng viên theo kiểu node** bằng `fp_names_rich.json` (chỉ Disease khi hỏi indication của một thuốc).
8. In top-k kèm tên, cộng rank của từng đáp án test bị giữ lại.

Thời gian: PrimeKG `best_iter1b600` mất 683–688 s cho cả một lần train + eval đầy đủ, nên một pass inference đơn thuần nhẹ hơn nhiều. Bộ nhớ GPU cần tương đương lần eval gốc trên card 24 GB. Cùng script đó nên **lưu lại mảng `full_ranks`** — `full_ranks()` trả về một numpy array rank filtered 1-indexed kích thước [2E], nhưng `evaluate()` hiện chỉ gộp nó thành MR/MRR/H@k rồi bỏ. Lưu nó lại là cách duy nhất để có bảng per-relation, thứ hiện **không tồn tại cho bất kỳ mô hình nào**, FL++ hay KLaR.

Cho nhánh counterfactual "không text": cách sạch nhất là so sánh với KLaR (đã là baseline thuần cấu trúc) và thêm một **baseline NN-text** kiểu Nadkarni — lấy embedding của láng giềng gần nhất trong không gian text thay cho node unseen. Ghi chú cold-start nói rõ đây là baseline mà reviewer sẽ đòi, vì KLaR 0.011 gần như ngẫu nhiên nên "thắng nó" không khó.

### Xác thực với bằng chứng ngoài

Cho các **đáp án bị giữ lại**, không cần gì cả — chúng là ground truth. Cho phần **top-10 mới** (những dự đoán không nằm trong train/valid/test), dùng thang bậc bằng chứng. Ghi chú đề xuất T0 (đã phê duyệt) → T1 (Phase 3) → T2 (Phase 1–2) → T3 (quan sát trên người) → T4 (tiền lâm sàng) → T5 (chỉ đồng xuất hiện) → T6 (không có), cộng một cột **outcome riêng biệt** (POS/NEG/HARM/ONGOING) và một **leak flag** (cặp này có trong đồ thị train hoặc nguồn upstream của nó không?). Cột outcome quan trọng hơn vẻ ngoài: semaglutide đã *thất bại* Phase 3 trên AD (chênh lệch CDR-SB tuần 104: −0.08, p=0.57 và 0.10, p=0.46, [PubMed 41865758](https://pubmed.ncbi.nlm.nih.gov/41865758/)), valacyclovir còn *tệ hơn* placebo (ADAS-Cog +10.86 so với +6.92, diff 3.93, p=.01, [PubMed 41405855](https://pubmed.ncbi.nlm.nih.gov/41405855/)). Phần lớn bài KG đếm "đang thử nghiệm" là hỗ trợ bất kể kết quả; reviewer sẽ để ý.

Nguồn tra cứu máy đọc được: **ClinicalTrials.gov API v2** (`https://clinicaltrials.gov/api/v2/studies?query.cond=...&query.intr=<drug>&fields=NCTId,Phase,OverallStatus,HasResults`, [docs](https://clinicaltrials.gov/data-api/api)), **CTD** (`CTD_chemicals_diseases.tsv.gz` tại [ctdbase.org/downloads](https://ctdbase.org/downloads/), chỉ dùng `DirectEvidence = therapeutic`, vì "marker/mechanism" bao gồm cả chất *gây* bệnh), **Open Targets** GraphQL `knownDrugs`, và **Alzforum Therapeutics** cho trạng thái thất bại/đang chạy. Cẩn thận rò rỉ: CTD và DrugBank là nguồn upstream của PrimeKG, nên một "hit" chỉ tìm thấy trong CTD có thể đã nằm trong dữ liệu nguồn của đồ thị train — hãy ghi nguồn của từng hit.

### Báo cáo gì

Một **bảng chính**: mỗi dòng là một triple c2 thuốc–bệnh, các cột là rank dưới FL++ / KLaR / popularity / NN-text, cộng bậc train của đầu mút seen. Một **bảng phụ** là top-10 mới cho 2–3 node tiêu biểu (Sebelipase alfa, Racecadotril) với thang bậc bằng chứng, NCT/PMID, phase, năm xuất bản so với năm phát hành KG, và cột "không có bằng chứng". Một **hình**: MRR theo bậc đáp án (≤2 / 3–10 / >10) cho FL++ so với KLaR, dạng cột nhóm — hình này tự kể câu chuyện 13× mà không cần chữ.

Một bảng nữa đáng có vì ghi chú nói **chưa bài nào làm**: độ chồng lấn top-k giữa FL++ và popularity baseline (Jaccard hoặc số phần tử chung). Đó là một lỗ trống mở mà FuseLinker++ có thể lấp.

### Rủi ro và cạm bẫy

**Rủi ro nghiêm trọng nhất: c2 của PrimeKG chủ yếu là lá ontology, không phải sinh học.** Phân rã theo quan hệ: anatomy_anatomy 1089, molfunc_molfunc 598, bioprocess_bioprocess 568, phenotype_phenotype 419, disease_disease 387, drug_protein 332 — còn indication + off-label + contraindication cộng lại chỉ **12**. Theo kiểu node unseen: Anatomy 1089, Molecular function 627, Biological process 596, Phenotype 481, Disease 398, Drug 345. Những cạnh này là quan hệ "is-a / part-of" mà tên con *chứa* tên cha về mặt từ vựng: "sternal head of coracoid" → "zone of bone organ", "starch metabolic process" → "cellular glucan metabolic process", "Tessier number 14 facial cleft" → "Midline facial cleft". Một phần lợi thế 0.141 có thể là so trùng chuỗi. **Bạn phải nói điều này trong bài** — và cách tốt nhất để biến điểm yếu thành điểm mạnh là báo cáo MRR c2 *tách riêng* cho nhóm quan hệ ontology và nhóm thuốc–protein/thuốc–bệnh. Nếu lợi thế vẫn còn ở nhóm thứ hai, bạn đã trả lời phản biện trước khi nó được nêu.

**Rủi ro thứ hai: subset 50k.** Trong subset eval, c2 chỉ còn 485 triple và **đúng 1 indication** (Tetramethrin → Pthirus pubis infestation). Nếu case study chạy trên full test (4,038 c2) thì số liệu MRR tổng trong bảng chính của bài lại từ subset — bạn phải nói rõ case study dùng tập nào. Và kết quả PrimeKG là **single-seed (42)**, một hạn chế cần ghi.

**Rủi ro thứ ba: γ không nói được gì cho node unseen.** Có thể bạn muốn khoe cổng γ (text-đồ-thị so với text-tên) cho node cold-start. Đừng. Trong chế độ full-1vsall của mọi config chính, `gamma_eff = gamma * has_deg`, và node bậc 0 bị **cưỡng chế γ = 0 theo thiết kế**; `deg_conf` cũng bằng 0. Nói "γ = 0 cho node cold-start nên mô hình dùng text-tên" là một đồng nghĩa tuần hoàn, và reviewer đọc code sẽ thấy. γ chỉ có ý nghĩa *giữa các node seen* — ví dụ trên Kegg50k γ giảm khi bậc tăng (0.678 → 0.628 → 0.544), nhưng trên Hetionet và SuppKG lại cao nhất ở bậc trung bình. Với node unseen, hãy chỉ **nói bằng lời** rằng mô hình chỉ dùng text-tên. Cổng nhánh β cũng gần như phẳng theo bậc (PrimeKG 0.843 / 0.830 / 0.800), nên một hình β khó mà tiết lộ điều gì.

**Rủi ro thứ tư: không có explainer.** FuseLinker++ không hỗ trợ giải thích bằng đường đi. PPR là `appnp_propagate` cố định (α = 0.15, k = 10) không có trọng số per-neighbour học được, và RGCN không bộc lộ attention. Nếu reviewer so với đường đi multi-hop của TxGNN hay DrKGC, bạn thiếu. Thay thế khả dụng: láng giềng gần nhất trong không gian embedding text ("profile của donanemab gần lecanemab và aducanumab nhất"), đúng như NN-ComplEx của Nadkarni làm — và với node cold-start thì đây mới là *đúng* cơ chế cần cho thấy. Hoặc liệt kê láng giềng train chung giữa hai đầu mút, dùng các segment `neighbor_ids` trong `fp_texts_rich_full.jsonl`.

**Cạm bẫy cuối: chọn query sau khi thấy kết quả.** Hãy cố định quy tắc chọn *trước*: "mọi triple c2 có cả hai đầu là Drug hoặc Disease" là một quy tắc, và nó cho đúng 12 dòng — đủ nhỏ để in hết, nên không thể bị cáo buộc chọn lọc.

---

## Case study #2: colostrinin và các thực phẩm bổ sung trên SuppKG, kể như một câu chuyện định tính

### Nó là gì

Hai phần, cùng trên SuppKG_v1, và **cả hai được đóng khung là định tính, không phải bằng chứng vượt trội**.

**Phần A — cold-start có hậu thuẫn y văn.** Node `C0002395` "Alzheimer's Disease" trên SuppKG có bậc train 553 và — khác hẳn ba dataset kia — có **15 TREATS và 4 PREVENTS trong test**, tức 19 cạnh thuốc/chất bị giữ lại, mỗi cạnh đều có xuất xứ PubMed trong `fp_provenance.tsv` (499,702 mention SemRep kèm PMID, confidence và câu gốc; 37 dòng cho 19 triple này). Trong 19 head đó, **colostrinine (C0538802) có bậc train 0 — một node hoàn toàn chưa thấy**, và câu nguồn là PMID 19536420, confidence 0.917: "oral administration of ovine Colostrinin (CLN) … can effectively treat Alzheimer's disease patients". Giải thích cho người đọc không chuyên: colostrinin là một chế phẩm peptide từ sữa non cừu, bán như thực phẩm bổ sung. Query đúng là `(colostrinin, TREATS, ?)` — hỏi mô hình xếp hạng cái hub đã thấy (AD) từ một node mới, tức đúng chiều mà FL++ mạnh.

Đây là điểm cần hiểu cho chính xác, vì nó quyết định cách viết: **lợi thế c2 của FL++ gần như toàn bộ đến từ những query mà đáp án là đầu mút đã thấy**, còn việc xếp hạng *chính node unseen* làm đáp án thì gần 0 với mọi mô hình. Trên SuppKG, c2 MRR của FL++ là 0.0624 tổng thể, nhưng tách theo bậc đáp án: **0.0006 khi bậc ≤2, và 0.1453 khi bậc >10**. Nên câu hỏi phải đặt theo chiều "node mới → nó nối với gì", chứ không phải "cái gì nối với node mới".

**Phần B — tương tác thuốc–thảo dược, ground truth tốt hơn nhiều.** Dùng quan hệ `INTERACTS_WITH` và hỏi `(St John's wort, INTERACTS_WITH, ?)` hoặc `(ginkgo, INTERACTS_WITH, ?)`. Lý do: bằng chứng cho thực phẩm bổ sung *chữa* AD thì yếu một cách thảm hại — NCCIH nói thẳng "bằng chứng trực tiếp rằng thực phẩm bổ sung có thể phòng ngừa Alzheimer hoặc các dạng sa sút trí tuệ khác là thiếu" ([NCCIH Clinical Digest, 7/2022](https://www.nccih.nih.gov/health/providers/digest/dietary-supplements-and-cognitive-function-dementia-and-alzheimers-disease-science)) — nhưng bằng chứng **tương tác** thì vững: ginkgo + warfarin gắn với nguy cơ chảy máu nặng, và St John's wort là chất **cảm ứng mạnh cả CYP450 lẫn P-glycoprotein đường ruột** ([NCCIH Herb-Drug Interactions, 12/2024](https://www.nccih.nih.gov/health/providers/digest/herb-drug-interactions-science)); AAFP nói St John's wort và goldenseal "nên được tránh ở phần lớn bệnh nhân đang dùng bất kỳ liệu pháp dược lý nào" ([AAFP 2017](https://www.aafp.org/pubs/afp/issues/2017/0715/p101.html)). Cơ chế (cảm ứng CYP3A4/P-gp, cộng dồn nguy cơ chảy máu) dễ giải thích cho người đọc không chuyên, và đó là một ưu điểm thật của case study này.

### Vì sao nó thuyết phục — và vì sao nó chỉ đứng thứ hai

Nó thuyết phục vì **mỗi dự đoán đến kèm một câu trích dẫn và một PMID có sẵn trong dataset**. Bạn không phải đi tra cứu thủ công rồi bị hỏi "bạn chọn nguồn thế nào"; `fp_provenance.tsv` đưa luôn câu gốc. Nó cũng là case study duy nhất trong cả bốn dataset có một node cold-start *thật*, có hậu thuẫn y văn, trên một bệnh mà người đọc quan tâm. Và nó có một cặp đối chứng đẹp: trong valid, Galanthus nivalis (DC0331658) cũng có bậc train 0 — hoa giọt tuyết, nguồn tự nhiên của galantamine, một thuốc AD đã được phê duyệt năm 2001. Đó là một mối liên hệ sinh học thật mà cái tên mang theo.

Nó chỉ đứng thứ hai vì **số liệu tổng không cho phép tuyên bố gì**: FL++ 0.063 so với popularity 0.061. Hãy đóng khung nó đúng như ghi chú đề nghị — "khôi phục được điều y văn nói, cộng với cold-start" — và **không** trình bày như bằng chứng mô hình tốt hơn. Nếu bạn cố, bảng popularity sẽ hạ bạn.

### Chạy nó ra sao

Checkpoint: `FLP/runs/suppkg_v1/alt-gate_hybrid_pubmedbert_rich/seed42_iter1b600/best.pt` (~308 MB; stage2, iteration 792, valid MRR 0.0644, đã xác minh trên CPU). Đây là config chính của SuppKG theo memory `fuselinker-main-configs`. Cùng script inference như case study #1, chỉ đổi dataset và query. Một lượt train+eval SuppKG mất 211–226 s, nên inference rất nhẹ. KLaR có `best_model.pt` cho SuppKG.

**Một cảnh báo cụ thể**: `suppkg_v1/.../seed42_iter1b600/train.log` chứa **hai lần chạy nối tiếp nhau**; chỉ lần thứ hai (full-1vsall) khớp với `best.pt` (iteration 792, valid MRR 0.0644) — nhưng điều này được *suy ra từ việc số liệu trùng khớp*, chưa xác nhận. Và args của checkpoint SuppKG **thiếu `use_deg_gate`**, code mặc định nó là 1. Chưa ai kiểm chứng liệu nạp lại checkpoint có tái tạo đúng test MRR đã log hay không — sai lệch có thể đến từ tính tất định khi build compact graph của DGL. **Hãy làm việc này trước tiên**: nếu checkpoint tái tạo được MRR đã log, mọi thứ sau đó đứng vững; nếu không, mọi case study đều hỏng.

### Xác thực với bằng chứng ngoài

Với phần A, chuẩn đúng cho SuppKG là **y văn, không phải thử nghiệm**. Các cạnh AD của SuppKG đến từ trích xuất kiểu SemMedDB, nên ground truth của nó về bản chất ở mức T5 (đồng xuất hiện trong y văn). Hãy đối chiếu với CTD/PubMed và **ADDF CognitiveVitality** ([alzdiscovery.org/cognitive-vitality](https://www.alzdiscovery.org/cognitive-vitality)), nơi có báo cáo chuyên gia cho hơn 200 thuốc và thực phẩm bổ sung bao gồm curcumin, omega-3/DHA, ginkgo, vitamin E. Một dự đoán xếp hạng cao nhưng bị Cochrane đánh giá "không đủ bằng chứng" phải được ghi trung thực là "**được y văn hỗ trợ, chưa được xác thực lâm sàng**".

Hãy chuẩn bị tinh thần rằng nhiều cạnh test của SuppKG là **nhiễu SemRep**, và nói ra điều đó: "chloroform TREATS AD" đến từ một câu về dịch chiết chloroform:methanol (PMID 12677532, conf 0.517); "Conclude" (C0917903) đến từ câu "In conclusion, catechin…" (PMID 27176468); và các head chung chung như "derivatives", "Pigment", "Supplementation", "clinical treatment" cũng có mặt. Trong 19 triple test, chỉ chừng một nửa là chất cụ thể có thể kiểm tra. Báo cáo rank cho cả 19 nhưng **đánh dấu rõ cái nào là nhiễu** — sự trung thực đó chính là thứ làm case study đáng tin, và nó phản chiếu cách Rephetio báo cáo thẳng 15/100 thuốc *gây* co giật trong top-100 cho động kinh ([PMC5640425](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/)).

Với phần B, đối chiếu từng partner dự đoán với bảng NCCIH và AAFP. Danh sách cần kiểm: St John's wort với warfarin, cyclosporine, thuốc tránh thai đường uống, thuốc kháng retrovirus, SSRI; ginkgo với warfarin và các thuốc chống đông khác. Lưu ý NCCIH cũng cảnh báo rằng **phần lớn tương tác thảo dược–thuốc được liệt kê là giả định**, đến từ dữ liệu động vật hoặc in vitro — nên hãy tách "đã xác nhận ở người" khỏi "chỉ in vitro".

### Báo cáo gì

Một bảng 19 dòng cho các triple TREATS/PREVENTS → AD bị giữ lại: head, bậc train, rank FL++, rank KLaR, rank popularity, PMID + confidence từ provenance, và một cờ "nhiễu SemRep". Colostrinin (bậc 0) nên được tô đậm. Một bảng nhỏ hơn cho top-10 `INTERACTS_WITH` của St John's wort và ginkgo với mức bằng chứng. Và **bắt buộc** phải có cột popularity trong mọi bảng SuppKG — ghi chú nói rõ: với pop_rel đã ngang FL++ trên SuppKG (0.061 so với 0.063), so sánh này là thiết yếu, nếu không reviewer có thể lập luận rằng các thuốc "được xác nhận" chỉ là các thuốc xuất hiện nhiều. Dùng kiểm định hypergeometric/Fisher cho độ làm giàu, và nhớ rằng theo memory `popularity-baseline-full-filtered`, baseline c2 phải **tách theo chiều của đáp án**.

### Rủi ro và cạm bẫy

Rủi ro lớn nhất đã nói: **đừng tuyên bố vượt trội trên SuppKG**. Rủi ro thứ hai là **chất lượng node**: các tail hàng đầu của SuppKG cho TREATS+PREVENTS là node chung chung hoặc sinh vật — `*^patient` 283, Rattus norvegicus 151, House mice 116, "disease" 100 — nên AD là một trong rất ít tail thật sự dùng được (bệnh thật có nhiều cạnh test nhất cho TREATS là Diabetes với 30). Rủi ro thứ ba: SuppKG trong máy bạn là **phiên bản dẫn xuất của nhóm tác giả FuseLinker, không phải SuppKG v1 gốc** (memory `fuselinker-dataset-constraint`), nên đừng mô tả nó như dataset công khai mà không nói rõ.

---

## Những phương án đã cân nhắc và loại bỏ, kèm lý do

| Phương án | Lý do loại |
|---|---|
| Kegg50k, bất kỳ case study nào | Test-graph leak trong code gốc (adjacency baseline MRR 0.997), 74% negative sai kiểu khi eval; node AD có **0** cạnh thuốc held-out |
| Hetionet, "top-10 thuốc cho AD" | FL++ 0.053 vs popularity 0.037 — biên quá mỏng; chỉ **1** cạnh thuốc AD trong test (rivastigmine); không có `best.pt` cho config chính |
| PrimeKG, "top-10 thuốc cho AD" | Chỉ **1** indication held-out (Ipidacrine), và nó gần như chắc dễ vì Ipidacrine → node sibling 83960 đã trong train; trong subset 50k không còn indication AD nào |
| PrimeKG, bệnh nhiều cạnh held-out (viêm mũi dị ứng 17, tăng huyết áp 11, viêm khớp dạng thấp 9) | Hấp dẫn và dễ kiểm tra cho người đọc (kháng histamine, hạ huyết áp, NSAID), nhưng là **transductive** — không chiếu vào thế mạnh cold-start, nơi biên là 13× chứ không phải 1.5× |
| SuppKG như bằng chứng vượt trội | FL++ 0.063 vs popularity 0.061 |
| Time-split PrimeKG so với nguồn mới hơn | Tiền lệ tốt (TxGNN: 2/10 phê duyệt hậu-cutoff vào top 5%; PrimeKG-Plus tìm thấy **55** thực thể phê duyệt sau cutoff 6/2021, **46** vắng mặt trong đồ thị gốc). Nhưng cần map ID nặng, và danh sách 46 thuốc đó **chưa xác minh** (bioRxiv trả 403). Để dành cho vòng sau |
| Chạy lại Sorafenib + Parkinson của FuseLinker gốc trên Hetionet | Giá trị thật: loại bỏ cáo buộc cherry-picking và so trực tiếp với 8/10, 5/10 của bài tiền nhiệm. Nhưng là *bổ sung*, không phải case study chính, vì vẫn dùng chuẩn "có NCT hoặc PMID" dễ dãi và trên dataset biên mỏng |
| Hình γ cho node cold-start | `gamma_eff = gamma * has_deg`, nên γ = 0 cho node bậc 0 **theo thiết kế** — đồng nghĩa tuần hoàn |
| Giải thích bằng đường đi đồ thị | Không được hỗ trợ: PPR là APPNP cố định (α=0.15, k=10), RGCN không bộc lộ attention |

---

## Việc cần làm ngay, theo thứ tự

**Bước 0 — kiểm chứng checkpoint (chặn mọi thứ khác).** Viết script nạp `best.pt` cho SuppKG và PrimeKG, chạy đúng quy trình eval, và so với `test_results.json` đã log. Nếu MRR không tái tạo được, sửa trước khi làm gì thêm. Đặc biệt chú ý `use_deg_gate` thiếu trong args của SuppKG và hai lần chạy nối trong `train.log` của nó.

**Bước 1 — viết `predict_topk.py`.** Khoảng 40–60 dòng theo công thức ở trên. Phải có: lọc ứng viên theo kiểu node từ `fp_names_rich.json`, mask train/valid/test, in top-k kèm tên, in rank của từng đáp án held-out, và **lưu mảng `full_ranks`** ra file.

**Bước 2 — kiểm chứng lại chuyện leak của Kegg50k trên pipeline FL++.** Chạy baseline adjacency qua `evaluate.py` của FuseLinker++. Nếu nó không đạt 0.997 nữa, bạn có thể viết trong bài rằng lỗi thuộc code gốc đã được khắc phục — nhưng chỉ sau khi có số.

**Bước 3 — lấy số per-relation.** Nhóm `full_ranks` theo `triples[:,1]` cho cả FL++ và KLaR. Trên subset 50k PrimeKG, indication có 124, contraindication 404, off-label use 24 (quá mỏng). Hiện **không có per-relation MRR cho bất kỳ mô hình nào**, và đây là số liệu sẽ quyết định bạn nhấn vào quan hệ nào.

**Bước 4 — tách c2 theo họ quan hệ.** Báo cáo MRR c2 riêng cho ontology (anatomy/molfunc/bioprocess/phenotype/disease_disease) và cho sinh-dược (drug_protein, indication, contraindication). Đây là câu trả lời cho phản biện "chỉ là so trùng từ vựng".

**Bước 5 — baseline popularity cho PrimeKG.** Hiện còn thiếu vì bị OOM-killed (memory `popularity-baseline-full-filtered`). Cần có để điền cột popularity trong bảng case study. Nhớ tách theo chiều đáp án cho c2.

**Bước 6 — baseline NN-text kiểu Nadkarni.** Gán cho node unseen embedding của láng giềng gần nhất trong không gian text, rồi chấm điểm bằng KGE. Đây là baseline mà reviewer sẽ đòi, vì KLaR 0.011 gần như ngẫu nhiên.

**Bước 7 — pipeline tra cứu bằng chứng.** Script query ClinicalTrials.gov API v2 theo tên thuốc, cộng tải `CTD_chemicals_diseases.tsv.gz` và lọc `DirectEvidence = therapeutic`. Mở từng bản ghi NCT bằng tay để ghi phase, condition và **vai trò của thuốc** — ghi chú phương pháp luận cảnh báo rằng nhiều entry "trial" trong các bảng đã xuất bản thực ra là thử nghiệm mà thuốc đó không phải can thiệp cho bệnh đó.

**Bước 8 — kiểm tra trước khi viết:** colostrinin, Galanthus nivalis và các head SuppKG khác có thật là thực phẩm bổ sung không (chưa ai kiểm); lecanemab, donanemab, tirzepatide có thật vắng mặt trong snapshot DrugBank của PrimeKG không (cần grep tên node tại chỗ); và memantine có thật thiếu trong PrimeKG không — nếu đúng và FL++ xếp nó vào top-20, đó là một "rediscovery of a held-out-by-omission fact", một luận điểm mạnh.

---

## Kết luận

Điều đáng ngạc nhiên nhất từ các ghi chú không phải là PrimeKG tốt nhất, mà là **thế mạnh thực sự của FuseLinker++ hẹp hơn và cụ thể hơn những gì các số liệu tổng gợi ra**. Ở MRR tổng, bạn hơn KLaR 1.5× trên PrimeKG; ở cold-start, 13×; ở đáp án bậc ≤2, 13×; ở đáp án bậc >10, chỉ 1.5×. Đây không phải một mô hình tốt hơn nói chung — đây là một mô hình tốt hơn **ở phần đuôi thưa**, và nó tốt hơn vì nó đọc được chữ. Một case study cố chứng minh điều rộng hơn sẽ yếu đi; một case study chỉ chứng minh đúng điều hẹp đó, trên 12 dòng dữ liệu không thể cherry-pick, với ground truth là cạnh held-out thay vì kết quả tra PubMed, sẽ mạnh hơn phần lớn những gì họ bài báo này đang xuất bản. TxGNN đã chứng minh rằng một lợi thế chỉ-zero-shot vẫn đủ để lên Nature Medicine, miễn là nói thật về nó.

Có một đóng góp phụ mà bạn đang ở vị trí thuận lợi để giành lấy mà hầu như không mất gì: **không bài case study sinh-y nào trong các nguồn đã tra có báo cáo độ chồng lấn top-k với baseline popularity**, và cũng không bài nào trình bày top-k *có text* so với *không text* cho cùng một node unseen. Hai cột thêm vào bảng và một đoạn văn — nhưng chúng trả lời trước đúng hai phản biện mà một reviewer khó tính sẽ nêu, và chúng biến việc SuppKG chỉ ngang popularity từ một điểm yếu phải che giấu thành một phát hiện phương pháp luận mà bạn chủ động báo cáo.
