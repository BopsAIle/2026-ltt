# Hồ sơ node (Bên 1 / text embedding): nguồn bổ sung và kiểm tra rò rỉ theo từng loại node

*Khảo sát ngày 2026-11-13. Đi kèm kế hoạch `plan/l-n-k-ho-ch-t-o-joyful-dijkstra.md`, điểm quyết định 1 và bước R1.*

## 0. Giải thích thuật ngữ (đọc trước)

Mục này định nghĩa mọi thuật ngữ dùng trong tài liệu, viết cho người không học y sinh. Các mục 1–4 phía sau giữ nguyên nội dung.

### 0.1 Khái niệm chung

| Thuật ngữ | Nghĩa |
|---|---|
| **Node** | Một thực thể trong đồ thị tri thức: một gen, một thuốc, một bệnh, … |
| **Cạnh** (edge, bộ ba) | Một sự kiện nối 2 node, viết là (đầu, quan hệ, đuôi). Ví dụ (Tilmacoxib, DRUG_TARGET_GENE, PTGS2) nghĩa là "thuốc Tilmacoxib tác động lên gen PTGS2". |
| **Hàng xóm** | Node nối trực tiếp với node đang xét bằng một cạnh. "Đầu kia" của một cạnh là hàng xóm nằm ở phía bên kia cạnh đó. |
| **Train / valid / test** | Ba phần cạnh của dataset. Mô hình học trên train, chọn cấu hình bằng valid, và được chấm điểm trên test. Cạnh valid/test là "đáp án" mà mô hình phải tự đoán. |
| **Hồ sơ node** (profile) | Đoạn văn tiếng Anh mô tả một node, ví dụ `Gene: PLCE1 (phospholipase C epsilon 1). Synonyms: …`. Đoạn văn này được đưa qua PubMedBERT để ra vector 768 số. |
| **Trường** (field) | Một mục thông tin trong hồ sơ hoặc trong file nguồn, ví dụ trường `Synonyms`, trường `TARGET`. Tài liệu này xét từng trường một: có nên đưa vào hồ sơ không. |
| **Bên 1** (text embedding) | Vector tạo từ hồ sơ node. Chỉ được chứa **thông tin nội tại**: những điều đúng về bản thân node, không phụ thuộc node đó nối với ai. |
| **Bên 2** (graph embedding) | Vector tạo từ đoạn văn mô tả **hàng xóm** của node trong đồ thị train. Tài liệu này không bàn về Bên 2. |
| **Rò rỉ** (leak) | Hồ sơ của node chứa sẵn đáp án, tức là nhắc tới hàng xóm của node. Khi đó mô hình chỉ cần "đọc" đáp án trong đầu vào, kết quả cao nhưng không có giá trị. |
| **Rò rỉ nguyên văn** | Tên (hoặc mã) của hàng xóm xuất hiện đúng từng chữ trong trường. Đo được bằng so khớp chữ. |
| **Rò rỉ theo nghĩa** | Trường không ghi tên hàng xóm nhưng ý nghĩa của nó chỉ thẳng tới hàng xóm. Ví dụ trường ghi "Selective COX2 inhibitor" (chất ức chế COX2), trong khi cạnh cần đoán là thuốc → gen PTGS2, mà COX2 chính là tên khác của PTGS2. So khớp chữ không bắt được kiểu này. |
| **Bản full và 3 fold** | Bên 2 được dựng 4 lần: 1 lần từ toàn bộ cạnh train (full) và 3 lần mỗi lần giấu đi 1/3 cạnh train (fold 0, 1, 2). Bên 1 thì chỉ có **một** bản dùng chung cho cả 4, nên nếu Bên 1 lộ cạnh thì lộ ở mọi nơi. |
| **`E_mask`, giai đoạn 2** | Giai đoạn 2 là lúc huấn luyện mô hình dự đoán cạnh. Khi huấn luyện, một nhóm cạnh train (`E_mask`) bị giấu khỏi đồ thị để mô hình tập đoán chúng. Nếu hồ sơ vẫn ghi các cạnh đó thì việc giấu vô tác dụng. |
| **Ablation** | Phép thử "bỏ một thứ rồi đo lại": huấn luyện mô hình khi có và khi không có một trường, xem kết quả đổi bao nhiêu. Dùng để phát hiện rò rỉ theo nghĩa. |
| **R1, R5** | Tên các bước trong kế hoạch: R1 = dựng hồ sơ Bên 1; R5 = bước kiểm tra. |
| **PubMedBERT, token, `max_len`** | PubMedBERT là mô hình ngôn ngữ đã học trên bài báo y sinh, dùng để đổi văn bản thành vector. Token là mảnh từ mà mô hình đọc (một từ dài có thể thành nhiều token). `max_len` là số token tối đa; phần vượt quá bị cắt bỏ. |
| **md5** | Chuỗi kiểm tra của một file. Hai file có cùng md5 thì giống hệt nhau; dùng để chứng minh dữ liệu không bị đổi. |
| **REST** | Cách tải dữ liệu bằng địa chỉ web (URL), không cần đăng nhập. |
| **Flat file** | Định dạng văn bản của KEGG: mỗi mục là một khối chữ, tên trường viết hoa ở đầu dòng (`NAME`, `CLASS`, `TARGET`, …). |

### 0.2 Cách đọc các cột trong bảng ở mục 2

Mỗi dòng của bảng là một trường. Các cột:

| Cột | Định nghĩa chính xác | Ví dụ: trường `TARGET` của thuốc Kegg50k |
|---|---|---|
| **Phủ** | Số node có trường này (không rỗng) chia cho số node được xét. Phủ thấp nghĩa là nhiều node không có gì để ghi. | 99%: gần như thuốc nào cũng có trường `TARGET`. |
| **Node nhắc ≥ 1 hàng xóm** | Trong các node **có** trường, tỉ lệ node mà nội dung trường chứa tên của ít nhất một hàng xóm (hàng xóm tính trên cả train, valid và test). | 91%: với 91% số thuốc, trường này ghi tên ít nhất một hàng xóm của thuốc. |
| **% cạnh train** | Xét mọi cạnh train của các node có trường. Mỗi cạnh là một lần kiểm tra: tên đầu kia có nằm trong trường không. Cột này là tỉ lệ số lần "có". | 32%: gần 1/3 số cạnh train của thuốc đọc được ngay từ trường này. |
| **% cạnh valid+test** | Như trên nhưng với cạnh valid và test, tức là cạnh dùng để chấm điểm. Đây là cột nói trực tiếp "bao nhiêu đáp án bị lộ". | 40%. |
| **Nhóm** | Kết luận: CẤM, TRÁNH hay DÙNG (định nghĩa ở mục 1). | CẤM. |

Quy tắc so khớp tên:
- "Tên đầu kia" gồm: tên chính của node (đã bỏ thẻ trong ngoặc ở cuối như `(JAN)`), mã của node (ví dụ `D01974`, `hsa:5743`), và với gen thì thêm các tên đồng nghĩa của NCBI.
- Không phân biệt chữ hoa, chữ thường.
- Tên phải đứng riêng thành từ (hai bên không dính chữ hoặc số), và dài từ 3 ký tự trở lên.

Ví dụ cụ thể: thuốc `D01974` có trường `TARGET` ghi `PTGS2 (COX2) [HSA:5743]`. Dataset có cạnh (D01974, DRUG_TARGET_GENE, HSA:5743). Tên đầu kia là "PTGS2", có trong trường, nên cạnh này được tính là bị lộ.

Các ký hiệu khác trong bảng:
- **"—"**: chưa đo.
- **Khoảng "9–42%"**: dòng đó gộp nhiều trường; hai số là giá trị nhỏ nhất và lớn nhất trong các trường được gộp.
- **In đậm**: con số hoặc kết luận cần chú ý.

Lưu ý khi đọc số:
- Các bảng KEGG (2.1 phần KEGG, 2.2, 2.3, 2.4) đo trên **mẫu 100 node mỗi loại**, không phải toàn bộ.
- Vì mẫu nhỏ, cột valid+test của Kegg50k dựa trên rất ít cạnh: gen 58, thuốc 43, bệnh 54, network 110. Số "0%" ở đó nghĩa là "không thấy trong vài chục cạnh", chưa phải "chắc chắn bằng 0".
- "Node nhắc ≥ 1 hàng xóm" có thể cao trong khi "% cạnh" thấp. Lý do: một node có hàng trăm cạnh, trường chỉ nhắc một hai hàng xóm, nên tính theo cạnh thì bị pha loãng. Cột theo node cho thấy rủi ro rõ hơn.

### 0.3 Kiến thức y sinh tối thiểu

| Thuật ngữ | Nghĩa |
|---|---|
| **Gen, protein** | Gen là một đoạn ADN. Phần lớn gen chứa công thức để tế bào tạo ra một protein, là phân tử thực hiện công việc trong cơ thể. Trong các dataset này, node "gen" đại diện cho cả gen và protein của nó. |
| **Ký hiệu gen** (symbol) | Tên viết tắt chính thức của gen, ví dụ `PLCE1`, `PTGS2`. |
| **Tên đồng nghĩa** (synonym, alias) | Tên khác của cùng một thực thể. Ví dụ PTGS2 còn gọi là COX2; PLCE1 còn gọi là NPHS3. |
| **Vị trí trên nhiễm sắc thể** | Chỗ gen nằm trong bộ gen. `10q23.33` = nhiễm sắc thể số 10, nhánh dài (q), băng 23.33. |
| **Loại gen** (biotype) | Gen tạo ra sản phẩm gì: `protein-coding` (tạo protein), `ncRNA` (tạo ARN không mã hoá protein), `pseudo` (gen giả, không còn hoạt động). |
| **Miền** (domain) | Một đoạn của protein có hình dạng và chức năng riêng, lặp lại ở nhiều protein khác nhau. **Pfam** là danh mục các miền này. |
| **Họ gen / họ protein** | Nhóm các gen hoặc protein giống nhau về cấu trúc do cùng nguồn gốc. Ví dụ họ "Olfactory receptors" (thụ thể khứu giác). |
| **Vị trí trong tế bào** | Nơi protein hoạt động: màng tế bào, nhân, ty thể, … |
| **Pathway** (chu trình) | Một chuỗi phản ứng hoặc tín hiệu do nhiều gen cùng tham gia để làm một việc. Ví dụ "Olfactory transduction" là chuỗi tín hiệu giúp ngửi mùi. |
| **Network** (của KEGG) | Một đoạn ngắn của pathway, viết thành chuỗi gen nối tiếp nhau (ví dụ `EGF -> EGFR -> GRB2 -> …`), thường gắn với một bệnh cụ thể. |
| **Đích của thuốc** (target) | Gen hoặc protein mà thuốc gắn vào để có tác dụng. |
| **Cơ chế tác dụng** | Thuốc làm gì với đích. Ví dụ "COX-2 inhibitor" = chất ức chế protein COX-2. Biết cơ chế là gần như biết đích. |
| **Công dụng điều trị** (efficacy, indication) | Thuốc dùng để chữa bệnh gì hoặc có tác dụng gì. Ví dụ "Anti-inflammatory" = chống viêm. Biết công dụng là gần như biết bệnh. |
| **Biệt dược** (brand name) | Tên thương mại của thuốc do hãng đặt, khác với tên hoạt chất. Ví dụ hoạt chất Olprinone, biệt dược Coretec. |
| **Tên IUPAC** | Tên hoá học đầy đủ theo quy tắc quốc tế, thường rất dài và khó đọc. |

### 0.4 Các nguồn dữ liệu và mã định danh

| Tên | Là gì | Mã định danh |
|---|---|---|
| **NCBI Gene** (`gene_info`) | Danh mục gen của Viện Y tế Quốc gia Mỹ. | Entrez ID, là một số nguyên. Ví dụ PLCE1 = 51196. |
| **KEGG** | Cơ sở dữ liệu của Đại học Kyoto về gen, thuốc, bệnh, pathway. Kegg50k được dựng từ đây. | `HSA:51196` = gen người; `D01974` = thuốc; `H00001` = bệnh; `hsa04740` = pathway; `N00001` = network. |
| **KEGG BRITE** | Các cây phân loại của KEGG. Mỗi cây có mã `br…`, ví dụ `br08303` = cây ATC, `br08403` = cây bệnh theo ICD-11. | — |
| **HGNC** | Tổ chức quốc tế đặt tên chính thức cho gen người. | `HGNC:…` |
| **UniProt** | Cơ sở dữ liệu về protein. Phần **Swiss-Prot** là phần đã được chuyên gia duyệt. | Mã truy cập, ví dụ `P04637`. |
| **Disease Ontology (DO)** | Cây phân loại bệnh mở. Bệnh của Hetionet dùng mã của DO. | `DOID:…` |
| **DrugBank** | Cơ sở dữ liệu về thuốc. Thuốc của Hetionet dùng mã DrugBank. | `DB00982` |
| **`dhimmel/drugbank`** | Bản trích DrugBank dạng bảng do tác giả Hetionet đăng trên GitHub (dữ liệu năm 2015). | — |
| **ATC** | Hệ phân loại thuốc của WHO, 5 cấp từ thô đến chi tiết (xem ví dụ dưới bảng). | Mã ATC, ví dụ `C05AA01`. |
| **ICD-11** | Bảng phân loại bệnh quốc tế của WHO, bản thứ 11. | Ví dụ `2A70`. |
| **MeSH** | Bộ từ khoá chuẩn của Thư viện Y khoa Mỹ dùng để gắn nhãn bài báo. | — |
| **UMLS** | Bộ từ điển gộp của Thư viện Y khoa Mỹ, nối nhiều bộ từ vựng y khoa lại với nhau. Cần xin giấy phép. | **CUI**: mã khái niệm, chữ C và 7 chữ số. Ví dụ `C0001734` = aflatoxin. |
| **Semantic type / semantic group** | Hai mức phân loại của UMLS cho mỗi khái niệm. Type là mức chi tiết (127 loại, ví dụ "Pharmacologic Substance"). Group là mức thô (15 nhóm, ví dụ "Chemicals & Drugs", "Disorders", "Anatomy"). | — |
| **`SRDEF`, `MRCONSO`, `MRDEF`** | Tên file của UMLS. `SRDEF` = định nghĩa của từng semantic type. `MRCONSO` = mọi tên gọi của từng khái niệm. `MRDEF` = định nghĩa của từng khái niệm. | — |
| **NCI Thesaurus (NCIt)** | Bộ từ điển thuật ngữ của Viện Ung thư Quốc gia Mỹ. Tra được theo CUI. | Mã NCIt, ví dụ `C12345` (khác với CUI dù cùng bắt đầu bằng C). |
| **MedGen** | Cổng thông tin của NCBI về bệnh và tình trạng sức khoẻ, sắp xếp theo CUI. | CUI |
| **SuppKG** | Đồ thị tri thức về thực phẩm chức năng, do máy trích từ bài báo PubMed. Mỗi node là một CUI. | CUI |
| **iDISK và node DC** | iDISK là cơ sở dữ liệu thực phẩm chức năng của Đại học Minnesota. Node "DC" trong SuppKG là khái niệm lấy từ iDISK, mã bắt đầu bằng `DC`. | `DC0012155` |
| **`cui2name.json`** | File của nhóm tác giả ADInt, cho biết tên của từng CUI. | CUI |
| **PubChem, InChIKey** | PubChem là cơ sở dữ liệu hoá chất. InChIKey là mã 27 ký tự đại diện cho cấu trúc hoá học, dùng để tra cùng một chất ở nhiều nơi. | — |

Ví dụ 5 cấp ATC cho hydrocortisone bôi trị trĩ:
1. cấp 1, `C` = CARDIOVASCULAR SYSTEM (hệ tim mạch): chỉ cho biết hệ cơ quan;
2. cấp 2, `C05` = VASOPROTECTIVES (thuốc bảo vệ mạch);
3. cấp 3, `C05A` = AGENTS FOR TREATMENT OF HEMORRHOIDS… (thuốc trị trĩ): đã nêu công dụng;
4. cấp 4, `C05AA` = Corticosteroids: nhóm hoá học;
5. cấp 5, `C05AA01` = Hydrocortisone: chính hoạt chất.

Tài liệu chỉ đề xuất dùng cấp 1 vì từ cấp 2 trở đi tên nhóm đã nói thuốc chữa gì.

Giấy phép:
- **CC0 / public domain**: dùng tự do, không cần xin phép.
- **CC BY 4.0**: dùng tự do, phải ghi nguồn.
- **CC BY-NC 4.0**: như trên, nhưng không dùng cho mục đích thương mại.
- **KEGG**: chỉ cho người dùng học thuật; không đăng lại dữ liệu thô.

### 0.5 Tên các quan hệ được nhắc tới

| Dataset | Quan hệ | Nghĩa |
|---|---|---|
| Kegg50k | `DRUG_TARGET_GENE` | thuốc tác động lên gen |
| Kegg50k | `DRUG_TARGET_PATHWAY` | thuốc tác động lên pathway (qua gen đích) |
| Kegg50k | `DRUG_EFFICACY_DISEASE` | thuốc có hiệu quả với bệnh |
| Kegg50k | `PATHWAY_GENE`, `NETWORK_GENE` | gen thuộc pathway / network |
| Kegg50k | `DISEASE_GENE`, `DISEASE_PATHWAY`, `DISEASE_NETWORK` | bệnh liên quan tới gen / pathway / network |
| Kegg50k | `NETWORK_PATHWAY` | network là một phần của pathway |
| Hetionet | `CtD` | Compound treats Disease: thuốc chữa bệnh |
| Hetionet | `CbG` | Compound binds Gene: thuốc gắn vào gen (protein) |
| Hetionet | `GiG` | Gene interacts Gene: hai protein tương tác với nhau |
| SuppKG | `INHIBITS`, `INTERACTS_WITH` | A ức chế B; A tương tác với B |

### 0.6 Nghĩa của từng trường trong các bảng

**Gen (bảng 2.1)**

| Trường | Nguồn | Nội dung | Ví dụ với PLCE1 |
|---|---|---|---|
| `symbol` | NCBI | ký hiệu chính thức | PLCE1 |
| `description` | NCBI | tên đầy đủ | phospholipase C epsilon 1 |
| `Synonyms` | NCBI | các ký hiệu khác | NPHS3, PLCE, PPLC |
| `type_of_gene` | NCBI | loại gen | protein-coding |
| `map_location` | NCBI | vị trí trên nhiễm sắc thể | 10q23.33 |
| `Other_designations` | NCBI | các tên gọi khác của protein | PLC-epsilon-1; pancreas-enriched phospholipase C |
| `MOTIF` | KEGG | các miền Pfam có trong protein | — |
| `ORTHOLOGY` | KEGG | tên nhóm gen cùng chức năng ở nhiều loài (nhóm KO) | phosphatidylinositol phospholipase C, epsilon |
| `POSITION` | KEGG | vị trí trên nhiễm sắc thể (trùng `map_location`) | — |
| `locus_type` | HGNC | loại gen theo cách gọi của HGNC | gene with protein product |
| `gene_group` | HGNC | họ gen | — |
| họ protein (`SIMILARITY`) | UniProt | protein thuộc họ nào | — |
| vị trí trong tế bào | UniProt | nơi protein hoạt động | — |
| miền (`Domain`) | UniProt | các miền của protein | — |
| `keywords` | UniProt | từ khoá gắn cho protein; có cả từ khoá bệnh | — |
| `FUNCTION` | UniProt | đoạn văn mô tả chức năng; hay nhắc protein khác và bệnh | — |
| `PATHWAY` | KEGG | danh sách pathway chứa gen này. **Chính là cạnh `PATHWAY_GENE`.** | Ras signaling pathway; Calcium signaling pathway; … |
| `BRITE` | KEGG | vị trí của gen trong các cây phân loại KEGG; cây này lặp lại danh sách pathway | — |
| `DISEASE` | KEGG | bệnh liên quan tới gen. Chính là cạnh `DISEASE_GENE`. | Nephrotic syndrome |
| `DRUG_TARGET` | KEGG | thuốc nhắm vào gen này. Chính là cạnh `DRUG_TARGET_GENE`. | — |
| `NETWORK`, `ELEMENT` | KEGG | các network chứa gen này. Chính là cạnh `NETWORK_GENE`. | — |

**Thuốc Kegg50k (bảng 2.2)**

| Trường | Nội dung | Ví dụ với Tilmacoxib (D01974) |
|---|---|---|
| `NAME` | mọi tên của thuốc. Thẻ trong ngoặc cho biết loại tên: `JAN`, `USAN`, `INN` = tên hoạt chất chuẩn của Nhật, Mỹ, WHO; `TN` = biệt dược. | Tilmacoxib (JAN/USAN/INN) |
| ATC | vị trí trong cây ATC (xem 0.4) | — |
| `CLASS` | nhóm thuốc theo cơ chế | Anti-inflammatory › NSAID › Selective COX2 inhibitor |
| `EFFICACY` | tác dụng của thuốc, viết ngắn. Dòng con `DISEASE` bên dưới (nếu có) liệt kê bệnh. | Anti-inflammatory, COX-2 inhibitor |
| `COMMENT` | ghi chú tự do | Treatment of osteoarthritis and rheumatoid arthritis |
| `REMARK` | các mã tham chiếu (mã ATC, mã nhóm điều trị của Nhật) | — |
| `FORMULA` | công thức hoá học | C16H19FN2O3S |
| `TARGET` | gen đích. **Chính là cạnh `DRUG_TARGET_GENE`.** | PTGS2 (COX2) [HSA:5743] |
| `PATHWAY` | pathway của gen đích. Chính là cạnh `DRUG_TARGET_PATHWAY`. | Arachidonic acid metabolism |
| `DISEASE` | bệnh thuốc chữa. Chính là cạnh `DRUG_EFFICACY_DISEASE`. | — |
| `BRITE` | vị trí trong các cây phân loại thuốc, trong đó có cây phân loại theo đích | Enzymes › … › PTGS2 (COX2) |

**Bệnh Kegg50k (bảng 2.3)**

| Trường | Nội dung | Ví dụ với H00001 |
|---|---|---|
| `NAME` | tên bệnh và tên đồng nghĩa | B-cell acute lymphoblastic leukemia |
| `CATEGORY` | loại bệnh, rất thô | Cancer |
| `BRITE` – cây ICD-11 | đường đi từ gốc tới bệnh trong bảng phân loại ICD-11 | Neoplasms › Neoplasms of haematopoietic or lymphoid tissues › Precursor lymphoid neoplasms |
| `SUBGROUP` | các bệnh con (dạng cụ thể hơn) | B-cell lymphoblastic lymphoma |
| `SUPERGRP` | bệnh cha (nhóm rộng hơn) | Non-Hodgkin lymphoma |
| `DESCRIPTION` | đoạn văn mô tả bệnh; thường kể tên gen gây bệnh | "… ETV6-RUNX1 fusion …" |
| `GENE`, `DRUG`, `PATHWAY`, `NETWORK` | danh sách gen, thuốc, pathway, network của bệnh. Chính là các cạnh của bệnh. | Methotrexate; Imatinib mesylate; … |

**Pathway và network (bảng 2.4)**

| Trường | Nội dung | Ví dụ |
|---|---|---|
| Pathway `CLASS` | nhóm của pathway, 2 cấp | Organismal Systems; Sensory system |
| Pathway `DESCRIPTION` | đoạn văn mô tả; thường kể tên protein tham gia | — |
| Pathway `GENE`, `DRUG` | danh sách gen, thuốc của pathway. Chính là cạnh. | — |
| Network `TYPE` | loại network: `Reference` = chuỗi bình thường; `Variant` = chuỗi bị thay đổi do đột biến, virus hoặc thuốc | Reference |
| Network `CLASS` | các nhóm bệnh hoặc pathway mà network thuộc về | nt06260 Colorectal cancer |
| Network `DEFINITION` | chuỗi gen của network | EGF -> EGFR -> GRB2 -> SOS -> … |
| Network `GENE`, `DISEASE`, `PATHWAY` | danh sách gen, bệnh, pathway. Chính là cạnh. | — |

**Thuốc Hetionet (bảng 2.5)**

| Trường | Nội dung | Ví dụ |
|---|---|---|
| `type` | dạng thuốc: `small molecule` (phân tử nhỏ, tổng hợp hoá học) hay `biotech` (thuốc sinh học) | small molecule |
| `groups` | tình trạng pháp lý: `approved` (đã được duyệt), `investigational` (đang thử nghiệm), `withdrawn` (đã bị rút), `illicit` (chất cấm), `nutraceutical` (thực phẩm chức năng) | approved, investigational |
| `atc_codes` | mã ATC của thuốc | B01AE06 |
| `categories` | nhóm dược lý theo MeSH; nêu công dụng hoặc cơ chế | Antithrombins; Fibrinolytic Agents |
| Pharmacologic Class | nhóm dược lý lấy từ file Hetionet đầy đủ; nêu cơ chế | Calcium Channel Antagonists |
| `description` | đoạn văn mô tả thuốc; thường nêu bệnh và đích | — |

**Bệnh Hetionet (bảng 2.6)**

| Trường | Nội dung | Ví dụ với hypertension |
|---|---|---|
| `synonym` | tên đồng nghĩa | — |
| `is_a` | bệnh cha trong cây phân loại | artery disease |
| `def` | định nghĩa một câu | An artery disease characterized by chronic elevated blood pressure in the arteries. |

**SuppKG (bảng 2.7)**

| Trường | Nội dung |
|---|---|
| term | chuỗi tên mà SuppKG ghi cho node (đúng 1 chuỗi mỗi node) |
| NCIt synonyms | các tên gọi khác của khái niệm trong NCIt |
| NCIt lớp cha | khái niệm rộng hơn ngay phía trên trong cây NCIt. Với hoá chất, lớp cha thường là cơ chế (Curcumin → "Cyclooxygenase Inhibitor"). |
| NCIt definition | định nghĩa của khái niệm |
| NCIt P302 | thuộc tính "công dụng điều trị được chấp nhận": bệnh mà chất này chữa. `P302` là mã thuộc tính trong file NCIt. |
| MedGen definition, names | định nghĩa và các tên gọi trong MedGen; gần như chỉ có cho nhóm bệnh (Disorders) |

## 1. Cách đánh giá một trường

Một trường được đưa vào hồ sơ nếu thoả cả 3 điều kiện:

1. **Có nguồn thật.** Lấy từ một file tải về, có link và md5. Không viết tay, không dùng LLM.
2. **Mang thông tin riêng của node.** Câu cố định cho cả một loại (ví dụ "Category: Pharmacological substance") không đạt.
3. **Không lộ cạnh.** Hồ sơ Bên 1 dùng chung cho **mọi** bản (full và cả 3 fold). Nếu hồ sơ nhắc tới hàng xóm của node, thì:
   - cạnh valid/test bị lộ khi đánh giá;
   - cạnh train cũng bị lộ ở giai đoạn 2: che cạnh `E_mask` khỏi đồ thị không có tác dụng, vì hồ sơ vẫn ghi cạnh đó.

**Cách đo rò rỉ.** Lấy mẫu node, ghép trường cần thử, rồi đếm số cạnh (train và valid/test) mà tên đầu kia xuất hiện nguyên văn trong trường. Tên đầu kia gồm tên, ID và cả tên đồng nghĩa NCBI nếu là gen; ví dụ `COX2` / `COX-2` cho PTGS2.

Mỗi bảng dưới đây có các cột:
- *phủ*: % node có trường đó;
- *node nhắc ≥ 1 hàng xóm*: % node mà trường nhắc tên ít nhất một hàng xóm;
- *% cạnh train / % cạnh valid+test*: tỉ lệ cạnh có tên đầu kia nằm trong trường.

**Giới hạn của cách đo.** So khớp chữ chỉ bắt được rò rỉ **nguyên văn**. Rò rỉ **theo nghĩa** thì không bắt được, ví dụ "Selective COX2 inhibitor" → cạnh tới PTGS2, hay "Anti-inflammatory" → cạnh tới viêm khớp. Vì vậy các trường mô tả **cơ chế tác dụng** hoặc **công dụng điều trị** được xếp vào nhóm nguy hiểm dù số đo thấp. Bước R5 sẽ đo thêm bằng ablation từng trường, theo từng quan hệ.

**Ba nhóm trường:**
- **CẤM.** Trường chính là danh sách cạnh, hoặc là nguồn gốc dựng ra cạnh của dataset.
- **TRÁNH.** Text tự do hoặc phân loại theo cơ chế / công dụng; lộ nguyên văn hoặc lộ theo nghĩa.
- **DÙNG.** Thuộc tính nội tại, số đo rò rỉ ≈ 0.

## 2. Kết quả theo dataset và loại node

### 2.1 Gene — Kegg50k (8,881) và Hetionet (18,270)

| Nguồn · trường | Phủ | Node nhắc ≥ 1 hàng xóm | % cạnh train | % cạnh valid+test | Nhóm |
|---|---|---|---|---|---|
| NCBI gene_info (đang dùng): symbol, description, Synonyms, type_of_gene, map_location, Other_designations | 89–99.7% | — | — | ≈ 1% (đo cả hồ sơ) | DÙNG (đã chốt câu 2 = A) |
| KEGG gene `MOTIF` (miền Pfam) | 100% | 1% | 0.2% | 0.0% | **DÙNG** |
| KEGG gene `ORTHOLOGY` (tên nhóm KO) | 100% | 4% | 0.3% | 3.4% | DÙNG (mức lộ ngang tên gen) |
| KEGG gene `POSITION` | 100% | 0% | 0% | 0% | trùng NCBI map_location |
| HGNC `locus_type` | 100% | 0% | 0% | 0% | **DÙNG** |
| HGNC `gene_group` (họ gen) | 83.7% | 4% | 0.1% | 0.0% | **DÙNG** (*) |
| UniProt họ protein (SIMILARITY) | 61% | 2% | 0% | 0% | **DÙNG** |
| UniProt vị trí trong tế bào | 85% | 0% | 0% | 0% | **DÙNG** |
| UniProt miền (Domain) | 49% | 0% | 0% | 0% | DÙNG (trùng phần lớn với Pfam) |
| UniProt keywords | 100% | 3% | 0.1% | 0% | TRÁNH: có từ khoá bệnh ("Deafness", "Diabetes mellitus") |
| UniProt `FUNCTION` (đoạn mô tả chức năng) | 88% | **25%** | 1.2% | 0.7% | **TRÁNH**: nhắc tên protein tương tác, pathway, bệnh |
| KEGG gene `PATHWAY` | 90% | 96% | **70%** | **70%** | **CẤM** (= cạnh PATHWAY_GENE) |
| KEGG gene `BRITE` (cây KO, chứa pathway) | 100% | 86% | **69%** | **71%** | **CẤM** |
| KEGG gene `DISEASE`, `DRUG_TARGET`, `NETWORK`, `ELEMENT` | 9–42% | 43–79% | 8–25% | 11–32% | **CẤM** |

(*) Họ gen có tương quan với pathway. Ví dụ họ "Olfactory receptors" gần như trùng với pathway Olfactory transduction. Đây là thuộc tính nội tại của gen, không phải danh sách cạnh. R5 sẽ đo riêng.

Mẫu: Hetionet 100 gen ngẫu nhiên (HGNC, UniProt); Kegg50k 100 gen (KEGG flat file).

### 2.2 Drug — Kegg50k (4,670)

| Trường KEGG DRUG | Phủ | Node nhắc ≥ 1 hàng xóm | % cạnh train | % cạnh valid+test | Nhóm |
|---|---|---|---|---|---|
| `NAME` (mọi tên, có biệt dược) | 100% | 0% | 0% | 0% | **DÙNG** (đang dùng tối đa 4 tên) |
| ATC **cấp 1** (ví dụ "CARDIOVASCULAR SYSTEM") | ~66% | — | — | — | **DÙNG**: rất thô, không nêu bệnh hay đích |
| ATC cấp 2–5 (ví dụ "AGENTS FOR TREATMENT OF HEMORRHOIDS…") | 66% | 11% | 3.0% | 2.9% | TRÁNH: nêu công dụng |
| `CLASS` (ví dụ "Selective COX2 inhibitor") | 77% | 9% | 2.0% | 2.7% | **TRÁNH**: cơ chế = đích (lộ theo nghĩa) |
| `EFFICACY` (ví dụ "Anti-inflammatory, COX-2 inhibitor") | 100% | 7% | 1.5% | 2.3% | **CẤM**: tên quan hệ `DRUG_EFFICACY_DISEASE` cho thấy cạnh này dựng từ chính trường EFFICACY |
| `COMMENT` (ví dụ "Treatment of osteoarthritis…") | 57% | 4% | 0.5% | 3.6% | TRÁNH |
| `REMARK` | 75% | 0% | 0% | 0% | bỏ: chỉ là mã số (mã nhóm điều trị Nhật, ATC code) |
| `FORMULA` | 97% | 0% | 0% | 0% | bỏ: PubMedBERT gần như không hiểu công thức hoá học |
| `TARGET` | 99% | 91% | 32% | **40%** | **CẤM** |
| `PATHWAY`, `DISEASE`, `BRITE` (gồm cây theo đích) | 31–100% | 63–90% | 26–40% | 28–46% | **CẤM** |

**Kết luận:** thuốc chỉ thêm được ATC cấp 1. Mọi trường giàu thông tin hơn đều nói về **đích** hoặc **công dụng**, mà đó chính là 3 quan hệ của thuốc trong Kegg50k (DRUG_TARGET_GENE, DRUG_TARGET_PATHWAY, DRUG_EFFICACY_DISEASE).

### 2.3 Disease — Kegg50k (1,873)

| Trường KEGG DISEASE | Phủ | Node nhắc ≥ 1 hàng xóm | % cạnh train | % cạnh valid+test | Nhóm |
|---|---|---|---|---|---|
| `NAME` (+ tên đồng nghĩa) | 100% | 10% | 2.1% | 0% | **DÙNG** |
| `CATEGORY` (ví dụ "Cancer") | 100% | 0% | 0% | 0% | **DÙNG** |
| `BRITE` – cây ICD-11 (ví dụ "02 Neoplasms › Neoplasms of haematopoietic or lymphoid tissues › Precursor lymphoid neoplasms") | 99% | 11% | 2.3% | 0% | **DÙNG**: chỉ lấy nhánh ICD-11 (br08403), bỏ các nhánh BRITE khác |
| `SUBGROUP` / `SUPERGRP` (bệnh con / bệnh cha) | 21–28% | 5–11% | 0.5–2.1% | 0% | DÙNG |
| `DESCRIPTION` | 100% | **79%** | 22% | **13%** | **TRÁNH**: ví dụ H00001 nêu ETV6, RUNX1, TCF3, BCR, ABL1, KMT2A |
| `GENE`, `DRUG`, `PATHWAY`, `NETWORK` | 22–93% | 11–99% | 2–67% | 0–59% | **CẤM** |

### 2.4 Pathway (329) và Network (448) — Kegg50k

| Trường | Phủ | Node nhắc ≥ 1 hàng xóm | % cạnh train | % cạnh valid+test | Nhóm |
|---|---|---|---|---|---|
| Pathway `CLASS` (ví dụ "Organismal Systems; Sensory system") | 99% | 0% | 0% | 0% | **DÙNG** |
| Pathway `DESCRIPTION` | 76% | **53%** | 1.0% | 1.3% | TRÁNH: kể tên protein trong pathway |
| Pathway `GENE`, `DRUG` | 74–98% | 85–100% | 23–74% | 24–71% | **CẤM** |
| Network `TYPE` (Reference / Variant / …) | 100% | 0% | 0% | 0% | DÙNG (ít thông tin) |
| Network `CLASS` (ví dụ "nt06260 Colorectal cancer") | 100% | 56% | 12.5% | 11.8% | **CẤM**: tên bệnh / pathway liên quan |
| Network `DEFINITION` (ví dụ "EGF -> EGFR -> GRB2 -> …") | 100% | 90% | 22% | **32%** | **CẤM**: chuỗi gen |
| Network `GENE`, `DISEASE`, `PATHWAY` | 73–99% | 96–100% | 15–63% | 12–68% | **CẤM** |

Bản thân tên network đã chứa tên gen (ví dụ "EGF-EGFR-RAS-ERK signaling pathway"): 12.7% cạnh valid/test có tên đầu kia nằm trong tên network. Tên đã được dùng từ bản cũ, và tên là bắt buộc, nên chỉ báo cáo con số này.

### 2.5 Compound — Hetionet (1,524)

Nguồn: `dhimmel/drugbank` (bản trích DrugBank do tác giả Hetionet dựng, phủ 1,524/1,524) và file JSON đầy đủ của Hetionet (có sẵn trên máy) cho Pharmacologic Class. DrugBank chính thức chặn tải tự động (HTTP 403).

| Trường | Phủ | Node nhắc ≥ 1 hàng xóm | % cạnh train | % cạnh valid+test | Nhóm |
|---|---|---|---|---|---|
| `type` + `groups` (ví dụ "small molecule; approved, investigational") | 100% | 0% | 0% | 0% | **DÙNG** |
| ATC **cấp 1** (từ `atc_codes`, tên lấy theo cây ATC của KEGG br08303) | 82% | 0% | 0% | 0% | **DÙNG** |
| `categories` (MeSH, ví dụ "Antithrombins; Fibrinolytic Agents") | 82% | 2% | 0.0% | 0.1% | TRÁNH: công dụng / cơ chế → lộ CtD, CbG theo nghĩa |
| Pharmacologic Class (ví dụ "Calcium Channel Antagonists") | 47% | 5% | 0.1% | 0.1% | **TRÁNH**: cơ chế → lộ CbG theo nghĩa |
| `description` | 100% | **30%** | 0.9% | 0.9% | **TRÁNH** |

Tỉ lệ theo cạnh của Hetionet thấp vì mỗi thuốc có rất nhiều cạnh, nên tỉ lệ bị pha loãng. Cột "node nhắc ≥ 1 hàng xóm" phản ánh rủi ro rõ hơn.

Tên đồng nghĩa có thể lấy thêm từ PubChem theo InChIKey (dhimmel có InChIKey), nhưng **chưa thử**.

### 2.6 Disease — Hetionet (136)

Nguồn: Disease Ontology (`doid.obo`, bản 2026-10-29, CC0), phủ 136/136.

| Trường | Phủ | Node nhắc ≥ 1 hàng xóm | % cạnh train | % cạnh valid+test | Nhóm |
|---|---|---|---|---|---|
| `synonym` | 88% | 8% | 0.0% | 0.0% | **DÙNG** |
| `is_a` (bệnh cha, ví dụ hypertension → "artery disease") | 100% | 1% | 0.0% | 0.0% | **DÙNG** |
| `def` (ví dụ "An artery disease characterized by chronic elevated blood pressure in the arteries.") | 94% | 5% | 0.0% | 0.0% | **DÙNG**: định nghĩa ngắn, mô tả hình thái |

### 2.7 SuppKG v1 (38,915)

Hiện có: tên `cui2name` + 1 term, semantic type và group. iDISK (cho node DC) **không còn tải được**: bản trên kho UMN ghi "no longer available" hoặc "embargoed".

| Nguồn · trường | Phủ | Node nhắc ≥ 1 hàng xóm | % cạnh train | % cạnh valid+test | Nhóm |
|---|---|---|---|---|---|
| NCI Thesaurus (tra theo UMLS CUI): synonyms | 31.9% | 3% | 0.2% | 0.0% | **DÙNG**: lọc bỏ tên hoá học IUPAC dài và mã số (ví dụ "C.I. 75300") |
| NCI Thesaurus: lớp cha | 31.9% | 3% | 0.1% | 0.1% | **DÙNG cho bệnh, giải phẫu, sinh lý, thủ thuật; TRÁNH cho Chemicals & Drugs**: với hoá chất, lớp cha thường là cơ chế, ví dụ Curcumin → "Cyclooxygenase Inhibitor; Tyrosine Kinase Inhibitor", lộ INHIBITS / INTERACTS_WITH theo nghĩa |
| NCI Thesaurus: definition | 27.8% | 14% | 0.8% | 0.6% | DÙNG cho nhóm không phải hoá chất (*); TRÁNH cho Chemicals & Drugs (định nghĩa hoá chất thường kể cơ chế, ví dụ "Curcumin blocks …") |
| NCI Thesaurus: P302 (công dụng điều trị) | ~1% | 18% | 0.8% | 2.2% | **CẤM** |
| MedGen (NCBI): definition, names | 12.9% (chỉ nhóm Disorders, 59% của nhóm) | 8–10% | 0.6–0.7% | 0.6–1.0% | DÙNG (*) |
| NCIt **hoặc** MedGen: có definition | **32.7%** tính cả hoá chất; nếu bỏ definition của hoá chất: 46.3% trong 17,351 node không phải hoá chất, tức **20.7%** toàn bộ | | | | |
| UMLS MRCONSO / MRDEF (cần licence, **đang chờ**) | gần 100% synonyms; definition cao hơn nhiều | — | — | — | DÙNG khi có licence |

(*) Tỉ lệ 14% "node nhắc ≥ 1 hàng xóm" bị thổi phồng. Hàng xóm ở SuppKG thường là từ chung chung ("disease", "growth", "cell"), nên khớp nhầm nhiều.

Độ phủ NCIt theo nhóm:
- Chemicals & Drugs: 27.8%;
- Disorders: 41%;
- Anatomy: 57%;
- Physiology: 20%.

## 3. Nguồn mới đề xuất tải về `raw/`

| Nguồn | Link | Dùng cho | Giấy phép |
|---|---|---|---|
| KEGG flat file (REST `get`) | `https://rest.kegg.jp/get/<id>` (10 mục / lần gọi) | Kegg50k: gene (MOTIF, ORTHOLOGY), drug (ATC cấp 1), disease (CATEGORY, ICD-11, SUBGROUP / SUPERGRP), pathway (CLASS), network (TYPE) | KEGG: chỉ dùng học thuật |
| KEGG BRITE ATC | `https://rest.kegg.jp/get/br:br08303` | tên ATC cấp 1 cho thuốc Hetionet | như trên |
| HGNC complete set | `https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt` | gene: locus_type, gene_group | miễn phí (CC0) |
| UniProt REST | `https://rest.uniprot.org/uniprotkb/<acc>.json?fields=protein_families,cc_subcellular_location,ft_domain` | gene: họ protein, vị trí trong tế bào, miền | CC BY 4.0 |
| Disease Ontology | `https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo` | bệnh Hetionet | CC0 |
| dhimmel/drugbank | `https://raw.githubusercontent.com/dhimmel/drugbank/gh-pages/data/drugbank.tsv` | thuốc Hetionet: type, groups, atc_codes | DrugBank CC BY-NC 4.0 |
| NCI Thesaurus OWL | `https://evs.nci.nih.gov/ftp1/NCI_Thesaurus/Thesaurus.OWL.zip` (46 MB nén, 755 MB giải nén) | SuppKG: synonyms, lớp cha, definition | CC BY 4.0 |
| MedGen | `https://ftp.ncbi.nlm.nih.gov/pub/medgen/MGDEF.RRF.gz`, `MGCONSO.RRF.gz` | SuppKG nhóm Disorders | public domain |
| UMLS bản mới nhất (sau khi có licence) | MRCONSO.RRF, MRDEF.RRF | SuppKG, ADInt: synonyms, definition | licence UMLS |

Các file thử nghiệm đang nằm ở scratchpad của phiên này (`dl_kegg_sample`, `dl_doid`, `dl_hgnc`, `dl_misc`, `dl_medgen`, `dl_ncit`, `dl_uniprot`), chưa chép vào `raw/`.

## 4. Mẫu hồ sơ đề xuất (chỉ gồm trường DÙNG)

- **Gene:** `Gene: PLCE1 (phospholipase C epsilon 1). Synonyms: NPHS3, PLCE, PPLC. Biotype: protein-coding; HGNC locus type: gene with protein product. Location: chromosome 10 (10q23.33). Gene family: <HGNC gene_group>. Protein family: <UniProt>. Domains: <Pfam>. Subcellular location: <UniProt>. Alternative product: <Other_designations, tối đa 2>.`
- **Drug (Kegg50k):** `Drug: Olprinone hydrochloride hydrate. Other names: <tên phụ>; brand name: Coretec. ATC group: <cấp 1>.`
- **Compound (Hetionet):** `Compound: Isotretinoin. Type: small molecule; status: approved. ATC group: <cấp 1>.`
- **Disease (Kegg50k):** `Disease: B-cell acute lymphoblastic leukemia. Synonyms: B-cell acute lymphocytic leukemia. Category: Cancer. ICD-11: Neoplasms > Neoplasms of haematopoietic or lymphoid tissues > Precursor lymphoid neoplasms. Broader disease: Non-Hodgkin lymphoma.`
- **Disease (Hetionet):** `Disease: hypertension. Synonyms: <DO>. Is a: artery disease. Definition: An artery disease characterized by chronic elevated blood pressure in the arteries.`
- **Pathway:** `KEGG pathway: Olfactory transduction. Class: Organismal Systems; Sensory system.`
- **Network:** `KEGG network: EGF-EGFR-RAS-ERK signaling pathway. Type: reference network.`
- **SuppKG:** `Entity: <tên>. Synonyms: <term, NCIt / UMLS>. Semantic group: <…>. Semantic type: <…>. Is a: <lớp cha NCIt>. Definition: <NCIt / MedGen / UMLS>.`

Hồ sơ gen và SuppKG có thể vượt 128 token. Có hai cách xử lý:
- tăng `max_len` của Bên 1 lên 256 (PubMedBERT hỗ trợ 512);
- hoặc cắt theo thứ tự ưu tiên trường.
