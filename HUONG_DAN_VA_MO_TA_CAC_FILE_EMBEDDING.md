# TỔNG HỢP VÀ HƯỚNG DẪN CHI TIẾT CÁC LOẠI EMBEDDING TRONG FUSELINKER VÀ FUSELINKER+

Tài liệu này giải thích chi tiết toàn bộ các file embedding (`.npy`) và dữ liệu đi kèm đã được tạo và lưu trữ trên Google Drive ([Thư mục Embedding](https://drive.google.com/drive/folders/1zP8EW_ZyyWs3okntaUnYwU8GPIxPK69g)), bao gồm:
1. **Bản chất của từng loại embedding là gì?**
2. **Quy trình và phương pháp sinh ra chúng?**
3. **Mục đích sử dụng trong mô hình FuseLinker / FuseLinker+?**

---

## I. TỔNG QUAN PHÂN LOẠI CÁC TỆP EMBEDDING

Toàn bộ các file embedding được chia làm **2 thế hệ chính**:
1. **Thế hệ 1 (FuseLinker gốc):** Sử dụng các embedding văn bản tên thực thể thô kết hợp với **Poincaré embeddings** (biểu diễn đồ thị không gian cong hyperbolic) và **LLM embeddings** (LLaMA2, PMC-LLaMA).
2. **Thế hệ 2 (FuseLinker+ — tiền tố `fp_`):** Bỏ hoàn toàn Poincaré; phân tách thành **Góc nhìn nội tại (Text View `fp_name_*`)** và **Góc nhìn ngoại tại (Graph-Text View `fp_graphtext_*`)** kèm **Đặc trưng cấu trúc số (`fp_graphfeat_*`)**, chia out-of-fold (fold0, fold1, fold2) để chống rò rỉ dữ liệu tuyệt đối.

---

## II. CHI TIẾT TỪNG LOẠI EMBEDDING

### 1. Nhóm Embedding Tên Thực Thể (`fp_name_*` và `*_pretrained_embeddings_*`)

* **Tên file đại diện:**
  - FuseLinker+: `fp_name_pubmedbert_768.npy`, `fp_name_bert_768.npy`, `fp_name_flant5_768.npy`
  - FuseLinker gốc: `pubmedbert_pretrained_embeddings_768.npy`, `bert_pretrained_embeddings_768.npy`, `flant5_pretrained_embeddings_768.npy`
  - Các bản LLM lớn: `llama2_pretrained_embeddings_4096.npy`, `pmcllama_pretrained_embeddings_4096.npy`, `medllama_pretrained_embeddings_4096.npy`
* **Kích thước:**
  - $N \times 768$ (đối với PubMedBERT, BERT, Flan-T5)
  - $N \times 4096$ (đối với LLaMA2, PMC-LLaMA, MedLLaMA)  
  *(Trong đó $N$ là tổng số lượng node của dataset)*.
* **Bản chất:**
  - Đại diện cho **Góc nhìn thực thể nội tại (Intrinsic / Text-centric View)**. Trả lời câu hỏi: *"Node này là thực thể y sinh gì?"*.
  - Hoàn toàn độc lập với các cạnh đồ thị, chỉ phụ thuộc vào tên gọi và ngữ nghĩa từ vựng của node.
* **Cách sinh ra:**
  1. **Bước 1 (Chuẩn hóa tên):** Đọc từ các nguồn dữ liệu gốc y sinh chuẩn (`names.py`):
     - Gen: Ghép ký hiệu chuẩn và mô tả chức năng từ NCBI Gene (`SYMBOL (description)`).
     - Thuốc / Hợp chất: Lấy tên chuẩn DrugBank/KEGG Drug, làm sạch biệt dược.
     - Bệnh: Tên chuẩn DOID / MeSH.
     - SuppKG: Tên preferred UMLS/iDISK từ `cui2name.json` và mảng `terms`.
  2. **Bước 2 (Mã hóa):** Đưa chuỗi tên qua mô hình ngôn ngữ (Tokenizer $\to$ Transformer Encoder) $\to$ Trích xuất vector biểu diễn (Mean-pooling có attention mask) $\to$ Chuẩn hóa $L_2$ (`encode.py`).
* **Mục đích sử dụng:**
  - Khởi tạo vector đặc trưng ban đầu (`pretrained_text_embeddings`) cho mỗi node trong KG, giải quyết bài toán khởi đầu lạnh (cold-start).
  - Đóng vai trò là nhánh văn bản (Text branch) trong cơ chế Gated Fusion hoặc Contrastive Learning giữa Text và Graph.

---

### 2. Nhóm Embedding Văn Bản Hóa Đồ Thị (`fp_graphtext_*`)

* **Tên file đại diện:**
  - `fp_graphtext_pubmedbert_768_full.npy` (bản dùng cho suy luận / test)
  - `fp_graphtext_pubmedbert_768_fold0.npy`, `fold1.npy`, `fold2.npy` (bản out-of-fold dùng cho huấn luyện)
  - Tương tự cho `bert` và `flant5`.
* **Kích thước:** $N \times 768$.
* **Bản chất:**
  - Đại diện cho **Góc nhìn cấu trúc ngoại tại (Extrinsic / Graph-centric View)**. Trả lời câu hỏi: *"Node này đứng ở đâu và tương tác với ai trong mạng?"*.
  - Được sinh ra bằng cách dịch cấu trúc kết nối láng giềng của node thành ngôn ngữ tự nhiên rồi encode qua Language Model.
* **Cách sinh ra:**
  1. **Bước 1 (Chống rò rỉ dữ liệu):** Chia tập cạnh `train` thành 3 fold độc lập (`folds.py`).
  2. **Bước 2 (Văn bản hóa láng giềng `verbalize.py`):** Với mỗi node, gom các cạnh nối theo từng nhóm `(loại quan hệ, chiều)`. Với mỗi nhóm, chọn top hàng xóm có bậc cao nhất và sinh thành câu văn tự nhiên:
     > `"<Loại node>. <Cụm từ quan hệ>: hàng_xóm_1, hàng_xóm_2, hàng_xóm_3..."`
     > *(Ví dụ: `"Gene. is part of pathways: Calcium signaling pathway, cAMP signaling pathway."`)*  
     Nếu node không có cạnh nào thì sinh: `"<Loại node>. No known connections."`.
  3. **Bước 3 (Mã hóa và Tổng hợp đoạn `encode.py`):**
     - Đưa từng đoạn câu qua PubMedBERT để lấy vector $768$ chiều.
     - Tính tổng có trọng số giữa các đoạn quan hệ theo công thức:
       $$x_{\text{graph}} = \sum_{r} \log(1 + n_r) \cdot x_r$$
       (với $n_r$ là số lượng hàng xóm thực tế của quan hệ đó).
     - Chuẩn hóa vector kết quả về độ dài đơn vị $L_2 = 1.0$.
* **Mục đích sử dụng:**
  - **Thay thế hoàn toàn cho Poincaré embeddings**.
  - Đưa thông tin cấu trúc đồ thị về cùng không gian vector ngữ nghĩa $768$ chiều với nhánh Text, giúp mô hình dễ dàng dung hợp (fusion) và học tương phản (contrastive learning) mà không gặp bất tương thích hình học.
  - Các bản `fold0, fold1, fold2` đảm bảo khi huấn luyện cross-validation, embedding của node không bị rò rỉ thông tin từ các cạnh nằm trong tập kiểm thử của fold đó.

---

### 3. Nhóm Vector Đặc Trưng Cấu Trúc Số (`fp_graphfeat_*`)

* **Tên file đại diện:**
  - `fp_graphfeat_full.npy`, `fp_graphfeat_fold0.npy`, `fp_graphfeat_fold1.npy`, `fp_graphfeat_fold2.npy`
* **Kích thước:**
  - `kegg50k`: $N \times 28$
  - `hetionet_aligned`: $N \times 32$
  - `suppkg_v1`: $N \times 38$
* **Bản chất:**
  - Các chỉ số topo hình học số học chính xác của node trên đồ thị `train`.
* **Cách sinh ra (`features.py`):**
  Tính toán trực tiếp từ ma trận kề của đồ thị `train`:
  - Thống kê bậc: $\log(1 + \text{deg})$, $\log(1 + \text{in\_deg})$, $\log(1 + \text{out\_deg})$.
  - Phân bố quan hệ: Tỷ lệ từng loại cạnh trong tập láng giềng vào/ra (`frac_<rel>_in`, `frac_<rel>_out`).
  - Trung tâm & Phân cụm: `PageRank` ($\log$), chỉ số lõi mạng `core_number` ($k$-core), hệ số phân cụm tam giác `clustering`.
  - Cờ trạng thái: `no_edges` (node cô lập), `no_in_edges`, `no_out_edges`.
  - Toàn bộ được chuẩn hóa Z-score (fit mean/std trên `train`, áp dụng cho các fold).
* **Mục đích sử dụng:**
  - Ghép nối trực tiếp (concatenate) với vector text-đồ thị hoặc đưa qua MLP để bổ sung các đặc trưng topo toàn cục chính xác mà mô hình ngôn ngữ không thể đếm được.

---

### 4. Nhóm Poincaré Embeddings (`poincare_embeddings.npy` — Thế hệ cũ)

* **Tên file:** `poincare_embeddings.npy` (có trong `hetionet`, `suppkg`, `adint`).
* **Kích thước:** $N \times d$ (50 hoặc 100 chiều).
* **Bản chất:**
  - Biểu diễn node trong không gian hyperbolic (mô hình đĩa/quả cầu Poincaré).
* **Cách sinh ra:**
  - Huấn luyện thuật toán Riemannian Optimization (RSGD) dựa trên các cạnh đồ thị tri thức để cực tiểu hóa hàm khoảng cách hyperbolic:
    $$d_H(u, v) = \text{arcosh}\left(1 + 2 \frac{\|u - v\|^2}{(1 - \|u\|^2)(1 - \|v\|^2)}\right)$$
* **Mục đích sử dụng:**
  - Trong FuseLinker gốc, Poincaré embedding đóng vai trò là `pretrained_domain_embeddings` (knowledge view). Nó mô hình hóa rất tốt các phân cấp hình cây (taxonomy/ontology).
  - *Lưu ý:* Sang thế hệ FuseLinker+, Poincaré bị loại bỏ vì gặp khó khăn khi ngoại suy cho node mới (out-of-graph) và khó dung hợp trực tiếp với vector Euclid của Text Transformer.

---

### 5. Nhóm Quan Hệ (`*_relation_embeddings_768.npy`)

* **Tên file:**
  - `pubmedbert_relation_embeddings_768.npy`, `bert_relation_embeddings_768.npy`, `flant5_relation_embeddings_768.npy`
* **Kích thước:** $R \times 768$ ($R$ là số lượng loại quan hệ trong tập dữ liệu: Hetionet 24, Kegg50k 36, SuppKG 21).
* **Bản chất & Cách sinh:**
  - Đưa tên mô tả của từng loại quan hệ (ví dụ: `"treats"`, `"causes"`, `"upregulates"`, `"participates in"`) qua Language Model tương ứng để lấy vector ngữ nghĩa.
* **Mục đích sử dụng:**
  - Dùng để khởi tạo ma trận quan hệ trong các lớp RGCN (Relational Graph Convolutional Network) và các hàm chấm điểm liên kết (TransE, DistMult, RotatE) trong bài toán dự đoán liên kết (Link Prediction).

---

### 6. File Hoán Vị Chỉ Số (`row_permutation_from_original.npy`)

* **Nơi xuất hiện:** `hetionet_aligned/`
* **Bản chất & Mục đích:**
  - Mảng 1 chiều chứa chỉ số hoán vị ($N$ phần tử) giúp ánh xạ 1-1 giữa thứ tự node trong bộ Hetionet gốc của tác giả và thứ tự chuẩn theo quy tắc xuất hiện lần đầu (first-appearance) của FuseLinker Plus.

---

## III. BẢNG TỔNG KẾT VAI TRÒ TRONG KIẾN TRÚC FUSELINKER

```
                      +---------------------------------------+
                      |       Entity Node v trong KG          |
                      +-------------------+-------------------+
                                          |
                   +----------------------+----------------------+
                   |                                             |
                   v                                             v
     [BÊN 1: Intrinsic / Text View]                [BÊN 2: Extrinsic / Graph View]
      File: fp_name_pubmedbert_768.npy              File: fp_graphtext_pubmedbert_768_*.npy
     (Tên chuẩn, Sinh học, Vị trí NST)             (Top láng giềng đặc thù + Quy mô n_r)
                   |                                             |
                   +----------------------+----------------------+
                                          |
                                          v
                           +------------------------------+
                           |     Gated Fusion Module      | <--- Phối hợp đặc trưng số
                           |     / Contrastive Learning   |      (fp_graphfeat_*.npy)
                           +--------------+---------------+
                                          |
                                          v
                           +------------------------------+
                           |  RGCN / Link Prediction Head | <--- Khởi tạo ma trận quan hệ
                           |      (Dự đoán cạnh mới)      |      (*_relation_embeddings_*.npy)
                           +------------------------------+
```

| Tên nhóm file | Chiều | Đầu vào sinh ra | Vai trò trong mô hình |
|---|:---:|---|---|
| `fp_name_*` | 768 / 4096 | Tên chuẩn + Phân loại y sinh | **Text View:** Bản chất nội tại của thực thể, giải quyết cold-start |
| `fp_graphtext_*` | 768 | Cạnh train láng giềng văn bản hóa | **Graph View:** Vị trí và tương tác mạng, thay thế Poincaré |
| `fp_graphfeat_*` | 28–38 | Thống kê topo cạnh train | **Graph Structure:** PageRank, $k$-core, bậc, phân bố quan hệ |
| `*_relation_*` | 768 | Tên quan hệ KG | **Relation Init:** Khởi tạo toán tử quan hệ cho RGCN/Scorer |
| `poincare_*` | 50–100 | Đồ thị phân cấp Hyperbolic | **Baseline cũ:** Knowledge embedding dạng hình học hyperbol |
