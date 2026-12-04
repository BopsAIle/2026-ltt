# Nhiệm vụ: cài đặt và đánh giá FuseLinker+ (Bản Đặc Tả Nhiệm Vụ & Kế Hoạch Chuẩn Nhất)

> [!NOTE]
> **Đồng bộ hóa & Cập nhật trạng thái dự án (2026-11-18):**
> Toàn bộ các Task 1 đến Task 6 theo đặc tả dưới đây đã được triển khai hoàn tất trong gói `fuselinker_plus/`, kiểm chứng 100% unit tests và nghiệm thu thực nghiệm đầy đủ:
> - **Đặc tả kỹ thuật & Toán học chi tiết:** Tham chiếu [model.markdown](file:///home/anhlq/Documents/2026-ltt/plan/model.markdown)
> - **Báo cáo kết quả thực nghiệm toàn diện (36 runs Kegg50k + 7 runs SuppKG_v1):** Tham chiếu [tien_trinh_fuselinker_plus.md](file:///home/anhlq/Documents/2026-ltt/plan/tien_trinh_fuselinker_plus.md)
> - **Giải thích chi tiết các thước đo & cấu hình ablation:** Tham chiếu [explain_train_fuselinker_plus.md](file:///home/anhlq/Documents/2026-ltt/plan/explain_train_fuselinker_plus.md)
> - **Quy chuẩn tạo embedding rich 768d:** Tham chiếu [quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md](file:///home/anhlq/Documents/2026-ltt/plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md)

Bạn là kỹ sư ML. Nhiệm vụ là cài đặt **FuseLinker+**, một bản cải tiến của FuseLinker cho bài toán link prediction trên knowledge graph y sinh. Sau đó chạy thí nghiệm để biết từng thành phần mới thật sự đóng góp bao nhiêu. Thiết kế dưới đây đã được chủ dự án chốt dựa trên quy chuẩn tạo embedding mới nhất (đối chiếu tài liệu hợp nhất [quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md](file:///home/anhlq/Documents/2026-ltt/plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md)). Phần nào được đánh dấu **giả định** thì cài đúng như mô tả, nhưng nêu lại trong báo cáo cuối để chủ dự án xác nhận.

Mỗi task kết thúc bằng một **tiêu chí hoàn thành**. Chỉ chuyển sang task tiếp theo khi tiêu chí đó đã đạt và đã kiểm chứng bằng output thật, không phải bằng suy luận.

## Hai nguồn đầu vào của mỗi node

FuseLinker+ nhận **hai embedding** độc lập cho mỗi node. Cả hai đều do cùng một encoder ngôn ngữ sinh ra ($N \times 768$, chuẩn hóa $L_2 = 1.0$):

| Ký hiệu | Tên gọi trong plan | File chuẩn (`--embedding_tag rich`) | Bản chất ngữ nghĩa | Nội dung & Quy chuẩn trích xuất |
|---|---|---|---|---|
| $t_v$ | **Text Embedding (Hồ sơ thực thể nội tại / Intrinsic View)** | `fp_name_rich_<encoder>_768.npy` | Trả lời câu hỏi: *"Bản thân node này là thực thể y sinh gì?"* | Encode **hồ sơ thuộc tính nội tại** của node: Tên chuẩn, tên đồng nghĩa, tên khác / sản phẩm protein, họ gen (HGNC), họ protein (UniProt), định nghĩa phân loại (DOID, NCIt). **Tuyệt đối không dùng cạnh đồ thị**, loại bỏ hoàn toàn câu Category cố định (chống loãng token), loại bỏ cơ chế tác dụng và đích phân tử (chống rò rỉ). Bao phủ 100% node kể cả node cô lập. Đặt `max_len = 256`. Dùng **1 bản duy nhất** cho cả train và eval. |
| $g_v$ | **Graph Embedding (Ngữ cảnh cấu trúc đồ thị / Extrinsic View)** | `fp_graphtext_rich_<encoder>_768_full.npy` *(bản eval)*<br/>`fp_graphtext_rich_<encoder>_768_fold{0,1,2}.npy` *(bản out-of-fold)* | Trả lời câu hỏi: *"Node này đứng ở đâu và tương tác với ai trong mạng?"* | Encode **ngữ cảnh topo mạng**: Mở đầu bắt buộc bằng **Mỏ neo định danh (Anchor Identity)** (tên + loại + bậc + vai trò mạng `role`) để triệt tiêu hoàn toàn sụp đổ biểu diễn ở node bậc 0 và node chia sẻ chung hàng xóm. Tiếp theo là các đoạn quan hệ theo **Chiến lược Xếp hạng Lai (Hybrid Specificity)**: 2 Hub (bậc cao nhất) + 3 Đặc thù (bậc thấp nhất), phân cách bằng `; `, không lặp lại tiền tố `{type}. `. Mã hóa từng đoạn rồi gộp có trọng số $w = \log(1 + n_r)$ và chuẩn hóa $L_2 = 1.0$. |

### Ví dụ ngữ cảnh cấu trúc đồ thị ($g_v$) chuẩn mới:

**Trường hợp A: Node có bậc trung bình/cao (Gen `PLCE1` trong Kegg50k):**
```text
[Đoạn 0 - Anchor (weight = log(1 + 9))]:
Graph Context: Node 'PLCE1 (phospholipase C epsilon 1)' (Gene) has 9 connections (in: 9, out: 0, role: moderate-degree bridge).

[Đoạn 1 - Pathway (weight = log(1 + 8))]:
is part of pathways (8 connections): Inositol phosphate metabolism; AGE-RAGE signaling pathway in diabetic complications; Phosphatidylinositol signaling system; general hubs: Calcium signaling pathway; cAMP signaling pathway.

[Đoạn 2 - Disease (weight = log(1 + 1))]:
is associated with diseases (1 connection): Nephrotic syndrome.
```

**Trường hợp B: Node cô lập trong tập train (Degree = 0, có ở Hetionet và SuppKG):**
```text
[Đoạn 0 - Anchor (weight = log(1 + 1))]:
Graph Context: Node 'Zanamivir' (Compound) is an isolated entity with 0 connections in the training network.
```
*(Khác biệt cốt lõi: Nhờ có tên thực thể `'Zanamivir'` làm mỏ neo, PubMedBERT ánh xạ node về không gian ngữ nghĩa phù hợp, triệt tiêu hoàn toàn hiện tượng vector trùng khít 100% như câu `"No known connections"` của bản cũ).*

- `<encoder>` $\in$ {`pubmedbert`, `bert`, `flant5`}. Mặc định là `pubmedbert`. Hai file luôn dùng **cùng một encoder**.
- Mỗi file có $N \times 768$ phần tử, kiểu `float32`. Mỗi hàng đã chuẩn hoá $L_2 = 1.0$. Thứ tự hàng trùng với thứ tự `Data` (`entity2index.pkl`).
- Mã nguồn pipeline tạo embedding nằm ở `ROOT/fuselinker_plus/embeddings/` (`names_rich.py`, `verbalize_rich.py`, `build_rich.py`, `checks_rich.py`).
- Tài liệu quy chuẩn chi tiết:
  - [quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md](file:///home/anhlq/Documents/2026-ltt/plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md) (Bản hợp nhất chuẩn nhất ngày 16/11/2026).
  - [mo_ta_chi_tiet_2_loai_embedding_va_truong_du_lieu.md](file:///home/anhlq/Documents/2026-ltt/plan/mo_ta_chi_tiet_2_loai_embedding_va_truong_du_lieu.md).
  - [nguon_du_lieu_bo_sung_node.md](file:///home/anhlq/Documents/2026-ltt/plan/nguon_du_lieu_bo_sung_node.md).
- Trong toàn bộ plan, mọi chỗ nói "hai nguồn" hay "hai embedding" đều là **Text Embedding (nội tại)** và **Graph-text Embedding (cấu trúc đồ thị)**. **Tuyệt đối loại bỏ Poincaré embedding** (không tạo, không nạp, không dùng kể cả cho baseline).

## Bối cảnh mã nguồn

Gốc workspace: `/home/anhlq/Documents/2026-ltt/` (gọi tắt là `ROOT`).

- Mã FuseLinker nằm ở `ROOT/FuseLinker2026/fuselinker/`. Chỉ đọc, không sửa thư mục này.
  - `task_node_mask/model.py`: `TextEmbeddingAutoencoder`, `EmbeddingLayer` (trộn hai embedding đầu vào bằng hệ số $w$ cố định), `RGCN` (DGL `RelGraphConv`, regularizer `bdd`), `LinkPredict` (DistMult + BCE + L2).
  - `task_node_mask/train_base.py`: tương đương `main.py` gốc. Vòng train trên subgraph sample, đánh giá cuối cùng. Hai embedding được nạp qua cờ `--text_embedding_file` và `--knowledge_embedding_file`.
  - `task_node_mask/train_upgrade_base2.py`, `task_node_mask/model_base2.py`: bản thử nghiệm kết hợp nhánh PPR chạy trên toàn đồ thị rồi gather về subgraph của R-GCN (`h_ppr = h_ppr_full[node_ids]`).
  - `task_degree_edge/model_base4.py`, `task_degree_edge/train_upgrade.py`: có cơ chế PPR toàn đồ thị loại bỏ cặp node bị che của batch hiện tại (`context_graph`, `masked_pairs`, `_PPRDiffusion`), rồi cắt về các node của subgraph. Đọc kỹ để tham khảo cách viết.
  - `common/myutils.py`: dựng đồ thị (`build_graph`, thêm cạnh ngược, quan hệ ngược $r + \text{num\_rels}$), lấy mẫu subgraph và sinh negative sample trên subgraph (`generate_sampled_graph_and_labels`, `negative_sampling`), đánh giá filtered (`calc_mrr`, `filter`).
  - `common/data_loader.py`: class `Data` gán chỉ số cho entity và relation.
  - `common/paths.py`: `resolve_data_dir` (tên dataset $\to$ `fuselinker/<data>/`).
- `task_degree_edge/lukepi_graph.py` có hàm `generate_lukepi_masked_graph_and_labels` lấy mẫu subgraph, che một phần cạnh và sinh nhãn phân loại quan hệ kèm lớp "cạnh giả". Chỉ tham khảo.
- Không sửa thư mục `ROOT/fuselinker_plus/embeddings/` (đã hoàn thiện và test xanh).
- Môi trường: Linux, server GPU 24GB VRAM, venv `ROOT/FuseLinker2026/.venv` (Python 3.10.12, torch 2.1.2+cu121, DGL 2.1.0+cu121, có CUDA).

### Dữ liệu

| Bộ | File | Số node (= số dòng embedding) | Cạnh train / valid / test | Số quan hệ | Đặc điểm phân bố bậc & node cô lập trong train |
|---|---|---|---|---|---|
| Kegg50k | `kegg50k/{train,valid,test}.txt` | 16,201 | 57,080 / 3,000 / 3,000 | 9 | Đuôi dài: 50% node bậc $\le 2$, hub lớn nhất 1,958. **100% node có cạnh trong train (0 node bậc 0)**. |
| suppkg_v1 | `suppkg_v1/{train,valid,test}.tsv` | 38,915 | 268,692 / 33,579 / 33,612 | 15 | Hub lớn nhất 3,611. **Có 2,877 node cô lập bậc 0 trong train (7.39%)** và $\approx 1.5$k triple test/valid chứa node chưa xuất hiện trong train ($c_2, c_3$). |
| hetionet_aligned | `hetionet_aligned/{train,valid,test}.tsv` | 19,930 | 449,520 / 56,208 / 56,378 | 13 | Có 287 node cô lập bậc 0 trong train (1.44%). Đã có đủ embedding rich. |

- Cả ba đều là file phân cách bằng tab, không có header, mỗi dòng theo cấu trúc `head<TAB>relation<TAB>tail`.
- Mỗi thư mục dataset có `fp_manifest_rich.json` (và bản cũ `fp_manifest.json`), `fp_checks_rich.json`, `fp_names_rich.json`, `fp_texts_rich_*.jsonl`, `fp_graphfeat_rich_*.npy`, `fp_folds.tsv`.
- **Chỉ dùng hai file** ở mục "Hai nguồn đầu vào" (phiên bản `rich`). Không dùng các file `.npy` cũ khác (`poincare_embeddings.npy`, `*_pretrained_embeddings_*.npy`, các bảng text không có anchor).

### Bẫy đã biết

1. **Thứ tự dòng embedding:** Dòng thứ $i$ của file `.npy` ứng với entity có chỉ số $i$ do `Data` gán. `Data` gán chỉ số theo thứ tự xuất hiện lần đầu khi duyệt `pd.concat([train, valid, test])`. Phải đọc dữ liệu đúng như `train_base.py` (`pd.read_csv(path, sep='\t', header=None)`, nối theo thứ tự train, valid, test) rồi dùng lại `Data`. Lưu ý `train_base.py` gán cứng đuôi `.tsv`, nhưng Kegg50k dùng `.txt` (đã xử lý trong `fdata.split_paths`).
2. **Rò rỉ test trong `train_base.py`:** Khi đánh giá, script gốc chạy R-GCN trên đồ thị dựng từ **cạnh test** (`test_graph = myutils.build_graph(..., test_data_np)`). Vì vậy số liệu kiểu MRR $\approx 0.73$, Hits@10 $\approx 0.95$ trong các log cũ bị thổi phồng và không dùng làm baseline được. Mọi lần đánh giá trong dự án này phải lan truyền thông tin trên đồ thị chỉ gồm cạnh train.
3. **DistMult gốc đã là dự đoán cạnh bị che:** `generate_sampled_graph_and_labels` chỉ đưa `graph_split_size` (0.5) số cạnh sample vào đồ thị R-GCN, nhưng dùng tất cả cạnh sample làm positive. Vì vậy head dự đoán cạnh mask ở đây phân loại **loại quan hệ**, không lặp lại bài toán có/không có cạnh.
4. **Giao thức đánh giá của FuseLinker dễ:** Mỗi đáp án đúng chỉ được xếp hạng với `neg_sample_size_eval` (100) ứng viên âm lấy ngẫu nhiên từ các node có trong tập test. Giao thức này thưởng cho thiên lệch độ phổ biến của node. Vì vậy phải báo thêm kết quả xếp hạng với toàn bộ node (`full` filtered ranking).
5. `train_base.py` ghi đè các file `.pkl` trong thư mục dữ liệu. Code mới tuyệt đối không ghi gì vào thư mục dữ liệu.
6. **Vấn đề rò rỉ cạnh subgraph của bản `full` và Giải pháp Out-of-Fold:**
   - **Bản `full`:** Text-đồ thị `full` liệt kê hàng xóm theo **toàn bộ train**. Khi một iteration giấu một nửa cạnh của subgraph để mô hình dự đoán, $g_v$ bản `full` vẫn "nhìn thấy" các cạnh đó trong text.
   - **Valid/test hoàn toàn sạch:** Bản `full` chỉ dựng từ train và không chứa cạnh valid/test (đã kiểm chứng $0$ vi phạm bộ ba trong `fp_checks_rich.json`).
   - **Bản out-of-fold (`fold0`, `fold1`, `fold2`):** Hệ thống **đã dựng sẵn** 3 bảng fold out-of-fold `fp_graphtext_rich_<encoder>_768_fold{0,1,2}.npy` và `fp_folds.tsv` cho cả 3 bộ dữ liệu. Mọi cạnh thuộc fold $k$ đều vắng mặt hoàn toàn trong văn bản của bảng `fold{k}`.
   - Chiến lược: Ở Task 5 (ablation), chạy trước trên bản `full` để so sánh trực diện công bằng giữa các thành phần kiến trúc, đồng thời theo dõi chỉ số $\gamma$ trung bình để kiểm tra xem mô hình có bị ỷ lại vào $g_v$ hay không. Sau đó tiến hành chạy đối chiếu với bản out-of-fold.
7. **BatchNorm trong các Projector khi vừa chạy toàn đồ thị (PPR) vừa chạy subgraph:**
   - Nếu gọi các Projector (`nn.BatchNorm1d`) trên toàn bộ $N$ node (cho nhánh PPR) ở chế độ `train()`, running stats của `BatchNorm1d` sẽ bị thay đổi khác với khi chỉ chạy trên `uniq_v` của subgraph. Tạm chuyển `BatchNorm1d` sang `eval()` khi encode toàn đồ thị cho PPR, hoặc chỉ cập nhật BN trên các node của subgraph (tham khảo `task_degree_edge/model_base4.py:755-770`).

## Kiến trúc FuseLinker+ (Lai: PPR toàn đồ thị + R-GCN & Loss trên subgraph)
## Kiến trúc FuseLinker+ (Không gian ẩn 384d & Quy trình 2 Giai đoạn: Pre-train $\to$ Fine-tune)

### Sơ đồ kiến trúc trực quan (Model Architecture Diagram)
Nhằm tối ưu hóa sức chứa biểu diễn cho mạng đồ thị y sinh phức tạp, đồng thời giải quyết triệt để vấn đề xung đột gradient khi huấn luyện nhiều hàm loss cùng lúc:
- **Kích thước không gian ẩn:** Đặt chuẩn **$d = 384$** (thay cho $200$ chiều cũ). $384$ là điểm vàng: bằng đúng một nửa của $768$ ($768/2 = 384$), tối ưu Tensor Core, tăng gần gấp đôi sức chứa cho DistMult và R-GCN mà chỉ tiêu tốn $\approx 4.5$ GB VRAM trên GPU 24GB.
- **Cấu trúc mạng chiếu (Funnel Projector Bottleneck):** Cả $t_v$ và $g_v$ đều qua MLP hình phễu **$768 \to 512 \to 384$** (thay vì $768 \to 768 \to 384$). Nấc trung gian $512$ giúp nén mượt mà thông tin dư thừa của text trước khi đưa về không gian topo $384$ chiều.
- **Quy trình Huấn luyện 2 Giai đoạn (Two-Stage Training):**
  - **Giai đoạn 1 (Self-Supervised Pre-training):** Huấn luyện 3 hàm loss tự giám sát ($L_{\text{CL}}, L_{\text{mask}}, L_{\text{deg}}$) để căn chỉnh hai view và học biểu diễn topo mạng.
  - **Giai đoạn 2 (Target Task Fine-tuning):** Nạp trọng số backbone đã pre-train, **chỉ huấn luyện DUY NHẤT hàm loss mục tiêu $L_{\text{DM}}$**.

---

### Sơ đồ kiến trúc 2 Giai đoạn trực quan (Two-Stage Architecture Diagram)

```mermaid
flowchart TD
    subgraph S1["1. ĐẦU VÀO ĐỘC LẬP (N x 768)"]
        TV["Text Embedding t_v (N x 768)\nHồ sơ thực thể nội tại (Intrinsic View)"]
        GV["Graph-Text Embedding g_v (N x 768)\nNgữ cảnh cấu trúc đồ thị (Extrinsic View)"]
    end
    subgraph STAGE1["GIAI ĐOẠN 1: SELF-SUPERVISED PRE-TRAINING (1,500 - 2,000 iterations)"]
        direction TB
        subgraph IN1["Đầu vào độc lập"]
            TV1["t_v: Text Profile (N x 768)"]
            GV1["g_v: Graph-Text (N x 768)"]
        end

    subgraph S2["2. CHIẾU VỀ d CHIỀU (PROJECTORS)"]
        PROJ_T["Text Projector (MLP)\n768 -> 2d -> d -> t_v"]
        PROJ_G["Graph-Text Projector (MLP)\n768 -> 2d -> d -> g_v"]
        TV --> PROJ_T
        GV --> PROJ_G
    end
        subgraph PROJ1["Funnel Projectors (768 -> 512 -> 384)"]
            PT1["Text Projector: 768 -> 512 -> 384"]
            PG1["Graph Projector: 768 -> 512 -> 384"]
            TV1 --> PT1
            GV1 --> PG1
        end

    subgraph S3["3. CĂN CHỈNH CONTRASTIVE (InfoNCE)"]
        NORM_T["L2 Normalize:\nt_tilde = t_v / ||t_v||"]
        NORM_G["L2 Normalize:\ng_tilde = g_v / ||g_v||"]
        CL["InfoNCE đối xứng trên uniq_v\nLoss L_CL (tau = 0.1)"]
        PROJ_T -->|"t_v"| NORM_T
        PROJ_G -->|"g_v"| NORM_G
        NORM_T --> CL
        NORM_G --> CL
    end
        subgraph CL_BLOCK["Căn chỉnh góc nhìn (Cross-View Alignment)"]
            NORM_T["L2 Normalize t_tilde"]
            NORM_G["L2 Normalize g_tilde"]
            CL["InfoNCE đối xứng trên uniq_v\nLoss L_CL (tau = 0.1)"]
            PT1 --> NORM_T --> CL
            PG1 --> NORM_G --> CL
        end

    subgraph S4["4. GATED FUSION ĐỘNG"]
        GATE["Cổng Fusion động:\ngamma_v = sigmoid(W_gamma [g_v; t_v] + b_gamma)"]
        ZV["Biểu diễn kết hợp z_v:\nz_v = gamma_v * g_tilde + (1 - gamma_v) * t_tilde"]
        PROJ_T -->|"t_v"| GATE
        PROJ_G -->|"g_v"| GATE
        NORM_T --> ZV
        NORM_G --> ZV
        GATE --> ZV
    end
        subgraph GNN_BLOCK["Mô hình hóa cấu trúc mạng (GNN Backbone)"]
            GATE1["Gated Fusion: gamma_v\nz_v = gamma * g_tilde + (1 - gamma) * t_tilde"]
            NORM_T --> GATE1
            NORM_G --> GATE1
            PT1 -->|"t_v"| GATE1
            PG1 -->|"g_v"| GATE1

    subgraph S5["5. HAI NHÁNH ĐỒ THỊ LAI (PPR TOÀN CỤC + R-GCN SUBGRAPH)"]
        direction TB
        subgraph B_PPR["Nhánh PPR Toàn Đồ Thị (APPNP)"]
            Z_ALL["z_all (N x d)\nToàn bộ node V (BN eval)"]
            PPR_DIFF["Diffusion trên đồ thị train (loại bỏ mask_pairs):\nZ^{k+1} = (1 - alpha) * A_hat * Z^k + alpha * z_all (K=10)"]
            PPR_GATHER["Index select về subgraph nodes:\nh_ppr = Z^K[uniq_v] (|uniq_v| x d)"]
            Z_ALL --> PPR_DIFF --> PPR_GATHER
            PPR1["PPR toàn cục (APPNP K=10)\nh_ppr = Z^K[uniq_v]"]
            RGCN1["R-GCN Subgraph trên g_sub\nh_rgcn"]
            GATE1 -->|"z_all"| PPR1
            GATE1 -->|"z_sub"| RGCN1

            FUSE1["Branch Fusion (MLP/Gate)\nh_v = Fusion(h_ppr, h_rgcn) + z_sub"]
            PPR1 --> FUSE1
            RGCN1 --> FUSE1
        end

        subgraph B_RGCN["Nhánh R-GCN Subgraph"]
            Z_SUB["z_sub = z_v[uniq_v] (|uniq_v| x d)"]
            RGCN_LAYER["RelGraphConv trên đồ thị con g_sub\n(R quan hệ + cạnh ngược, BDD/basis reg)"]
            H_RGCN["h_rgcn (|uniq_v| x d)"]
            Z_SUB --> RGCN_LAYER --> H_RGCN
        subgraph HEADS1["2 Head Tự Giám Sát Cấu Trúc"]
            H_DEG["Head 2: Degree Regression\nLoss L_deg (MSE)"]
            H_MASK["Head 3: Masked Edge Relation\nLoss L_mask (R+1 CE / Link BCE)"]
            FUSE1 --> H_DEG
            FUSE1 --> H_MASK
        end

        ZV --> Z_ALL
        ZV --> Z_SUB
        subgraph LOSS1["Tổng Loss Giai đoạn 1"]
            L1["L_pretrain = L_CL + lambda_mask * L_mask + lambda_deg * L_deg"]
            CL --> L1
            H_MASK --> L1
            H_DEG --> L1
        end
    end

    subgraph S6["6. GỘP NHÁNH TRÊN SUBGRAPH (uniq_v)"]
        FUSION["Branch Fusion (MLP hoặc Gate):\nh_v = Fusion(h_ppr, h_rgcn) + z_sub"]
        PPR_GATHER --> FUSION
        H_RGCN --> FUSION
        Z_SUB -->|"Residual"| FUSION
    subgraph TRANSITION["CHUYỂN TIẾP TRỌNG SỐ (Checkpoint Loading)"]
        direction TB
        CP["Lưu best_pretrain_checkpoint.pt\nNạp trọng số Backbone (Projectors, Fusion, PPR, R-GCN) sang Giai đoạn 2\nTháo bỏ Head 2 (Degree) và Head 3 (Mask)"]
    end

    subgraph S7["7. BA HEAD DỰ ĐOÁN ĐA NHIỆM (Tính trên uniq_v)"]
        H_DM["Head 1: DistMult Link Prediction\nPositive edges + 20 Negative samples\nLoss L_DM (BCE + L2)"]
        H_DEG["Head 2: Degree Regression\nMLP: d -> d -> 1 đoán log(1 + deg)\nLoss L_deg (MSE)"]
        H_MASK["Head 3: Masked Edge Relation\nMLP trên [h_h || h_t || h_h * h_t]\nLoss L_mask (R+1 class CE hoặc link BCE)"]
    subgraph STAGE2["GIAI ĐOẠN 2: TARGET TASK FINE-TUNING (4,000 - 5,000 iterations)"]
        direction TB
        subgraph IN2["Đầu vào: t_v & g_v (384d Backbone)"]
            BB["Pre-trained Backbone đã học vững chắc ở Stage 1\n(Projectors Funnel + Gated Fusion + PPR + R-GCN)"]
        end

        FUSION --> H_DM
        FUSION --> H_DEG
        FUSION --> H_MASK
        subgraph HEADS2["Duy nhất 1 Head Mục Tiêu"]
            H_DM["Head 1: DistMult Link Prediction\nPositive edges + 20 Negatives per positive"]
            BB --> H_DM
        end

        subgraph LOSS2["Duy nhất 1 Hàm Loss"]
            L2["L_finetune = L_DM (BCE + L2 reg)\n(100% gradient tối ưu cho bài toán xếp hạng liên kết)"]
            H_DM --> L2
        end
    end

    subgraph S8["8. TỔNG HỢP LOSS ĐA MỤC TIÊU"]
        TOTAL_LOSS["L = L_DM + lambda_deg * L_deg + lambda_mask * L_mask + lambda_cl * L_CL"]
        H_DM --> TOTAL_LOSS
        H_DEG --> TOTAL_LOSS
        H_MASK --> TOTAL_LOSS
        CL -->|"L_CL"| TOTAL_LOSS
    end
    STAGE1 --> TRANSITION --> STAGE2
```

---

### Chi tiết các tầng và luồng xử lý
### Chi tiết các tầng và luồng xử lý 2 Giai đoạn

Để tiết kiệm VRAM (server 24GB) và giữ tốc độ huấn luyện nhanh:
- **Nhánh PPR** chạy trên **toàn bộ đồ thị train** (vì PPR trên subgraph vài trăm cạnh rời rạc không có ý nghĩa), sau đó **gather (`index_select`)** kết quả về đúng tập node `uniq_v` của subgraph hiện tại.
- **Nhánh R-GCN, gộp nhánh, DistMult, lấy mẫu âm và các loss phụ** đều chỉ chạy trên **subgraph** được lấy mẫu ở mỗi iteration.
Ký hiệu: $d = 384$ (`--n_hidden 384`), $d_{\text{inter}} = 512$ (`--projector_hidden 512`), $V$ là toàn bộ `num_nodes`, `uniq_v` là các node trong subgraph batch hiện tại ($|\text{uniq\_v}| \ll N$).

Ký hiệu: $d = \text{n\_hidden}$ (mặc định 200), $V$ là toàn bộ `num_nodes`, `uniq_v` là các node trong subgraph của iteration hiện tại ($|\text{uniq\_v}| \ll N$, mỗi node có chỉ số cục bộ $0 \dots |\text{uniq\_v}|-1$ trong subgraph $g_{\text{sub}}$).
#### 1. Tầng đầu vào & Mạng chiếu Phễu (Funnel Projectors)
- Nạp embedding text $t_v$ và graph-text $g_v$ ($N \times 768$), chuẩn hoá min-max toàn cục từng file.
- **Mạng chiếu phễu (MLP Funnel $768 \to 512 \to 384$):**
  - Nhánh text: $\text{Linear}(768, 512) \to \text{BatchNorm1d}(512) \to \text{ReLU} \to \text{Dropout}(0.2) \to \text{Linear}(512, 384) \to t_v$.
  - Nhánh graph-text: $\text{Linear}(768, 512) \to \text{BatchNorm1d}(512) \to \text{ReLU} \to \text{Dropout}(0.2) \to \text{Linear}(512, 384) \to g_v$.
  - *Lý do:* Nén thông tin mượt mà theo 2 nấc, loại bỏ nhiễu của text trước khi vào không gian topo, giảm $\approx 300\text{k}$ tham số so với cấu hình $768 \to 768 \to 384$. Bỏ hoàn toàn Decoder và $L_{\text{rec}}$.

1. **Đầu vào:** Nạp embedding graph-text $g_v$ và text embedding nội tại $t_v$ ($N \times 768$). Chuẩn hoá min-max toàn cục từng file (như `EmbeddingLayer` gốc).
2. **Chiếu về $d$ chiều (`encode_nodes`):**
   - Embedding graph-text (768 chiều) qua MLP Projector $768 \to 2d \to d$ để ra $g_v$.
   - Text embedding nội tại (768 chiều) cũng qua MLP Projector đối xứng $768 \to 2d \to d$ để ra $t_v$.
   - **Bỏ hoàn toàn nhánh Decoder và hàm loss tái tạo $L_{\text{rec}}$:** Do các embedding đầu vào hiện tại đã được trích xuất và chuẩn hóa rất triệt để (100% node có profile y sinh riêng biệt và mỏ neo định danh, không còn hiện tượng trùng lặp hay sụp đổ biểu diễn), việc giữ lại Decoder tái tạo không còn cần thiết, giúp mô hình đối xứng, gọn nhẹ và tránh phân mảnh gradient.
3. **Contrastive Learning:** Chuẩn hoá L2: $\tilde{g}_v = g_v / \|g_v\|_2$, $\tilde{t}_v = t_v / \|t_v\|_2$. Tính InfoNCE đối xứng với nhiệt độ $\tau$ trên các node `uniq_v` của subgraph:
   - Cặp dương là $(\tilde{g}_v, \tilde{t}_v)$ của cùng một node $v \in \text{uniq\_v}$;
   - Cặp âm là $\tilde{t}_u$ (và $\tilde{g}_u$) của các node khác trong $\text{uniq\_v}$.
   
   Loss này là $L_{\text{CL}}$. Do Bên 1 thuần túy là thuộc tính y sinh nội tại (không chứa câu Category cố định), Bên 2 thuần túy là ngữ cảnh cấu trúc topo (có anchor identity), InfoNCE học cách **căn chỉnh bản chất y sinh với vai trò tương tác mạng** mà không bị sụp đổ biểu diễn hay false negatives.
4. **Gated fusion:**
   - $\gamma_v = \sigma(W_\gamma [g_v; t_v] + b_\gamma)$, với $W_\gamma \in \mathbb{R}^{d \times 2d}$, khởi tạo $b_\gamma = 0$ để lúc đầu $\gamma \approx 0.5$.
   - $z_v = \gamma_v \odot \tilde{g}_v + (1 - \gamma_v) \odot \tilde{t}_v$. $\gamma$ gần 1 nghĩa là node dựa vào ngữ cảnh đồ thị; $\gamma$ gần 0 nghĩa là node dựa vào ngữ nghĩa thực thể nội tại (rất quan trọng cho node bậc thấp và node mới $c_2, c_3$).
5. **Hai nhánh đồ thị (khác phạm vi khi train, cùng phạm vi khi eval):**
   - **Nhánh PPR (chạy trên toàn đồ thị $V$, rồi cắt về `uniq_v`):**
     - Tính $z_{\text{all}}$ ($[N, d]$) cho toàn bộ node trong $V$ (chú ý chuyển BN sang `eval()` khi encode toàn đồ thị).
     - Lan truyền kiểu APPNP trên **đồ thị train toàn cục đã loại bỏ các cặp node thuộc tập cạnh bị giấu của subgraph hiện tại** (theo cả hai chiều, tham khảo `task_degree_edge/model_base4.py:1003-1013`), để PPR không truyền thông tin trực tiếp qua cạnh đang cần dự đoán.
     - Công thức: khởi đầu $Z^0 = z_{\text{all}}$, lặp $Z^{k+1} = (1 - \alpha) \hat{A} Z^k + \alpha z_{\text{all}}$ trong $K$ bước bằng sparse matmul. $\hat{A} = \tilde{D}^{-1/2} (A + I) \tilde{D}^{-1/2}$ vô hướng, bỏ loại quan hệ. Mặc định $\alpha = 0.15$, $K = 10$.
     - Cắt về các node của subgraph: $h_{\text{ppr}} = Z^K[\text{uniq\_v}]$ (kích thước $[|\text{uniq\_v}|, d]$).
   - **Nhánh R-GCN (chạy trên subgraph $g_{\text{sub}}$):**
     - Nhận đầu vào $z_{\text{sub}} = z[\text{uniq\_v}]$ ($[|\text{uniq\_v}|, d]$) và chạy `RGCN` gốc (có cạnh ngược, `bdd`, `num_bases`, `num_hidden_layers`) trên đồ thị con $g_{\text{sub}}$ ($|\text{uniq\_v}|$ node, chỉ chứa nửa số cạnh quan sát được của batch).
     - Kết quả là $h_{\text{rgcn}}$ (kích thước $[|\text{uniq\_v}|, d]$).
6. **Gộp hai nhánh trên `uniq_v`** thành $h_v$ ($[|\text{uniq\_v}|, d]$). Cách gộp chọn bằng `--branch_fusion`:
   - `mlp` (mặc định): $h_v = \text{MLP}([h_{\text{ppr}} \parallel h_{\text{rgcn}}])$, MLP $2d \to d \to d$.
   - `gate`: $\beta_v = \sigma(W_\beta [h_{\text{ppr}}; h_{\text{rgcn}}] + b_\beta)$, rồi $h_v = \beta_v \odot h_{\text{ppr}} + (1 - \beta_v) \odot h_{\text{rgcn}}$.
   - Cả hai cách đều cộng thêm residual $z_{\text{sub}}$.
7. **Ba head (tất cả đều tính trên subgraph `uniq_v`):**
   - **DistMult:** giữ đúng cơ chế của `train_base.py` và `myutils.generate_sampled_graph_and_labels`:
     - Positive là toàn bộ `graph_batch_size` cạnh của subgraph (bao gồm cả cạnh trong $g_{\text{sub}}$ và cạnh bị giấu khỏi $g_{\text{sub}}$, với chỉ số node cục bộ $0 \dots |\text{uniq\_v}|-1$).
     - Negative được sinh bằng `myutils.negative_sampling` ngay trên các node của subgraph ($0 \dots |\text{uniq\_v}|-1$), với `--negative_sample` (mặc định 20) mẫu âm cho mỗi positive.
     - $\text{score} = \sum h_h \odot w_r \odot h_t$. Loss $L_{\text{DM}} = \text{BCE} + \text{L2 regularization}$ như `LinkPredict.get_loss`.
   - **Bậc node:** MLP $d \to d \to 1$ dự đoán $\log(1 + \text{deg}_v)$ cho các node $v \in \text{uniq\_v}$, với $\text{deg}_v$ tính trên toàn bộ tập train. Loss $L_{\text{deg}}$ là MSE trên `uniq_v`.
   - **Cạnh bị che:** MLP trên $[h_h \parallel h_t \parallel h_h \odot h_t]$, chỉ tính trên **phần cạnh bị giấu khỏi $g_{\text{sub}}$** (50% cạnh không đưa vào $g_{\text{sub}}$ ở bước chia `graph_split_size`) cộng với các cặp âm lấy ngẫu nhiên giữa các node trong `uniq_v` (không trùng cạnh thật của subgraph). Loss $L_{\text{mask}}$ chọn bằng `--mask_head`:
     - `relation` (mặc định): phân loại $R+1$ lớp. Cạnh bị giấu mang nhãn là quan hệ thật $0 \dots R-1$, cặp âm mang nhãn lớp "giả" $R$ (tương tự `generate_lukepi_masked_graph_and_labels`).
     - `link`: BCE có cạnh / không có cạnh.
8. **Loss tổng:** $L = L_{\text{DM}} + \lambda_{\text{deg}} L_{\text{deg}} + \lambda_{\text{mask}} L_{\text{mask}} + \lambda_{\text{cl}} L_{\text{CL}}$ (tất cả đều tính trên subgraph `uniq_v`). Mỗi $\lambda$ là một tham số dòng lệnh, đặt bằng 0 để tắt thành phần đó.
9. **Chế độ nối tiếp** (`--branch_mode serial`, dùng cho ablation): trên các node `uniq_v`, tính $x_{\text{sub}} = \text{MLP}([z_{\text{sub}} \parallel h_{\text{ppr}}])$, rồi đưa $x_{\text{sub}}$ vào `RGCN` chạy trên subgraph $g_{\text{sub}}$ để ra $h_v$, không qua bước gộp nhánh. Mặc định là `parallel`.
#### 2. Căn chỉnh đối nghịch (Contrastive InfoNCE)
- Chuẩn hoá L2: $\tilde{g}_v = g_v / \|g_v\|_2$, $\tilde{t}_v = t_v / \|t_v\|_2$.
- Tính InfoNCE đối xứng với nhiệt độ $\tau = 0.1$ trên `uniq_v`:
  $$L_{\text{CL}} = \frac{1}{2} \left[ \ell(\tilde{g}_v, \tilde{t}_v) + \ell(\tilde{t}_v, \tilde{g}_v) \right]$$
  Cặp dương là cùng 1 thực thể $v$, cặp âm là các thực thể khác trong batch.

### Cờ dòng lệnh cho đầu vào
#### 3. Gated Fusion động
- $\gamma_v = \sigma(W_\gamma [g_v; t_v] + b_\gamma)$ với $W_\gamma \in \mathbb{R}^{d \times 2d}$, khởi tạo $b_\gamma = 0$ để lúc đầu $\gamma \approx 0.5$.
- Biểu diễn kết hợp: $z_v = \sqrt{d} \cdot \left[ \gamma_v \odot \tilde{g}_v + (1 - \gamma_v) \odot \tilde{t}_v \right] \in \mathbb{R}^{384}$ (với cờ `--fusion_scale 1`, hệ số $\sqrt{d} = \sqrt{384} \approx 19.596$ giúp khôi phục biên độ phương sai chuẩn sau khi chuẩn hóa $L_2$).

- `--encoder {pubmedbert,bert,flant5}` (mặc định `pubmedbert`).
- `--embedding_tag` (mặc định `rich`). Cho phép chọn giữa bộ embedding chuẩn mới (`rich`) và bản nháp ban đầu (`""`).
- `--graphtext_version {full,fold0,fold1,fold2}` (mặc định `full`).
- Tự động suy ra đường dẫn:
  - Text embedding nội tại: `fp_name_[<tag>_]<encoder>_768.npy` (mặc định `fp_name_rich_pubmedbert_768.npy`).
  - Graph-text embedding: `fp_graphtext_[<tag>_]<encoder>_768_<version>.npy` (mặc định `fp_graphtext_rich_pubmedbert_768_full.npy`).
- Cho phép ghi đè cụ thể bằng `--graphtext_embedding_file` và `--name_embedding_file`.
- Nếu file không tồn tại hoặc sai kích thước (khác $N \times 768$) thì **dừng chương trình với lỗi ngay lập tức**. Tuyệt đối không rơi về embedding ngẫu nhiên như code gốc.
#### 4. Hai nhánh đồ thị Lai (PPR toàn cục + R-GCN Subgraph)
- **Nhánh PPR (APPNP toàn đồ thị):**
  - Chạy trên toàn bộ $N$ node với $z_{\text{all}} \in \mathbb{R}^{N \times 384}$ (chuyển BatchNorm sang `eval()`).
  - Đồ thị train toàn cục đã loại bỏ các cặp node `mask_ids` của batch. Lan truyền $K=10$ bước: $Z^{k+1} = (1 - \alpha) \hat{A} Z^k + \alpha z_{\text{all}}$ ($\alpha = 0.15$).
  - Gather về subgraph: $h_{\text{ppr}} = Z^K[\text{uniq\_v}] \in \mathbb{R}^{|\text{uniq\_v}| \times 384}$.
- **Nhánh R-GCN (RelGraphConv trên subgraph):**
  - Đầu vào $z_{\text{sub}} = z[\text{uniq\_v}]$. Chạy RelGraphConv trên đồ thị con $g_{\text{sub}}$ (chỉ chứa nửa số cạnh quan sát được, có cạnh ngược và regularizer `bdd` với `num_bases = 24` tương thích chuẩn với $384d$) $\to h_{\text{rgcn}} \in \mathbb{R}^{|\text{uniq\_v}| \times 384}$.
- **Gộp nhánh trên `uniq_v`:**
  - Nhánh song song: $h_v = \text{MLP}([h_{\text{ppr}} \parallel h_{\text{rgcn}}]) + z_{\text{sub}}$ (MLP $2d \to d \to d = 768 \to 384 \to 384$), hoặc qua cổng Gated Residual Sigmoid mềm: $h_v = (\beta \odot h_{\text{ppr}} + (1 - \beta) \odot h_{\text{rgcn}}) + z_{\text{sub}}$ (cấu hình tối ưu `alt-gate`).

### Chế độ train và đánh giá
---

**Khi train (mỗi iteration):**
### Hai Giai đoạn Huấn luyện Cụ thể

1. Dùng cơ chế lấy mẫu subgraph của FuseLinker gốc (`myutils.generate_sampled_graph_and_labels`):
   - Lấy mẫu `--graph_batch_size` (mặc định 250) cạnh từ `train_data_np` theo `--edge_sampler` (`uniform` hoặc `neighbor`).
   - Đánh lại chỉ số các node xuất hiện trong batch thành $0 \dots |\text{uniq\_v}|-1$ (mảng `uniq_v` giữ ánh xạ về ID toàn cục $0 \dots N-1$).
   - Sinh `--negative_sample` (mặc định 20) mẫu âm cho mỗi cạnh dương bằng cách thay ngẫu nhiên head hoặc tail bằng một node trong $0 \dots |\text{uniq\_v}|-1$ (`samples`, `labels` cho $L_{\text{DM}}$).
   - Chia `--graph_split_size` (mặc định 0.5): chọn một nửa số cạnh (`keep_ids`) để dựng đồ thị con $g_{\text{sub}}$ cho R-GCN; nửa còn lại (`mask_ids`) bị giấu khỏi $g_{\text{sub}}$ và được dùng làm positive cho $L_{\text{mask}}$. Dùng phép chia hoán vị không hoàn lại (`np.random.permutation`) để `keep_ids` và `mask_ids` tách biệt hoàn toàn.
2. **Chạy nhánh PPR trên toàn đồ thị train:** loại bỏ các cặp node thuộc `mask_ids` (theo cả hai chiều, dùng ID toàn cục `uniq_v[src]`, `uniq_v[dst]`) khỏi đồ thị train toàn cục, tính $Z^K$ bằng $K$ bước sparse matmul, rồi lấy $h_{\text{ppr}} = Z^K[\text{uniq\_v}]$. (Khi `--use_ppr` tắt ở cấu hình B1/+cl/+gate, bỏ qua hoàn toàn bước toàn đồ thị này và chỉ encode trên `uniq_v`).
3. **Chạy nhánh R-GCN trên subgraph $g_{\text{sub}}$**, gộp với $h_{\text{ppr}} $ trên `uniq_v`, rồi tính $L_{\text{DM}}$, $L_{\text{mask}}$, $L_{\text{deg}}$, $L_{\text{CL}}$ trên subgraph.
4. Một optimizer Adam, clip gradient theo `--grad_norm` (mặc định 1.0) như `train_base.py`.
#### GIAI ĐOẠN 1: Self-Supervised Pre-training (1,500 – 2,000 iterations)
* **Mục tiêu:** Căn chỉnh 2 không gian chiếu và dạy GNN học cấu trúc topo mạng mà không cần nhãn Link Prediction.
* **Các Head kích hoạt:**
  * Contrastive InfoNCE: $L_{\text{CL}}$ trên 2 Projector.
  * Head 2 (Bậc node): MLP $384 \to 384 \to 1$ dự đoán $\log(1 + \text{deg}_v) \to L_{\text{deg}}$ (MSE).
  * Head 3 (Cạnh bị che): MLP trên $[h_h \parallel h_t \parallel h_h \odot h_t]$ trên 50% cạnh bị giấu $\to L_{\text{mask}}$ ($R+1$ class Cross-Entropy hoặc BCE link).
* **Head 1 (DistMult):** **Tắt hoàn toàn**, không sinh 20 mẫu âm (tốc độ chạy nhanh gấp đôi).
* **Hàm Loss Stage 1:**
  $$L_{\text{pretrain}} = L_{\text{CL}} + \lambda_{\text{mask}} L_{\text{mask}} + \lambda_{\text{deg}} L_{\text{deg}}$$
  *(Mặc định $\lambda_{\text{mask}} = 0.5, \lambda_{\text{deg}} = 0.1$).*
* **Tiêu chí checkpoint:** Cứ `--evaluate_every` iteration tính $L_{\text{pretrain}}$ trên valid split, giữ lại checkpoint có loss thấp nhất: `best_pretrain.pt`.

**Khi đánh giá (valid và test):**
#### GIAI ĐOẠN 2: Target Task Fine-tuning (4,000 – 5,000 iterations)
* **Nạp checkpoint:** Tải toàn bộ trọng số của 2 Projectors, Gated Fusion, PPR, R-GCN, và Branch Fusion từ `best_pretrain.pt`.
* **Tháo bỏ các head phụ:** Loại bỏ hoàn toàn Head 2 ($L_{\text{deg}}$) và Head 3 ($L_{\text{mask}}$).
* **Kích hoạt Head 1 (DistMult):**
  * Lấy mẫu âm: 20 negative samples cho mỗi positive edge trên subgraph.
  * Điểm số: $\text{score} = \sum_{i=1}^{384} h_{h,i} \cdot w_{r,i} \cdot h_{t,i}$.
* **Hàm Loss Stage 2:** **CHỈ CÓ 1 HÀM LOSS DUY NHẤT:**
  $$L_{\text{finetune}} = L_{\text{DM}} = \text{BCE}(\text{score}, \text{labels}) + \text{reg\_param} \cdot (\|h\|_2^2 + \|w_r\|_2^2)$$
  *100% gradient tập trung dẫn dắt mạng giải quyết bài toán xếp hạng liên kết, hoàn toàn không có xung đột gradient.*
* **Tối ưu hóa:** Learning rate cho DistMult và GNN là $\text{lr} = 0.001$. Tùy chọn đặt learning rate nhỏ hơn cho 2 Projector ($\text{lr}_{\text{proj}} = 0.0003$) để bảo vệ biểu diễn đã căn chỉnh ở Stage 1 không bị trôi lệch quá nhanh.

- Cứ `--evaluate_every` iteration thì tính MRR trên tập **valid** và giữ checkpoint tốt nhất. Đánh giá test chỉ một lần, trên checkpoint đó.
- Khi đánh giá (valid hay test), chạy forward trên **toàn bộ đồ thị train** (`train_graph` có đủ $N$ node và toàn bộ cạnh train, không giấu cạnh nào) cho cả nhánh PPR lẫn nhánh R-GCN, để thu được bảng embedding cuối cùng $[N, d]$ cho mọi node.
- Mỗi lần đánh giá valid, ghi thêm vào log: $L_{\text{DM}}$ trung bình trên train của khoảng đó, MRR valid, và **giá trị trung bình của $\gamma$** trên toàn bộ node (tách theo nhóm bậc `<=2`, `3-10`, `>10`). Mục đích là theo dõi sự dịch chuyển của cổng fusion giữa hai nguồn.
---

Nếu loss không giảm vì $z_v$ (tổ hợp các vector đơn vị) có biên độ quá nhỏ so với đầu vào R-GCN gốc, thêm cờ `--fusion_scale` để nhân $z_v$ với $\sqrt{d}$. Ghi rõ trong báo cáo nếu phải dùng cờ này.
### Cờ dòng lệnh cho đầu vào & Huấn luyện 2 Giai đoạn

- `--n_hidden 384` (mặc định 384 chiều).
- `--projector_hidden 512` (mặc định 512 cho tầng ẩn phễu).
- `--stage {pretrain,finetune,joint}`:
  - `pretrain`: Chạy Stage 1 với $L_{\text{pretrain}}$ (xuất `best_pretrain.pt`).
  - `finetune`: Chạy Stage 2 với $L_{\text{DM}}$ (nạp `--pretrain_checkpoint`).
  - `joint`: Chạy cùng lúc cả 4 loss (dùng cho cấu hình đối chứng ablation `alt-joint`).
- `--pretrain_checkpoint <path>`: Đường dẫn checkpoint nạp cho Stage 2.
- `--encoder {pubmedbert,bert,flant5}` (mặc định `pubmedbert`).
- `--embedding_tag rich` (mặc định `rich`).
- `--graphtext_version {full,fold0,fold1,fold2}` (mặc định `full`).
- Nếu file embedding thiếu hoặc sai kích thước (khác $N \times 768$) thì **dừng chương trình với lỗi ngay lập tức**.

---

## Đánh giá

Viết một hàm đánh giá trả về đủ các giao thức và các lát cắt dữ liệu (slices) trong một lần gọi:

### 1. Hai giao thức xếp hạng ứng viên (Protocols)
- **`sampled`**: đúng giao thức của FuseLinker (`neg_sample_size_eval` = 100, ứng viên lấy từ các node trong test, filtered), để so sánh được với paper gốc.
- **`full`**: filtered ranking trên toàn bộ node trong KG ($N$ node), xét cả hai chiều thay đầu và thay đuôi. Loại bỏ mọi triple đã biết trong train, valid và test, trừ chính đáp án.

### 2. Bốn hướng (mức độ) đánh giá trên tập test (Test Slices)
Tập test được phân hoạch và đánh giá độc lập theo 4 hướng:
1. **Hướng 1 (c1) - Cạnh đã xuất hiện trong train (Both Seen / Transductive):**
   - Tập các cạnh $(h, r, t)$ trong test mà cả 2 node đầu và đuôi đều đã từng xuất hiện trong tập train: $h \in V_{\text{train}} \land t \in V_{\text{train}}$.
   - Đánh giá khả năng suy luận liên kết chuẩn trong miền cấu trúc đã biết.
2. **Hướng 2 (c2) - Cạnh có đúng 1 node xuất hiện trong train (Semi-inductive / One Seen):**
   - Tập các cạnh $(h, r, t)$ trong test có đúng 1 node xuất hiện trong train và 1 node hoàn toàn mới: $(h \in V_{\text{train}} \land t \notin V_{\text{train}}) \lor (h \notin V_{\text{train}} \land t \in V_{\text{train}})$.
   - Đánh giá khả năng liên kết một thực thể mới vào mạng lưới đồ thị hiện có.
3. **Hướng 3 (c3) - Cạnh có cả 2 node chưa từng xuất hiện trong train (Fully-inductive / Both Unseen):**
   - Tập các cạnh $(h, r, t)$ trong test mà cả 2 node đều chưa từng xuất hiện trong train: $h \notin V_{\text{train}} \land t \notin V_{\text{train}}$.
   - Đánh giá năng lực tổng quát hóa zero-shot hoàn toàn dựa trên Text Embedding thực thể nội tại ($t_v$).
4. **Hướng 4 (c4) - Toàn bộ tập test (Overall):**
   - Đánh giá trên toàn bộ tập test ($|\text{Test}|$), không lọc hay phân tách cạnh/node, cung cấp thước đo tổng quát toàn diện.

*Lưu ý:* Về mặt phân hoạch thực thể, tập test được chia thành 3 nhóm rời nhau $c_1 + c_2 + c_3$ với tổng số cạnh bằng $c_4$:
$$N(c_1) + N(c_2) + N(c_3) = N(c_4)$$

### 3. Chỉ số và lưu trữ kết quả
- Với mỗi hướng trong 4 hướng ($c_1, c_2, c_3, c_4$) và với mỗi giao thức (`sampled`, `full`):
  - Báo cáo số cạnh ($|E|$), số câu hỏi ($2|E|$), cùng các chỉ số: **MR, MRR, Hits@1, Hits@3, Hits@10**.
  - Báo thêm MRR và Hits@1 theo nhóm bậc của node cần dự đoán (bậc tính trên tập train): `<=2`, `3-10`, `>10`.
- Mỗi lần chạy ghi vào `results.csv` với các cột:
  `dataset, config, encoder, graphtext_file, name_file, seed, protocol, slice, n_edges, n_queries, MR, MRR, H@1, H@3, H@10, MRR_deg_le2, MRR_deg_3_10, MRR_deg_gt10, H1_deg_le2, H1_deg_3_10, H1_deg_gt10, best_iteration, elapsed_time`
  *(Trong đó `slice` $\in$ {`c1_train_seen`, `c2_one_seen`, `c3_both_unseen`, `c4_overall`})*.

---

## Các task

- Đặt code ở `ROOT/fuselinker_plus/`, cạnh thư mục `embeddings/` sẵn có: `data.py`, `model.py`, `evaluate.py`, `train.py`, `summarize.py`.
- Đặt code ở `ROOT/fuselinker_plus/`: `data.py`, `model.py`, `evaluate.py`, `train.py`, `summarize.py`.
- Đặt test ở `ROOT/tests/fuselinker_plus/`.
- Import `Data` và các hàm dựng đồ thị từ `ROOT/FuseLinker2026/fuselinker/common/` qua module `fl_common.py`.
- Các class mô hình viết mới hoàn toàn, giữ phong cách tương thích DGL và argparse. Đặt tên biến và tham số theo hai nguồn `graphtext` và `name`.

**Task 1 - Dữ liệu và đồ thị (`data.py`).** Viết hàm nạp dữ liệu KG và hai bảng embedding (`--embedding_tag rich`), hàm lấy mẫu subgraph batch kèm tách `keep_ids`/`mask_ids` và sinh nhãn cho $L_{\text{DM}}$ và $L_{\text{mask}}$, và lớp `PPRAdjacency` quản lý ma trận chuẩn hoá $\hat{A}$ trên đồ thị train toàn cục đã bỏ các cặp node trong `mask_ids`.
*Hoàn thành khi:* có unit test chứng minh:
- (a) Số node bằng số dòng của cả file graph-text và file text embedding ở cả Kegg50k và SuppKG, khớp với `nodes` trong `fp_manifest_rich.json` (và `fp_manifest.json`); thứ tự node khớp chính xác `entity2index.pkl`;
- (a) Số node bằng số dòng của cả 2 file embedding ở Kegg50k và SuppKG, khớp `nodes` trong `fp_manifest_rich.json`; thứ tự node khớp chính xác `entity2index.pkl`;
- (b) MD5 của các file split `train/valid/test` khớp với `inputs` trong manifest;
- (c) Trong mỗi subgraph batch, không cạnh nào thuộc `mask_ids` xuất hiện trong $g_{\text{sub}}$, và không cặp node nào thuộc `mask_ids` còn tồn tại (theo cả hai chiều) trong đồ thị toàn cục dùng cho PPR ở iteration đó; các mẫu âm của $L_{\text{DM}}$ chỉ lấy node trong `uniq_v`;
- (c) Trong mỗi subgraph batch, không cạnh nào thuộc `mask_ids` xuất hiện trong $g_{\text{sub}}$, và không cặp node nào thuộc `mask_ids` còn tồn tại trong đồ thị toàn cục dùng cho PPR ở iteration đó;
- (d) Đồ thị dùng khi đánh giá chỉ chứa triple của tập train;
- (e) File embedding thiếu hoặc sai kích thước thì gây lỗi dừng ngay lập tức, không rơi về embedding ngẫu nhiên.
- (e) File embedding thiếu hoặc sai kích thước thì gây lỗi dừng ngay lập tức.

**Task 2 - Mô hình (`model.py`).** Viết các module: projector cho graph-text và projector cho text nội tại (đều là MLP $768 \to 2d \to d$), contrastive InfoNCE, gated fusion, nhánh PPR toàn đồ thị (có gather về `uniq_v`), nhánh R-GCN trên subgraph, gộp nhánh (`mlp` và `gate`), ba head. Hỗ trợ đủ các cờ `--branch_mode`, `--branch_fusion`, `--mask_head`, `--encoder`, `--embedding_tag` và các $\lambda$.
**Task 2 - Mô hình (`model.py`).** Viết các module: Funnel Projectors ($768 \to 512 \to 384$), Contrastive InfoNCE, Gated Fusion, nhánh PPR toàn đồ thị (gather về `uniq_v`), nhánh R-GCN trên subgraph, Branch Fusion, Head 1 (DistMult), Head 2 (Bậc node), Head 3 (Masked relation). Hỗ trợ chế độ nạp checkpoint backbone từ Stage 1 sang Stage 2.
*Hoàn thành khi:* có unit test chứng minh:
- Lúc khởi tạo $\gamma \approx 0.5$;
- InfoNCE với hai view cùng node cho loss thấp hơn rõ rệt so với view ngẫu nhiên;
- Forward pass chạy trơn tru ở cả chế độ train (truyền $g_{\text{sub}}$ + `uniq_v` + đồ thị PPR toàn cục) và chế độ eval (truyền `train_graph` toàn cục) với mọi tổ hợp cờ, cho ra tensor $[|\text{uniq\_v}|, d]$ (train) và $[N, d]$ (eval) không chứa NaN/Inf.
- Forward pass chạy trơn tru ở cả chế độ pre-train (xuất 3 loss phụ) và chế độ fine-tune (chỉ xuất $L_{\text{DM}}$) với tensor $[|\text{uniq\_v}|, 384]$ (train) và $[N, 384]$ (eval) không chứa NaN/Inf.

**Task 3 - Đánh giá (`evaluate.py`).** Viết hàm đánh giá hỗ trợ 2 giao thức (`full` và `sampled`), tự động phân chia tập test thành 4 hướng đánh giá ($c_1, c_2, c_3, c_4$) và bóc tách theo nhóm bậc node train (`<=2`, `3-10`, `>10`).
*Hoàn thành khi:* có unit test trên đồ thị đồ chơi kiểm chứng:
- Thứ hạng rank đúng tính được bằng tay cho cả 4 hướng và cả 2 giao thức;
- Khớp tính chất phân hoạch $N(c_1) + N(c_2) + N(c_3) = N(c_4)$;
- Giao thức `sampled` trả về đúng kết quả của `myutils.calc_mrr` khi dùng cùng embedding và cùng seed.
*Hoàn thành khi:* có unit test trên đồ thị đồ chơi kiểm chứng rank đúng tính được bằng tay cho cả 4 hướng và cả 2 giao thức; khớp tính chất phân hoạch $N(c_1) + N(c_2) + N(c_3) = N(c_4)$.

**Task 4 - Huấn luyện (`train.py`).** Viết script huấn luyện với tham số `--seed`: thiết lập seed đồng bộ cho `random`, `numpy`, `torch`, `dgl`.
*Hoàn thành khi:* chạy thử trên Kegg50k khoảng 200 iteration cho từng cấu hình trong bảng ablation mà không gặp lỗi, loss tổng giảm ổn định, log ghi nhận $\gamma$ trung bình phân theo nhóm bậc, và xuất đúng dòng kết quả vào `results.csv`.
**Task 4 - Huấn luyện 2 Giai đoạn (`train.py`).** Viết script hỗ trợ luồng 2 Stage:
- Stage 1: `--stage pretrain --iterations 1500` (lưu `best_pretrain.pt`).
- Stage 2: `--stage finetune --pretrain_checkpoint <path> --iterations 4500` (đánh giá valid/test và ghi `results.csv`).
*Hoàn thành khi:* chạy thử trên Kegg50k qua cả 2 giai đoạn mà không gặp lỗi, $L_{\text{pretrain}}$ giảm ổn định ở Stage 1, $L_{\text{DM}}$ giảm sâu ở Stage 2, log ghi nhận $\gamma$ trung bình phân theo nhóm bậc, và xuất đúng dòng kết quả vào `results.csv`.

**Task 5 - Baseline sạch và ablation trên Kegg50k.** Mọi cấu hình dùng **cùng hai đầu vào chuẩn**: `fp_graphtext_rich_pubmedbert_768_full.npy` và `fp_name_rich_pubmedbert_768.npy` (hoặc `--embedding_tag rich`), cùng `--graph_batch_size 250` và `--negative_sample 20`. Mỗi cấu hình chạy 3 seed (ví dụ 42, 43, 44):
**Task 5 - Baseline sạch và ablation trên Kegg50k (Đối chiếu 2-Stage vs Joint).** Mọi cấu hình dùng **cùng hai đầu vào chuẩn**: `fp_graphtext_rich_pubmedbert_768_full.npy` và `fp_name_rich_pubmedbert_768.npy` (`--n_hidden 384`, `--graph_batch_size 250`, `--negative_sample 20`). Mỗi cấu hình chạy 3 seed (42, 43, 44):

| Mã | Cấu hình | Mô tả chi tiết |
| Mã | Cấu hình | Mô tả chi tiết quy trình huấn luyện |
|---|---|---|
| B0 | FuseLinker gốc sạch | Dùng `LinkPredict` gốc và vòng train subgraph của FuseLinker, nhưng đánh giá đúng chuẩn trên đồ thị train (không rò rỉ đồ thị test). Nạp $g_v$ qua `--knowledge_embedding_file` và $t_v$ qua `--text_embedding_file` |
| B1 | FuseLinker+ tối giản | Code mới, tắt toàn bộ thành phần mới: chiếu hai nguồn qua MLP rồi trộn bằng $w$ cố định 0.5, không PPR, mọi $\lambda$ phụ = 0 |
| +cl | B1 + $L_{\text{CL}}$ | Bật Contrastive InfoNCE căn chỉnh hai view sau bước chiếu ($\lambda_{\text{cl}} > 0$) |
| +gate | +cl + Gated Fusion | Bật cổng fusion động $\gamma_v$ thay cho trọng số $w$ cố định |
| +ppr | +gate + PPR | Bật nhánh PPR toàn đồ thị (`parallel`, `mlp` fusion) kết hợp R-GCN |
| +deg | +ppr + $L_{\text{deg}}$ | Bật head phụ dự đoán bậc node train ($\lambda_{\text{deg}} > 0$) |
| +mask | +deg + $L_{\text{mask}}$ | Bật head phụ dự đoán quan hệ cạnh bị che ($\lambda_{\text{mask}} > 0$, `relation`) = **FuseLinker+ Đầy đủ** |
| alt-serial | FuseLinker+ nối tiếp | Cấu hình đầy đủ với `--branch_mode serial` (PPR $\to$ R-GCN) |
| alt-gate | FuseLinker+ cổng gộp | Cấu hình đầy đủ với `--branch_fusion gate` (thay vì `mlp`) |
| alt-link | FuseLinker+ link mask | Cấu hình đầy đủ với `--mask_head link` (BCE phân loại nhị phân) |
| B0 | FuseLinker gốc sạch | Dùng `LinkPredict` gốc, đánh giá đúng chuẩn trên đồ thị train (không rò rỉ test). Nạp $g_v$ qua `--knowledge_embedding_file` và $t_v$ qua `--text_embedding_file` |
| B1 | FuseLinker+ tối giản | Không pre-train. Chiếu qua Funnel Projector rồi trộn bằng $w=0.5$ cố định, không PPR, train thẳng $L_{\text{DM}}$ |
| +gate | B1 + Gated Fusion | Không pre-train. Bật cổng fusion động $\gamma_v$ thay cho $w$ cố định, train thẳng $L_{\text{DM}}$ |
| +ppr | +gate + PPR | Không pre-train. Bật nhánh PPR toàn đồ thị (`parallel`, `mlp` fusion) kết hợp R-GCN, train thẳng $L_{\text{DM}}$ |
| stage1a-only | 2-Bước: Chỉ Stage 1A | Stage 1A ($L_{\text{CL}}$) $\to$ Stage 2 ($L_{\text{DM}}$) (Bỏ qua Stage 1B để đo giá trị của căn chỉnh view) |
| stage1b-only | 2-Bước: Chỉ Stage 1B | Stage 1B ($L_{\text{mask}}$) $\to$ Stage 2 ($L_{\text{DM}}$) (Bỏ qua Stage 1A để đo giá trị của Masked Graph Modeling) |
| full-3stage | **FuseLinker+ 3 Bước Chuẩn** | **Quy trình 3 bước chuẩn**: Stage 1A ($L_{\text{CL}}$) $\to$ Stage 1B ($L_{\text{mask}}$) $\to$ Stage 2 ($L_{\text{DM}}$) trên tệp `full` |
| alt-joint | FuseLinker+ Joint (1 Vòng lặp) | Cấu hình đầy đủ nhưng train Joint cả 3 loss ($L_{\text{CL}} + L_{\text{mask}} + L_{\text{DM}}$) cùng lúc trong 1 vòng lặp (đối chiếu trực diện với 3-Bước!) |
| alt-serial | FuseLinker+ 3 Bước nối tiếp | Cấu hình 3 bước đầy đủ với `--branch_mode serial` (PPR $\to$ R-GCN) |
| alt-gate | FuseLinker+ 3 Bước cổng gộp | Cấu hình 3 bước đầy đủ với `--branch_fusion gate` (cổng Sigmoid mềm thay vì `mlp`) |
| **full-3stage_oof** | **FuseLinker+ 3 Bước + OOF** | Quy trình 3 bước chuẩn kết hợp cơ chế Out-of-Fold 3 bảng fold (`fold0, fold1, fold2`) triệt tiêu hoàn toàn shortcut learning |
| **alt-gate_oof** | **Cấu hình Tối ưu Toàn diện** | Kết hợp cơ chế Out-of-Fold với cổng gộp mềm Gated Residual (`alt-gate`) — đạt đỉnh hiệu năng cao nhất trên toàn bộ các chỉ số |

*Hoàn thành khi:* `results.csv` có đủ $12 \times 3 = 36$ lần chạy cho Kegg50k (mỗi lần chạy ghi nhận đủ 4 hướng $c_1, c_2, c_3, c_4$ cho cả hai giao thức `sampled` và `full`), và script `summarize.py` xuất ra bảng mean $\pm$ std so sánh rõ ràng giữa 3-Bước, Joint và Out-of-Fold.

**Task 6 - suppkg_v1 (và hetionet_aligned).**
- Báo cáo chủ dự án ước lượng thời gian chạy dựa trên số đo thực tế ở Task 5 trước khi chạy toàn diện, vì `suppkg_v1` lớn gấp $\approx 4.7$ lần Kegg50k về số cạnh train.
- Tập trung phân tích chuyên sâu năng lực dự đoán trên các lát cắt inductive $c_2$ và $c_3$ của `suppkg_v1` (nơi có 2,877 node cô lập bậc 0 trong train). Nhờ có Anchor Identity ở Bên 2 và biểu diễn 384d vững chắc sau Bước 1 và 2 (Stage 1A & 1B), đây là bộ dữ liệu then chốt để chứng minh giá trị vượt trội của FuseLinker+. Đã chạy nghiệm thu 7 cấu hình đối chứng trên `suppkg_v1` (chi tiết tại [tien_trinh_fuselinker_plus.md](file:///home/anhlq/Documents/2026-ltt/plan/tien_trinh_fuselinker_plus.md)).

---

## Cơ chế Out-of-Fold (Chống rò rỉ cạnh đồ thị khi huấn luyện)

Dữ liệu 3-fold out-of-fold (`fp_graphtext_rich_<encoder>_768_fold{0,1,2}.npy` và `fp_folds.tsv`) **đã được tạo sẵn đầy đủ** trên đĩa.

### Quy trình áp dụng Out-of-Fold khi huấn luyện:
1. **Mỗi iteration chọn một fold $k \in \{0, 1, 2\}$:** Nạp bảng embedding `fold{k}` cho toàn bộ batch của iteration đó.
2. **Tách biệt vai trò giữa $G_k$ và $\text{fold}_k$:**
   - **Cạnh mục tiêu cần dự đoán** (cả cạnh dương đưa vào DistMult $L_{\text{DM}}$ lẫn cạnh bị che $L_{\text{mask}}$) **bắt buộc lấy từ $\text{fold}_k$** (tập cạnh đã bị giấu hoàn toàn khỏi văn bản của bảng `fold{k}`).
   - **Cạnh mục tiêu cần dự đoán** (ở Stage 1 là cạnh bị che $L_{\text{mask}}$, ở Stage 2 là cạnh dương DistMult $L_{\text{DM}}$) **bắt buộc lấy từ $\text{fold}_k$** (tập cạnh đã bị giấu hoàn toàn khỏi văn bản của bảng `fold{k}`).
   - **Đồ thị truyền tin (message passing cho R-GCN và PPR)** **chỉ dùng các cạnh thuộc $G_k = \text{train} \setminus \text{fold}_k$**.
   - *Mục đích:* Triệt tiêu hoàn toàn lối tắt học vẹt (shortcut learning), đảm bảo mô hình không thể "đọc" được tên của hàng xóm đích từ văn bản graph-text.
3. **Khi đánh giá (valid/test):** Nạp bảng `fp_graphtext_rich_<encoder>_768_full.npy` và chạy message passing trên toàn bộ tập train.

Kết quả của Task 5 (chạy trên bản `full`) sẽ là mốc đối chiếu chuẩn để đo lường chính xác mức độ ảnh hưởng của cơ chế out-of-fold.

---

## Báo cáo cuối

Gửi chủ dự án:
- Bảng mean $\pm$ std của Task 5 cho cả hai giao thức trên **cả 4 hướng đánh giá** ($c_1$: transductive cả 2 node trong train, $c_2$: semi-inductive 1 node trong train, $c_3$: fully-inductive 2 node chưa từng trong train, $c_4$: toàn bộ test bình thường). Phân tích chi tiết mức độ tổng quát hóa inductive ($c_2, c_3$) so với transductive ($c_1$).
- Với mỗi thành phần: mức thay đổi MRR và Hits@1 so với dòng ngay trên nó, và mức thay đổi đó có lớn hơn độ lệch chuẩn giữa các seed hay không.
- So sánh hiệu quả thực tế giữa **2-Stage Training (`pre-full`) vs Joint Training (`alt-joint`)**: Chứng minh lợi thế của việc tách riêng Pre-training và Fine-tuning.
- Với mỗi thành phần trong Stage 1 ($L_{\text{CL}}, L_{\text{mask}}, L_{\text{deg}}$): đo lường mức đóng góp cụ thể vào hiệu năng cuối cùng của DistMult ở Stage 2.
- Phân tích hiệu quả theo nhóm bậc node: mức tăng có tập trung ở nhóm node bậc thấp ($\le 2$) hay ở nhóm hub.
- **Theo dõi cổng fusion $\gamma$ và dấu hiệu rò rỉ của bản `full`:**
  - Khoảng cách giữa $L_{\text{DM}}$ trên train và trên valid ở checkpoint tốt nhất;
  - $\gamma$ trung bình theo từng nhóm bậc (`<=2`, `3-10`, `>10`): $\gamma$ có bị thiên lệch quá mức về phía graph-text ở node bậc thấp hay không.
- Các giả định đã dùng và mọi chỗ phải lệch khỏi thiết kế này (ví dụ `--fusion_scale`), kèm lý do.
- Lệnh CLI để tái lập từng cấu hình thí nghiệm.

Tuyệt đối không xoá hoặc ghi đè file trong `ROOT/FuseLinker2026/`. Không ghi vào các thư mục dataset.
