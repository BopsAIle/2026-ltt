# Kế hoạch & Hướng dẫn AI: Chuyển tải (Offload) Job Paper FL-MoE từ A100 sang Server RTX 4090 (24 GB VRAM)

> **Tài liệu dành cho AI Agent & Người vận hành**
> - **Phân vai tự động cho AI khi đọc file này:**
>   - Nếu bạn đang chạy trên **Server RTX 4090 (24 GB)**: **BỎ QUA Mục 2** (chỉ dành cho cụm SLURM A100), hãy thực hiện tuần tự **Mục 3 → Mục 4 → Mục 5 → Mục 6.1**.
>   - Nếu bạn đang chạy trên **Server A100 (SLURM)**: thực hiện **Mục 2** trước, sau khi RTX 4090 chạy xong mới làm **Mục 6.2 → 6.3 → 7**.
> - **Mục tiêu:** Chuyển các task nhẹ/trung bình (≤ 13 GB VRAM) trong chuỗi thí nghiệm đối chứng của paper **FL-MoE (BioTriMoE)** từ cụm SLURM A100 (đang bị giới hạn `vip1` 1 GPU/user và chia sẻ hàng đợi với nhiều dự án khác) sang **server RTX 4090 24 GB** để chạy song song, rút tổng khối lượng chờ trên A100 từ **127 tasks xuống chỉ còn 18 GPU tasks**.
> - **Thời điểm chốt trạng thái:** `2026-12-30` (repo `/data2/cmdir/home/anhnv01/ltt/2026-ltt`, branch `webdemo-kg-demo`, commit `eda06f2` + các sửa đổi cục bộ chưa commit).
> - **Nguyên tắc tuyệt đối:**
>   1. **Không chạy trùng task** giữa A100 và RTX 4090.
>   2. **Không ghi đè mù quáng (overwrite)** các file JSONL/CSV khi gộp kết quả về A100 — **bắt buộc dùng bước merge có khử trùng lặp** ở Mục 6.
>   3. **Không sửa siêu tham số / batch / dim** so với manifest gốc (`slurm_a100/manifests/*.tsv`) để đảm bảo đồng nhất 100% giữa số liệu A100 và RTX 4090.

---

## 1. Bảng phân chia khối lượng chính xác (127 tasks còn lại → 0 trùng lặp, 0 bỏ sót)

> **Lưu ý:** Toàn bộ `162/162` tasks chạy bản thân mô hình **FL-MoE** (`w0-p0`, `w0b-p0ext`, `w3a` phần MoE, `w3b` phần `p33_moe_auc_primekg`, `w2-p2`, `w34-cs`, `w5-moe-abl`) **đã hoàn tất 100%** trên A100. 127 tasks dưới đây hoàn toàn là các baseline/đối chứng & kiểm định cho paper FL-MoE.

### Mode A — Khuyến nghị (RTX 4090 24 GB dành riêng, trống ≥ 20 GB VRAM)

| Wave | SLURM JobID (A100) | Manifest (`slurm_a100/manifests/`) | Còn lại | **Chuyển sang RTX 4090** | **Giữ lại trên A100 80 GB** | **Chạy CPU sau khi gộp** |
|---|---|---|---:|---|---|---|
| `ltt-w04-p04` | `107824` | `wave04_p04_klar_b0.tsv` | 12 (`24–35`) | **9 tasks (`27–35`)**: `FuseLinker B0` PrimeKG (~5–8 GB) | **3 tasks (`24–26`)**: `KLaR ep4 flant5` (`24` đang chạy sắp xong) | — |
| `ltt-w3a-smallkg` | `107833` | `wave3a_smallkg_bench.tsv` | 13 (`9–11,21–23,33–39`) | **13 tasks (`9–11,21–23,33–39`)**: `KLaR` 3 KG nhỏ (~2–10 GB) + `B0` Het/Supp s43–44 (~3–6 GB) | **0** *(hủy job trên A100)* | — |
| `ltt-w3b-auc` | `107834` | `wave3b_auc_bench_stats.tsv` | 5 (`2–4,7–8`) | **3 tasks (`2–4`)**: Softmax AUC KGE (`kegg/het/supp`, ~10–13 GB max) | **0** *(hủy job trên A100)* | **2 tasks (`7–8`)**: `summarize_a100_efficiency.py`, `paired_stat_test.py` |
| `ltt-w1-p1` | `107835` | `wave1_p1_baselines.tsv` | 84 (`0–83`) | **78 tasks (`6–83`)**: 24 KGE PrimeKG `d384` (`6–29`, ~6–10 GB) → 4 bilinear sweep (`30–33`) → 2 `RGCN d400` sweep Het/Supp (`34–35`, ~10–13 GB) → 48 KGE/GNN 3 KG nhỏ `d400/512` (`36–83`, ~2–8 GB) | **6 tasks (`0–5`)**: `RGCN` PrimeKG `d384` (`0–2`, rủi ro 15–22+ GB) + `TransR` PrimeKG `d384` (`3–5`, rất chậm) | — |
| `ltt-w14-redgnn` | `107836` | `wave14_p14_redgnn.tsv` | 13 (`0–12`) | **3 tasks (`0–2`)**: `RED-GNN` KEGG50k (~5–7 GB) | **9 tasks (`3–11`)**: `RED-GNN` Hetionet (**30–38 GB OOM trên 24 GB!**), SuppKG (~13–17 GB), PrimeKG (~7–20 GB, rất lâu) | **1 task (`12`)**: `paired_stat_test.py` cuối cùng |
| **TỔNG** | | | **127** | **106 tasks** | **18 GPU tasks** | **3 CPU tasks** |

### Mode B — Dự phòng (Nếu RTX 4090 dùng chung, chỉ còn ~10–12 GB VRAM trống)
Giữ thêm **4 tasks** (mức 10–13 GB) lại trên A100:
- `107834` (`ltt-w3b-auc`): giữ `3–4` (`p33_std_softmax_het`, `p33_std_softmax_supp`), chỉ chuyển `2` (`kegg`) sang 4090.
- `107835` (`ltt-w1-p1`): giữ `34–35` (`p13a_hetionet_aligned_RGCN_d400_sweep`, `p13a_suppkg_v1_RGCN_d400_sweep`), chuyển `6–33,36–83` (76 tasks) sang 4090.
- Tổng Mode B: **102 tasks trên 4090**, **22 GPU tasks trên A100**, **3 CPU tasks sau khi gộp**.

> **Ràng buộc thứ tự bắt buộc trên RTX 4090:**
> Trong `wave1_p1_baselines.tsv`, các task `30–33` (`p12b_primekg_{DistMult,ComplEx,Analogy,RESCAL}_reg1e2_sweep`) đọc `baselines_kge/out/results_primekg.jsonl` để so sánh `valid_mrr` với bản gốc (`lr=3e-3, reg=0.0`). Vì vậy **bắt buộc chạy `6–29` xong TRƯỚC `30–33`**.

---

## 2. Quy trình cho AI trên Server A100 (Bước 1 — Đóng gói code & Cắt bớt SLURM)

> **Chỉ thị cho AI chạy trên A100 (`/data2/cmdir/home/anhnv01/ltt/2026-ltt`):**
> Thực hiện tuần tự các bước 2.1 → 2.3. **Không hủy task `107824_24` đang chạy.**

### 2.1. Kiểm tra lại trạng thái hiện tại trước khi cắt SLURM
```bash
cd /data2/cmdir/home/anhnv01/ltt/2026-ltt
squeue -u "$USER" -o "%.18i %.16j %.8T %.10M %.10l %E %R" | grep -E "JOBID|ltt-"
python3 slurm_a100/check_progress.py
```

### 2.2. Đồng bộ code sang RTX 4090 (qua `git push`/`git pull`, hoặc gói tar dự phòng)
Toàn bộ code sửa cục bộ (`baselines_kge/kge_models.py`, `baselines_kge/run_redgnn.py`, `case-study/primekg/scripts/train_b0_primekg.py`, `slurm_a100/` gồm cả `slurm_a100/run_rtx4090_offload.py` và `RTX4090_OFFLOAD_PLAN.md`) đã được commit sẵn trên nhánh `webdemo-kg-demo`.

- **Cách chuẩn (khuyến nghị):** `git push origin webdemo-kg-demo` trên A100, rồi `git pull origin webdemo-kg-demo` trên RTX 4090.
- **Cách dự phòng (không cần push Git):** tạo 1 gói patch nhẹ rồi `scp`/`rsync` sang RTX 4090:

```bash
cd /data2/cmdir/home/anhnv01/ltt/2026-ltt
tar -czf /tmp/ltt_offload_code_bundle.tar.gz \
  RTX4090_OFFLOAD_PLAN.md \
  baselines_kge/kge_models.py \
  baselines_kge/run_kge.py \
  baselines_kge/run_redgnn.py \
  case-study/primekg/scripts/train_b0_primekg.py \
  slurm_a100/manifests/ \
  slurm_a100/run_rtx4090_offload.py \
  slurm_a100/run_klar_smallkg.py \
  slurm_a100/eval_softmax_auc_all.py \
  slurm_a100/run_primekg_bilinear_sweep.py \
  slurm_a100/run_rgcn_sweep.py \
  slurm_a100/paired_stat_test.py \
  slurm_a100/summarize_a100_efficiency.py \
  slurm_a100/check_progress.py \
  slurm_a100/00_setup_env_and_data.sh
ls -lh /tmp/ltt_offload_code_bundle.tar.gz
```

### 2.3. Cắt bỏ đúng các array task đã chuyển sang 4090 trên SLURM A100

> **Cảnh báo bash:** Luôn bọc dấu ngoặc kép quanh `[...]` để shell không mở rộng glob.
> **Cảnh báo Dependency:** Sau khi hủy `107833` và `107834`, **phải cập nhật dependency của `107835`** trỏ thẳng vào `afterany:107824` để tránh trạng thái `DependencyNeverSatisfied`.

**Áp dụng cho Mode A (RTX 4090 24 GB dedicated):**
```bash
# 1) Cắt 9 task B0 PrimeKG khỏi 107824 (GIỮ LẠI 24, 25, 26 = KLaR ep4 flant5)
scancel "107824_[27-35]"

# 2) Hủy hoàn toàn 107833 (w3a: cả 13 task chuyển sang 4090)
#    và 107834 (w3b: 3 task AUC sang 4090, 2 task CPU chạy tay sau khi gộp)
scancel 107833 107834

# 3) Nối lại dependency cho 107835 (w1-p1) chạy ngay sau khi 107824_26 xong
scontrol update JobId=107835 Dependency=afterany:107824

# 4) Cắt 78 task khỏi 107835 (GIỮ LẠI 0..5 = RGCN PrimeKG & TransR PrimeKG)
scancel "107835_[6-83]"

# 5) Cắt 3 task RED-GNN KEGG50k khỏi 107836 (GIỮ LẠI 3..11 = RED-GNN Het/Supp/PrimeKG và 12 = stat)
scancel "107836_[0-2]"

# 6) Xác minh lại hàng đợi A100 — PHẢI khớp chính xác:
#    - 107824: chỉ còn 24..26 (3 tasks)
#    - 107835: chỉ còn 0..5 (6 tasks), Dependency=afterany:107824
#    - 107836: chỉ còn 3..12 (10 tasks), Dependency=afterany:107835
squeue -u "$USER" -o "%.18i %.16j %.8T %.10M %.10l %E %R" | grep -E "JOBID|ltt-"
```

*(Nếu dùng **Mode B** — 4090 dùng chung ~10–12 GB trống: ở bước 2 chỉ `scancel 107833` và `scancel 107834_2 107834_7 107834_8`, cập nhật `107834` thành `Dependency=afterany:107824`, giữ `107835` phụ thuộc `afterany:107834`; ở bước 4 dùng `scancel "107835_[6-33]"` và `scancel "107835_[36-83]"` để giữ lại `0-5,34-35`.)*

*(Tùy chọn — nếu muốn tránh các job dự án khác chen ngang 18 GPU tasks còn lại trên A100, chỉ thực hiện khi người dùng đồng ý: `scontrol hold 109877 110136 108127 108134 108135 117536`.)*

---

## 3. Quy trình cho AI trên Server RTX 4090 (Bước 2 — Chuẩn bị môi trường & dữ liệu)

> **Chỉ thị cho AI chạy trên Server RTX 4090:**
> Đặt biến `REPO_DIR` là thư mục chứa `2026-ltt` trên máy 4090 (ví dụ `/home/anhlq/Documents/2026-ltt` hoặc thư mục làm việc hiện tại).

### 3.1. Kiểm tra GPU & dung lượng VRAM trống
```bash
nvidia-smi
```
- Nếu GPU có **≥ 20 GB VRAM trống** (không ai dùng chung) → chạy **Mode A** (`106` tasks).
- Nếu GPU **dùng chung** và chỉ còn **~11–14 GB trống** → báo người dùng và chỉ chạy **Mode B** (`102` tasks).

### 3.2. Đồng bộ mã nguồn từ A100
1. Nếu đã push từ A100, chỉ cần pull nhánh `webdemo-kg-demo`:
   ```bash
   cd "${REPO_DIR}"
   git fetch origin && git checkout webdemo-kg-demo && git pull origin webdemo-kg-demo
   ```
   *(Nếu dùng gói tar dự phòng thay vì Git, giải nén `tar -xzf /path/to/ltt_offload_code_bundle.tar.gz` vào `${REPO_DIR}`.)*
2. Kiểm tra các file bắt buộc đã tồn tại:
   ```bash
   ls -l baselines_kge/kge_models.py baselines_kge/run_redgnn.py \
         case-study/primekg/scripts/train_b0_primekg.py \
         slurm_a100/run_rtx4090_offload.py \
         slurm_a100/manifests/wave1_p1_baselines.tsv \
         slurm_a100/run_klar_smallkg.py slurm_a100/eval_softmax_auc_all.py
   ```

### 3.3. Kiểm tra 2 repo con (`FuseLinker2026/`, `klar/`) & dữ liệu (KHÔNG cần `klar/data/`)
Cả `FuseLinker2026/` và `klar/` đều nằm trong `.gitignore` (repo con độc lập nên `git pull` repo chính sẽ không kéo theo). Các task offload trên RTX 4090 cần:
- Mã nguồn `FuseLinker2026/` (`common/myutils.py`, `task_node_mask/model.py`) và 4 bộ dữ liệu + embeddings trong `FuseLinker2026/fuselinker/{kegg50k,hetionet_aligned,suppkg_v1,primekg}/` (~9,7 GB).
- Mã nguồn `klar/` (`klar/klar/model/klar_net.py`, `klar/train_klar.py`, `klar/scripts/run_primekg.py`) cho 9 task `w3a_klar_*`. **Không cần tải `klar/data/`** (vì `run_klar_smallkg.py` đọc trực tiếp từ `FuseLinker2026/fuselinker/`).
- **Vá bắt buộc đường dẫn cứng trong `klar/scripts/run_primekg.py`:** bản gốc `klar` hardcode `ROOT = "/home/anhlq/Documents/2026-ltt"`. Chạy đoạn dưới đây để tự động kiểm tra, clone nếu thiếu, và gỡ hardcode:

```bash
cd "${REPO_DIR}"
# 1) Clone repo con nếu chưa có
[[ -f FuseLinker2026/fuselinker/common/myutils.py ]] || git clone --depth 1 https://github.com/BopsAIle/FuseLinker2026.git FuseLinker2026
[[ -f klar/klar/model/klar_net.py ]] || git clone --depth 1 https://github.com/BopsAIle/klar.git klar

# 2) Gỡ hardcode /home/anhlq/Documents/2026-ltt trong klar/scripts/run_primekg.py (nếu còn)
python3 - << 'PY'
from pathlib import Path
p = Path("klar/scripts/run_primekg.py")
txt = p.read_text()
old = 'ROOT = "/home/anhlq/Documents/2026-ltt"'
new = 'from pathlib import Path\nROOT = str(Path(__file__).resolve().parents[2])'
if old in txt:
    p.write_text(txt.replace(old, new, 1))
    print("[PATCHED] Removed hardcoded ROOT in klar/scripts/run_primekg.py")
else:
    print("[OK] klar/scripts/run_primekg.py already portable")
PY
```

Chạy kiểm tra toàn diện môi trường Python + DGL + PyTorch CUDA + toàn bộ 6 module offload + 4 dataset (thay `PYTHON_BIN` bằng Python trong venv/conda có PyTorch CUDA + DGL):
```bash
cd "${REPO_DIR}"
PYTHON_BIN="$(which python3)"   # ĐỔI thành đường dẫn conda/venv đúng trên máy 4090!
PYTHONPATH="${REPO_DIR}" "${PYTHON_BIN}" - << 'PY'
import sys
from pathlib import Path
import torch, dgl, numpy, pandas, scipy, sklearn
assert torch.cuda.is_available(), "CUDA not available!"
print("GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))

# 1) Kiểm tra import toàn bộ các module/script offload
sys.path.insert(0, str(Path("slurm_a100").resolve()))
import baselines_kge.kge_models
import baselines_kge.run_kge
import baselines_kge.run_redgnn
import fuselinker_plus.train
import eval_softmax_auc_all
import run_klar_smallkg
import run_primekg_bilinear_sweep
import run_rgcn_sweep
print("[OK] All 6 offload module families imported cleanly")

# 2) Kiểm tra ConvE dim=200/384/400 trên GPU
from baselines_kge.kge_models import ConvE
for dim in (200, 384, 400):
    m = ConvE(100, 10, dim).cuda()
    y = m.score_all(torch.zeros(4, dtype=torch.long, device="cuda"), torch.zeros(4, dtype=torch.long, device="cuda"))
    assert y.shape == (4, 100)
print("[OK] ConvE dim=200/384/400 passed on GPU")

# 3) Kiểm tra 4 dataset + embeddings cần thiết cho B0 và KLaR
from fuselinker_plus import data as fdata
for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"):
    kg = fdata.load_kg(ds)
    print(f"[OK] {ds}: N={kg.num_nodes}, R={kg.num_rels}, train={len(kg.train_data)}")
    for enc in (("pubmedbert", "bert", "flant5") if ds == "primekg" else ("pubmedbert",)):
        for fn in (f"fp_name_rich_{enc}_768.npy", f"fp_graphtext_rich_{enc}_768_full.npy"):
            p = Path(kg.data_dir) / fn
            assert p.is_file(), f"Missing {p}"
print("[ALL PREFLIGHT CHECKS PASSED]")
PY

# 4) Selftest nhanh RED-GNN trên CPU (~1 giây)
PYTHONPATH="${REPO_DIR}" "${PYTHON_BIN}" -m baselines_kge.run_redgnn --data kegg50k --selftest
```

Nếu thiếu dữ liệu `FuseLinker2026/fuselinker/<ds>/`, tải từ Google Drive (chọn 1 trong 2 cách):
```bash
# Cách 1: rclone (nếu đã cấu hình remote gdrive theo CLAUDE.md)
ID=1d0OS95uGplf34aMMl4jqAek37Ps0swJs
for ds in kegg50k hetionet_aligned suppkg_v1 primekg; do
  rclone copy "gdrive:FuseLinker2026/fuselinker/${ds}" "FuseLinker2026/fuselinker/${ds}" --drive-root-folder-id "$ID" -P
done

# Cách 2: gdown (không cần cấu hình rclone — dùng public folder ID từ slurm_a100/00_setup_env_and_data.sh)
# pip install -U gdown
gdown --folder https://drive.google.com/drive/folders/1kcq6er5aqu1V3R-MMClYaTdozjjxS6RY -O FuseLinker2026/fuselinker/kegg50k --remaining-ok --continue
gdown --folder https://drive.google.com/drive/folders/1NhyNF81i9N8dWfr-cPhf6fJ_8bLXjIDd -O FuseLinker2026/fuselinker/hetionet_aligned --remaining-ok --continue
gdown --folder https://drive.google.com/drive/folders/1Jvi2khUwYNXrLo57_ludZIVM75Cttyu1 -O FuseLinker2026/fuselinker/suppkg_v1 --remaining-ok --continue
gdown --folder https://drive.google.com/drive/folders/1DEJcxA2RnENvV8nvdzMrdT9EbCzY5ctV -O FuseLinker2026/fuselinker/primekg --remaining-ok --continue
```

---

## 4. Script chạy tự động cho AI trên RTX 4090 (Bước 3 — Thực thi 106 tasks)

> **Chỉ thị cho AI trên RTX 4090:**
> 1. Script runner đã có sẵn tại `slurm_a100/run_rtx4090_offload.py` (không cần tạo lại; mã nguồn tham chiếu bên dưới nếu dùng gói cũ).
> 2. Chạy trong `tmux` hoặc `nohup` để không bị ngắt SSH.
> 3. **Luôn chạy `--dry-run` trước** để xác minh đúng danh sách **106 tasks** (Mode A) hoặc **102 tasks** (Mode B), rồi mới chạy thật.
> 4. Script tự động:
>    - Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `DGLBACKEND=pytorch`, `PYTHONPATH=<repo>`.
>    - Đọc trực tiếp lệnh từ `slurm_a100/manifests/*.tsv` (thay `{PYTHON}` bằng Python hiện tại).
>    - Bỏ qua các task đã có `slurm_a100/done/<wave>/<task_id>.done` (hỗ trợ resume an toàn sau sự cố).
>    - Ghi log ra `slurm_a100/logs/<wave>/<task_id>.log` và đánh dấu `.done` giống hệt A100.
>    - Chạy theo thứ tự ưu tiên **nhanh/nhẹ trước → nặng sau**, và **bảo đảm `w1-p1` indices `6–29` chạy trước `30–33`**.
>    - Nếu 1 task fail (exit != 0), ghi nhận lỗi vào `slurm_a100/logs/rtx4090_failures.log` và **tiếp tục task kế tiếp** (không làm treo cả chuỗi; riêng `30–33` sẽ tự kiểm tra điều kiện tiên quyết).

### 4.1. Tạo file `slurm_a100/run_rtx4090_offload.py`

```python
#!/usr/bin/env python3
"""Autonomous RTX 4090 offload runner for 2026-ltt FL-MoE baseline tasks.

Usage:
  python3 slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0 --dry-run
  python3 slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0
  # Multi-GPU 4090 (e.g. 2 GPUs, split by shard 0/2 and 1/2):
  python3 slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0 --stage fast_and_small
  python3 slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 1 --stage primekg_heavy
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLURM_DIR = ROOT / "slurm_a100"
MANIFEST_DIR = SLURM_DIR / "manifests"
DONE_DIR = SLURM_DIR / "done"
LOG_DIR = SLURM_DIR / "logs"


def build_plan(mode: str, stage: str) -> list[tuple[str, str, list[int]]]:
    """Return ordered list of (wave_name, manifest_file, array_indices)."""
    # Group 1: Fast & small-KG tasks (quickest results first)
    fast_and_small: list[tuple[str, str, list[int]]] = [
        ("ltt-w3a-smallkg", "wave3a_smallkg_bench.tsv",   [9, 10, 11, 21, 22, 23, 33, 34, 35, 36, 37, 38, 39]),
        ("ltt-w3b-auc",     "wave3b_auc_bench_stats.tsv", [2, 3, 4] if mode == "dedicated" else [2]),
        ("ltt-w14-redgnn",  "wave14_p14_redgnn.tsv",      [0, 1, 2]),
        ("ltt-w1-p1",       "wave1_p1_baselines.tsv",     list(range(36, 84)) + ([34, 35] if mode == "dedicated" else [])),
    ]
    # Group 2: PrimeKG tasks (B0 + 8 KGE d384 -> then 4 bilinear sweeps)
    # IMPORTANT: indices 6..29 MUST finish before 30..33!
    primekg_heavy: list[tuple[str, str, list[int]]] = [
        ("ltt-w04-p04", "wave04_p04_klar_b0.tsv", list(range(27, 36))),
        ("ltt-w1-p1",   "wave1_p1_baselines.tsv", list(range(6, 30)) + [30, 31, 32, 33]),
    ]

    if stage == "fast_and_small":
        return fast_and_small
    if stage == "primekg_heavy":
        return primekg_heavy
    return fast_and_small + primekg_heavy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dedicated", "shared"], default="dedicated",
                    help="dedicated=106 tasks (>=20GB free VRAM); shared=102 tasks (~11-14GB free VRAM)")
    ap.add_argument("--stage", choices=["all", "fast_and_small", "primekg_heavy"], default="all")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter with torch+dgl")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true")
    args = ap.parse_args()

    plan = build_plan(args.mode, args.stage)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    env["DGLBACKEND"] = "pytorch"
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OPENBLAS_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")

    # Expand all tasks
    queue: list[tuple[str, int, str, str]] = []
    for wave, mf_name, indices in plan:
        lines = [l for l in (MANIFEST_DIR / mf_name).read_text().splitlines() if l.strip()]
        for idx in indices:
            row = lines[idx]
            task_id, raw_cmd = row.split("\t", 1)
            cmd = raw_cmd.replace("{PYTHON}", args.python)
            queue.append((wave, idx, task_id, cmd))

    print(f"=== RTX 4090 Offload Plan | mode={args.mode} | stage={args.stage} | gpu={args.gpu} | total={len(queue)} tasks ===", flush=True)
    if args.dry_run:
        for i, (wave, idx, tid, cmd) in enumerate(queue, 1):
            done = (DONE_DIR / wave / f"{tid}.done").exists()
            st = "SKIP(done)" if done else "RUN"
            print(f"[{i:3d}/{len(queue)}] {st:10s} | {wave}[{idx:2d}] {tid} :: {cmd}")
        return

    fail_log = LOG_DIR / "rtx4090_failures.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ok_cnt = skip_cnt = fail_cnt = 0

    for i, (wave, idx, tid, cmd) in enumerate(queue, 1):
        done_file = DONE_DIR / wave / f"{tid}.done"
        log_file = LOG_DIR / wave / f"{tid}.log"
        done_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.parent.mkdir(parents=True, exist_ok=True)

        if done_file.exists():
            skip_cnt += 1
            print(f"[{i:3d}/{len(queue)}] [SKIP] {wave}/{tid} (already done)", flush=True)
            continue

        t0 = time.time()
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{i:3d}/{len(queue)}] [START {ts}] {wave}[{idx}] {tid}", flush=True)

        with open(log_file, "w") as lf:
            lf.write(f"=== RTX4090 OFFLOAD | {wave}[{idx}] {tid} | GPU={args.gpu} | START={ts} ===\n")
            lf.write(f"CMD: {cmd}\n\n")
            lf.flush()
            proc = subprocess.run(["bash", "-c", cmd], cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)

        dt = time.time() - t0
        if proc.returncode == 0:
            done_file.write_text(datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z") + " (rtx4090)\n")
            ok_cnt += 1
            print(f"[{i:3d}/{len(queue)}] [DONE  {dt/60:5.1f}m] {wave}/{tid}", flush=True)
        else:
            fail_cnt += 1
            msg = f"{datetime.now().isoformat()} | FAIL rc={proc.returncode} ({dt:.1f}s) | {wave}[{idx}] {tid} | log={log_file}\n"
            with open(fail_log, "a") as ff:
                ff.write(msg)
            print(f"[{i:3d}/{len(queue)}] [FAIL rc={proc.returncode} {dt/60:5.1f}m] {wave}/{tid} -> see {log_file}", flush=True)
            if args.stop_on_error:
                sys.exit(proc.returncode)

    print(f"\n=== FINISHED: ok={ok_cnt}, skipped={skip_cnt}, failed={fail_cnt}, total={len(queue)} ===", flush=True)
    if fail_cnt > 0:
        print(f"Check failures in: {fail_log}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
```

### 4.2. Lệnh khởi chạy trên RTX 4090

**Trường hợp 1 GPU RTX 4090:**
```bash
cd "${REPO_DIR}"
# 1) Kiểm tra khô (bắt buộc thấy total=106 với mode=dedicated)
"${PYTHON_BIN}" slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0 --dry-run

# 2) Chạy nền trong tmux
tmux new -s ltt4090
"${PYTHON_BIN}" slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0 2>&1 | tee slurm_a100/logs/rtx4090_master.log
```

**Trường hợp server có 2 GPU RTX 4090 (chạy song song 2 nhánh độc lập, không đụng file ghi chung):**
- GPU 0 chạy `fast_and_small` (**69 tasks** — chỉ ghi vào `kegg50k`, `hetionet_aligned`, `suppkg_v1`, `klar/output/`, `auc_aurc_std_*.json`):
  ```bash
  "${PYTHON_BIN}" slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0 --stage fast_and_small 2>&1 | tee slurm_a100/logs/rtx4090_gpu0.log
  ```
- GPU 1 chạy `primekg_heavy` (**37 tasks** — chỉ ghi vào `results_primekg.jsonl` và `fuselinker_plus/results/results.csv` cho PrimeKG):
  ```bash
  "${PYTHON_BIN}" slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 1 --stage primekg_heavy 2>&1 | tee slurm_a100/logs/rtx4090_gpu1.log
  ```
  *(Lưu ý nhỏ: nếu 2 GPU cùng chạy song song, `w3a_b0_{het,supp}` trên GPU 0 và `p04_b0_primekg_*` trên GPU 1 có thể cùng append vào `fuselinker_plus/results/results.csv` ở 4 task cuối của `w3a`. Để tuyệt đối không race condition trên `results.csv`, hãy để GPU 0 chạy xong `w3a` (~20 phút) rồi hãy khởi động GPU 1!)*

---

## 5. Xử lý sự cố cho AI trên RTX 4090 (Troubleshooting)

1. **Nếu gặp `CUDA OutOfMemoryError` ở bất kỳ task nào:**
   - **KHÔNG** tự ý sửa `--dim` hoặc `--batch` mà không ghi chú lại (sẽ sai chuẩn đối sánh).
   - Kiểm tra xem có tiến trình khác chiếm VRAM không (`nvidia-smi`).
   - Nếu OOM xảy ra ở `p33_std_softmax_{het,supp}` hoặc `p13a_*_RGCN_d400_sweep` (mức 10–13 GB) do GPU bị dùng chung → chuyển task đó về A100 chạy lại bằng:
     ```bash
     # Trên A100:
     sbatch --qos=vip1 --time=24:00:00 --array=<idx> slurm_a100/run_array.sbatch <wave> slurm_a100/manifests/<manifest.tsv>
     ```
2. **Nếu `p12b_primekg_*_reg1e2_sweep` (indices 30–33) báo `base_val=-1.0`:**
   - Nghĩa là task nền tương ứng ở `6–29` (`DistMult/ComplEx/Analogy/RESCAL` s42) chưa xong hoặc bị lỗi. Kiểm tra `baselines_kge/out/results_primekg.jsonl`, chạy lại task nền bị lỗi trước, xóa `.done` của task sweep rồi chạy lại.
3. **Theo dõi tiến độ realtime trên RTX 4090:**
   ```bash
   python3 slurm_a100/check_progress.py
   cat slurm_a100/logs/rtx4090_failures.log 2>/dev/null || echo "0 failures"
   ```

---

## 6. Quy trình Gộp Kết quả An toàn từ RTX 4090 về A100 (Bước 4 — KHÔNG ĐƯỢC GHI ĐÈ!)

> **CẢNH BÁO CỰC KỲ QUAN TRỌNG:**
> Cả A100 và RTX 4090 đều append vào các file tổng hợp sau:
> - `baselines_kge/out/results_primekg.jsonl` *(4090 ghi 8 KGE + sweep; A100 ghi RGCN + TransR + RED-GNN)*
> - `baselines_kge/out/results_hetionet_aligned.jsonl` *(4090 ghi KGE d400; A100 ghi RED-GNN)*
> - `baselines_kge/out/results_suppkg_v1.jsonl` *(4090 ghi KGE d400; A100 ghi RED-GNN)*
> - `baselines_kge/out/results_kegg50k.jsonl` *(4090 ghi KGE d400/512 + RED-GNN)*
> - `fuselinker_plus/results/results.csv` *(4090 ghi B0 PrimeKG & B0 Het/Supp)*
>
> **TUYỆT ĐỐI KHÔNG** dùng `rsync` chép đè trực tiếp các file `.jsonl` / `.csv` lên thư mục chính của A100! Hãy chép toàn bộ kết quả của 4090 vào một thư mục trung gian `/tmp/rtx4090_results/` trên A100, rồi chạy script gộp khử trùng lặp dưới đây.

### 6.1. Đóng gói kết quả trên RTX 4090 sau khi chạy xong
```bash
cd "${REPO_DIR}"
tar -czf /tmp/rtx4090_results_bundle.tar.gz \
  --ignore-failed-read \
  baselines_kge/out/results_*.jsonl \
  baselines_kge/out/ranks/ \
  fuselinker_moe/results/auc_aurc_std_*.json \
  fuselinker_plus/results/results.csv \
  klar/output/kegg50k/ \
  klar/output/hetionet_aligned/ \
  klar/output/suppkg_v1/ \
  klar/output/ranks/ \
  slurm_a100/done/ \
  slurm_a100/logs/
ls -lh /tmp/rtx4090_results_bundle.tar.gz
```
*(Tùy chọn: nếu `klar/output/*/best_model.pt` quá lớn và không cần cho paper FL-MoE, có thể thêm `--exclude='*.pt'` để gói nhẹ đi hàng GB; **bắt buộc giữ** tất cả `.jsonl`, `.json`, `.csv`, `.npz`, `.done`, `.log`.)*

### 6.2. Giải nén vào vùng staging và gộp an toàn trên A100
```bash
mkdir -p /tmp/rtx4090_stage
tar -xzf /path/to/rtx4090_results_bundle.tar.gz -C /tmp/rtx4090_stage

cd /data2/cmdir/home/anhnv01/ltt/2026-ltt
python3 - << 'PY'
import csv, json, shutil
from pathlib import Path

ROOT = Path("/data2/cmdir/home/anhnv01/ltt/2026-ltt")
STAGE = Path("/tmp/rtx4090_stage")

# 1) Merge JSONL an toàn (khử trùng lặp theo khóa nhận diện run)
def merge_jsonl(rel_path: str, key_fn):
    dst = ROOT / rel_path
    src = STAGE / rel_path
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    merged = {}
    order = []
    for p in (dst, src):
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = key_fn(r)
            if k not in merged:
                order.append(k)
            merged[k] = r
    dst.write_text("\n".join(json.dumps(merged[k]) for k in order) + "\n")
    print(f"[MERGED JSONL] {rel_path}: {len(order)} unique records")

for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"):
    merge_jsonl(
        f"baselines_kge/out/results_{ds}.jsonl",
        lambda r: (r.get("data"), r.get("model"), r.get("dim"), r.get("lr"), r.get("reg"), r.get("seed"), r.get("tag", "")),
    )
for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1"):
    merge_jsonl(
        f"klar/output/{ds}/results_{ds}_a100.jsonl",
        lambda r: (r.get("data"), r.get("model"), r.get("encoder"), r.get("seed"), r.get("tag", "")),
    )

# 2) Merge fuselinker_plus/results/results.csv (khử trùng lặp theo toàn bộ hàng)
rel_csv = "fuselinker_plus/results/results.csv"
src_csv, dst_csv = STAGE / rel_csv, ROOT / rel_csv
if src_csv.exists():
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    fieldnames = None
    for p in (dst_csv, src_csv):
        if not p.exists():
            continue
        with open(p, newline="") as f:
            reader = csv.DictReader(f)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            for row in reader:
                sig = (row.get("dataset"), row.get("config"), row.get("encoder"), row.get("seed"),
                       row.get("protocol"), row.get("slice"), row.get("run_dir"))
                if sig not in seen:
                    seen.add(sig)
                    rows.append(row)
    with open(dst_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"[MERGED CSV  ] {rel_csv}: {len(rows)} unique rows")

# 3) Copy các file đơn lẻ không bao giờ trùng tên (.npz ranks, auc json, .done, .log)
copy_globs = [
    "baselines_kge/out/ranks/*.npz",
    "klar/output/ranks/*.npz",
    "fuselinker_moe/results/auc_aurc_std_*.json",
    "slurm_a100/done/*/*.done",
    "slurm_a100/logs/*/*.log",
]
for pat in copy_globs:
    n = 0
    for src_f in STAGE.glob(pat):
        rel = src_f.relative_to(STAGE)
        dst_f = ROOT / rel
        if not dst_f.exists():
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            n += 1
    print(f"[COPIED      ] {pat}: +{n} new files")
PY
```

### 6.3. Chạy 3 task CPU tổng hợp cuối cùng trên A100 & nghiệm thu 100%
Chỉ chạy sau khi **cả 18 GPU tasks trên A100 và 106 tasks trên RTX 4090 đều đã xong và gộp xong**:

```bash
cd /data2/cmdir/home/anhnv01/ltt/2026-ltt
PYTHON="/data2/cmdir/home/anhnv01/nmt/envs/dgl/bin/python"
export PYTHONPATH="$(pwd)"

# 1) Tổng hợp bảng hiệu năng A100 (P4.1)
"${PYTHON}" slurm_a100/summarize_a100_efficiency.py
date '+%Y-%m-%d %H:%M:%S %Z' > slurm_a100/done/ltt-w3b-auc/p41_a100_efficiency_summary.done

# 2) Kiểm định thống kê cặp cuối cùng trên đủ 3-seed ranks (FL-MoE vs KGE/RGCN/RED-GNN/PrismLink) (P4.3)
"${PYTHON}" slurm_a100/paired_stat_test.py
date '+%Y-%m-%d %H:%M:%S %Z' > slurm_a100/done/ltt-w3b-auc/p43_paired_stat_prelim.done
date '+%Y-%m-%d %H:%M:%S %Z' > slurm_a100/done/ltt-w14-redgnn/p43_paired_stat_final.done

# 3) Nghiệm thu toàn bộ tiến độ FL-MoE paper
python3 slurm_a100/check_progress.py
```

---

## 7. Checklist nghiệm thu cuối cùng (Definition of Done cho AI)

- [ ] **A100 SLURM:** Đã cắt đúng các task offload (`107824_[27-35]`, `107833`, `107834`, `107835_[6-83]`, `107836_[0-2]`) và nối `107835` → `afterany:107824`.
- [ ] **RTX 4090:** Chạy xong toàn bộ `106/106` tasks (Mode A) hoặc `102/102` tasks (Mode B) với `0` dòng lỗi trong `slurm_a100/logs/rtx4090_failures.log`.
- [ ] **A100 80 GB:** Chạy xong `18/18` GPU tasks giữ lại (`KLaR ep4 flant5` ×3, `RGCN PrimeKG` ×3, `TransR PrimeKG` ×3, `RED-GNN Het/Supp/PrimeKG` ×9).
- [ ] **Merge an toàn:** Đã chạy script Mục 6.2 — kiểm tra `baselines_kge/out/results_primekg.jsonl` có đủ **cả 10 KGE/GNN `d384` + 4 bilinear sweep + `RED-GNN`** (không bị mất hàng của máy nào).
- [ ] **Hậu kỳ CPU:** Đã có đủ:
  - `fuselinker_moe/results/auc_aurc_std_{kge_kegg,kge_het,kge_supp}.json`
  - `klar/output/{kegg50k,hetionet_aligned,suppkg_v1}/results_*_a100.jsonl` và `klar/output/primekg/results_primekg_a100.jsonl` (đủ 27/27 runs)
  - `fuselinker_plus/results/results.csv` (đủ `B0` PrimeKG 9 runs + Het/Supp s43–44)
  - `prismlink_lite/results/a100_efficiency_benchmark.md` & `paired_stat_tests_a100.md`
