# A100 Experiment Handoff & Results Lookup Guide (`2026-ltt`)

- **Ngày ghi nhận:** `2026-12-23 09:55 +07`
- **Repo / Branch / Commit:** `/data2/cmdir/home/anhnv01/ltt/2026-ltt` · `do-an-fuselinker-moe` · `b042897`
- **Python env:** `/data2/cmdir/home/anhnv01/nmt/envs/dgl/bin/python`
- **Dữ liệu & Embeddings:** Đã tải đủ (`slurm_a100/done/DATA_READY.done`, `KLAR_DATA_READY.done`).
- **Trạng thái lúc bàn giao:** Job khác `107553` (`bdf-overn`) đang dùng suất 1 GPU (`vip1`) trên `node004` (~11h/14h). Khi `107553` xong, cụm còn nhiều GPU trống nên chuỗi `ltt-*` sẽ tự chạy liên tục.

---

## 1. Lệnh kiểm tra nhanh khi login lại

```bash
cd /data2/cmdir/home/anhnv01/ltt/2026-ltt

# 1) Xem toàn bộ hàng đợi của bạn (JobID, trạng thái, TIME / TIME_LIMIT, dependency)
squeue -u $USER -o "%.18i %.16j %.8T %.10M %.10l %E %R"

# 2) Xem dashboard tiến độ 11 wave (541 tasks) + tóm tắt kết quả MRR A100 đã xong
python3 slurm_a100/check_progress.py

# 3) Xem log của task đang chạy / vừa chạy gần nhất
tail -n 40 $(ls -t slurm_a100/logs/*/*.log 2>/dev/null | head -n 1)

# 4) Kiểm tra lịch sử các task đã kết thúc / lỗi / timeout kể từ hôm nay
sacct -u $USER -S 2026-12-23 --format=JobID%18,JobName%16,State%12,Elapsed,Timelimit,ExitCode | grep -E "JobID|ltt-"

# 5) Liệt kê các task có log nhưng chưa có file .done (đang chạy hoặc lỗi)
for f in slurm_a100/logs/*/*.log; do
  w=$(basename "$(dirname "$f")"); t=$(basename "$f" .log)
  [[ ! -f "slurm_a100/done/${w}/${t}.done" ]] && echo "${w}/${t} -> ${f}"
done
```

> **Lưu ý về `107567` (`wire-max44`):** Nếu muốn giữ chuỗi `ltt-*` chạy liền mạch không bị `wire-max44` chen vào sau `107121`:
> ```bash
> scontrol hold 107567      # tạm giữ wire-max44
> scontrol release 107567   # mở lại khi cần
> ```

---

## 2. Danh sách đầy đủ 12 SLURM Jobs đã submit (**541 array tasks + 1 smoke test**)

| Thứ tự | JobID | Wave Name | Tasks | `TIME_LIMIT` / task | Dependency | Nội dung TODO |
|---:|---|---|---:|---|---|---|
| 0 | `107120` | `ltt-smoke` | 1 | `00:30:00` | — | Kiểm tra CUDA, ConvE `dim=200/384/400`, load 4 KG |
| 1 | `107121` | `ltt-w0-p0` | 27 | `24:00:00` | `afterok:107120` | **P0.1–P0.3**: PrimeKG 2L/d384/4ep Full (PrismLink, FL-MoE, Lite; 3 enc × 3s) |
| 2 | `107823` | `ltt-w0b-p0ext` | 16 | `24:00:00` | `afterany:107121` | **P0.2b** (FL-MoE b600/b1200 s43–44) + **P0.5** (`PrismLink − Stage-1B` SuppKG & PrimeKG) |
| 3 | `107824` | `ltt-w04-p04` | 36 | `24:00:00` | `afterany:107823` | **P0.4**: KLaR (`b600`, `b1200`, `ep4`) × 9 + FuseLinker B0 × 9 trên PrimeKG |
| 4 | `107833` | `ltt-w3a-smallkg` | 40 | `12:00:00` | `afterany:107824` | 3 KG nhỏ 5-trong-1: Lite/v2/MoE (27) + KLaR small-KG (9) + B0 s43–44 (4) |
| 5 | `107834` | `ltt-w3b-auc` | 9 | `24:00:00` | `afterany:107833` | **P3.3** (AUC 4 KG + Softmax KGE/PrismLink) + **P4.1** (`analyze` + Efficiency) + **P4.3** (Stat sơ bộ) |
| 6 | `107835` | `ltt-w1-p1` | 84 | `24:00:00` | `afterany:107834` | **P1.1–P1.3**: 10 KGE PrimeKG `d384` + 4 bilinear sweep + Het/Supp/KEGG `d400`/`d512` |
| 7 | `107836` | `ltt-w14-redgnn` | 13 | `36:00:00` | `afterany:107835` | **P1.4**: RED-GNN trên 4 KG × 3s (12) + **P4.3** Paired Stat cuối (1) |
| 8 | `107837` | `ltt-w2-p2` | 36 | `24:00:00` | `afterany:107836` | **P2.1 & P2.2**: Kiến trúc & 6 siêu tham số huấn luyện đồng nhất trên 4 KG |
| 9 | `107838` | `ltt-w34-cs` | 30 | `24:00:00` | `afterany:107837` | **P3.4**: Đa encoder (`BERT`, `Flan-T5`) + Learned rivals CS9/CS10 + FL-MoE CS + Legacy CS4/CS5 |
| 10 | `107839` | `ltt-w4-lite-abl` | 148 | `24:00:00` | `afterany:107838` | **P3.1**: Ablation PrismLink-Lite + Leave-one-channel-out 4 KG × 3s |
| 11 | `107840` | `ltt-w5-moe-abl` | 102 | `24:00:00` | `afterany:107839` | **P3.2**: Ablation FL-MoE trên 4 KG × 3s |

**Chạy lại riêng 1 task bị lỗi (nếu có):** `run_array.sbatch` tự bỏ qua mọi task đã có file `.done`, nên chỉ cần chạy lại đúng chỉ số mảng `<idx>`:
```bash
sbatch --qos=vip1 --time=24:00:00 --array=<idx> \
  slurm_a100/run_array.sbatch <wave_name> slurm_a100/manifests/<manifest.tsv>
```

---

## 3. Bản đồ Tra cứu File Kết quả theo từng Hạng mục TODO

| Hạng mục | Đường dẫn file kết quả cần mở | Ghi chú lọc (`tag` / nội dung) |
|---|---|---|
| **P0.1, P0.5** (PrismLink v2 PrimeKG & `−Stage-1B`) | `fuselinker_v2/results/results_primekg.jsonl`, `results_suppkg_v1.jsonl`, `results_v2.csv` | Tag `_a100_2l_ep4_full`, `_a100_abl_no1b`, `_a100_2l_ep4_abl_no1b` |
| **P0.2, P0.2b, P2.2, P3.2** (FL-MoE) | `fuselinker_moe/results/results_{kegg50k,hetionet_aligned,suppkg_v1,primekg}.jsonl` | Tag `_a100_2l_ep4_full`, `_v4_b600_full`, `_v4_b1200_full`, `_a100_uniform`, `_v4_abl_*`, `_a100_abl_*` |
| **P0.3, P2.1, P3.1** (PrismLink-Lite) | `prismlink_lite/results/results_{kegg50k,hetionet_aligned,suppkg_v1,primekg}.jsonl`, `results_v2.csv` | Tag `_a100_2l_ep4_full`, `_cs`, `_a100_uniform_cid{0,1}`, `_abl_*`, `_a100_abl_*` |
| **P0.4** (KLaR PrimeKG & FuseLinker B0) | `klar/output/primekg/results_primekg_a100.jsonl` và `fuselinker_plus/results/results.csv` | KLaR `budget` ∈ `{b600, b1200, ep4}`; B0 lọc `config=B0`, `_a100` |
| **P1.1 – P1.4** (10 KGE/GNN + RED-GNN) | `baselines_kge/out/results_{kegg50k,hetionet_aligned,suppkg_v1,primekg}.jsonl` | Tag `_a100_d384_ep4_full`, `_reg1e2`, `_a100_d400*`, `_a100_d512`, `_a100_p14` (`RED-GNN`) |
| **P3.3** (AUC / PR-AUC / AURC chuẩn hóa) | `prismlink_lite/results/auc_aurc_lite.json` (đủ 4 KG)<br>`fuselinker_moe/results/auc_aurc_primekg.json`<br>`fuselinker_moe/results/auc_aurc_std_{kge_kegg,kge_het,kge_supp,prismlink}.json`<br>`klar/output/{kegg50k,hetionet_aligned,suppkg_v1}/results_*_a100.jsonl` | Softmax chuẩn hóa thống nhất, đủ `PR_1:100`, đủ RotatE SuppKG, TransE, RGCN, PrismLink, KLaR |
| **P3.4** (Case Studies) | `case-study/lite_cs/out/learned_rivals_kegg50k_a100.json`<br>`fuselinker_moe/case_studies/out_kegg2026/{,bert/,flant5/}summary_kegg2026.json`<br>`fuselinker_moe/case_studies/out_hetionet_cs8/{,bert/,flant5/}pred_ens_top10.jsonl`<br>`case-study/hetionet_cs4/out/a100_modern_models.json`<br>`case-study/primekg_cs5/out/a100_modern_models.json` | Đủ 3 encoder, 5 đối chứng học cho Lite CS9/CS10, và 2 case study cũ chạy lại |
| **P4.1** (Hiệu năng A100 + C3/C5 SuppKG) | `prismlink_lite/results/a100_efficiency_benchmark.md` & `.json`<br>`prismlink_lite/results/analysis_lite.md` & `.json` | Train/Infer Time, Peak VRAM (MB), Trainable Params trên cùng A100 + C2–C7 đủ 4 KG |
| **P4.2** (`sampled-100` đủ 3 seeds) | Trường `test_sampled` / `sampled_test` trong JSONL của FL-MoE, Lite, PrismLink; `klar/output/*/results_*_a100.jsonl`; `fuselinker_plus/results/results.csv` | Đủ 3 seeds × 4 KG cho mọi đối chứng |
| **P4.3** (Kiểm định thống kê cặp) | `prismlink_lite/results/paired_stat_tests_a100.md` & `.json` | Paired Bootstrap 95% CI (10k mẫu) & Wilcoxon `p`-value trên 3-seed `ranks` |
| **Logs & Checkpoints** | `slurm_a100/logs/<wave>/<task>.log` · `slurm_a100/slurm_out/`<br>Checkpoints: `prismlink_lite/runs/`, `fuselinker_v2/runs/`, `fuselinker_moe/out/ckpts/`, `klar/output/` | Tất cả `.npz` ranks lưu ở `*/out/ranks/` và `klar/output/ranks/` |

---

## 4. Thay đổi code cục bộ & Việc còn lại không cần GPU

- **Các file code đã sửa cục bộ (chưa commit/push):**
  - `A100_EXPERIMENTS_TODO.md` (cập nhật checklist JobID)
  - `baselines_kge/kge_models.py` (mở rộng `ConvE` cho `dim=384/400`) + mới `baselines_kge/run_redgnn.py`
  - `fuselinker_moe/train.py`, `prismlink_lite/train.py`, `fuselinker_v2/train.py` (lưu `ranks` cho FL-MoE + log `peak_vram_mb`, `trainable_params`)
  - `prismlink_lite/eval_auc_aurc.py`, `prismlink_lite/analyze.py` (fallback tag đa KG)
  - `case-study/primekg/scripts/train_b0_primekg.py`, `case-study/lite_cs/scripts/{common.py,confirm.py,deep_rivals.py}`, `fuselinker_moe/case_studies/{run_kegg2026.py,run_hetionet_cs8.py,run_kegg_extra.py}` (gỡ đường dẫn cứng `/home/anhlq/...`, hỗ trợ `--encoder`, chống crash file gitignored)
  - Toàn bộ bộ công cụ `slurm_a100/` (untracked).
- **Việc duy nhất còn lại không cần GPU:** **P4.4** — đồng bộ số liệu KLaR chuẩn, `#s=3` KEGG50k, `c2q/c2a` trong `tab:cold` và 3 encoder trong `tab:enc` ở `paper/prismlink_lite_vi/`.
