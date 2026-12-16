# 2026-ltt — ghi chú dự án

## Dữ liệu lớn đã chuyển lên Google Drive (2026-12-13)

Để giải phóng ổ đĩa, các thư mục lớn dưới đây đã được upload lên Google Drive,
kiểm tra md5 từng file (`rclone check`), rồi **xoá khỏi máy**.

- Folder Drive: **"ĐỒ ÁN"**
  https://drive.google.com/drive/folders/1d0OS95uGplf34aMMl4jqAek37Ps0swJs
  (folder id `1d0OS95uGplf34aMMl4jqAek37Ps0swJs`)
- Trên Drive giữ **nguyên đường dẫn tương đối** như trong repo:

| Đường dẫn (local = Drive) | Dung lượng | Nội dung |
|---|---|---|
| `FuseLinker2026/fuselinker/{hetionet,suppkg,kegg50k,hetionet_aligned,suppkg_v1,primekg,adint}/` | ~19 GB | Splits + embedding gốc của các dataset |
| `klar/data/` | 5.8 GB | Dữ liệu KLaR |
| `klar/output/`, `klar/output_v2/` | 11.4 GB | Checkpoint KLaR |
| `FuseLinker2026/fuselinker/compare_submodules/checkpoints/` | 22 GB | Checkpoint `.pth` thí nghiệm so sánh submodule cũ |
| `fuselinker_plus/runs/` | 50 GB | Checkpoint `.pt` (gồm `best.pt`) + log/json của mọi run FL++ |

Code của `fuselinker_plus`, `klar`, `case-study` đọc từ các đường dẫn trên:
**phải tải về đúng chỗ trước khi chạy lại thí nghiệm.**

### Tải về lại (rclone)

Máy này đã có remote `gdrive` (cấu hình trong `~/.config/rclone/rclone.conf`,
dùng OAuth client riêng của chủ dự án — không ghi secret vào file này).

```bash
cd /home/anhlq/Documents/2026-ltt
ID=1d0OS95uGplf34aMMl4jqAek37Ps0swJs
# một thư mục:
rclone copy gdrive:klar/output klar/output --drive-root-folder-id $ID -P
# chỉ một file:
rclone copy gdrive:fuselinker_plus/runs/kegg50k/<run>/best.pt fuselinker_plus/runs/kegg50k/<run>/ --drive-root-folder-id $ID -P
# xem có gì:
rclone lsf gdrive:fuselinker_plus/runs --drive-root-folder-id $ID
```

### Upload thêm lên cùng folder

```bash
rclone copy <thu_muc_local> gdrive:<thu_muc_local> --drive-root-folder-id $ID --transfers 4 --drive-chunk-size 64M -P
rclone check <thu_muc_local> gdrive:<thu_muc_local> --drive-root-folder-id $ID --one-way   # kiểm tra trước khi xoá local
```

Máy mới chưa có remote: `rclone config create gdrive drive scope drive client_id <ID> client_secret <SECRET>`
(client ID/secret lấy ở Google Cloud Console → Google Auth Platform → Clients; email phải nằm trong
Audience → Test users). Không dùng client mặc định của rclone: bị lỗi `rate_limit_exceeded`.
