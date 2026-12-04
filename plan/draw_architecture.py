import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Ensure MPLCONFIGDIR is set to tmp
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_build'

fig, ax = plt.subplots(figsize=(26, 9), dpi=300)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 26)
ax.set_ylim(0, 9)
ax.axis('off')

# Helper to draw rounded box with black border
def draw_box(x, y, w, h, title, subtitle_lines=[], bg_color='#ffffff', edge_color='#000000', lw=1.6, title_color='#000000', text_color='#111111', title_fontsize=11, text_fontsize=9, boxstyle='round,pad=0.2,rounding_size=0.15', linestyle='-'):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=boxstyle,
        edgecolor=edge_color,
        facecolor=bg_color,
        linewidth=lw,
        linestyle=linestyle,
        zorder=2
    )
    ax.add_patch(box)
    
    # Text positioning
    if subtitle_lines:
        ty = y + h - 0.35
        ax.text(x + w/2, ty, title, ha='center', va='center', fontsize=title_fontsize, fontweight='bold', color=title_color, zorder=3)
        line_spacing = (h - 0.6) / (len(subtitle_lines) + 0.5)
        for i, line in enumerate(subtitle_lines):
            ly = ty - 0.35 - i * line_spacing
            ax.text(x + w/2, ly, line, ha='center', va='center', fontsize=text_fontsize, color=text_color, zorder=3)
    else:
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=title_fontsize, fontweight='bold', color=title_color, zorder=3)
    return box

# Helper to draw black arrow
def draw_arrow(start, end, label=None, label_pos=None, linestyle='-', color='#000000', lw=1.5, arrowstyle='->,head_width=0.4,head_length=0.6'):
    arrow = patches.FancyArrowPatch(
        start, end,
        arrowstyle=arrowstyle,
        connectionstyle="arc3,rad=0",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        zorder=4
    )
    ax.add_patch(arrow)
    if label and label_pos:
        ax.text(label_pos[0], label_pos[1], label, ha='center', va='center', fontsize=8.5, fontweight='semibold', color='#000000',
                bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.9), zorder=5)

# Helper for container/group box
def draw_container(x, y, w, h, title):
    cbox = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.2,rounding_size=0.2',
        edgecolor='#000000',
        facecolor='#fafafa',
        linewidth=2.0,
        linestyle='--',
        zorder=1
    )
    ax.add_patch(cbox)
    ax.text(x + 0.25, y + h - 0.3, title, ha='left', va='center', fontsize=11.5, fontweight='bold', color='#000000', zorder=2)

# =========================================================================
# 1. INPUT CONTAINERS
# =========================================================================
draw_container(0.3, 0.4, 4.2, 8.2, "1. DUAL-VIEW INPUTS (768d)")

# Box Name
draw_box(
    0.5, 4.6, 3.8, 3.2,
    "Entity Profile (name)",
    [
        "• Tên chuẩn, đồng nghĩa, locus, phân cấp",
        "• Trích xuất NCBI, KEGG, UMLS, DOID",
        "• Tuyệt đối không chứa cạnh đồ thị",
        "• PubMedBERT (768d, L2-normalized)",
        "-> name_table [N, 768] (Min-Max)"
    ],
    bg_color='#f0f8ff', edge_color='#000000', lw=1.6
)

# Box Graph-Text
draw_box(
    0.5, 0.7, 3.8, 3.2,
    "Graph-Context (graphtext)",
    [
        "• Mỏ neo định danh (Anchor Identity)",
        "• Top-K xếp hạng lai: 2 Hubs + 3-4 Spec (IDF)",
        "• Tóm tắt vị trí topo (bậc, vai trò mạng)",
        "• PubMedBERT (768d, L2-normalized)",
        "-> graphtext_table [N, 768] (OOF Folds)"
    ],
    bg_color='#f0f8ff', edge_color='#000000', lw=1.6
)

# =========================================================================
# 2. FUNNEL PROJECTORS
# =========================================================================
draw_container(5.0, 0.4, 3.8, 8.2, "2. FUNNEL PROJECTORS")

# Name Projector
draw_box(
    5.2, 4.6, 3.4, 3.2,
    "name_projector",
    [
        "• Linear(768 -> 512)",
        "• BatchNorm1d(512)",
        "• ReLU + Dropout(0.2)",
        "• Linear(512 -> 384)",
        "-> t_v in R^(384d)"
    ],
    bg_color='#fffaf0', edge_color='#000000', lw=1.6
)

# GraphText Projector
draw_box(
    5.2, 0.7, 3.4, 3.2,
    "graphtext_projector",
    [
        "• Linear(768 -> 512)",
        "• BatchNorm1d(512)",
        "• ReLU + Dropout(0.2)",
        "• Linear(512 -> 384)",
        "-> g_v in R^(384d)"
    ],
    bg_color='#fffaf0', edge_color='#000000', lw=1.6
)

# Arrows from 1 -> 2
draw_arrow((4.3, 6.2), (5.2, 6.2))
draw_arrow((4.3, 2.3), (5.2, 2.3))

# =========================================================================
# 3. ALIGNMENT & DYNAMIC FUSION
# =========================================================================
draw_container(9.3, 0.4, 4.7, 8.2, "3. ALIGNMENT & GATED FUSION")

# L2-Norm Boxes
draw_box(9.5, 6.0, 1.8, 1.0, "L2 Normalize", ["t_unit = t_v / ||t_v||"], bg_color='#ffffff', edge_color='#000000', lw=1.5, title_fontsize=10, text_fontsize=8)
draw_box(9.5, 2.0, 1.8, 1.0, "L2 Normalize", ["g_unit = g_v / ||g_v||"], bg_color='#ffffff', edge_color='#000000', lw=1.5, title_fontsize=10, text_fontsize=8)

draw_arrow((8.6, 6.2), (9.5, 6.5), label="t_v", label_pos=(9.05, 6.4))
draw_arrow((8.6, 2.3), (9.5, 2.5), label="g_v", label_pos=(9.05, 2.4))

# Stage 1A Contrastive Box
draw_box(
    11.6, 6.5, 2.2, 1.6,
    "Stage 1A: InfoNCE",
    [
        "Symmetric CL (tau=0.1)",
        "L_CL(g_unit, t_unit)",
        "Căn chỉnh 2 góc nhìn"
    ],
    bg_color='#fff0f0', edge_color='#000000', lw=1.6, title_color='#b71c1c', title_fontsize=10, text_fontsize=8
)

# Dashed arrows to Stage 1A
draw_arrow((11.3, 6.5), (11.6, 7.3), linestyle='--', label="t_unit", label_pos=(11.35, 7.1))
draw_arrow((11.3, 2.5), (11.6, 6.8), linestyle='--', label="g_unit", label_pos=(11.35, 4.7))

# Dynamic Gated Fusion Box
draw_box(
    9.6, 3.5, 4.2, 2.0,
    "Dynamic Gated Fusion",
    [
        "gamma_v = sigmoid(W_gamma [g_v; t_v] + b_gamma)",
        "• Khởi tạo zero-init: W=0, b=0 -> gamma = 0.5",
        "• z_v = sqrt(384) * [gamma*g_u + (1-gamma)*t_u]",
        "-> z_v in R^(384d) (Độ lệch chuẩn chuẩn hóa)"
    ],
    bg_color='#f3e5f5', edge_color='#000000', lw=1.8, title_fontsize=11, text_fontsize=8.5
)

draw_arrow((10.4, 6.0), (10.4, 5.5))
draw_arrow((10.4, 3.0), (10.4, 3.5))

# Unified Node Encoding Box
draw_box(
    10.1, 0.7, 3.2, 1.8,
    "Unified Node Encoding",
    [
        "z_all in R^(N x 384)",
        "• Tính toàn bộ N node",
        "• Đồng nhất BatchNorm1d",
        "• z_sub = z_all[uniq_v]"
    ],
    bg_color='#ffffff', edge_color='#000000', lw=1.6, title_fontsize=10.5, text_fontsize=8.5
)

draw_arrow((11.7, 3.5), (11.7, 2.5))

# =========================================================================
# 4. HYBRID GRAPH BACKBONE
# =========================================================================
draw_container(14.5, 0.4, 6.5, 8.2, "4. HYBRID GRAPH BACKBONE & FUSION")

# Branch RGCN
draw_box(
    14.8, 5.0, 3.2, 2.8,
    "Nhánh Cục Bộ: R-GCN",
    [
        "• g_sub: 50% keep_ids (+ reverse)",
        "• RelGraphConv (regularizer='bdd')",
        "• num_bases = 24 (block size 16)",
        "• Chunked TypedLinear (chống OOM)",
        "-> h_rgcn in R^(|V_sub| x 384)"
    ],
    bg_color='#f1f8e9', edge_color='#000000', lw=1.6, title_fontsize=10.5, text_fontsize=8.5
)

# Branch PPR
draw_box(
    14.8, 0.8, 3.2, 2.8,
    "Nhánh Toàn Cục: PPR (APPNP)",
    [
        "• Ma trận kề sạch Â_batch",
        "  (Loại masked pairs của batch)",
        "• K = 10 bước khuếch tán, alpha = 0.15",
        "• Z^(k+1) = (1-a) Â Z^k + a Z^0",
        "-> h_ppr = Z^(K)[uniq_v] in R^(384d)"
    ],
    bg_color='#f1f8e9', edge_color='#000000', lw=1.6, title_fontsize=10.5, text_fontsize=8.5
)

# Arrows from z_all to branches
draw_arrow((13.3, 1.8), (14.8, 6.4), label="z_sub", label_pos=(14.0, 4.3))
draw_arrow((13.3, 1.4), (14.8, 2.2), label="z_all", label_pos=(14.0, 1.6))

# Branch Fusion Box
draw_box(
    18.5, 3.2, 2.2, 2.6,
    "Branch Fusion",
    [
        "• alt-gate (tối ưu):",
        "  beta = sig(W[ppr; r])",
        "  h_fuse = beta*ppr +",
        "           (1-beta)*rgcn",
        "• hoặc MLP: 768->384"
    ],
    bg_color='#ffffff', edge_color='#000000', lw=1.6, title_fontsize=10.5, text_fontsize=8
)

draw_arrow((18.0, 6.4), (18.5, 4.9))
draw_arrow((18.0, 2.2), (18.5, 4.1))

# Residual Connection (+)
circle_plus = patches.Circle((19.6, 1.6), 0.35, edgecolor='#000000', facecolor='#ffffff', linewidth=1.6, zorder=3)
ax.add_patch(circle_plus)
ax.text(19.6, 1.6, "+", ha='center', va='center', fontsize=14, fontweight='bold', color='#000000', zorder=4)

draw_arrow((19.6, 3.2), (19.6, 1.95), label="h_fused", label_pos=(20.1, 2.6))
# Residual line from z_sub
draw_arrow((14.0, 4.0), (19.25, 1.6), linestyle='--', label="Skip: + z_sub", label_pos=(16.8, 3.5))

# Resulting node embedding h
draw_box(
    18.6, 0.6, 2.0, 0.6,
    "h in R^(|V_sub| x 384)",
    [],
    bg_color='#ffffff', edge_color='#000000', lw=1.6, title_fontsize=9.5
)
draw_arrow((19.6, 1.25), (19.6, 0.9))

# =========================================================================
# 5. PREDICTION HEADS & OBJECTIVES
# =========================================================================
draw_container(21.4, 0.4, 4.3, 8.2, "5. PREDICTION HEADS & LOSSES")

# Stage 1B Head
draw_box(
    21.7, 4.8, 3.7, 3.0,
    "Stage 1B: Masked Head",
    [
        "• Tự giám sát liên kết đồ thị",
        "• Input: [h_u; h_v; h_u * h_v] in R^(3d)",
        "• MLP: 1152 -> 384 -> (R + 1)",
        "• Dự đoán R quan hệ + fake link",
        "-> Loss: L_mask (Cross-Entropy)",
        "*(Tháo bỏ hoàn toàn ở Stage 2)*"
    ],
    bg_color='#fff0f0', edge_color='#000000', lw=1.6, title_color='#b71c1c', title_fontsize=10.5, text_fontsize=8.5
)

# Stage 2 Head
draw_box(
    21.7, 0.8, 3.7, 3.2,
    "Stage 2: DistMult Head",
    [
        "• Mục tiêu dự đoán liên kết KGE",
        "• Ma trận quan hệ W_R in R^(R x 384)",
        "• Điểm số: f(s,r,o) = sum(h_s * w_r * h_o)",
        "• 20 mẫu âm / cặp dương",
        "-> Loss: L_DM (BCE with Logits)",
        "• Kèm suy giảm trọng số L2 Reg"
    ],
    bg_color='#e8f5e9', edge_color='#000000', lw=1.6, title_color='#1b5e20', title_fontsize=10.5, text_fontsize=8.5
)

draw_arrow((20.6, 0.75), (21.7, 6.3), label="Stage 1B: h", label_pos=(21.1, 4.0))
draw_arrow((20.6, 0.75), (21.7, 2.4), label="Stage 2: h", label_pos=(21.1, 1.5))

# Save PNG, SVG, PDF
out_png = '/home/anhlq/Documents/2026-ltt/plan/fuselinker_plus_architecture.png'
out_svg = '/home/anhlq/Documents/2026-ltt/plan/fuselinker_plus_architecture.svg'
out_pdf = '/home/anhlq/Documents/2026-ltt/plan/fuselinker_plus_architecture.pdf'

plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(out_svg, bbox_inches='tight', facecolor='white')
plt.savefig(out_pdf, bbox_inches='tight', facecolor='white')
print(f"Saved PNG to {out_png}")
print(f"Saved SVG to {out_svg}")
print(f"Saved PDF to {out_pdf}")
