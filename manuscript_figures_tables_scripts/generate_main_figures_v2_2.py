"""
Generate Main Figures 1-4 (v2.2 — Second-Round Audit Reconciled, True 180 mm Print Width).
Fixes every second-round audit item:
  - Fig 1: cross-patient 4,105 pairs (total 4,171), remove Pre-Specified from Stage 1,
           neutral counterfactual title, formal math subscripts, non-proven HCC controls.
  - Fig 2: Panel A xlim [-0.10, 0.135]; Panel B clean label spacing; Panel C non-crossing brackets
           + legend above bars + actual 90.03% specificity wording.
  - Fig 3: Mask-Complete subset wording on B1/B2.
  - Fig 4: Exact OpenSwissHCC 86-lesion population P5/P95 (-1.5391 / +1.4639) & archived sigma_rob
           (asserting L2 ~ 2.013, 0.0 outside diff), enlarged 2.5D MRI tiles + zoomed lesion row,
           explicit 2.5D vs 3D A- distinction, Panel C relabeled 'Unmatched (Rerun)'.
"""

import os
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec
from PIL import Image

BASE_SUPP = r"D:\codex\mrihcc\Liver_MRI_HCC_Audit\10_postlock_v1_supplement"
STAGE3B   = r"D:\codex\mrihcc\stage3b_final_results"
CACHE_25D = r"D:\codex\mrihcc\_cpu_audit_dl\extracted_25d_caches\cache_25d"

OUT_ROOT  = r"D:\codex\mrihcc\manuscript_drafts\v2_submission_pack"
OUT_PNG   = os.path.join(OUT_ROOT, "figures_png")
OUT_TIFF  = os.path.join(OUT_ROOT, "figures_tiff")
OUT_PDF   = os.path.join(OUT_ROOT, "figures_pdf")
OUT_SVG   = os.path.join(OUT_ROOT, "figures_svg")
os.makedirs(OUT_PNG, exist_ok=True)
os.makedirs(OUT_TIFF, exist_ok=True)
os.makedirs(OUT_PDF, exist_ok=True)
os.makedirs(OUT_SVG, exist_ok=True)

W_180MM = 7.087

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 7.4,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.6,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.75,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE   = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL   = "#009E73"
C_SLATE  = "#4A5568"
C_NAVY   = "#1B365D"


def save_pub_figure(fig, stem):
    png_path  = os.path.join(OUT_PNG, f"{stem}_300dpi.png")
    tiff_path = os.path.join(OUT_TIFF, f"{stem}_600dpi_LZW.tiff")
    pdf_path  = os.path.join(OUT_PDF, f"{stem}.pdf")
    svg_path  = os.path.join(OUT_SVG, f"{stem}.svg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=600, format="png", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    im.save(tiff_path, compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"[OK] {stem}: PNG={im.size[0]//2}x{im.size[1]//2}px ({os.path.getsize(png_path)//1024}KB), TIFF={os.path.getsize(tiff_path)//1024}KB, PDF={os.path.getsize(pdf_path)//1024}KB, SVG={os.path.getsize(svg_path)//1024}KB")


def roc_auc_np(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _edt_2d_exact(mask_2d):
    m = mask_2d.astype(bool)
    if not np.any(m):
        return np.zeros(m.shape, dtype=np.float64)
    in_y, in_x = np.where(m)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    adj_out = (~m) & (
        padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:] |
        padded[:-2, :-2] | padded[:-2, 2:] | padded[2:, :-2] | padded[2:, 2:]
    )
    by, bx = np.where(adj_out)
    if len(by) == 0:
        return np.ones(m.shape, dtype=np.float64)
    dist = np.zeros(m.shape, dtype=np.float64)
    dy = in_y[:, None] - by[None, :]
    dx = in_x[:, None] - bx[None, :]
    dist[in_y, in_x] = np.sqrt(np.min(dy * dy + dx * dx, axis=1))
    return dist


def _gaussian_blur_2d(arr, sigma):
    if sigma <= 1e-6:
        return arr.copy()
    rad = int(np.ceil(4.0 * sigma))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    tmp = np.apply_along_axis(lambda v: np.convolve(np.pad(v, rad, mode="reflect"), k, mode="valid"), 1, arr)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, rad, mode="reflect"), k, mode="valid"), 0, tmp)


def make_inward_feathered_weight_np(domain_mask):
    w = np.zeros(domain_mask.shape, dtype=np.float64)
    for s in range(domain_mask.shape[0]):
        m = domain_mask[s].astype(bool)
        if not np.any(m):
            continue
        dist_in = _edt_2d_exact(m)
        r = float(dist_in.max())
        sigma_in = min(1.5, 0.15 * max(r, 1.0))
        if sigma_in <= 0.1:
            ws = m.astype(np.float64)
        else:
            ws = np.clip(dist_in / max(2.0 * sigma_in, 1e-6), 0.0, 1.0)
            ws = _gaussian_blur_2d(ws, sigma=sigma_in * 0.5)
            ws[~m] = 0.0
            mx = ws.max()
            if mx > 0:
                ws = ws / mx
        ws[~m] = 0.0
        w[s] = ws
    return w


def build_exact_ap_am_25d(img_v_3hw, lesion_mask, dose_d, p5_pop, p95_pop):
    w_L = make_inward_feathered_weight_np(lesion_mask)
    active_L = lesion_mask & (w_L > 0)
    a_plus = img_v_3hw.copy().astype(np.float64)
    x0 = a_plus[active_L]
    upper_L = np.maximum(p95_pop, x0)
    lower_L = np.minimum(p5_pop, x0)
    x1 = np.clip(x0 + dose_d * w_L[active_L], lower_L, upper_L)
    a_plus[active_L] = x1
    target_l2 = float(np.linalg.norm(x1 - x0))
    sat_ap = float(np.mean(x1 >= upper_L - 1e-7))
    assert float(np.max(np.abs(a_plus[~active_L] - img_v_3hw[~active_L]))) == 0.0

    lo_safe = float(min(p5_pop, float(img_v_3hw.min())))
    hi_safe = float(max(p95_pop, float(img_v_3hw.max())))
    d = -w_L[active_L]
    lo, hi = 0.0, 1.0
    while float(np.linalg.norm(np.clip(x0 + hi * d, lo_safe, hi_safe) - x0)) < target_l2 and hi < 1e4:
        hi *= 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.linalg.norm(np.clip(x0 + mid * d, lo_safe, hi_safe) - x0)) < target_l2:
            lo = mid
        else:
            hi = mid
    a_minus = img_v_3hw.copy().astype(np.float64)
    a_minus[active_L] = np.clip(x0 + 0.5 * (lo + hi) * d, lo_safe, hi_safe)
    achieved_am = float(np.linalg.norm(a_minus[active_L] - x0))
    assert float(np.max(np.abs(a_minus[~active_L] - img_v_3hw[~active_L]))) == 0.0
    return a_plus.astype(np.float32), a_minus.astype(np.float32), target_l2, achieved_am, sat_ap


# ===========================================================================
# FIGURE 1 (v2.2): Strict Time Boundaries, 4,105 Cross-Patient Pairs, Math Subscripts
# ===========================================================================
def build_figure1():
    fig, ax = plt.subplots(figsize=(W_180MM, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="white", ec="#333333", title_col="#111111", lw=0.85, tfs=7.3, bfs=6.4):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
                              facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h - 1.5, title, ha="center", va="top",
                fontsize=tfs, fontweight="bold", color=title_col)
        if body:
            ax.text(x + w/2, y + h - 4.7, body, ha="center", va="top",
                    fontsize=bfs, color="#222222", linespacing=1.28)

    def arrow(x1, y1, x2, y2, col="#333333", lw=1.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color=col, lw=lw))

    # STAGE 1 (No 'Pre-Specified' on internal endpoints)
    ax.text(2.5, 98.5, "STAGE 1  |  Internal Development and Evaluation (Pre-Lock)",
            fontsize=7.7, fontweight="bold", color=C_NAVY, va="top")
    box(2.5, 76.5, 30.0, 19.0,
        "LLD-MMRI Development Cohort",
        "498 patients / 498 lesions\n"
        "HCC: 157 (31.5%)\n"
        "Hemangioma 79, Cyst 53 (132; 26.5%)\n"
        "Other non-HCC: 209 (42.0%)\n"
        "(ICC 58, Abscess 54, Met 51, FNH 46)")

    box(35.5, 76.5, 30.0, 19.0,
        "Model Training & Calibration",
        "Patient-level 5-fold CV × 3 seeds\n"
        "2.5D ConvNeXt-Tiny (7 arms, 105)\n"
        "3D ResNet-18 (4 core arms, 60)\n"
        "Nested 64/16/20% split; temp. scaling\n"
        "Target 90% spec thr (actual 90.03%)")

    box(68.5, 76.5, 29.0, 19.0,
        "Internal Evaluation Endpoints",
        "Primary paired phase ΔAUROC (H1)\n"
        "Exact additive H2 decomposition\n"
        "($C_{\\mathrm{easy}}$ vs $C_{\\mathrm{other}}$)\n"
        "Internal sensitivity at locked\n"
        "90.03% specificity (307/341)")

    arrow(32.9, 86.0, 35.1, 86.0)
    arrow(65.9, 86.0, 68.1, 86.0)

    # LOCK GATE 3 FREEZE BOUNDARY
    ax.plot([2.5, 97.5], [71.8, 71.8], ls="--", color="#222222", lw=1.2)
    ax.text(50, 71.8, "  Lock Gate 3 Freeze Boundary (OSF: osf.io/79gqm) — 165 checkpoints & operating thresholds frozen  ",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="square,pad=0.25", fc="#F0F4F8", ec=C_NAVY, lw=0.7))
    arrow(50, 76.1, 50, 73.6, C_NAVY)
    arrow(50, 70.0, 50, 67.2, C_NAVY)

    # STAGE 2 (Lock Gate 3 appears once on freeze line only)
    ax.text(2.5, 66.2, "STAGE 2  |  Pre-Specified Zero-Recalibration External Validation",
            fontsize=7.7, fontweight="bold", color=C_NAVY, va="top")

    box(2.5, 48.0, 29.0, 15.5,
        "OpenSwissHCC v2 Screening",
        "132 CLD patients screened\n"
        "Excluded: 69 HCC-negative patients\n"
        "without target lesion annotations\n"
        "Included: 63 patients / 140 lesions")

    box(34.5, 48.0, 31.5, 15.5,
        "External Lesion Stratification",
        "97 HCC (37 biopsy, 60 imaging)\n"
        "→ 86 perturbation-eligible HCCs\n"
        "→ 66 APHE+ W+ core H3 (45 pts)\n"
        "43 non-proven HCC controls (27 pts;\n"
        "5 LR-2, 19 LR-3, 19 LR-4)")

    box(69.0, 48.0, 28.5, 15.5,
        "Pre-Specified Endpoints",
        "Frozen pooled AUROC (140 lesions)\n"
        "Paired external ΔAUROC (H1)\n"
        "Locked-threshold sens / spec\n"
        "6-arm portal venous counterfactual\n"
        "audit on 66 APHE+ W+ HCC (H3)")

    arrow(31.9, 55.8, 34.1, 55.8)
    arrow(66.4, 55.8, 68.6, 55.8)

    # STAGE 3 (Clean submission header, remove secondary '3 vs 15 models')
    ax.text(2.5, 43.2, "STAGE 3  |  Post-Lock Supplemental Analyses",
            fontsize=7.7, fontweight="bold", color=C_NAVY, va="top")

    box(2.5, 21.5, 30.5, 19.0,
        "Internal Spectrum & Thresholds",
        "Conditional gain diff ($D_{\\mathrm{conditional}}$)\n"
        "Case-mix standardization ($w$: 0–100%)\n"
        "Nested cross-fitted thresholds\n"
        "Cross-architecture diffs (2.5D − 3D)\n"
        "T0–T3 3-seed case-mix retraining",
        fc="#F9FAFB", ec="#555555")

    box(35.0, 21.5, 31.0, 19.0,
        "External Ranking & Spatial 2×2",
        "Internal–external ΔΔAUROC\n"
        "Within-liver (66 pairs / 27 pts) vs\n"
        "cross-patient (4,105 pairs; total 4,171)\n"
        "$2^{19}$ LR-4 reference-standard bounds\n"
        "Elastix P1 vs P0: 140 (27 ctrl pts) →\n"
        "A/V 115 (16) → A/V/D 103 (10)",
        fc="#F9FAFB", ec="#555555")

    box(68.0, 21.5, 29.5, 19.0,
        "Washout Counterfactual Audit",
        "Natural enhancement proxy ($W_{\\mathrm{proxy}}$:\n"
        "$n = 70$ W+ vs $n = 17$ W−)\n"
        "Direct W+ ($n = 66$) vs W− ($n = 17$)\n"
        "counterfactual response comparison\n"
        "3D common-feasible equal-L2 matching\n"
        "on APHE+ W+ core HCC ($n = 66$)",
        fc="#F9FAFB", ec="#555555")

    arrow(50.0, 47.6, 50.0, 43.8, "#444444")

    # SUPPORTIVE COHORTS
    box(2.5, 2.0, 95.0, 15.0,
        "Supportive External Sensitivity & Dual-Reader Cohorts (Electronic Supplementary Material)",
        "WAW-TACE-2 (Poland): 204 HCC patients screened → 9 excluded (no independent V phase) → 195 patients / 307 lesions\n"
        "(302 lesions / 191 patients with complete delayed phase); locked-threshold sensitivity, acquisition strata & dual-reader audit.\n"
        "LiverHccSeg (US TCGA-LIHC): 14 HCC patients / 16 consensus lesions; locked-threshold sensitivity & dual-reader audit.",
        fc="white", ec="#666666", title_col="#333333", tfs=7.1, bfs=6.0)

    arrow(50.0, 21.1, 50.0, 17.5, "#666666")

    save_pub_figure(fig, "Figure1_Study_Flow")


# ===========================================================================
# FIGURE 2 (v2.2): Panel A xlim -0.10, Panel B label spacing, Panel C non-crossing brackets
# ===========================================================================
def build_figure2():
    df_c  = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_1_and_1_2_conditional_and_phase_decomp.csv"))
    df_s  = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_10_casemix_standardization.csv"))
    df_op = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_3_operating_point_and_pauroc.csv"))
    df_cf = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_3_crossfitted_operating_point.csv"))

    fig = plt.figure(figsize=(W_180MM, 6.6))
    gs_outer = GridSpec(2, 1, height_ratios=[1.30, 1.00], hspace=0.40)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28)
    gs_B = gs_top[1].subgridspec(2, 1, hspace=0.14)

    # --- Panel A ---
    axA = fig.add_subplot(gs_top[0])
    comps = [
        ("2.5D", "V-A"), ("2.5D", "AV-A"), ("2.5D", "AV-V"), ("2.5D", "AVD-AV"), ("2.5D", "AVD-A"),
        ("3D",   "V-A"), ("3D",   "AV-A"), ("3D",   "AV-V"), ("3D",   "AVD-AV"), ("3D",   "AVD-A"),
    ]
    rows = [df_c[(df_c["arch"] == a) & (df_c["comparison"] == c)].iloc[0] for a, c in comps]
    y_pos = np.arange(len(rows))[::-1]
    axA.axvline(0, color="#555555", ls="--", lw=0.8)
    axA.axhline(4.5, color="#BBBBBB", ls=":", lw=0.9)

    for idx, r in enumerate(rows):
        y = y_pos[idx]
        axA.errorbar(r["delta_easy_cond"], y + 0.23,
                     xerr=[[r["delta_easy_cond"] - r["delta_easy_lo"]], [r["delta_easy_hi"] - r["delta_easy_cond"]]],
                     fmt="o", color=C_BLUE, ms=3.5, elinewidth=1.0, capsize=1.8,
                     label="Hem/Cyst (n=132)" if idx == 0 else None)
        axA.errorbar(r["delta_other_cond"], y,
                     xerr=[[r["delta_other_cond"] - r["delta_other_lo"]], [r["delta_other_hi"] - r["delta_other_cond"]]],
                     fmt="s", color=C_ORANGE, ms=3.3, elinewidth=1.0, capsize=1.8,
                     label="Other non-HCC (n=209)" if idx == 0 else None)
        axA.errorbar(r["D_conditional"], y - 0.23,
                     xerr=[[r["D_conditional"] - r["D_cond_lo"]], [r["D_cond_hi"] - r["D_conditional"]]],
                     fmt="D", color=C_TEAL, ms=3.2, elinewidth=1.0, capsize=1.8,
                     label="$D_{\\mathrm{cond}}$ (Easy − Other)" if idx == 0 else None)

    axA.set_yticks(y_pos)
    axA.set_yticklabels([f"{r['arch']} {r['comparison'].replace('-', '−')}" for r in rows], fontsize=6.8)
    axA.set_xlim(-0.10, 0.135)
    axA.set_ylim(-0.6, 9.6)
    axA.set_xlabel("Conditional ΔAUROC or $D_{\\mathrm{conditional}}$ (95% CI)", fontsize=7.5, fontweight="bold")
    axA.set_title("A. Subgroup Conditional Gains (2.5D & 3D)", fontsize=8.2, fontweight="bold", loc="left", pad=22)
    axA.grid(axis="x", alpha=0.25, lw=0.5)
    axA.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.1,
               frameon=True, facecolor="white", columnspacing=0.7, handletextpad=0.3)

    # --- Panel B ---
    axB1 = fig.add_subplot(gs_B[0])
    axB2 = fig.add_subplot(gs_B[1], sharex=axB1)
    for axB, arch, ttl_tag in [(axB1, "2.5D", "2.5D ConvNeXt-Tiny"), (axB2, "3D", "3D ResNet-18")]:
        axB.axhline(0, color="#555555", ls="--", lw=0.75)
        axB.axvline(38.7, color="#888888", ls=":", lw=0.9)
        for cmp, col, mk, lbl in [("AV-A", C_BLUE, "o", "AV − A"), ("AVD-AV", C_TEAL, "s", "AVD − AV")]:
            sub = df_s[(df_s["arch"] == arch) & (df_s["comparison"] == cmp)].sort_values("w_easy")
            w_pct = sub["w_easy"].values * 100.0
            axB.plot(w_pct, sub["delta_auroc_w"].values, color=col, lw=1.4, marker=mk, ms=2.8, label=lbl)
            axB.fill_between(w_pct, sub["ci95_lo"].values, sub["ci95_hi"].values, color=col, alpha=0.15)
        axB.set_ylim(-0.048, 0.108)
        axB.text(0.02, 0.93, ttl_tag, transform=axB.transAxes, fontsize=6.9, fontweight="bold", va="top", color=C_NAVY)
        axB.grid(alpha=0.25, lw=0.5)
        axB.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", handlelength=1.4)

    # Clean non-overlapping placement for LLD-MMRI (38.7%)
    axB1.text(40.8, -0.040, "LLD-MMRI (38.7%)", fontsize=6.2, color="#444444", va="bottom", ha="left")
    plt.setp(axB1.get_xticklabels(), visible=False)
    axB1.set_title("B. Case-Mix Standardization (Fixed Scores)", fontsize=8.2, fontweight="bold", loc="left", pad=8)
    axB2.set_xlim(0, 100)
    axB2.set_xlabel("Hemangioma / Cyst Share Among Non-HCC, $w$ (%)", fontsize=7.5, fontweight="bold")
    fig.text(0.515, 0.67, "Standardized ΔAUROC($w$) (95% CI)", va="center", rotation="vertical", fontsize=7.5, fontweight="bold")

    # --- Panel C: Non-crossing brackets + legend cleanly ABOVE bars ---
    axC = fig.add_subplot(gs_outer[1])
    models = ["2.5D_A", "2.5D_V", "2.5D_AV", "2.5D_AVD", "3D_A", "3D_V", "3D_AV", "3D_AVD"]
    x = np.arange(len(models))
    wb = 0.35
    lk_s, cf_s, cf_lo, cf_hi = [], [], [], []
    for m in models:
        arch, arm = m.split("_")
        r_op = df_op[(df_op["arch"] == arch) & (df_op["arm"] == arm)].iloc[0]
        r_cf = df_cf[df_cf["model_id"] == m].iloc[0]
        lk_s.append(r_op["sensitivity"] * 100.0)
        cf_s.append(r_cf["crossfit_sens"] * 100.0)
        cf_lo.append((r_cf["crossfit_sens"] - r_cf["crossfit_sens_ci95_lo"]) * 100.0)
        cf_hi.append((r_cf["crossfit_sens_ci95_hi"] - r_cf["crossfit_sens"]) * 100.0)

    axC.bar(x - wb/2, lk_s, width=wb, color=C_BLUE, alpha=0.88,
            label="Locked OOF (target 90% spec; actual 90.03%, 307/341)")
    axC.bar(x + wb/2, cf_s, width=wb, color=C_ORANGE, alpha=0.88,
            label="Nested Cross-Fit (actual spec 87.4%–91.5%; 95% CI bars)")
    axC.errorbar(x + wb/2, cf_s, yerr=[cf_lo, cf_hi], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0)
    axC.axvline(3.5, color="#BBBBBB", ls=":", lw=0.9)

    # Clean two-line direct callout above 2.5D AV & AVD (NO crossing brackets!)
    axC.text(2.5, 89.5,
             "2.5D AV → AVD  |  Cross-fit: +5.7 pp (+9 HCC; 93→102/157; spec 89.1%→91.5%)",
             ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_ORANGE)
    axC.text(2.5, 79.5,
             "2.5D AV → AVD  |  Locked OOF: +15.9 pp (+25 HCC; 89→114/157; spec 90.03%)",
             ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_BLUE)

    axC.set_xticks(x)
    axC.set_xticklabels([m.replace("_", " ") for m in models], fontsize=7.1)
    axC.set_ylim(0, 102)
    axC.set_ylabel("HCC Sensitivity (%)", fontsize=7.5, fontweight="bold")
    axC.set_title("C. Operating-Point Sensitivity: Locked OOF vs Nested Cross-Fitting", fontsize=8.2, fontweight="bold", loc="left", pad=22)
    axC.grid(axis="y", alpha=0.25, lw=0.5)
    axC.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.3, frameon=True, facecolor="white")

    save_pub_figure(fig, "Figure2_Internal_CaseMix_OperatingPoint")


# ===========================================================================
# FIGURE 3 (v2.2): Mask-Complete Labeling on B1/B2
# ===========================================================================
def build_figure3():
    df_wb = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_4_external_within_between_decomp.csv"))
    s21 = pd.read_csv(os.path.join(BASE_SUPP, r"phase2_preproc\table_2_1_swiss_spatial_qc.csv"))
    p1  = pd.read_csv(os.path.join(BASE_SUPP, r"phase2_eval\preds_p1_external_full.csv"))
    p0  = pd.read_csv(os.path.join(STAGE3B, "stage3b_external_predictions.csv"))

    df = p0[["patient_id","lesion_id","hcc_label","p_2.5D_AV","p_2.5D_AVD","p_3D_AV","p_3D_AVD"]].merge(
        p1[["patient_id","lesion_id","prob_2.5D_AV","prob_2.5D_AVD","prob_3D_AV","prob_3D_AVD"]],
        on=["patient_id","lesion_id"]
    ).merge(s21[["patient_id","lesion_id","shift_AV_pre_mm","shift_VD_pre_mm"]], on=["patient_id","lesion_id"])

    m115 = df["shift_AV_pre_mm"].notna()
    m103 = df["shift_AV_pre_mm"].notna() & df["shift_VD_pre_mm"].notna()

    forest_rows = []
    for cname, mask in [
        ("All 140\n(27 ctrl pts)", np.ones(len(df), dtype=bool)),
        ("A/V Mask-Complete 115*\n(16 ctrl pts)", m115),
        ("A/V/D Mask-Complete 103\n(10 ctrl pts)", m103),
    ]:
        sub = df[mask].reset_index(drop=True)
        y = sub["hcc_label"].values
        pats = sub["patient_id"].unique()
        pidx = [np.where(sub["patient_id"].values == p)[0] for p in pats]
        rng = np.random.default_rng(20261208)
        boots = [np.concatenate([pidx[i] for i in rng.integers(0, len(pats), size=len(pats))]) for _ in range(2000)]

        def stat_ci(fn):
            pt = fn(np.arange(len(sub)))
            vals = [fn(idx) for idx in boots if 0 < y[idx].sum() < len(idx)]
            lo, hi = np.percentile(vals, [2.5, 97.5])
            return pt, lo, hi

        for arch, av0, av1, avd0, avd1 in [
            ("2.5D", "p_2.5D_AV", "prob_2.5D_AV", "p_2.5D_AVD", "prob_2.5D_AVD"),
            ("3D",   "p_3D_AV",   "prob_3D_AV",   "p_3D_AVD",   "prob_3D_AVD"),
        ]:
            for lbl, fn in [
                ("AV (P1−P0)", lambda idx, a0=av0, a1=av1: roc_auc_np(y[idx], sub[a1].values[idx]) - roc_auc_np(y[idx], sub[a0].values[idx])),
                ("AVD (P1−P0)", lambda idx, d0=avd0, d1=avd1: roc_auc_np(y[idx], sub[d1].values[idx]) - roc_auc_np(y[idx], sub[d0].values[idx])),
                ("AVD−AV Interaction", lambda idx, a0=av0, a1=av1, d0=avd0, d1=avd1:
                    (roc_auc_np(y[idx], sub[d1].values[idx]) - roc_auc_np(y[idx], sub[d0].values[idx])) -
                    (roc_auc_np(y[idx], sub[a1].values[idx]) - roc_auc_np(y[idx], sub[a0].values[idx]))),
            ]:
                pt, lo, hi = stat_ci(fn)
                forest_rows.append({"arch": arch, "cohort": cname, "metric": lbl, "pt": pt, "lo": lo, "hi": hi})
    df_f = pd.DataFrame(forest_rows)

    fig = plt.figure(figsize=(W_180MM, 6.4))
    gs = GridSpec(2, 1, height_ratios=[1.15, 1.0], hspace=0.40)
    gs_B = gs[1].subgridspec(1, 2, wspace=0.18)

    axA = fig.add_subplot(gs[0])
    models = ["p_2.5D_A", "p_2.5D_AV", "p_2.5D_AVD", "p_3D_A", "p_3D_AV", "p_3D_AVD"]
    y_pos = np.arange(len(models))[::-1]
    axA.axvline(0.50, color="#555555", ls="--", lw=0.8)
    axA.axhline(2.5, color="#BBBBBB", ls=":", lw=0.9)

    offs = [0.28, 0.14, 0.0, -0.14, -0.28]
    for idx, m in enumerate(models):
        r = df_wb[df_wb["model"] == m].iloc[0]
        y = y_pos[idx]
        axA.errorbar(r["auc_within_pteq"], y + offs[0],
                     xerr=[[r["auc_within_pteq"] - r["auc_within_pteq_lo"]], [r["auc_within_pteq_hi"] - r["auc_within_pteq"]]],
                     fmt="D", mfc="white", mec=C_NAVY, ecolor=C_NAVY, ms=3.8, elinewidth=1.0, capsize=1.8,
                     label="Within-liver, patient-equal (27 pts)" if idx == 0 else None)
        axA.errorbar(r["auc_within_pairwt"], y + offs[1],
                     xerr=[[r["auc_within_pairwt"] - r["auc_within_pairwt_lo"]], [r["auc_within_pairwt_hi"] - r["auc_within_pairwt"]]],
                     fmt="o", color=C_TEAL, ms=3.8, elinewidth=1.0, capsize=1.8,
                     label="Within-liver, pair-weighted (66 pairs)" if idx == 0 else None)
        axA.errorbar(r["auc_between_coexist"], y + offs[2],
                     xerr=[[r["auc_between_coexist"] - r["auc_between_coexist_lo"]], [r["auc_between_coexist_hi"] - r["auc_between_coexist"]]],
                     fmt="s", color=C_BLUE, ms=3.5, elinewidth=0.9, capsize=1.6,
                     label="Coexisting cross-patient (1,697 pairs)" if idx == 0 else None)
        axA.errorbar(r["auc_total"], y + offs[3],
                     xerr=[[r["auc_total"] - r["auc_total_lo"]], [r["auc_total_hi"] - r["auc_total"]]],
                     fmt="^", color=C_SLATE, ms=3.6, elinewidth=0.9, capsize=1.6,
                     label="Pooled total (4,171 pairs)" if idx == 0 else None)
        axA.errorbar(r["auc_between_hcconly"], y + offs[4],
                     xerr=[[r["auc_between_hcconly"] - r["auc_between_hcconly_lo"]], [r["auc_between_hcconly_hi"] - r["auc_between_hcconly"]]],
                     fmt="v", color=C_ORANGE, ms=3.5, elinewidth=0.9, capsize=1.6,
                     label="HCC-only cross-patient (2,408 pairs)" if idx == 0 else None)

    axA.set_yticks(y_pos)
    axA.set_yticklabels([m.replace("p_", "").replace("_", " ") for m in models], fontsize=7.2)
    axA.set_xlim(0.20, 0.86)
    axA.set_ylim(-0.55, 5.55)
    axA.set_xlabel("OpenSwissHCC AUROC (95% Patient-Clustered CI)", fontsize=7.5, fontweight="bold")
    axA.set_title("A. Within-Liver vs Cross-Patient Ranking Decomposition (Gate 3 Frozen Baseline)", fontsize=8.2, fontweight="bold", loc="left", pad=26)
    axA.grid(axis="x", alpha=0.25, lw=0.5)
    axA.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.3, frameon=True, facecolor="white", columnspacing=0.9)

    cohorts = ["All 140\n(27 ctrl pts)", "A/V Mask-Complete 115*\n(16 ctrl pts)", "A/V/D Mask-Complete 103\n(10 ctrl pts)"]
    y_c = np.arange(len(cohorts))[::-1]
    m_cfg = [
        ("AV (P1−P0)",         C_SLATE,  "s",  0.22),
        ("AVD (P1−P0)",        C_BLUE,   "o",  0.00),
        ("AVD−AV Interaction", C_ORANGE, "D", -0.22),
    ]
    for ai, (arch, ttl) in enumerate([("2.5D", "B1. Spatial Preprocessing: 2.5D (Gate 3 P0 vs P1)"),
                                      ("3D",   "B2. Spatial Preprocessing: 3D (Gate 3 P0 vs P1)")]):
        ax = fig.add_subplot(gs_B[ai])
        ax.axvline(0, color="#555555", ls="--", lw=0.8)
        for ci, cname in enumerate(cohorts):
            if ci < 2:
                ax.axhline(y_c[ci] - 0.5, color="#DDDDDD", ls=":", lw=0.8)
            for mname, col, mk, dy in m_cfg:
                r = df_f[(df_f["arch"] == arch) & (df_f["cohort"] == cname) & (df_f["metric"] == mname)].iloc[0]
                yy = y_c[ci] + dy
                ax.errorbar(r["pt"], yy, xerr=[[r["pt"] - r["lo"]], [r["hi"] - r["pt"]]],
                            fmt=mk, color=col, ms=3.8, elinewidth=1.1, capsize=2.0,
                            label=mname if ci == 0 else None)
                ax.text(r["hi"] + 0.008, yy, f"{r['pt']:+.3f}", va="center", ha="left", fontsize=6.3, color=col, fontweight="bold")
        ax.set_yticks(y_c)
        ax.set_yticklabels(cohorts if ai == 0 else ["", "", ""], fontsize=6.6)
        ax.set_xlim(-0.11, 0.32)
        ax.set_ylim(-0.55, 2.55)
        ax.set_xlabel("Paired ΔAUROC (P1 − P0)", fontsize=7.5, fontweight="bold")
        ax.set_title(ttl, fontsize=7.9, fontweight="bold", loc="left", pad=18)
        ax.grid(axis="x", alpha=0.25, lw=0.5)
        if ai == 0:
            ax.legend(loc="lower center", bbox_to_anchor=(1.08, 1.01), ncol=3, fontsize=6.5, frameon=True, facecolor="white")

    fig.text(0.01, -0.02, "*In A/V Mask-Complete 115 (16 control patients), AVD evaluation extends beyond lesions with all 3 masks (exploratory). P1 combines official Elastix registration and unified crop center.",
             fontsize=6.2, color="#555555", style="italic")

    save_pub_figure(fig, "Figure3_External_Ranking_Spatial")


# ===========================================================================
# FIGURE 4 (v2.2): Exact Stage 3B Population P5/P95 (-1.5391/+1.4639), Zoomed Lesion Row, Unmatched (Rerun)
# ===========================================================================
def build_figure4():
    # Objectively selected APHE+ W+ HCC (median lesion area 548 vs 551 px, 0.0% pre-edit >=P95 saturation, all 3 masks present)
    pid, lid = "sub-036", "L1"
    h3 = pd.read_csv(os.path.join(STAGE3B, "stage3b_h3_six_arm_cases.csv"))
    h3_05 = h3[h3["dose_mult"] == 0.5].copy()
    ed_86 = h3_05[["patient_id", "lesion_id"]].drop_duplicates()

    # Compute EXACT Stage 3B OpenSwissHCC 86-editable-HCC population P5 and P95 on valid V pixels!
    pix_list = []
    for _, er in ed_86.iterrows():
        fp = os.path.join(CACHE_25D, f"{er['patient_id']}_{er['lesion_id']}.npz")
        if os.path.exists(fp):
            d = np.load(fp)
            vf = d["vf_V"] > 0
            pix_list.append(d["img_V"].astype(np.float32)[vf])
    all_v_pix = np.concatenate(pix_list)
    p5_pop = float(np.percentile(all_v_pix, 5))
    p95_pop = float(np.percentile(all_v_pix, 95))

    # Archived sigma_liver_rob_25d = 0.27288 from stage3a_swiss_lesion_qc.csv
    npz = np.load(os.path.join(CACHE_25D, f"{pid}_{lid}.npz"))
    img_A_3 = npz["img_A"].astype(np.float32)
    img_V_3 = npz["img_V"].astype(np.float32)
    img_D_3 = npz["img_delay"].astype(np.float32)
    lbl_V_3 = npz["lbl_V"] > 0
    sig_rob_25d = 0.27288

    a_plus_3, a_minus_3, l2_ap, l2_am, sat_ap = build_exact_ap_am_25d(
        img_V_3, lbl_V_3, 0.5 * sig_rob_25d, p5_pop, p95_pop
    )
    print(f"[Fig4A Verify] OpenSwissHCC 86-lesion P5={p5_pop:.4f}, P95={p95_pop:.4f} | {pid} {lid} L2_A+={l2_ap:.3f}, L2_A-={l2_am:.3f}, sat_A+={sat_ap*100:.1f}%")
    assert sat_ap < 0.05, f"Unexpectedly high saturation {sat_ap}"
    assert abs(l2_ap - l2_am) / max(l2_ap, 1e-6) < 1e-3, "A- L2 mismatch"

    def to_rad(arr2d):
        return np.rot90(arr2d, k=1)

    img_A = to_rad(img_A_3[1])
    img_V = to_rad(img_V_3[1])
    img_D = to_rad(img_D_3[1])
    img_Ap = to_rad(a_plus_3[1])
    img_Am = to_rad(a_minus_3[1])
    mA = to_rad(npz["lbl_A"][1])
    mV = to_rad(npz["lbl_V"][1])
    mD = to_rad(npz["lbl_delay"][1])

    # Compute lesion bounding box for 2.5x zoomed inset row (centered on V lesion)
    ys, xs = np.where(mV > 0)
    cy_l, cx_l = int(np.mean(ys)), int(np.mean(xs))
    half = 38
    y0, y1 = max(0, cy_l - half), min(img_V.shape[0], cy_l + half)
    x0, x1 = max(0, cx_l - half), min(img_V.shape[1], cx_l + half)

    sub08 = h3_05[(h3_05["patient_id"] == pid) & (h3_05["lesion_id"] == lid)]

    # W+ vs W- Bootstrap 95% CIs
    models_w = ["2.5D_AV", "2.5D_AVD", "2.5D_V", "3D_AV", "3D_AVD"]
    wp_stats, wn_stats = [], []
    for mid in models_w:
        for grp_code, out_lst in [("washout+", wp_stats), ("washout-", wn_stats)]:
            g = h3_05[(h3_05["model_id"] == mid) & (h3_05["aphe_code"] == "APHE+") & (h3_05["venous_washout_code"] == grp_code)].reset_index(drop=True)
            arr = (g["dA_plus"].values < 0).astype(float)
            pats = g["patient_id"].unique()
            pidx = [np.where(g["patient_id"].values == p)[0] for p in pats]
            rng = np.random.default_rng(20261208)
            boots = [np.concatenate([pidx[i] for i in rng.integers(0, len(pats), size=len(pats))]) for _ in range(2000)]
            pt = arr.mean() * 100.0
            lo, hi = np.percentile([arr[i].mean() * 100.0 for i in boots], [2.5, 97.5])
            out_lst.append((pt, lo, hi))

    l2 = pd.read_csv(os.path.join(BASE_SUPP, r"phase2_eval\table_2_3_3d_l2_matching_cases.csv"))
    h3_u = h3.drop_duplicates(["patient_id", "lesion_id"])
    m66 = l2.merge(h3_u[["patient_id", "lesion_id", "aphe_code", "venous_washout_code"]],
                   on=["patient_id", "lesion_id"], how="left")
    m66 = m66[(m66["aphe_code"] == "APHE+") & (m66["venous_washout_code"] == "washout+")]

    fig = plt.figure(figsize=(W_180MM, 7.3))
    gs_outer = GridSpec(2, 1, height_ratios=[1.18, 1.05], hspace=0.34)
    gs_top_split = gs_outer[0].subgridspec(1, 2, width_ratios=[4.6, 1.35], wspace=0.28)
    gs_A = gs_top_split[0].subgridspec(2, 5, hspace=0.06, wspace=0.05)
    gs_BC = gs_outer[1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.28)

    fig.text(0.01, 0.995, f"A. Representative APHE+ W+ HCC (OpenSwissHCC {pid} {lid}): 2.5D Center-Slice Inputs (L2 = {l2_ap:.2f}) & Case Δz",
             fontsize=7.9, fontweight="bold", color=C_NAVY, ha="left", va="top")

    # Unified window/level for V original, A+, A-
    vmin_A, vmax_A = np.percentile(img_A, [2, 98])
    vmin_V, vmax_V = np.percentile(img_V, [2, 98])
    vmin_D, vmax_D = np.percentile(img_D, [2, 98])

    tiles = [
        (img_A,  mA, vmin_A, vmax_A, "Arterial\n(APHE+)", "#FF4D4D"),
        (img_V,  mV, vmin_V, vmax_V, "Venous\n(Washout+)", "#FFD700"),
        (img_D,  mD, vmin_D, vmax_D, "Delayed\n(Original)", "#00E5FF"),
        (img_Ap, mV, vmin_V, vmax_V, "2.5D A+\n(+0.5σ)", "#FF8C00"),
        (img_Am, mV, vmin_V, vmax_V, "2.5D A−\n(L2-Match)", "#38BDF8"),
    ]
    for i, (im, msk, lo, hi, ttl, ccol) in enumerate(tiles):
        # Row 0: Full 192x192 axial slice
        ax0 = fig.add_subplot(gs_A[0, i])
        ax0.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
        ax0.contour(msk, levels=[0.5], colors=[ccol], linewidths=0.85)
        ax0.set_title(ttl, fontsize=6.6, fontweight="bold", pad=3)
        ax0.set_xticks([]); ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_visible(True); sp.set_color("#333333"); sp.set_linewidth(0.6)
        if i == 0:
            ax0.set_ylabel("Full Crop", fontsize=6.4, fontweight="bold")

        # Row 1: Zoomed lesion view (2.5x)
        ax1 = fig.add_subplot(gs_A[1, i])
        ax1.imshow(im[y0:y1, x0:x1], cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
        ax1.contour(msk[y0:y1, x0:x1], levels=[0.5], colors=[ccol], linewidths=1.0)
        ax1.set_xticks([]); ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_visible(True); sp.set_color("#333333"); sp.set_linewidth(0.6)
        if i == 0:
            ax1.set_ylabel("Zoomed", fontsize=6.4, fontweight="bold")

    # Right tile of Panel A: exact sub-008 L1 Δz across 4 models
    axA_bar = fig.add_subplot(gs_top_split[1])
    case_models = ["2.5D_AV", "2.5D_AVD", "3D_AV", "3D_AVD"]
    cy = np.arange(len(case_models))[::-1]
    ap_dz = [float(sub08[sub08["model_id"] == m]["dA_plus"].iloc[0]) for m in case_models]
    am_dz = [float(sub08[sub08["model_id"] == m]["dA_minus"].iloc[0]) for m in case_models]
    axA_bar.axvline(0, color="#444444", ls="--", lw=0.7)
    axA_bar.barh(cy + 0.17, ap_dz, height=0.30, color=C_BLUE, label="A+ Δz")
    axA_bar.barh(cy - 0.17, am_dz, height=0.30, color=C_ORANGE, label="A− Δz")
    axA_bar.set_yticks(cy)
    axA_bar.set_yticklabels([m.replace("_", " ") for m in case_models], fontsize=6.4)
    # Dynamic x-axis limit for sub-036 L1 Δz
    max_abs = max(max(abs(v) for v in ap_dz), max(abs(v) for v in am_dz), 0.01) * 1.25
    axA_bar.set_xlim(-max_abs, max_abs)
    axA_bar.set_xlabel("Case Δz (0.5σ)", fontsize=6.8, fontweight="bold")
    axA_bar.set_title("Model Δz*", fontsize=6.8, fontweight="bold", pad=16)
    axA_bar.tick_params(axis="x", labelsize=6.0)
    axA_bar.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=5.8,
                   frameon=True, facecolor="white", handlelength=0.9, columnspacing=0.6)

    # --- Panel B ---
    axB = fig.add_subplot(gs_BC[0])
    x = np.arange(len(models_w))
    wb = 0.36
    wp_pt = [s[0] for s in wp_stats]
    wp_err = [[s[0] - s[1] for s in wp_stats], [s[2] - s[0] for s in wp_stats]]
    wn_pt = [s[0] for s in wn_stats]
    wn_err = [[s[0] - s[1] for s in wn_stats], [s[2] - s[0] for s in wn_stats]]

    axB.axhline(50, color="#666666", ls="--", lw=0.75)
    axB.bar(x - wb/2, wp_pt, width=wb, color=C_BLUE, alpha=0.88, label="W+ HCC (n = 66)")
    axB.bar(x + wb/2, wn_pt, width=wb, color=C_ORANGE, alpha=0.88, label="W− HCC (n = 17)")
    axB.errorbar(x - wb/2, wp_pt, yerr=wp_err, fmt="none", ecolor="#222222", elinewidth=0.85, capsize=1.8)
    axB.errorbar(x + wb/2, wn_pt, yerr=wn_err, fmt="none", ecolor="#222222", elinewidth=0.85, capsize=1.8)

    axB.set_xticks(x)
    axB.set_xticklabels([m.replace("_", "\n") for m in models_w], fontsize=6.9)
    axB.set_ylim(0, 112)
    axB.set_ylabel("A+ Expected Direction Rate, Δz < 0 (%)", fontsize=7.4, fontweight="bold")
    axB.set_title("B. Portal Venous A+ Response by Washout Group", fontsize=7.9, fontweight="bold", loc="left", pad=8)
    axB.grid(axis="y", alpha=0.25, lw=0.5)
    axB.legend(loc="upper center", ncol=2, fontsize=6.3, frameon=True, facecolor="white")

    # --- Panel C: Relabeled 'Unmatched (Rerun)' vs 'Equal-L2 (Rerun)' ---
    axC = fig.add_subplot(gs_BC[1])
    models_3d = ["3D_V", "3D_AV", "3D_AVD"]
    y_pos = np.arange(len(models_3d))[::-1]
    axC.axvline(50, color="#666666", ls="--", lw=0.75)

    for idx, mid in enumerate(models_3d):
        g = m66[m66["model_id"] == mid].reset_index(drop=True)
        pats = g["patient_id"].unique()
        pidx = [np.where(g["patient_id"].values == p)[0] for p in pats]
        rng = np.random.default_rng(20261208)
        boots = [np.concatenate([pidx[i] for i in rng.integers(0, len(pats), size=len(pats))]) for _ in range(2000)]

        def pci(arr):
            pt = arr.mean() * 100.0
            lo, hi = np.percentile([arr[i].mean() * 100.0 for i in boots], [2.5, 97.5])
            return pt, lo, hi

        ap0 = pci((g["dlo_A_plus_orig"].values < 0).astype(float))
        am0 = pci((g["dlo_A_minus_orig"].values > 0).astype(float))
        ap1 = pci((g["dlo_A_plus_common"].values < 0).astype(float))
        am1 = pci((g["dlo_A_minus_common"].values > 0).astype(float))

        yy = y_pos[idx]
        axC.errorbar(ap0[0], yy + 0.21, xerr=[[ap0[0]-ap0[1]], [ap0[2]-ap0[0]]],
                     fmt="o", color=C_BLUE, alpha=0.45, ms=3.8, elinewidth=0.95, capsize=1.8,
                     label="Unmatched A+" if idx == 0 else None)
        axC.errorbar(ap1[0], yy + 0.07, xerr=[[ap1[0]-ap1[1]], [ap1[2]-ap1[0]]],
                     fmt="o", color=C_BLUE, ms=4.2, elinewidth=1.15, capsize=2.0,
                     label="Equal-L2 A+" if idx == 0 else None)
        axC.errorbar(am0[0], yy - 0.07, xerr=[[am0[0]-am0[1]], [am0[2]-am0[0]]],
                     fmt="s", color=C_ORANGE, alpha=0.45, ms=3.6, elinewidth=0.95, capsize=1.8,
                     label="Unmatched A−" if idx == 0 else None)
        axC.errorbar(am1[0], yy - 0.21, xerr=[[am1[0]-am1[1]], [am1[2]-am1[0]]],
                     fmt="s", color=C_ORANGE, ms=4.0, elinewidth=1.15, capsize=2.0,
                     label="Equal-L2 A−" if idx == 0 else None)

    # Reframed Panel C: Focus on Equal-L2 Directional Asymmetry (not claiming matching increased asymmetry)
    axC.text(0.50, -0.24,
             "Equal-L2 paired (A+ − A−), n = 66: 3D AVD +39.4 pp [+23.6, +53.6]  |  3D AV +13.6 pp [−4.1, +29.5]  |  3D V +10.6 pp [−4.8, +24.6]",
             transform=axC.transAxes, ha="center", va="top", fontsize=5.9, color=C_NAVY, fontweight="bold")

    axC.set_yticks(y_pos)
    axC.set_yticklabels([m.replace("_", " ") for m in models_3d], fontsize=7.1)
    axC.set_xlim(22, 94)
    axC.set_ylim(-0.55, 2.85)
    axC.set_xlabel("Expected Direction Rate on APHE+ W+ HCC, n = 66 (%)", fontsize=7.4, fontweight="bold")
    axC.set_title("C. 3D Directional Asymmetry Under Equal-L2 Perturbation", fontsize=7.8, fontweight="bold", loc="left", pad=8)
    axC.grid(axis="x", alpha=0.25, lw=0.5)
    axC.legend(loc="upper center", ncol=2, fontsize=5.9, frameon=True, facecolor="white", columnspacing=0.6, handletextpad=0.3)

    fig.text(0.01, -0.025, "*MRI tiles show 2.5D center-slice inputs; 3D A− uses a separate direct clamping protocol (Method S5).",
             fontsize=6.1, color="#555555", style="italic")

    save_pub_figure(fig, "Figure4_Washout_Counterfactual_MRI")


if __name__ == "__main__":
    build_figure1()
    build_figure2()
    build_figure3()
    build_figure4()
    print("ALL 4 MAIN FIGURES (v2.2) GENERATED SUCCESSFULLY.")
