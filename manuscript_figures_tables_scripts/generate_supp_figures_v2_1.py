"""
Generate Supplementary Figures S1-S3 (v2.1 — Audit-Reconciled, True 180 mm Print Width).
Outputs 300 DPI PNG previews + 600 DPI LZW-compressed RGB TIFFs.
"""

import os
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

BASE_SUPP = r"D:\codex\mrihcc\Liver_MRI_HCC_Audit\10_postlock_v1_supplement"
V2_EVID   = r"D:\codex\pg\hcc_manuscript_20261216\v2_evidence"
OUT_ROOT  = r"D:\codex\mrihcc\manuscript_drafts\v2_submission_pack"
OUT_PNG   = os.path.join(OUT_ROOT, "figures_png")
OUT_TIFF  = os.path.join(OUT_ROOT, "figures_tiff")
os.makedirs(OUT_PNG, exist_ok=True)
os.makedirs(OUT_TIFF, exist_ok=True)

W_180MM = 7.087

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.5,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE   = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL   = "#009E73"
C_SLATE  = "#4A5568"
C_NAVY   = "#1B365D"


def save_pub_figure(fig, stem):
    png_path = os.path.join(OUT_PNG, f"{stem}_300dpi.png")
    tiff_path = os.path.join(OUT_TIFF, f"{stem}_600dpi_LZW.tiff")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=600, format="png", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    im.save(tiff_path, compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"[OK] {stem}: PNG={im.size[0]//2}x{im.size[1]//2}px ({os.path.getsize(png_path)//1024}KB), TIFF={os.path.getsize(tiff_path)//1024}KB")


def spearman_np(x, y):
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    return float(np.corrcoef(rx, ry)[0, 1])


# ===========================================================================
# FIGURE S1: 3-Panel Per-Class Decomposition (AV-A, AVD-A, AVD-AV) Shared X-Axis
# ===========================================================================
def build_fig_s1():
    df = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_2_per_class_decomp.csv"))
    cls_order = [
        ("Hepatic_hemangioma", "Hemangioma (n=79)"),
        ("Hepatic_cyst", "Cyst (n=53)"),
        ("Intrahepatic_cholangiocarcinoma", "ICC (n=58)"),
        ("Hepatic_abscess", "Abscess (n=54)"),
        ("Hepatic_metastasis", "Metastasis (n=51)"),
        ("FOCAL_NODULAR_HYPERPLASIA", "FNH (n=46)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(W_180MM, 3.6), sharey=True, sharex=True)
    y_pos = np.arange(len(cls_order))[::-1]

    for ai, (cmp, ttl) in enumerate([("AV-A", "A. AV − A"), ("AVD-A", "B. AVD − A"), ("AVD-AV", "C. AVD − AV")]):
        ax = axes[ai]
        ax.axvline(0, color="#555555", ls="--", lw=0.75)
        ax.axhline(3.5, color="#CCCCCC", ls=":", lw=0.8)
        for idx, (ckey, _) in enumerate(cls_order):
            y = y_pos[idx]
            r25 = df[(df["arch"] == "2.5D") & (df["comparison"] == cmp) & (df["non_hcc_class"] == ckey)].iloc[0]
            r3d = df[(df["arch"] == "3D") & (df["comparison"] == cmp) & (df["non_hcc_class"] == ckey)].iloc[0]
            ax.errorbar(r25["weighted_contrib"], y + 0.14,
                        xerr=[[r25["weighted_contrib"] - r25["contrib_lo"]], [r25["contrib_hi"] - r25["weighted_contrib"]]],
                        fmt="o", color=C_BLUE, ms=3.5, elinewidth=1.0, capsize=1.8,
                        label="2.5D ConvNeXt-Tiny" if (idx == 0 and ai == 0) else None)
            ax.errorbar(r3d["weighted_contrib"], y - 0.14,
                        xerr=[[r3d["weighted_contrib"] - r3d["contrib_lo"]], [r3d["contrib_hi"] - r3d["weighted_contrib"]]],
                        fmt="s", color=C_ORANGE, ms=3.3, elinewidth=1.0, capsize=1.8,
                        label="3D ResNet-18" if (idx == 0 and ai == 0) else None)
        ax.set_xlim(-0.022, 0.036)
        ax.set_title(ttl, fontsize=8.0, fontweight="bold", loc="left", pad=6)
        ax.grid(axis="x", alpha=0.25, lw=0.5)
        if ai == 0:
            ax.set_yticks(y_pos)
            ax.set_yticklabels([c[1] for c in cls_order], fontsize=6.8)
        if ai == 1:
            ax.set_xlabel("Weighted AUROC Contribution, $C_c$ (95% CI)", fontsize=7.4, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.04), ncol=2,
               fontsize=6.6, frameon=True, facecolor="white")
    fig.subplots_adjust(wspace=0.10, top=0.86)
    save_pub_figure(fig, "FigureS1_PerClass_Decomposition")


# ===========================================================================
# FIGURE S2: Integer-Tick 2^19 LR-4 Range & T0-T3 Dot Plot (with T3 Draw Points)
# ===========================================================================
def build_fig_s2():
    df_lr4 = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_8B_lr4_exact_combinatorial_envelope.csv"))
    df_ab  = pd.read_csv(os.path.join(BASE_SUPP, r"phase3_casemix_retrain\table_3_1_casemix_ablation_summary.csv"))

    fig = plt.figure(figsize=(W_180MM, 3.6))
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.26)

    # Panel A: Exact combinatorial range (integer x-ticks, explicit non-CI range note)
    axA = fig.add_subplot(gs[0])
    axA.axhline(0.50, color="#555555", ls="--", lw=0.8)
    for met, col, lbl in [
        ("AUROC_2.5D_AV",  C_BLUE,   "2.5D AV (max 0.492)"),
        ("AUROC_2.5D_AVD", C_TEAL,   "2.5D AVD (max 0.553)"),
        ("AUROC_3D_V",     C_ORANGE, "3D V (max 0.628)"),
    ]:
        sub = df_lr4[df_lr4["metric"] == met].sort_values("k_lr4_as_hcc")
        k = sub["k_lr4_as_hcc"].values
        axA.plot(k, sub["median"].values, color=col, lw=1.4, marker="o", ms=2.5, label=lbl)
        axA.fill_between(k, sub["min"].values, sub["max"].values, color=col, alpha=0.15)
    axA.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19])
    axA.set_xlim(0, 19)
    axA.set_ylim(0.32, 0.68)
    axA.set_xlabel("LR-4 Controls Relabeled as HCC (k of 19; Integer Count)", fontsize=7.2, fontweight="bold")
    axA.set_ylabel("OpenSwissHCC AUROC (Min–Median–Max)", fontsize=7.2, fontweight="bold")
    axA.set_title("A. Exact 2^19 LR-4 Combinatorial Range", fontsize=7.8, fontweight="bold", loc="left", pad=6)
    axA.grid(alpha=0.25, lw=0.5)
    axA.legend(loc="upper left", fontsize=6.3, frameon=True, facecolor="white")

    # Panel B: Clean Dot Plot (No truncated bar chart!) + Individual T3 draw points
    axB = fig.add_subplot(gs[1])
    axB.axhline(0.50, color="#555555", ls="--", lw=0.8)
    regimes = ["T0\n(Gate 3\n7-class)", "T1\n(Binary\nAll 498)", "T2\n(Binary\nNo H/C 366)", "T3\n(Binary\nMatched 366)"]
    x = np.arange(len(regimes))

    # 3 series: Non-Hem/Cyst 366 (AV), External Swiss 140 (AV), External Swiss 140 (V)
    s_int_av = [
        0.8714,
        df_ab[(df_ab["regime"] == "T1") & (df_ab["arm"] == "AV")]["int_nonEasy366_auroc"].mean(),
        df_ab[(df_ab["regime"] == "T2") & (df_ab["arm"] == "AV")]["int_nonEasy366_auroc"].mean(),
        df_ab[(df_ab["regime"] == "T3") & (df_ab["arm"] == "AV")]["int_nonEasy366_auroc"].mean(),
    ]
    s_ext_av = [
        0.4229,
        df_ab[(df_ab["regime"] == "T1") & (df_ab["arm"] == "AV")]["ext_swiss140_auroc"].mean(),
        df_ab[(df_ab["regime"] == "T2") & (df_ab["arm"] == "AV")]["ext_swiss140_auroc"].mean(),
        df_ab[(df_ab["regime"] == "T3") & (df_ab["arm"] == "AV")]["ext_swiss140_auroc"].mean(),
    ]
    s_ext_v = [
        0.5042,
        df_ab[(df_ab["regime"] == "T1") & (df_ab["arm"] == "V")]["ext_swiss140_auroc"].mean(),
        df_ab[(df_ab["regime"] == "T2") & (df_ab["arm"] == "V")]["ext_swiss140_auroc"].mean(),
        df_ab[(df_ab["regime"] == "T3") & (df_ab["arm"] == "V")]["ext_swiss140_auroc"].mean(),
    ]

    axB.plot(x, s_int_av, color=C_BLUE,   lw=1.3, marker="o", ms=5.0, label="Internal Non-Hem/Cyst 366 (2.5D AV)")
    axB.plot(x, s_ext_v,  color=C_TEAL,   lw=1.3, marker="s", ms=4.8, label="External Swiss 140 (2.5D V)")
    axB.plot(x, s_ext_av, color=C_ORANGE, lw=1.3, marker="^", ms=5.0, label="External Swiss 140 (2.5D AV)")

    # Overlay T3 individual 3-draw scatter points
    t3_int = df_ab[(df_ab["regime"] == "T3") & (df_ab["arm"] == "AV")]["int_nonEasy366_auroc"].values
    t3_eav = df_ab[(df_ab["regime"] == "T3") & (df_ab["arm"] == "AV")]["ext_swiss140_auroc"].values
    t3_ev  = df_ab[(df_ab["regime"] == "T3") & (df_ab["arm"] == "V")]["ext_swiss140_auroc"].values
    dx = np.array([-0.10, 0.0, 0.10])
    axB.scatter(3 + dx, t3_int, s=16, facecolors="white", edgecolors=C_BLUE,   lw=1.0, zorder=5)
    axB.scatter(3 + dx, t3_ev,  s=16, facecolors="white", edgecolors=C_TEAL,   lw=1.0, zorder=5)
    axB.scatter(3 + dx, t3_eav, s=16, facecolors="white", edgecolors=C_ORANGE, lw=1.0, zorder=5)

    for xi, (v1, v2, v3) in enumerate(zip(s_int_av, s_ext_v, s_ext_av)):
        axB.text(xi, v1 + 0.025, f"{v1:.3f}", ha="center", va="bottom", fontsize=6.2, color=C_BLUE)
        axB.text(xi, v2 + 0.022, f"{v2:.3f}", ha="center", va="bottom", fontsize=6.2, color=C_TEAL)
        axB.text(xi, v3 - 0.032, f"{v3:.3f}", ha="center", va="top",    fontsize=6.2, color=C_ORANGE)

    axB.set_xticks(x)
    axB.set_xticklabels(regimes, fontsize=6.5)
    axB.set_ylim(0.32, 0.98)
    axB.set_ylabel("AUROC (3-Seed Mean; Open Dots = T3 Draws)", fontsize=7.2, fontweight="bold")
    axB.set_title("B. Case-Mix Retraining Ablation (T0–T3)", fontsize=7.8, fontweight="bold", loc="left", pad=6)
    axB.grid(axis="y", alpha=0.25, lw=0.5)
    axB.legend(loc="center left", bbox_to_anchor=(0.01, 0.67), fontsize=6.0, frameon=True, facecolor="white")

    save_pub_figure(fig, "FigureS2_LR4_Bounds_And_T0T3_Ablation")


# ===========================================================================
# FIGURE S3: Exact Paired 115-Lesion Spatial Shift & Real Dual-Reader Scatter
# ===========================================================================
def build_fig_s3():
    s21 = pd.read_csv(os.path.join(BASE_SUPP, r"phase2_preproc\table_2_1_swiss_spatial_qc.csv"))
    paired = s21.dropna(subset=["shift_AV_pre_mm", "shift_AV_post_mm"]).copy()
    pre = paired["shift_AV_pre_mm"].values
    post = paired["shift_AV_post_mm"].values
    n_imp = int(np.sum(post < pre))
    n_wor = int(np.sum(post >= pre))

    # Real dual-reader scatter data (WAW-TACE-2 n=307 & LiverHccSeg n=16, 2.5D AV)
    r1 = pd.read_csv(os.path.join(V2_EVID, "wawtace2_zero_shot_preds_R1_25d.csv"))
    r2 = pd.read_csv(os.path.join(V2_EVID, "wawtace2_zero_shot_preds_R2.csv"))
    mw = r1[["patient_id", "lesion_id", "p_2.5D_AV"]].merge(
        r2[["patient_id", "lesion_id", "p_2.5D_AV"]], on=["patient_id", "lesion_id"], suffixes=("_R1", "_R2")
    )
    rho_waw = spearman_np(mw["p_2.5D_AV_R1"], mw["p_2.5D_AV_R2"])

    lh = pd.read_csv(os.path.join(V2_EVID, "liverhccseg_zero_shot_preds.csv"))
    lh1 = lh[lh["rater"] == "rater1"][["patient_id", "lesion_id", "p_2.5D_AV"]]
    lh2 = lh[lh["rater"] == "rater2"][["patient_id", "lesion_id", "p_2.5D_AV"]]
    ml = lh1.merge(lh2, on=["patient_id", "lesion_id"], suffixes=("_R1", "_R2"))
    rho_lh = spearman_np(ml["p_2.5D_AV_R1"], ml["p_2.5D_AV_R2"])

    fig = plt.figure(figsize=(W_180MM, 3.6))
    gs = GridSpec(1, 2, width_ratios=[1.0, 1.08], wspace=0.28)

    # Panel A: Paired 115-lesion slope/connected scatter plot
    axA = fig.add_subplot(gs[0])
    for y0, y1 in zip(pre, post):
        col = C_TEAL if y1 < y0 else C_ORANGE
        axA.plot([0, 1], [y0, y1], color=col, alpha=0.28, lw=0.7)
    axA.scatter(np.zeros(len(pre)), pre, s=10, color=C_SLATE, alpha=0.55, zorder=3)
    axA.scatter(np.ones(len(post)), post, s=10, color=C_NAVY, alpha=0.55, zorder=3)
    axA.plot([0, 1], [np.median(pre), np.median(post)], color="black", lw=2.0, marker="D", ms=4.5, zorder=5,
             label=f"Median: {np.median(pre):.2f} → {np.median(post):.2f} mm")

    axA.text(0.98, 0.96, f"Paired n = {len(paired)} lesions\nImproved: {n_imp} ({n_imp/len(paired)*100:.1f}%)\nIncreased/Eq: {n_wor} ({n_wor/len(paired)*100:.1f}%)",
             transform=axA.transAxes, ha="right", va="top", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", lw=0.7))
    axA.set_xticks([0, 1])
    axA.set_xticklabels(["Pre-Reg (P0)\nMedian 3.56 mm", "Official Elastix (P1)\nMedian 2.56 mm"], fontsize=7.0)
    axA.set_xlim(-0.22, 1.22)
    axA.set_ylabel("A–V Lesion Centroid Shift (mm)", fontsize=7.3, fontweight="bold")
    axA.set_title("A. Paired Inter-Phase Spatial Shift (n = 115)", fontsize=7.8, fontweight="bold", loc="left", pad=6)
    axA.grid(axis="y", alpha=0.25, lw=0.5)

    # Panel B: Real Dual-Reader Predicted Probability Scatter (2.5D AV)
    axB = fig.add_subplot(gs[1])
    axB.plot([0, 1], [0, 1], color="#666666", ls="--", lw=0.8)
    axB.axvline(0.5968, color="#999999", ls=":", lw=0.8)
    axB.axhline(0.5968, color="#999999", ls=":", lw=0.8)
    axB.scatter(mw["p_2.5D_AV_R1"], mw["p_2.5D_AV_R2"], s=12, alpha=0.55, color=C_BLUE, edgecolors="none",
                label=f"WAW-TACE-2 (n = {len(mw)}, ρ = {rho_waw:.3f})")
    axB.scatter(ml["p_2.5D_AV_R1"], ml["p_2.5D_AV_R2"], s=24, alpha=0.90, color=C_ORANGE, marker="^",
                edgecolors="black", linewidths=0.4, label=f"LiverHccSeg (n = {len(ml)}, ρ = {rho_lh:.3f})")
    axB.text(0.61, 0.04, "Locked 90.0%\nthr = 0.597", fontsize=6.1, color="#555555")
    axB.set_xlim(-0.02, 1.02)
    axB.set_ylim(-0.02, 1.02)
    axB.set_xlabel("Reader 1 Mask: Predicted HCC Probability (2.5D AV)", fontsize=7.1, fontweight="bold")
    axB.set_ylabel("Reader 2 Mask: Predicted HCC Probability", fontsize=7.1, fontweight="bold")
    axB.set_title("B. Model Prediction Consistency Across Dual-Reader Masks", fontsize=7.4, fontweight="bold", loc="left", pad=6)
    axB.grid(alpha=0.25, lw=0.5)
    axB.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white")

    save_pub_figure(fig, "FigureS3_Spatial_QC_And_Supportive_Cohorts")


if __name__ == "__main__":
    build_fig_s1()
    build_fig_s2()
    build_fig_s3()
    print("ALL 3 SUPPLEMENTARY FIGURES (v2.1, 180mm) GENERATED SUCCESSFULLY.")
