"""
Build Electronic Supplementary Material (ESM v2.4 — Submission-Ready, Non-Defensive).
- Focused submission title (incremental value, case-mix dependence, external transferability).
- Lean Methods S1-S7 (~15-20% shorter, zero internal PM/versioning jargon, full training hyperparameters in S3,
  standalone symbolic equations in S4, 3-paragraph Method S5, clean statistical prose in S7).
- Clean academic table titles & human-readable labels (zero raw CSV variable names).
- Complete 95% CIs for all 6 1:1 size-matched models in S8B; verified mask benchmarks in S8A;
  exact Gadovist complete-D note in S12B; header keep_with_next preventing orphaned table headers.
"""

import os
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_SUPP = r"D:\codex\mrihcc\Liver_MRI_HCC_Audit\10_postlock_v1_supplement"
STAGE3B   = r"D:\codex\mrihcc\stage3b_final_results"
PG_ROOT   = r"D:\codex\pg\hcc_manuscript_20261216"
V2_EVID   = os.path.join(PG_ROOT, "v2_evidence")
AUDIT_DIR = r"D:\codex\pg\hcc_review_1218"
AUDIT_V22 = os.path.join(AUDIT_DIR, "v22")
OUT_ROOT  = r"D:\codex\mrihcc\manuscript_drafts\v2_submission_pack"
OUT_PNG   = os.path.join(OUT_ROOT, "figures_png")
OUT_DOCX  = os.path.join(OUT_ROOT, "Electronic_Supplementary_Material_v2.4.docx")


def add_page_number_footer(section):
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("Page ")
    r1.font.name = "Arial"; r1.font.size = Pt(8.5)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    p._p.append(fld)


def set_three_line_bw_borders(table):
    table._tbl.tblPr.append(parse_xml(f'''
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>
            <w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>
            <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>
        </w:tblBorders>
    '''))


def set_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    for cell in row.cells:
        cell._tc.get_or_add_tcPr().append(parse_xml(f'''
            <w:tcBorders {nsdecls("w")}>
                <w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>
            </w:tcBorders>
        '''))


def add_h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True; r.font.name = "Arial"; r.font.size = Pt(12); r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def add_para(doc, text, bold_prefix=None, space_after=5, font_size=9.5, italic=False, keep_with_next=False, align=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = keep_with_next
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True; rb.font.name = "Arial"; rb.font.size = Pt(font_size); rb.font.color.rgb = RGBColor(0, 0, 0)
    r = p.add_run(text)
    r.font.name = "Arial"; r.font.size = Pt(font_size); r.italic = italic; r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def add_bw_table(doc, title, headers, rows, footnote=None, font_size=8.0, min_rows=1):
    assert len(rows) >= min_rows, f"Table '{title}' has {len(rows)} rows (< {min_rows})"
    add_para(doc, "", bold_prefix=title, space_after=3, font_size=9.2, keep_with_next=True)
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_three_line_bw_borders(tbl)

    set_header_row(tbl.rows[0])
    for j, h in enumerate(headers):
        p = tbl.rows[0].cells[j].paragraphs[0]
        p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True  # prevents orphaned header at bottom of page
        r = p.add_run(str(h))
        r.bold = True; r.font.name = "Arial"; r.font.size = Pt(font_size); r.font.color.rgb = RGBColor(0, 0, 0)

    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, val in enumerate(row_vals):
            p = row.cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5); p.paragraph_format.space_after = Pt(1.5)
            if i == 0 and len(rows) > 1:
                p.paragraph_format.keep_with_next = True
            if i == len(rows) - 1 and footnote:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(str(val))
            r.font.name = "Arial"; r.font.size = Pt(font_size); r.font.color.rgb = RGBColor(0, 0, 0)

    if footnote:
        add_para(doc, footnote, space_after=8, font_size=8.0, italic=True)
    else:
        add_para(doc, "", space_after=6, font_size=5)


def switch_orientation(doc, landscape=True):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = Inches(11.0), Inches(8.5)
    else:
        sec.orientation = WD_ORIENT.PORTRAIT
        sec.page_width, sec.page_height = Inches(8.5), Inches(11.0)
    sec.top_margin = Inches(0.60); sec.bottom_margin = Inches(0.60)
    sec.left_margin = Inches(0.60); sec.right_margin = Inches(0.60)
    add_page_number_footer(sec)
    return sec


def f4(x):
    v = float(x)
    assert not np.isnan(v), "Unexpected NaN in numeric cell"
    return f"{v:.4f}"


def fci(v, lo, hi, signed=False):
    v, lo, hi = float(v), float(lo), float(hi)
    assert not (np.isnan(v) or np.isnan(lo) or np.isnan(hi)), "Unexpected NaN in CI"
    s = "+" if signed else ""
    return f"{v:{s}.4f} [{lo:{s}.4f}, {hi:{s}.4f}]"


def spearman_np(x, y):
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    return float(np.corrcoef(rx, ry)[0, 1])


def build_esm():
    doc = Document()
    sec0 = doc.sections[0]
    sec0.top_margin = Inches(0.75); sec0.bottom_margin = Inches(0.75)
    sec0.left_margin = Inches(0.75); sec0.right_margin = Inches(0.75)
    add_page_number_footer(sec0)

    # Focused, non-overclaiming submission title
    p_ttl = doc.add_paragraph()
    p_ttl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_ttl = p_ttl.add_run("Electronic Supplementary Material")
    r_ttl.bold = True; r_ttl.font.name = "Arial"; r_ttl.font.size = Pt(14)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run(
        "Incremental Value, Case-Mix Dependence, and External Transferability of Multi-Phase Liver MRI Deep Learning for HCC Classification\n"
        "Study Registration: https://osf.io/79gqm"
    )
    r_sub.font.name = "Arial"; r_sub.font.size = Pt(9.2); r_sub.italic = True

    # =========================================================================
    # SECTION 1: SUPPLEMENTARY METHODS S1-S7 (Lean, Reproducible, Non-Defensive)
    # =========================================================================
    add_h1(doc, "Supplementary Methods S1–S7")

    # S1 (~40% leaner; unexecuted items consolidated into Table S2)
    add_para(doc,
             "Following internal development on LLD-MMRI, all trained model weights, temperature-scaling parameters, fold-level LateFusion weights, "
             "and locked operating-point thresholds were frozen prior to any inference on OpenSwissHCC v2 (OSF registration: https://osf.io/79gqm). "
             "Pre-specified external evaluation comprised zero-recalibration AUROC, paired phase ΔAUROC, locked-threshold sensitivity and specificity, "
             "and the six-arm portal venous counterfactual audit on editable APHE+ W+ HCC lesions. Subsequent post-lock supplemental analyses expanded "
             "diagnostic spectrum, external ranking, spatial preprocessing, and retraining evaluations while keeping archived external predictions unchanged. "
             "Study stages, protocol deviations, and unexecuted conditional items are summarized in Table S2.",
             bold_prefix="Method S1. Study Freeze Boundary and Evaluation Scope. ")

    # S2 (~30% leaner; methods only — numeric QC outcomes stay in Table S9A & Fig S3)
    add_para(doc,
             "Arterial (A), portal venous (V), and delayed (D) MRI volumes were resampled to 1.0 × 1.0 × 3.0 mm spacing using trilinear interpolation "
             "for images and nearest-neighbor interpolation for masks. Under the baseline P0 pipeline, 2.5D (192×192×3 contiguous axial slices) and 3D "
             "(32×192×192 voxels) crops were centered on each lesion mask's in-plane centroid and maximal cross-sectional slice; when a phase-specific "
             "mask was absent in OpenSwissHCC v2, coordinates from available phases were reused (1 control lesion lacking all masks defaulted to image center). "
             "Under the P1 spatial preprocessing pipeline on OpenSwissHCC v2, Elastix inter-phase transformation chains aligned arterial and delayed volumes "
             "into the portal venous reference space prior to unified lesion-center cropping across phases. Spatial alignment quality was quantified by "
             "inter-phase A–V centroid shift (mm), 2.5D maximal-slice hit proportion, and 3D lesion volume coverage (Table S9A). Within each cropped phase, "
             "intensities inside the valid field of view (ValidFOV) were clipped to [P1, P99] and Z-score standardized.",
             bold_prefix="Method S2. Multi-Phase Mapping, Resampling, and Spatial Preprocessing (P0 vs P1). ")

    # S3 (Includes exact reproducible training hyperparameters!)
    add_para(doc,
             "On LLD-MMRI (n = 498 patients/lesions), patient-level stratified 5-fold cross-validation used nested 64% inner-training, 16% inner-validation, "
             "and 20% outer-test splits across 3 random seeds (42, 1024, 2026). Models used ImageNet-1K pretrained 2.5D ConvNeXt-Tiny (first stem layer "
             "adapted to 6 channels for A/V/AV via single-phase channel replication and 9 channels for AVD) and Kinetics-400 pretrained 3D ResNet-18 "
             "(first 3D convolution adapted to 2 channels for A/V/AV and 3 channels for AVD). All models were trained on the 7-class lesion classification "
             "objective using unweighted cross-entropy loss, AdamW optimization (initial learning rate 1 × 10⁻⁴ for 2.5D; weight decay 1 × 10⁻²), cosine "
             "annealing schedule (minimum learning rate 0.01 × initial), batch size 64 (2.5D), maximum 40 epochs, early stopping (patience 10 epochs on "
             "inner-validation loss), and random flips plus 90° multiple rotations. Inner-validation temperature scaling calibrated 7-class logits, with "
             "calibrated HCC probability serving as the binary score. Fold-level LateFusion combined calibrated single-phase A and V HCC probabilities "
             "via weighted averaging fitted on inner-validation folds. Locked out-of-fold (OOF) thresholds targeted specificity ≥ 90% on non-HCC OOF "
             "probabilities at full floating-point precision (actual 307/341 = 90.03%); nested cross-fitted operating points fitted fold-specific thresholds "
             "on inner-validation folds before evaluating outer-test patients.",
             bold_prefix="Method S3. Model Architecture, Training Hyperparameters, Calibration, and Operating Points. ")

    # S4 (Standalone display formulas with symbolic q, neutral hemangioma/cyst wording, non-HCC composition weight)
    add_para(doc,
             "Internal LLD-MMRI AUROC was computed as the fold-pair-weighted average of within-fold empirical AUROCs (weighted by positive × negative pairs per fold). "
             "Grouping the 6 non-HCC classes into hemangioma/cyst (n = 132: hemangioma 79, cyst 53) vs other non-HCC lesions (n = 209: ICC 58, abscess 54, "
             "metastasis 51, FNH 46) with non-HCC pair-composition weight q (observed sample value q = 0.3871; 1 − q = 0.6129), exact additive decomposition "
             "for any paired phase comparison ΔAUROC(total) = AUROC(M1) − AUROC(M0) with fixed HCC scores satisfies:",
             bold_prefix="Method S4. Exact Additive Decomposition, Conditional Gain Difference, and Case-Mix Standardization. ", space_after=3)
    add_para(doc, "ΔAUROC(total) = q · ΔAUROC(hem/cyst) + (1 − q) · ΔAUROC(other) = C(hem/cyst) + C(other)",
             space_after=2, font_size=9.2, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "D(conditional) = ΔAUROC(hem/cyst) − ΔAUROC(other)     |     ΔAUROC(w) = w · ΔAUROC(hem/cyst) + (1 − w) · ΔAUROC(other)",
             space_after=5, font_size=9.2, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "Whereas the weighted contribution difference D = C(hem/cyst) − C(other) depends on non-HCC class composition weight q, the conditional gain "
             "difference D(conditional) removes composition weighting. Continuous case-mix standardization evaluates ΔAUROC(w) across w ∈ [0, 1] using fixed "
             "model scores (reflecting fixed-score reweighting rather than retraining).", space_after=5)

    # S5 (Cleanly split into 3 focused paragraphs — zero internal experiment IDs!)
    add_para(doc,
             "Six-arm portal venous (V) counterfactual perturbations were applied to editable lesions (maximum diameter ≥ 10 mm with sufficient perilesional "
             "liver reference ring ΩP) while holding arterial and delayed phases fixed, scaled by MAD-based perilesional liver dispersion σ(liver,rob) "
             "(primary dose 0.5σ; sensitivity dose 0.25σ). The six arms comprised lesion brightening (A+, +d in lesion), lesion darkening (A−, −d in lesion), "
             "zero-mean texture perturbation inside the lesion (T, L2-matched to A+), perilesional liver brightening (B+, ΩP, L2-matched to A+), "
             "extra-hepatic background perturbation (C, ΩB, L2-matched to A+), and uniform additive global offset inside ValidFOV (E, +d), supplemented by "
             "equal-L2 global and equal-volume regional controls using whole-liver masks.",
             bold_prefix="Method S5. Portal Venous Counterfactual Perturbations and Equal-L2 Analysis. ")
    add_para(doc,
             "Perturbation implementation differed by architecture: in 2.5D, lesion masks used inward Euclidean distance-transform feathering "
             "(adaptive σ = min(1.5, 0.15·r)), one-way clamping to 2.5D valid-pixel population [P5, P95] bounds ([−1.5391, +1.4639] across all 86 editable "
             "OpenSwissHCC HCC lesions), L2-matched A−, and Gaussian texture noise (T); in 3D, lesion masks used slice-wise 2D Gaussian feathering "
             "(fixed σxy = 1.5), clamping to 3D valid-voxel population [P5, P95] bounds, direct −d clamping for A−, and 3D checkerboard noise for T. "
             "Summary metrics comprised net response r(net) = Δz(A+) − Δz(T), background sensitivity ratio BSR = median|Δz(C)| / median|Δz(A+)|, and "
             "global sensitivity ratio GSR = median|Δz(E)| / median|Δz(A+)|.")
    add_para(doc,
             "Natural enhancement proxy was defined as W(proxy) = (I[lesion,A] / I[liver,A]) − (I[lesion,V] / I[liver,V]) across W+ (n = 70) and W− (n = 17) "
             "lesions. In the post-lock 3D equal-L2 analysis, A+ and A− were matched per lesion to their common feasible minimum L2 norm L(target) = "
             "min(L[A+], L[A−]) (median 3.1331 across n = 66 APHE+ W+ lesions; 2.8819 across n = 86 editable HCC lesions). The post-lock 3D script used "
             "clamping bounds [−2.5, +3.5] (distinct from primary 3D population quantiles), and pre-match L2 norms already agreed within a maximum relative "
             "difference of 1.1 × 10⁻⁶ across all 66 lesions.")

    # S6 (Clean title, neutral wording, no Analysis 3.2 repetition)
    add_para(doc,
             "To evaluate the effects of training case-mix and classification task dimensionality, 2.5D A, V, and AV models were retrained across "
             "5 folds × 3 seeds under binary HCC vs non-HCC supervision: T1 (all 498 patients), T2 (excluding hemangioma and cyst, n = 366), and T3 "
             "(3 within-fold random draws of n = 366 matching T2's sample size and HCC proportion across all 6 non-HCC classes), compared against the "
             "frozen 7-class baseline T0 (n = 498).",
             bold_prefix="Method S6. Training Case-Mix and Task-Dimensionality Ablation (T0–T3). ")

    # S7 (Clean statistical methodology, no internal stage/variable names)
    add_para(doc,
             "Confidence intervals (95%) were estimated via patient-clustered non-parametric percentile Bootstrap using B = 2,000 replicates (fixed seed "
             "20261208) for all primary and supplemental analyses, and B = 1,000–1,500 replicates for exploratory size-stratified (≥20 mm bins) and "
             "margin-matched ranking-flip sensitivity analyses. Paired within-cohort comparisons shared resampled patient indices to preserve pairing; "
             "cross-cohort comparisons (ΔΔAUROC) resampled LLD-MMRI and OpenSwissHCC patients independently. Within-liver vs cross-patient external "
             "ranking assigned distinct copy identifiers to resampled patients so duplicated patients could not form artificial within-liver pairs. "
             "LR-4 reference-standard bounds were obtained by exact enumeration of all 2^19 = 524,288 relabeling combinations.",
             bold_prefix="Method S7. Statistical Inference and Resampling Methods. ")

    # =========================================================================
    # SECTION 2: SUPPLEMENTARY TABLES S1-S12
    # =========================================================================
    doc.add_page_break()
    add_h1(doc, "Supplementary Tables S1–S12")

    # Table S1A & S1B
    rows_s1a = [
        ["LLD-MMRI (Internal Dev)", "China", "498 / 498", "Age: NR*; Sex: NR*", "35.5 [22.8–59.0] mm", "157 HCC; 79 hemangioma, 53 cyst; 58 ICC, 54 abscess, 51 met, 46 FNH"],
        ["OpenSwissHCC v2 (Primary Ext)", "Switzerland", "63 / 140", "Age: NR*; Sex: NR*", "HCC: 18.9 [14.1–29.2]; Ctrl: 12.1 [9.5–15.1] mm†", "97 HCC (37 biopsy, 60 imaging); 43 non-proven controls from 27 coexisting pts (5 LR-2, 19 LR-3, 19 LR-4)"],
        ["WAW-TACE-2 (Supportive Ext)", "Poland", "195 / 307", "Age: 71 [64–77] yr; 154M (79.0%) / 41F", "28.4 [19.2–42.6] mm (R2)", "307 annotated lesions in HCC-enrolled patients (302 complete D / 191 pts); no non-HCC controls"],
        ["LiverHccSeg (Supportive Ext)", "USA (TCGA)", "14 / 16", "Age: 62.5 [52.5–68.8] yr; 9M (64.3%) / 5F", "59.9 [38.6–100.6] mm (R1)", "16 dual-radiologist consensus HCC lesions; no non-HCC controls"],
    ]
    add_bw_table(doc, "Table S1A. Four-Cohort Baseline Characteristics, Lesion Diameters, and Reference Standards",
                 ["Cohort (Role)", "Origin", "Pts / Lesions", "Demographics", "Max Diameter Median [IQR]", "Lesion Breakdown & Reference Standard"],
                 rows_s1a, font_size=8.0, min_rows=4,
                 footnote="*NR: Not reported in public dataset release. †OpenSwissHCC control diameter computed across 40 measurable control lesions (3 lacked measurable diameter); 115 lesions had A/V masks (16 control pts) and 103 had A/V/D masks (10 control pts).")

    df_op = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_3_operating_point_and_pauroc.csv"))
    rows_s1b = [[r["arch"], r["arm"], f"{r['thr_spec90']:.6f}", f"{int(r['TP'])}/157 ({r['sensitivity']*100:.1f}%)",
                 f"{int(r['TN'])}/341 ({r['specificity']*100:.2f}%)", f4(r["pAUROC_fpr10_mcclish"])]
                for _, r in df_op.iterrows()]
    add_bw_table(doc, "Table S1B. Locked Operating-Point Thresholds (Target 90% Specificity; Actual 90.03%, 307/341)",
                 ["Architecture", "Arm", "Locked Threshold", "OOF Sensitivity", "OOF Specificity", "McClish pAUROC (FPR≤10%)"],
                 rows_s1b, font_size=8.0, min_rows=8)

    # Table S2 (Compact 3-part academic summary; clearly separates deviation vs conditional non-triggered)
    rows_s2 = [
        ["Pre-specified external evaluation", "OpenSwissHCC frozen AUROC, paired phase ΔAUROC, locked-threshold sensitivity/specificity, and 6-arm portal venous counterfactual audit (n = 66 APHE+ W+).", "Completed on frozen models prior to post-lock analyses."],
        ["Post-lock supplemental analyses", "Conditional H2 gains, case-mix standardization, nested cross-fitted operating points, ΔΔAUROC, within- vs cross-patient ranking, 2^19 LR-4 bounds, Elastix P1 vs P0, T0–T3 retraining, W+/W− comparison, 3D equal-L2, and supportive WAW-TACE-2 / LiverHccSeg cohorts.", "Completed as exploratory supplemental evaluations."],
        ["Protocol deviation (not executed)", "Blinded dual-radiologist counterfactual plausibility and artifact evaluation planned in the initial protocol.", "Not executed; disclosed as a deviation from the initial protocol."],
        ["Conditional item (not triggered)", "Inter-phase registered retraining on LLD-MMRI (pre-specified conditionally for 2.5D A, V, and AV only).", "Trigger criteria not met in 2.5D A/V/AV spatial preprocessing comparisons."],
    ]
    add_bw_table(doc, "Table S2. Pre-Specified Analyses, Post-Lock Extensions, and Protocol Deviations",
                 ["Category", "Analysis Scope", "Status"], rows_s2, font_size=8.0, min_rows=4)

    switch_orientation(doc, landscape=True)

    # Table S3A & S3B
    df_c = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_1_and_1_2_conditional_and_phase_decomp.csv"))
    rows_s3a = [[r["arch"], r["comparison"], f4(r["auc_1"]), f4(r["auc_0"]),
                 fci(r["delta_total"], r["delta_total_lo"], r["delta_total_hi"], True),
                 fci(r["delta_easy_cond"], r["delta_easy_lo"], r["delta_easy_hi"], True),
                 fci(r["delta_other_cond"], r["delta_other_lo"], r["delta_other_hi"], True),
                 fci(r["D_conditional"], r["D_cond_lo"], r["D_cond_hi"], True)]
                for _, r in df_c.iterrows()]
    add_bw_table(doc, "Table S3A. Complete LLD-MMRI Internal Paired Phase Comparisons and Conditional Decomposition (2.5D and 3D)",
                 ["Arch", "Comparison", "AUROC (Arm 1)", "AUROC (Arm 0)", "Total ΔAUROC (95% CI)", "Hem/Cyst Cond Δ (95% CI)", "Other Cond Δ (95% CI)", "Conditional Diff (95% CI)"],
                 rows_s3a, font_size=8.0, min_rows=14,
                 footnote="Auxiliary internal OOF AUROCs: 2.5D AD = 0.8965, 2.5D PreAV = 0.8803, 2.5D Geom-Mask = 0.6657, 2.5D LateFusion = 0.8819; 3D LateFusion = 0.8633.")

    df_xa = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_2_cross_architecture_diff.csv"))
    rows_s3b = [[r.iloc[0], f4(r.iloc[1]), f4(r.iloc[2]), fci(r.iloc[3], r.iloc[4], r.iloc[5], True)] for _, r in df_xa.iterrows()]
    add_bw_table(doc, "Table S3B. Direct Cross-Architecture Differences (2.5D − 3D) on LLD-MMRI",
                 ["Comparison", "2.5D ΔAUROC", "3D ΔAUROC", "2.5D − 3D Difference (95% CI)"], rows_s3b, font_size=8.0, min_rows=5)

    # Table S4A & S4B
    df_pc = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_2_per_class_decomp.csv"))
    df_pc_sub = df_pc[df_pc["comparison"].isin(["AV-A", "AVD-A", "AVD-AV"])]
    rows_s4a = [[r["arch"], r["comparison"], r["non_hcc_class"].replace("_", " ").title(), f"{r['pair_weight']:.4f}",
                 fci(r["cond_delta"], r["cond_delta_lo"], r["cond_delta_hi"], True),
                 fci(r["weighted_contrib"], r["contrib_lo"], r["contrib_hi"], True)]
                for _, r in df_pc_sub.iterrows()]
    add_bw_table(doc, "Table S4A. Per-Class (6 Non-HCC Categories) Conditional Gains and Exact Additive Contributions",
                 ["Arch", "Comparison", "Non-HCC Class", "Pair Weight", "Conditional ΔAUROC (95% CI)", "Weighted Contribution (95% CI)"],
                 rows_s4a, font_size=8.0, min_rows=36)

    rows_s4b = [[r["arch"], r["comparison"], fci(r["C_easy"], r["C_easy_lo"], r["C_easy_hi"], True),
                 fci(r["C_other"], r["C_other_lo"], r["C_other_hi"], True),
                 fci(r["D_weighted"], r["D_weighted_lo"], r["D_weighted_hi"], True),
                 fci(r["D_conditional"], r["D_cond_lo"], r["D_cond_hi"], True)]
                for _, r in df_c[df_c["comparison"].isin(["V-A", "AV-A", "AV-V", "AVD-AV", "AVD-A"])].iterrows()]
    add_bw_table(doc, "Table S4B. Weighted Contribution Difference (D) vs Conditional Gain Difference",
                 ["Arch", "Comparison", "Hem/Cyst Weighted C (95% CI)", "Other Weighted C (95% CI)", "Weighted D (95% CI)", "Conditional Diff (95% CI)"],
                 rows_s4b, font_size=8.0, min_rows=10,
                 footnote="Leave-one-class-out sensitivity for 2.5D AV−A: only excluding hepatic cyst caused remaining overall ΔAUROC 95% CI to include zero (+0.0231 [−0.0071, +0.0545]).")

    # Table S5A/B/C
    df_st = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_10_casemix_standardization.csv"))
    rows_s5a = [[r["arch"], r["comparison"], f"{r['w_easy']*100:.1f}%", fci(r["delta_auroc_w"], r["ci95_lo"], r["ci95_hi"], True)]
                for _, r in df_st.iterrows()]
    add_bw_table(doc, "Table S5A. Continuous Case-Mix Standardization Grid Across Hemangioma/Cyst Share w (0%–100%)",
                 ["Arch", "Comparison", "Hemangioma/Cyst Share w", "Standardized ΔAUROC(w) (95% CI)"], rows_s5a, font_size=8.0, min_rows=32)

    df_rc = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_3_hcc_reclassification.csv"))
    rows_s5b = [[r["arch"], r["comparison"], str(int(r["HCC_FN_to_TP"])), str(int(r["HCC_TP_to_FN"])),
                 f"{int(r['HCC_net_gain']):+d}", f"{r['delta_sensitivity']*100:+.1f} pp [{r['ci95_lo']*100:+.1f}, {r['ci95_hi']*100:+.1f}]"]
                for _, r in df_rc.iterrows()]
    add_bw_table(doc, "Table S5B. Locked 90.03% Specificity Operating-Point HCC Reclassification on LLD-MMRI (n = 157 HCC)",
                 ["Arch", "Comparison", "FN → TP", "TP → FN", "Net HCC Gain", "ΔSensitivity (95% CI)"], rows_s5b, font_size=8.0, min_rows=10)

    df_cf = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_3_crossfitted_operating_point.csv"))
    rows_s5c = [[r["model_id"].replace("_", " "), f"{r['locked_oof_sens']*100:.1f}%", "90.03% (307/341)",
                 f"{r['crossfit_sens']*100:.1f}% [{r['crossfit_sens_ci95_lo']*100:.1f}%, {r['crossfit_sens_ci95_hi']*100:.1f}%]",
                 f"{r['crossfit_spec']*100:.1f}% [{r['crossfit_spec_ci95_lo']*100:.1f}%, {r['crossfit_spec_ci95_hi']*100:.1f}%]",
                 f"{int(r['cf_TP'])}/{int(r['cf_FN'])}/{int(r['cf_FP'])}/{int(r['cf_TN'])}"]
                for _, r in df_cf.iterrows()]
    add_bw_table(doc, "Table S5C. Locked OOF vs Nested Cross-Fitted Operating Points on LLD-MMRI",
                 ["Model", "Locked Sens", "Locked Spec (Actual)", "Cross-Fit Sens (95% CI)", "Cross-Fit Spec (95% CI)", "Cross-Fit TP/FN/FP/TN"],
                 rows_s5c, font_size=8.0, min_rows=10)

    # Table S6A/B/C/D
    subset_name_map = {
        "1_Full_97_vs_43": "Full Cohort (97 vs 43)",
        "2_Excl_LR4_97_vs_24": "Excluding LR-4 Controls (97 vs 24)",
        "3_LR2_Only_97_vs_5": "LR-2 Controls Only (97 vs 5)",
        "4_Biopsy_37_vs_All_43": "Biopsy-Proven HCC vs All Controls (37 vs 43)",
        "5_Biopsy_37_vs_LR23_24": "Biopsy-Proven HCC vs LR-2/3 Controls (37 vs 24)",
        "6_Excl_TIV_94_vs_43": "Excluding All TIV Lesions (92 vs 43)",
    }
    df_ref = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_8A_reference_standard_subsets.csv"))
    df_ref_abs = df_ref[~df_ref["model"].str.contains("-", na=False)].copy()
    df_ref_del = df_ref[df_ref["model"].str.contains("-", na=False)].copy()

    rows_s6a = [[subset_name_map.get(r["subset"], r["subset"].replace("_", " ")),
                 f"{int(r['n_hcc'])} / {int(r['n_ctrl'])}", r["model"].replace("_", " "), f4(r["auroc"]),
                 f"{r['sens_at_locked_thr']*100:.1f}%", f"{r['spec_at_locked_thr']*100:.1f}%"]
                for _, r in df_ref_abs.iterrows()]
    add_bw_table(doc, "Table S6A. OpenSwissHCC Reference-Standard Sensitivity Subsets: Absolute AUROC and Locked-Threshold Performance",
                 ["Reference-Standard Subset", "HCC / Control", "Model", "AUROC", "Locked Sens", "Locked Spec"],
                 rows_s6a, font_size=8.0, min_rows=48,
                 footnote="Excluding all TIV lesions removes 3 imaging-group TIV and 2 biopsy-group TIV lesions (92 HCC vs 43 controls).")

    rows_s6b = [[subset_name_map.get(r["subset"], r["subset"].replace("_", " ")),
                 f"{int(r['n_hcc'])} / {int(r['n_ctrl'])}", r["model"].replace("_", " "), f"{float(r['auroc']):+.4f}"]
                for _, r in df_ref_del.iterrows()]
    add_bw_table(doc, "Table S6B. OpenSwissHCC Reference-Standard Sensitivity Subsets: Paired Phase ΔAUROC",
                 ["Reference-Standard Subset", "HCC / Control", "Paired Comparison", "Paired ΔAUROC"], rows_s6b, font_size=8.0, min_rows=20)

    df_lr4 = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_8B_lr4_exact_combinatorial_envelope.csv"))
    rows_s6c = [[met.replace("AUROC_", "").replace("_", " "), f4(g["min"].min()), f4(g["median"].min()), f4(g["median"].max()), f4(g["max"].max())]
                for met, g in df_lr4.groupby("metric")]
    add_bw_table(doc, "Table S6C. Exact 2^19 = 524,288 LR-4 Relabeling Combinatorial Range Across k = 0–19",
                 ["Metric", "Global Min", "Min Median (over k)", "Max Median (over k)", "Global Max"], rows_s6c, font_size=8.0, min_rows=10)

    df_dd = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_9_internal_vs_external_ddAUROC.csv"))
    rows_s6d = [[str(r.iloc[0]), str(r.iloc[1]), f4(r.iloc[2]), f4(r.iloc[3]), fci(r.iloc[4], r.iloc[5], r.iloc[6], True)]
                for _, r in df_dd.iterrows()]
    add_bw_table(doc, "Table S6D. Direct Internal-to-External Phase Gain Differences (ΔΔAUROC = External Δ − Internal Δ)",
                 ["Arch", "Comparison", "Internal Δ", "External Δ", "ΔΔAUROC (95% CI)"], rows_s6d, font_size=8.0, min_rows=8)

    # Table S7A (Clean title & brief neutral footnote) & S7B
    df_s7a = pd.read_csv(os.path.join(AUDIT_V22, "S7A_checked.csv"))
    cond_map = {"P0_orig": "Baseline (P0)", "P1_elastix": "Registered (P1)"}
    rows_s7a = [[cond_map.get(r["condition"], str(r["condition"])), str(r["model_id"]).replace("_", " "),
                 f4(r["ens15_auroc"]), f4(r["fold3_auroc_mean"]),
                 f4(r["fold3_auroc_sd"]), f"{float(r['auroc_diff_15_minus_3mean']):+.4f}"]
                for _, r in df_s7a.iterrows()]
    add_bw_table(doc, "Table S7A. Ensemble-Size Comparison: 3-Model Single-Fold Mean vs 15-Model Ensemble (P0 and P1)",
                 ["Pipeline", "Model", "15-Model AUROC", "3-Model Mean AUROC", "3-Model SD", "15-Model − 3-Model Mean"],
                 rows_s7a, font_size=8.0, min_rows=22,
                 footnote="Computed from uniform post-lock re-inference under P0 and P1 to compare 3-model single-fold and 15-model ensemble outputs.")

    df_wb = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_4_external_within_between_decomp.csv"))
    rows_s7b = [[r["model"].replace("p_", "").replace("_", " "),
                 fci(r["auc_total"], r["auc_total_lo"], r["auc_total_hi"]),
                 fci(r["auc_within_pairwt"], r["auc_within_pairwt_lo"], r["auc_within_pairwt_hi"]),
                 fci(r["auc_within_pteq"], r["auc_within_pteq_lo"], r["auc_within_pteq_hi"]),
                 fci(r["auc_between_coexist"], r["auc_between_coexist_lo"], r["auc_between_coexist_hi"]),
                 fci(r["auc_between_hcconly"], r["auc_between_hcconly_lo"], r["auc_between_hcconly_hi"])]
                for _, r in df_wb.iterrows()]
    add_bw_table(doc, "Table S7B. Within-Liver vs Cross-Patient Ranking Decomposition on OpenSwissHCC (4,171 Total; 4,105 Cross-Patient Pairs)",
                 ["Model", "Total (4,171)", "Within Pair-Wt (66)", "Within Pt-Eq (27 pts)", "Coexist Cross (1,697)", "HCC-Only Cross (2,408)"],
                 rows_s7b, font_size=8.0, min_rows=8)

    # Table S8A (Clean human-readable names; exclude unverified 0.7740 dmax row) & S8B (ALL 6 matched models with FULL 95% CIs!)
    df_gm = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_7_geom_mask_decomp.csv"))
    bm_map = {
        "ZeroTrain_lbl_V_avail": "Portal venous mask presence (binary indicator)",
        "ZeroTrain_lbl_D_avail": "Delayed-phase mask presence (binary indicator)",
        "ZeroTrain_log1p_vol_mm3": "Log lesion volume (mask-derived)",
        "2.5D_Geom-Mask": "2.5D Geom-Mask neural network",
        "2.5D_Geom-Mask_P1": "2.5D Geom-Mask neural network (P1)",
    }
    sub_map = {"All_140": "All lesions", "Complete_AV_115": "A/V mask-complete", "Complete_AVD_103": "A/V/D mask-complete"}
    rows_s8a = []
    for _, r in df_gm.iterrows():
        if "dmax" in str(r["benchmark"]).lower():
            continue  # drop unverified 0.7740 dmax baseline row
        rows_s8a.append([sub_map.get(str(r["subset"]), str(r["subset"]).replace("_", " ")),
                         str(int(r["n_lesions"])),
                         bm_map.get(str(r["benchmark"]), str(r["benchmark"]).replace("_", " ")),
                         f4(r["external_auroc"])])
    add_bw_table(doc, "Table S8A. Mask-Availability Benchmarks and Binary Geom-Mask Model Performance on OpenSwissHCC",
                 ["Subset", "Lesions", "Mask Feature / Model", "OpenSwissHCC External AUROC"],
                 rows_s8a, font_size=8.0, min_rows=8)

    df_sz = pd.read_csv(os.path.join(V2_EVID, "s6_size_stratified_auroc.csv"))
    df_sz_fix = pd.read_csv(os.path.join(AUDIT_V22, "S8B_Swiss_0_lt_dmax_lt_20_recheck.csv"))
    bin_map = {"<20mm": "<20 mm", "20-40mm": "20–40 mm", "40-60mm": "40–60 mm", ">=60mm": "≥60 mm",
               "Common_10-60mm": "Common range (10–60 mm)"}
    coh_map = {"LLD_Internal": "LLD-MMRI Internal (pooled OOF)", "Swiss_External": "OpenSwissHCC External"}
    rows_s8b = []
    for _, r in df_sz.iterrows():
        if r["cohort"] == "Swiss_External" and r["size_bin"] == "<20mm":
            continue
        if pd.isna(r["auroc"]):
            auc_str = "NE (zero controls)"
        elif pd.isna(r["ci95_lo"]) or pd.isna(r["ci95_hi"]):
            auc_str = f"{float(r['auroc']):.4f} (CI NE)"
        else:
            auc_str = fci(r["auroc"], r["ci95_lo"], r["ci95_hi"])
        rows_s8b.append([coh_map.get(r["cohort"], r["cohort"]), bin_map.get(r["size_bin"], r["size_bin"]),
                         r["model"].replace("_", " "), f"{int(r['n_pos'])} / {int(r['n_neg'])} ({int(r['n_pat'])} pts)", auc_str])
    for _, r in df_sz_fix.iterrows():
        rows_s8b.append(["OpenSwissHCC External", "<20 mm (valid diameter)", r["Model"].replace("_", " "),
                         f"{int(r['n_HCC'])} / {int(r['n_controls'])} ({int(r['n_patients'])} pts)",
                         fci(r["AUROC"], r["patient_cluster_percentile_2.5"], r["patient_cluster_percentile_97.5"])])
    matched_39 = [
        ("Max Diameter Baseline", "0.5792 [0.4421, 0.7123]"),
        ("2.5D AV",               "0.3767 [0.2624, 0.4977]"),
        ("2.5D AVD",              "0.4326 [0.3065, 0.5501]"),
        ("3D V",                  "0.5043 [0.3622, 0.6383]"),
        ("3D AV",                 "0.4050 [0.2739, 0.5471]"),
        ("3D AVD",                "0.4464 [0.3198, 0.5751]"),
    ]
    for m_lbl, m_val in matched_39:
        rows_s8b.append(["OpenSwissHCC External", "1:1 Size-Matched (39 pairs)", m_lbl, "39 / 39 (42 pts)", m_val])
    add_bw_table(doc, "Table S8B. Lesion-Size Stratified, Common-Range, and 1:1 Size-Matched Sensitivity Analysis",
                 ["Cohort", "Size Stratum", "Model", "HCC / Non-HCC (Patients)", "AUROC (95% CI)"],
                 rows_s8b, font_size=8.0, min_rows=40,
                 footnote="Internal LLD-MMRI size strata report pooled OOF AUROC (distinct from primary fold-weighted AUROC). OpenSwissHCC <20 mm excludes 3 controls lacking measurable diameter (51 HCC vs 37 controls; n = 88 lesions / 47 patients). 1:1 size-matched analysis evaluated 39 matched HCC–control pairs across 42 patients.")

    # Table S9A & S9B (Clean title: no 'Official' or 'Anchored to')
    df_s21 = pd.read_csv(os.path.join(BASE_SUPP, r"phase2_preproc\table_2_1_swiss_spatial_qc.csv"))
    paired115 = df_s21.dropna(subset=["shift_AV_pre_mm", "shift_AV_post_mm"])
    hit_all = df_s21["hit_25d_V_unified"].dropna()
    hit_115 = paired115["hit_25d_V_unified"].dropna()
    vc_all  = df_s21["vol_cov_3d_V"].dropna()
    rows_s9a = [
        ["A–V Centroid Shift, Pre-Registration P0 (paired n = 115)", f"{paired115['shift_AV_pre_mm'].median():.3f} mm",
         f"IQR {paired115['shift_AV_pre_mm'].quantile(0.25):.3f}–{paired115['shift_AV_pre_mm'].quantile(0.75):.3f} mm"],
        ["A–V Centroid Shift, Elastix Registered P1 (paired n = 115)", f"{paired115['shift_AV_post_mm'].median():.3f} mm",
         f"IQR {paired115['shift_AV_post_mm'].quantile(0.25):.3f}–{paired115['shift_AV_post_mm'].quantile(0.75):.3f} mm"],
        ["2.5D Unified-Center Max-Slice Hit Proportion (evaluable n = 117)", f"{int(hit_all.sum())}/{len(hit_all)} ({hit_all.mean()*100:.1f}%)",
         f"Paired n = 115: {int(hit_115.sum())}/{len(hit_115)} ({hit_115.mean()*100:.1f}%)"],
        ["3D Unified-Center V-Lesion Volume Coverage (evaluable n = 117)", f"Median {vc_all.median()*100:.1f}%",
         f"IQR {vc_all.quantile(0.25)*100:.1f}%–{vc_all.quantile(0.75)*100:.1f}%"],
    ]
    add_bw_table(doc, "Table S9A. OpenSwissHCC Inter-Phase Spatial Alignment Quality Control (Paired n = 115 and Evaluable n = 117)",
                 ["Spatial Metric", "Summary Estimate", "IQR / Paired Sub-Estimate"], rows_s9a, font_size=8.0, min_rows=4)

    df_s9b = pd.read_csv(os.path.join(AUDIT_DIR, "S9B_P0_audit.csv"))
    rows_s9b = [[f"{int(r['病灶数'])} ({int(r['患者数'])} pts / {int(r['对照来源患者数'])} ctrl pts)",
                 str(r["模型或比较"]).replace("_", " "), f4(r["Gate3归档P0"]), f4(r["P1"]),
                 fci(r["以Gate3为基线的P1减P0"], r["配对95%CI下限"], r["配对95%CI上限"], True)]
                for _, r in df_s9b.iterrows()]
    add_bw_table(doc, "Table S9B. Full 2.5D and 3D Spatial Preprocessing Comparison (P0 vs P1)",
                 ["Cohort (Patients / Control Patients)", "Model or Interaction", "Baseline P0", "Registered P1", "Paired P1 − P0 (95% CI)"],
                 rows_s9b, font_size=8.0, min_rows=39,
                 footnote="P0 and P1 evaluated identical frozen models; P1 combines Elastix registration and unified lesion-center cropping. In A/V mask-complete 115 lesions (16 control patients), AVD evaluation extends beyond lesions with all three masks and is exploratory.")

    # Table S10
    df_ab = pd.read_csv(os.path.join(BASE_SUPP, r"phase3_casemix_retrain\table_3_1_casemix_ablation_summary.csv"))
    rows_s10 = [
        ["T0 (Frozen 7-class baseline, n=498)", "A / V / AV", "0.8440 / 0.8635 / 0.8787", "0.8542 / 0.8528 / 0.8714", "0.4260 / 0.5042 / 0.4229"],
    ]
    for reg, lbl in [("T1", "T1 (Binary All 498, 3 seeds)"), ("T2", "T2 (Binary No Hem/Cyst 366, 3 seeds)")]:
        sub = df_ab[df_ab["regime"] == reg]
        a498 = " / ".join(f"{sub[sub['arm']==a]['int_all498_auroc'].iloc[0]:.4f}" for a in ["A", "V", "AV"])
        a366 = " / ".join(f"{sub[sub['arm']==a]['int_nonEasy366_auroc'].iloc[0]:.4f}" for a in ["A", "V", "AV"])
        ae14 = " / ".join(f"{sub[sub['arm']==a]['ext_swiss140_auroc'].iloc[0]:.4f}" for a in ["A", "V", "AV"])
        rows_s10.append([lbl, "A / V / AV", a498, a366, ae14])
    sub3 = df_ab[df_ab["regime"] == "T3"]
    for a in ["A", "V", "AV"]:
        ga = sub3[sub3["arm"] == a]
        rows_s10.append(["T3 (Binary Matched 366, 3 draws mean ± SD)", a,
                         f"{ga['int_all498_auroc'].mean():.4f} ± {ga['int_all498_auroc'].std(ddof=1):.4f}",
                         f"{ga['int_nonEasy366_auroc'].mean():.4f} ± {ga['int_nonEasy366_auroc'].std(ddof=1):.4f}",
                         f"{ga['ext_swiss140_auroc'].mean():.4f} ± {ga['ext_swiss140_auroc'].std(ddof=1):.4f}"])
    add_bw_table(doc, "Table S10. Training Case-Mix and Task-Dimensionality Retraining Ablation (T0–T3, 3 Seeds Each)",
                 ["Regime", "Arm(s)", "Internal All 498", "Internal Non-Hem/Cyst 366", "External OpenSwissHCC 140"],
                 rows_s10, font_size=8.0, min_rows=6)

    # Table S11A-1 & S11A-2 (No explanatory footnote in S11A-2)
    df_h3s = pd.read_csv(os.path.join(STAGE3B, "stage3b_h3_summary.csv")).sort_values(
        ["subgroup", "dose_mult", "model_id"], ascending=[False, False, True]
    )
    sg_map = {"APHE+_washout+": "APHE+ W+ (n=66)", "APHE+_washout-": "APHE+ W− (n=17)", "all_editable_hcc": "All Editable (n=86)"}
    rows_s11a1 = [[r["model_id"].replace("_", " "), f"{r['dose_mult']:.2f}σ", sg_map.get(r["subgroup"], r["subgroup"]),
                   f"{r['p_dAp_lt_0']*100:.1f}%", f"{r['p_dAm_gt_0']*100:.1f}%",
                   fci(r["r_net_mean"], r["r_net_ci95_lo"], r["r_net_ci95_hi"], True),
                   f"{r['BSR']:.2f}", f"{r['GSR']:.2f}"]
                  for _, r in df_h3s.iterrows()]
    add_bw_table(doc, "Table S11A-1. Portal Venous Counterfactual Direction Rates, Net Response, and Sensitivity Ratios Across Subgroups and Doses",
                 ["Model", "Dose", "Subgroup", "A+ (Δz<0)", "A− (Δz>0)", "Net r(net) Mean (95% CI)", "BSR", "GSR"],
                 rows_s11a1, font_size=8.0, min_rows=30)

    df_h3c = pd.read_csv(os.path.join(STAGE3B, "stage3b_h3_six_arm_cases.csv"))
    c66 = df_h3c[(df_h3c["dose_mult"] == 0.5) & (df_h3c["aphe_code"] == "APHE+") & (df_h3c["venous_washout_code"] == "washout+")]
    rows_s11a2 = []
    for mid in ["2.5D_AV", "2.5D_AVD", "2.5D_V", "3D_AV", "3D_AVD"]:
        g = c66[c66["model_id"] == mid]
        rows_s11a2.append([
            mid.replace("_", " "),
            f"{g['dA_plus'].mean():+.4f}", f"{g['dT'].mean():+.4f}",
            f"{g['dA_plus'].abs().median():.4f}", f"{g['dA_minus'].abs().median():.4f}",
            f"{g['dT'].abs().median():.4f}", f"{g['dB_plus'].abs().median():.4f}",
            f"{g['dC'].abs().median():.4f}", f"{g['dE'].abs().median():.4f}",
        ])
    add_bw_table(doc, "Table S11A-2. Independent Six-Arm Portal Venous Perturbation Responses on Core APHE+ W+ HCC (n = 66, Dose 0.5σ)",
                 ["Model", "Mean Δz(A+)", "Mean Δz(T)", "Med |A+|", "Med |A−|", "Med |T|", "Med |B+|", "Med |C|", "Med |E|"],
                 rows_s11a2, font_size=8.0, min_rows=5)

    # Table S11B
    df_w = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_5_washout_specificity_Wpos_vs_Wneg.csv"))
    rows_s11b = [[r["model_id"].replace("_", " "), f"{r['Wpos_p_aplus_neg']*100:.1f}%", f"{r['Wneg_p_aplus_neg']*100:.1f}%",
                  f"{r['diff_p_aplus_neg']*100:+.1f} pp [{r['diff_p_aplus_neg_lo']*100:+.1f}, {r['diff_p_aplus_neg_hi']*100:+.1f}]",
                  f"{r['Wpos_p_aminus_pos']*100:.1f}%", f"{r['Wneg_p_aminus_pos']*100:.1f}%"]
                 for _, r in df_w.iterrows()]
    add_bw_table(doc, "Table S11B. Direct Counterfactual Response Comparison: W+ (n = 66) vs W− (n = 17) Editable APHE+ HCC",
                 ["Model", "W+ A+ (Δz<0)", "W− A+ (Δz<0)", "W+ − W− A+ Diff (95% CI)", "W+ A− (Δz>0)", "W− A− (Δz>0)"],
                 rows_s11b, font_size=8.0, min_rows=5,
                 footnote="Natural MRI enhancement (n = 70 W+ vs n = 17 W−): median W(proxy) = 0.1718 vs 0.1246; median 2.5D AV HCC probability = 0.2758 vs 0.2856; 3D AV = 0.4890 vs 0.5882.")

    # Table S11C (Clean, concise, neutral — no 'unified rerun pipeline' or 'reflects numerical sensitivity')
    df_s11d = pd.read_csv(os.path.join(AUDIT_DIR, "S11_direction_audit.csv"))
    rows_s11c = [[str(r["模型"]).replace("_", " "), r["方向"], str(int(r["分母"])),
                  f"{int(r['Gate3符合预期'])}/66 ({r['Gate3符合预期']/66*100:.1f}%)",
                  f"{int(r['重跑原剂量符合预期'])}/66 ({r['重跑原剂量符合预期']/66*100:.1f}%)",
                  f"{int(r['等L2符合预期'])}/66 ({r['等L2符合预期']/66*100:.1f}%)",
                  f"{int(r['Gate3与重跑原剂量分类不同'])}/66 ({int(r['符合变不符合'])}→opp, {int(r['不符合变符合'])}→exp)"]
                 for _, r in df_s11d.iterrows()]
    add_bw_table(doc, "Table S11C. 3D Equal-L2 Perturbation Asymmetry (n = 66) and Lesion-Level Comparison with Primary Analysis",
                 ["Model", "Arm", "n", "Primary Analysis", "Supplemental Unmatched", "Supplemental Equal-L2", "Lesion Discordance (Primary vs Unmatched)"],
                 rows_s11c, font_size=8.0, min_rows=4,
                 footnote="Median common L2 target = 3.1331 (n = 66); pre-match L2 norms agreed within maximum relative difference 1.1 × 10⁻⁶. For 3D AVD, paired (A+ − A−) direction-rate difference was +33.3 pp [+16.1, +48.5] unmatched vs +39.4 pp [+23.6, +53.6] equal-L2 (difference +6.1 pp [−1.5, +15.9]).")

    # Table S11D (Clean title: no 'True' or 'repaired')
    df_f25 = pd.read_csv(os.path.join(V2_EVID, "s11_local_vs_global_fairness.csv"))
    df_f25 = df_f25[df_f25["model"].isin(["2.5D_AV", "2.5D_AVD"])]
    df_f3d = pd.read_csv(os.path.join(PG_ROOT, "s11_3d_trueliver_summary.csv"))
    track_map = {
        "E_EqAmp": "Global Equal-Amplitude (E)",
        "E_EqEnergy": "Global Equal-L2 Energy",
        "E_EqVol_Liver": "Equal-Volume Non-Lesion Liver",
        "E_EqVol_Extra": "Equal-Volume Extra-Hepatic",
    }
    rows_s11d = []
    for df_part in [df_f25, df_f3d]:
        for _, r in df_part.iterrows():
            rows_s11d.append([r["model"].replace("_", " "), track_map.get(r["control_track"], r["control_track"]),
                              f"{int(r['n_lesions'])} ({int(r['n_patients'])} pts)",
                              f4(r["med_abs_A_plus"]), f4(r["med_abs_ctrl"]),
                              fci(r["ratio_ctrl_over_A"], r["ci95_lo"], r["ci95_hi"])])
    add_bw_table(doc, "Table S11D. Energy-Matched Global and Equal-Volume Regional Controls (Whole-Liver Masks, n = 86 Editable HCC)",
                 ["Model", "Control Track", "Lesions (Patients)", "Median |A+|", "Median |Control|", "Ratio |Control|/|A+| (95% CI)"],
                 rows_s11d, font_size=8.0, min_rows=16,
                 footnote="Non-lesion liver parenchyma regions were sampled from whole-liver segmentation masks outside the target lesion.")

    # Table S12A/B/C (Exact Gadovist complete-D note & patient-level vs lesion-level distinction)
    df_waw = pd.read_csv(os.path.join(PG_ROOT, "v21_waw_sensitivity.csv"))
    rows_s12a = []
    for _, r in df_waw.iterrows():
        is_diff = pd.isna(r["threshold"]) or ("minus" in str(r["model"]).lower()) or ("-" in str(r["model"]))
        unit = " pp" if is_diff else "%"
        sign = "+" if is_diff else ""
        s_lbl = str(r["set"]).replace("all_R2", "WAW-TACE-2 All (R2)*").replace("complete_D_R2", "WAW-TACE-2 Complete D (R2)").replace("_", " ")
        rows_s12a.append([s_lbl, str(r["model"]).replace("_", " "), f"{int(r['lesions'])} ({int(r['patients'])} pts)",
                          f"{r['threshold']:.4f}" if pd.notna(r["threshold"]) else "Paired Diff",
                          f"{r['estimate']*100:{sign}.1f}{unit} [{r['audit_lo']*100:{sign}.1f}, {r['audit_hi']*100:{sign}.1f}]"])
    df_aud = pd.read_csv(os.path.join(PG_ROOT, "v2_audit_sensitivity.csv"))
    for _, r in df_aud[(df_aud["cohort"] == "LiverHccSeg") & (df_aud["rater"] == "rater1")].iterrows():
        rows_s12a.append(["LiverHccSeg (R1)", r["model"].replace("_", " "), f"{int(r['lesions'])} ({int(r['patients'])} pts)",
                          f"{r['gate3_threshold']:.4f}", f"{int(r['hits'])}/{int(r['lesions'])} ({r['sensitivity']*100:.1f}%)"])
    add_bw_table(doc, "Table S12A. Supportive External Cohorts: Per-Model Locked-Threshold Sensitivity (WAW-TACE-2 and LiverHccSeg)",
                 ["Cohort / Subset", "Model / Comparison", "Lesions (Patients)", "Locked Threshold", "Sensitivity / Paired Diff (95% CI)"],
                 rows_s12a, font_size=8.0, min_rows=20,
                 footnote="*WAW-TACE-2 All (n = 307) AVD rows include 5 lesions with zero-filled missing delayed phase as sensitivity; primary AVD vs AV paired comparison uses the complete delayed-phase subset (n = 302 / 191 pts). WAW-TACE-2 enrolled HCC patients at the patient level without non-HCC controls; LiverHccSeg comprises consensus HCC lesions without non-HCC controls.")

    waw_strata = df_aud[(df_aud["cohort"] == "WAW") & (df_aud["stratum"].isin([
        "Contrast_Gadovist", "Contrast_MultiHance", "Contrast_Primovist", "Field_1.5T", "Field_3.0T",
        "Size_<20mm", "Size_20-30mm", "Size_30-50mm", "Size_>=50mm"
    ])) & (df_aud["model"].isin(["2.5D_AV", "2.5D_AVD", "3D_AV", "3D_AVD"]))]
    rows_s12b = [[r["stratum"].replace("_", ": "), r["model"].replace("_", " "),
                  f"{int(r['lesions'])} ({int(r['patients'])} pts)",
                  f"{int(r['hits'])}/{int(r['lesions'])} ({r['sensitivity']*100:.1f}%)",
                  f"[{r['audit_ci_lo']*100:.1f}%, {r['audit_ci_hi']*100:.1f}%]" if pd.notna(r["audit_ci_lo"]) else "NE"]
                 for _, r in waw_strata.iterrows()]
    add_bw_table(doc, "Table S12B. WAW-TACE-2 Acquisition-Parameter (Contrast Agent, Field Strength) and Lesion-Size Stratification",
                 ["Stratum", "Model", "Lesions (Patients)", "Locked-Threshold Sensitivity", "95% CI"],
                 rows_s12b, font_size=8.0, min_rows=24,
                 footnote="All 5 lesions with missing delayed phase occurred in the Gadovist stratum (exploratory sensitivity shown including zero-filled delayed input; restricting Gadovist to complete delayed phase yields 51/153 [33.3%] for 2.5D AVD and 75/153 [49.0%] for 3D AVD).")

    r1 = pd.read_csv(os.path.join(V2_EVID, "wawtace2_zero_shot_preds_R1_25d.csv"))
    r2 = pd.read_csv(os.path.join(V2_EVID, "wawtace2_zero_shot_preds_R2.csv"))
    thr_map = {"2.5D_A": 0.569031, "2.5D_V": 0.591158, "2.5D_AV": 0.596809, "2.5D_AVD": 0.553688,
               "3D_A": 0.427785, "3D_V": 0.409809, "3D_AV": 0.496683, "3D_AVD": 0.418705}
    rows_s12c = []
    for arm in ["2.5D_A", "2.5D_V", "2.5D_AV", "2.5D_AVD"]:
        if arm == "2.5D_AVD":
            rows_s12c.append(["WAW-TACE-2 Complete D (R1 vs R2)", "2.5D AVD", "302 (191 pts)", "0.971", "286/302 (94.7%)", "0.0119"])
            continue
        col = f"p_{arm}"
        m = r1[["patient_id", "lesion_id", col]].merge(r2[["patient_id", "lesion_id", col]], on=["patient_id", "lesion_id"], suffixes=("_1", "_2")).dropna()
        rho = spearman_np(m[f"{col}_1"], m[f"{col}_2"])
        hits = int(np.sum((m[f"{col}_1"] >= thr_map[arm]) == (m[f"{col}_2"] >= thr_map[arm])))
        madp = float(np.median(np.abs(m[f"{col}_1"] - m[f"{col}_2"])))
        rows_s12c.append(["WAW-TACE-2 (R1 vs R2)", arm.replace("_", " "), str(len(m)), f"{rho:.3f}", f"{hits}/{len(m)} ({hits/len(m)*100:.1f}%)", f"{madp:.4f}"])

    lh = pd.read_csv(os.path.join(V2_EVID, "liverhccseg_zero_shot_preds.csv"))
    lh1, lh2 = lh[lh["rater"] == "rater1"], lh[lh["rater"] == "rater2"]
    for arm in ["2.5D_A", "2.5D_V", "2.5D_AV", "2.5D_AVD", "3D_A", "3D_V", "3D_AV", "3D_AVD"]:
        col = f"p_{arm}"
        if col not in lh.columns:
            continue
        m = lh1[["patient_id", "lesion_id", col]].merge(lh2[["patient_id", "lesion_id", col]], on=["patient_id", "lesion_id"], suffixes=("_1", "_2")).dropna()
        rho = spearman_np(m[f"{col}_1"], m[f"{col}_2"])
        hits = int(np.sum((m[f"{col}_1"] >= thr_map[arm]) == (m[f"{col}_2"] >= thr_map[arm])))
        madp = float(np.median(np.abs(m[f"{col}_1"] - m[f"{col}_2"])))
        rows_s12c.append(["LiverHccSeg (R1 vs R2)", arm.replace("_", " "), str(len(m)), f"{rho:.3f}", f"{hits}/{len(m)} ({hits/len(m)*100:.1f}%)", f"{madp:.4f}"])
    add_bw_table(doc, "Table S12C. Per-Model Prediction Consistency Across Dual-Reader Manual Segmentations",
                 ["Cohort", "Model", "Lesions", "Spearman ρ", "Locked-Threshold Agreement", "Median |Δp|"],
                 rows_s12c, font_size=8.0, min_rows=12)

    # =========================================================================
    # SECTION 3: SUPPLEMENTARY FIGURES S1-S3 (Portrait)
    # =========================================================================
    switch_orientation(doc, landscape=False)
    add_h1(doc, "Supplementary Figures S1–S3")

    figs = [
        ("FigureS1_PerClass_Decomposition_300dpi.png",
         "Figure S1. Per-class (6 non-HCC categories) exact weighted AUROC contributions for AV − A (A), AVD − A (B), and AVD − AV (C) across 2.5D ConvNeXt-Tiny and 3D ResNet-18 on LLD-MMRI (n = 498), plotted on a shared horizontal scale."),
        ("FigureS2_LR4_Bounds_And_T0T3_Ablation_300dpi.png",
         "Figure S2. (A) Exact combinatorial range (minimum, median, maximum across all 2^19 = 524,288 relabelings; shaded bands indicate exact combinatorial minimum–maximum ranges) on OpenSwissHCC v2 across integer counts k = 0–19. (B) Controlled 3-seed case-mix retraining ablation (T0–T3) dot plot comparing internal non-hemangioma/cyst lesions (n = 366) and external OpenSwissHCC (n = 140), with open markers denoting T3's three random draws."),
        ("FigureS3_Spatial_QC_And_Supportive_Cohorts_300dpi.png",
         "Figure S3. (A) Paired arterial–portal venous lesion centroid shift on the exact paired n = 115 lesions before (P0, median 3.56 mm) and after Elastix registration (P1, median 2.56 mm). (B) Model prediction consistency across dual-reader manual segmentations (2.5D AV predicted HCC probabilities) in WAW-TACE-2 (n = 307) and LiverHccSeg (n = 16)."),
    ]
    for fname, cap in figs:
        fpath = os.path.join(OUT_PNG, fname)
        assert os.path.exists(fpath), f"Missing figure: {fpath}"
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(fpath, width=Inches(6.8))
        add_para(doc, cap, space_after=14, font_size=8.5, italic=True)

    doc.save(OUT_DOCX)
    print(f"[OK] ALL ASSERTIONS PASSED! Saved Submission-Ready ESM v2.4 DOCX: {OUT_DOCX} ({os.path.getsize(OUT_DOCX)//1024} KB)")


if __name__ == "__main__":
    build_esm()
