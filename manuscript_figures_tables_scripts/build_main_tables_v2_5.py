import os
import re
import numpy as np
import pandas as pd
import docx
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

BASE_SUPP = r"D:\codex\mrihcc\Liver_MRI_HCC_Audit\10_postlock_v1_supplement"
STAGE3B   = r"D:\codex\mrihcc\stage3b_final_results"
AUDIT_DIR = r"D:\codex\pg\hcc_review_1218"
OUT_DOCX  = r"D:\codex\mrihcc\manuscript_drafts\v2_submission_pack\Main_Tables_1_to_4_v2.5.docx"

# ==================== FORMATTING HELPERS ====================
def set_run(run, size_pt=8.5, bold=False, italic=False, color=RGBColor(0, 0, 0)):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:eastAsia"), "宋体")

def add_rich_runs(p, text, size_pt=8.5, bold=False, italic=False, color=RGBColor(0, 0, 0)):
    """Render _{sub} and ^{sup} as native Word subscripts/superscripts."""
    tokens = re.split(r"(_\{[^}]+\}|\^\{[^}]+\})", str(text))
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("_{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            set_run(r, size_pt=size_pt, bold=bold, italic=italic, color=color)
            r.font.subscript = True
        elif tok.startswith("^{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            set_run(r, size_pt=size_pt, bold=bold, italic=italic, color=color)
            r.font.superscript = True
        else:
            r = p.add_run(tok)
            set_run(r, size_pt=size_pt, bold=bold, italic=italic, color=color)

def add_footer_page_num(section):
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)

def configure_section(section, landscape=False, tight_v=False):
    if landscape:
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width = Cm(29.7)
        section.page_height = Cm(21.0)
        section.top_margin = Cm(1.25 if tight_v else 1.7)
        section.bottom_margin = Cm(1.25 if tight_v else 1.7)
        section.left_margin = Cm(1.6)
        section.right_margin = Cm(1.6)
    else:
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)
    add_footer_page_num(section)

def add_table_title(doc, title_text, space_after=3):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = True
    add_rich_runs(p, title_text, size_pt=10.0, bold=True)
    return p

def add_footnote(doc, text, size_pt=7.8, space_before=3):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.12
    add_rich_runs(p, text, size_pt=size_pt, color=RGBColor(40, 40, 40))
    return p

def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=40, bottom=40, left=65, right=65):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)

def set_table_borders_three_line(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

def set_row_bottom_border(row, sz="6", color="000000"):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = tcPr.find(qn("w:tcBorders"))
        if tcBorders is None:
            tcBorders = OxmlElement("w:tcBorders")
            tcPr.append(tcBorders)
        bottom = parse_xml(f'<w:bottom {nsdecls("w")} w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>')
        tcBorders.append(bottom)

def set_row_top_border(row, sz="4", color="888888"):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = tcPr.find(qn("w:tcBorders"))
        if tcBorders is None:
            tcBorders = OxmlElement("w:tcBorders")
            tcPr.append(tcBorders)
        top = parse_xml(f'<w:top {nsdecls("w")} w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>')
        tcBorders.append(top)

def set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

def set_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))

def build_styled_table(doc, headers, rows, col_widths_cm=None, align_left_cols=(0,), font_pt=8.2, pad_v=36):
    ncols = len(headers)
    table = doc.add_table(rows=1, cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders_three_line(table)

    hdr_row = table.rows[0]
    set_repeat_header(hdr_row)
    set_cant_split(hdr_row)
    set_row_bottom_border(hdr_row, sz="8", color="000000")
    for ci, h in enumerate(headers):
        cell = hdr_row.cells[ci]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=pad_v + 12, bottom=pad_v + 12, left=65, right=65)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in align_left_cols else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_rich_runs(p, str(h), size_pt=font_pt, bold=True)

    for item in rows:
        row = table.add_row()
        set_cant_split(row)
        if isinstance(item, dict) and "section" in item:
            c0 = row.cells[0]
            for ci in range(1, ncols):
                c0.merge(row.cells[ci])
            set_cell_shading(c0, "EFEFEF")
            set_cell_margins(c0, top=pad_v, bottom=pad_v, left=65, right=65)
            p = c0.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.keep_with_next = True
            add_rich_runs(p, item["section"], size_pt=font_pt, bold=True)
            set_row_bottom_border(row, sz="4", color="BBBBBB")
            continue

        if isinstance(item, dict):
            vals = item["values"]
            is_bold = item.get("bold", False)
            if item.get("top_rule", False):
                set_row_top_border(row, sz="4", color="888888")
        else:
            vals = item
            is_bold = False

        assert len(vals) == ncols, f"Row length {len(vals)} != {ncols}: {vals}"
        for ci, val in enumerate(vals):
            cell = row.cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=pad_v, bottom=pad_v, left=65, right=65)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in align_left_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            s = str(val)
            assert s not in ("nan", "None", "NA"), f"Unexpected missing value: {vals}"
            add_rich_runs(p, s, size_pt=font_pt, bold=is_bold)

    if col_widths_cm:
        for row in table.rows:
            if len(row.cells) == ncols:
                for ci, w in enumerate(col_widths_cm):
                    row.cells[ci].width = Cm(w)
    return table

def fmt_f(x, d=4, signed=False, preserve_nonzero_sign=False):
    val = float(x)
    # Prevent rounding a strictly nonzero near-zero bound (e.g., -0.0000446) to 0.0000
    if preserve_nonzero_sign and val != 0.0 and abs(val) < 0.5 * (10 ** (-d)):
        d_use = d + 1
        while abs(val) < 0.5 * (10 ** (-d_use)) and d_use < 6:
            d_use += 1
        sign = "+" if (signed and val > 0) else ("−" if val < 0 else "")
        return f"{sign}{abs(val):.{d_use}f}"
    if abs(val) < 0.5 * (10 ** (-d)):
        val = 0.0
    if signed:
        sign = "+" if val > 0 else ("−" if val < 0 else "")
        return f"{sign}{abs(val):.{d}f}"
    return f"{val:.{d}f}" if val >= 0 else f"−{abs(val):.{d}f}"

def fmt_ci(val, lo, hi, d=4, signed=False, preserve_nonzero_sign=True):
    return (
        f"{fmt_f(val, d, signed)} "
        f"[{fmt_f(lo, d, signed, preserve_nonzero_sign)}, "
        f"{fmt_f(hi, d, signed, preserve_nonzero_sign)}]"
    )

def fmt_pp(val, lo=None, hi=None, d=1, signed=True):
    if lo is not None and hi is not None:
        return f"{fmt_f(val, d, signed)} [{fmt_f(lo, d, signed)}, {fmt_f(hi, d, signed)}] pp"
    return f"{fmt_f(val, d, signed)} pp"

def fmt_pct(val, d=1):
    return f"{float(val)*100:.{d}f}%"

# ==================== BOOTSTRAP FOR TABLE 4B ====================
def cluster_bootstrap_l2_table4b(df_l2, df_h3c, B=2000, seed=20261208):
    ref_h3 = df_h3c[(df_h3c["model_id"] == "3D_AVD") & (df_h3c["dose_mult"] == 0.5)]
    wpos_keys = ref_h3[(ref_h3["aphe_code"] == "APHE+") & (ref_h3["venous_washout_code"] == "washout+")][["patient_id", "lesion_id"]].drop_duplicates()
    assert len(wpos_keys) == 66, f"Expected 66 APHE+ W+ keys, got {len(wpos_keys)}"
    results = []
    for mid, label in [("3D_V", "3D V"), ("3D_AV", "3D AV"), ("3D_AVD", "3D AVD")]:
        rng = np.random.default_rng(seed)
        sub = df_l2[df_l2["model_id"] == mid].merge(wpos_keys, on=["patient_id", "lesion_id"], how="inner").copy()
        assert len(sub) == 66, f"Expected 66 APHE+ W+ lesions for {mid}, got {len(sub)}"
        ap_pre  = (sub["dlo_A_plus_orig"].values < 0).astype(float)
        am_pre  = (sub["dlo_A_minus_orig"].values > 0).astype(float)
        ap_post = (sub["dlo_A_plus_common"].values < 0).astype(float)
        am_post = (sub["dlo_A_minus_common"].values > 0).astype(float)

        diff_pre_pt  = (ap_pre.mean() - am_pre.mean()) * 100.0
        diff_post_pt = (ap_post.mean() - am_post.mean()) * 100.0
        delta_pt     = diff_post_pt - diff_pre_pt

        pats = sub["patient_id"].unique()
        pat_idx = [np.where(sub["patient_id"].values == p)[0] for p in pats]
        n_pats = len(pats)
        b_pre, b_post, b_del = np.empty(B), np.empty(B), np.empty(B)
        for b in range(B):
            picks = rng.integers(0, n_pats, size=n_pats)
            idx = np.concatenate([pat_idx[i] for i in picks])
            dp = (ap_pre[idx].mean() - am_pre[idx].mean()) * 100.0
            dq = (ap_post[idx].mean() - am_post[idx].mean()) * 100.0
            b_pre[b] = dp
            b_post[b] = dq
            b_del[b] = dq - dp

        results.append({
            "model": label,
            "ap_pre": f"{int(ap_pre.sum())}/66 ({ap_pre.mean()*100:.1f}%)",
            "am_pre": f"{int(am_pre.sum())}/66 ({am_pre.mean()*100:.1f}%)",
            "asym_pre": fmt_pp(diff_pre_pt, np.percentile(b_pre, 2.5), np.percentile(b_pre, 97.5)),
            "ap_post": f"{int(ap_post.sum())}/66 ({ap_post.mean()*100:.1f}%)",
            "am_post": f"{int(am_post.sum())}/66 ({am_post.mean()*100:.1f}%)",
            "asym_post": fmt_pp(diff_post_pt, np.percentile(b_post, 2.5), np.percentile(b_post, 97.5)),
            "change": fmt_pp(delta_pt, np.percentile(b_del, 2.5), np.percentile(b_del, 97.5)),
        })
    return results

# ==================== MAIN BUILDER ====================
def build_all_main_tables():
    df_t11   = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_1_and_1_2_conditional_and_phase_decomp.csv"))
    df_op    = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_3_operating_point_and_pauroc.csv"))
    df_rc    = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_3_hcc_reclassification.csv"))
    df_cf    = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_3_crossfitted_operating_point.csv"))
    df_ext   = pd.read_csv(os.path.join(STAGE3B, "stage3b_external_auroc_strata.csv"))
    df_ext_p = pd.read_csv(os.path.join(STAGE3B, "stage3b_primary_comparisons.csv"))
    df_ref   = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_8A_reference_standard_subsets.csv"))
    df_dd    = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_9_internal_vs_external_ddAUROC.csv"))
    df_s9b   = pd.read_csv(os.path.join(AUDIT_DIR, "S9B_P0_audit.csv"))
    df_h3s   = pd.read_csv(os.path.join(STAGE3B, "stage3b_h3_summary.csv"))
    df_h3c   = pd.read_csv(os.path.join(STAGE3B, "stage3b_h3_six_arm_cases.csv"))
    df_w     = pd.read_csv(os.path.join(BASE_SUPP, r"phase1_stats\table_1_5_washout_specificity_Wpos_vs_Wneg.csv"))
    df_l2    = pd.read_csv(os.path.join(BASE_SUPP, r"phase2_eval\table_2_3_3d_l2_matching_cases.csv"))

    doc = docx.Document()
    configure_section(doc.sections[0], landscape=False)

    # =========================================================================
    # TABLE 1 (Page 1, Portrait)
    # =========================================================================
    add_table_title(doc, "Table 1. Baseline Characteristics, Lesion Composition, and Reference Standards of Primary Study Cohorts")
    t1_headers = ["Characteristic", "LLD-MMRI (Internal Development)", "OpenSwissHCC v2 (Primary External Validation)"]
    t1_rows = [
        ["Origin and Study Role", "Single-center (China); model training, calibration, and threshold locking", "Multi-scanner public cohort (Switzerland); zero-recalibration external validation"],
        ["Patients / Lesions", "498 / 498 (1 lesion per patient)", "63 / 140 (excluded 69/132 patients without annotated target lesions)"],
        ["Lesion Max Diameter, Median [IQR]", "All lesions (n = 498): 35.5 [22.8–59.0] mm", "HCC (n = 97): 18.9 [14.1–29.2] mm\nControls (n = 40 measurable*): 12.1 [9.5–15.1] mm"],
        ["HCC Lesions and Reference Standard", "157 (31.5%)\nOriginal database diagnostic labels", "97 (69.3%)\n37 biopsy-proven; 57 imaging LI-RADS 5; 3 tumor in vein (TIV) classified as HCC per original database labels"],
        ["Non-HCC / Control Lesions", "341 (68.5%) across 6 classes:\n• Hemangioma/Cyst (n = 132, 38.7%): hemangioma 79, cyst 53\n• Other non-HCC (n = 209, 61.3%): ICC 58, abscess 54, metastasis 51, FNH 46", "43 (30.7%) non-proven controls from 27 patients contributing control lesions (all coexisting with HCC):\n• 5 LI-RADS 2, 19 LI-RADS 3, 19 LI-RADS 4\n• No uniform pathology or longitudinal exclusion standard"],
        ["Mask-Complete Subsets (Spatial Analysis)", "Not applicable (all phases annotated)", "A/V mask-complete: 115 lesions (90 HCC, 25 controls / 16 patients contributing control lesions)\nA/V/D mask-complete: 103 lesions (89 HCC, 14 controls / 10 patients contributing control lesions)"],
        ["Editable HCC Subset (Counterfactuals)", "Not applicable", "86 editable HCC lesions (diameter ≥ 10 mm with portal venous mask and liver reference ring): 66 APHE+ W+, 17 APHE+ W−, 3 APHE−"],
    ]
    build_styled_table(doc, t1_headers, t1_rows, col_widths_cm=[4.5, 6.2, 6.3], align_left_cols=(0, 1, 2), font_pt=8.4, pad_v=46)
    add_footnote(
        doc,
        "Note.—Patient age and sex are not reported in the public releases of either primary cohort. "
        "*Three of 43 OpenSwissHCC control lesions lacked measurable masks for diameter calculation (n = 40 measurable controls). "
        "Supportive positive-only external cohorts (WAW-TACE-2 and LiverHccSeg) are detailed in Table S1A. "
        "APHE = arterial phase hyperenhancement, FNH = focal nodular hyperplasia, HCC = hepatocellular carcinoma, ICC = intrahepatic cholangiocarcinoma, "
        "IQR = interquartile range, LI-RADS = Liver Imaging Reporting and Data System, W+ / W− = washout-positive / washout-negative.",
        size_pt=8.0,
    )

    # =========================================================================
    # TABLE 2 (Page 2, Landscape, Tight Single-Page Layout)
    # =========================================================================
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section(sec2, landscape=True, tight_v=True)
    add_table_title(doc, "Table 2. Internal Diagnostic Performance, Case-Mix Conditional Decomposition, and Operating-Point Sensitivity on LLD-MMRI (n = 498)", space_after=2)

    def get_t11(arch, comp):
        r = df_t11[(df_t11["arch"] == arch) & (df_t11["comparison"] == comp)]
        assert len(r) == 1, f"Missing t11 row: {arch} {comp}"
        return r.iloc[0]

    a_25, v_25, av_25, avd_25 = get_t11("2.5D", "V-A")["auc_0"], get_t11("2.5D", "V-A")["auc_1"], get_t11("2.5D", "AV-A")["auc_1"], get_t11("2.5D", "AVD-A")["auc_1"]
    a_3d, v_3d, av_3d, avd_3d = get_t11("3D", "V-A")["auc_0"], get_t11("3D", "V-A")["auc_1"], get_t11("3D", "AV-A")["auc_1"], get_t11("3D", "AVD-A")["auc_1"]

    t2a_headers = ["Metric / Phase Comparison", "2.5D ConvNeXt-Tiny", "3D ResNet-18"]
    t2a_rows = [
        {"section": "Part A. Within-Fold Pair-Weighted AUROC and Paired Phase Comparisons"},
        ["Single arterial (A) / portal venous (V) / AV / AVD AUROC", f"{fmt_f(a_25)} / {fmt_f(v_25)} / {fmt_f(av_25)} / {fmt_f(avd_25)}", f"{fmt_f(a_3d)} / {fmt_f(v_3d)} / {fmt_f(av_3d)} / {fmt_f(avd_3d)}"],
    ]
    for comp, label in [("V-A", "ΔAUROC: V − A (95% CI)"), ("AV-A", "ΔAUROC: AV − A (95% CI)"), ("AV-V", "ΔAUROC: AV − V (95% CI)"), ("AVD-AV", "ΔAUROC: AVD − AV (95% CI)"), ("AVD-A", "ΔAUROC: AVD − A (95% CI)")]:
        r25, r3d = get_t11("2.5D", comp), get_t11("3D", comp)
        t2a_rows.append([
            label,
            fmt_ci(r25["delta_total"], r25["delta_total_lo"], r25["delta_total_hi"], signed=True),
            fmt_ci(r3d["delta_total"], r3d["delta_total_lo"], r3d["delta_total_hi"], signed=True),
        ])
    build_styled_table(doc, t2a_headers, t2a_rows, col_widths_cm=[8.5, 9.0, 9.0], align_left_cols=(0,), font_pt=7.7, pad_v=22)

    p_g1 = doc.add_paragraph()
    p_g1.paragraph_format.space_before = Pt(2)
    p_g1.paragraph_format.space_after = Pt(1)

    t2b_headers = [
        "Selected Comparison*",
        "Hem/Cyst Weighted\nContribution C_{easy}",
        "Other Non-HCC Weighted\nContribution C_{other}",
        "Hem/Cyst Conditional Δ\n(95% CI)",
        "Other Non-HCC Conditional Δ\n(95% CI)",
        "Conditional Diff D_{cond}\n(95% CI)",
    ]
    t2b_rows = [{"section": "Part B. Exact Case-Mix Decomposition (Hemangioma/Cyst [q = 0.3871] vs Other Non-HCC [1 − q = 0.6129])"}]
    for arch, comp in [("2.5D", "V-A"), ("2.5D", "AV-A"), ("2.5D", "AV-V"), ("2.5D", "AVD-AV"), ("3D", "V-A"), ("3D", "AV-A"), ("3D", "AV-V"), ("3D", "AVD-AV")]:
        r = get_t11(arch, comp)
        t2b_rows.append([
            f"{arch} {comp.replace('-', ' − ')}",
            fmt_ci(r["C_easy"], r["C_easy_lo"], r["C_easy_hi"], signed=True),
            fmt_ci(r["C_other"], r["C_other_lo"], r["C_other_hi"], signed=True),
            fmt_ci(r["delta_easy_cond"], r["delta_easy_lo"], r["delta_easy_hi"], signed=True),
            fmt_ci(r["delta_other_cond"], r["delta_other_lo"], r["delta_other_hi"], signed=True),
            fmt_ci(r["D_conditional"], r["D_cond_lo"], r["D_cond_hi"], signed=True, preserve_nonzero_sign=True),
        ])
    build_styled_table(doc, t2b_headers, t2b_rows, col_widths_cm=[3.1, 4.6, 4.6, 4.7, 4.7, 4.8], align_left_cols=(0,), font_pt=7.5, pad_v=20)

    p_g2 = doc.add_paragraph()
    p_g2.paragraph_format.space_before = Pt(2)
    p_g2.paragraph_format.space_after = Pt(1)

    t2c_headers = [
        "Model / Comparison",
        "Locked OOF Sensitivity (TP/157)",
        "Locked OOF Specificity (TN/341)",
        "Nested Cross-Fit Sensitivity (95% CI)",
        "Nested Cross-Fit Specificity (95% CI)",
    ]
    t2c_rows = [{"section": "Part C. Operating-Point Comparison at 90% Target Specificity (Locked OOF vs Nested Cross-Fitting)"}]
    for arch, arm, mid in [("2.5D", "AV", "2.5D_AV"), ("2.5D", "AVD", "2.5D_AVD"), ("3D", "AV", "3D_AV"), ("3D", "AVD", "3D_AVD")]:
        ro = df_op[(df_op["arch"] == arch) & (df_op["arm"] == arm)].iloc[0]
        rc = df_cf[df_cf["model_id"] == mid].iloc[0]
        assert int(ro["TN"]) == 307
        t2c_rows.append([
            f"{arch} {arm}",
            f"{ro['sensitivity']*100:.1f}% ({int(ro['TP'])}/157)",
            f"{ro['specificity']*100:.2f}% ({int(ro['TN'])}/341)",
            f"{rc['crossfit_sens']*100:.1f}% [{rc['crossfit_sens_ci95_lo']*100:.1f}%, {rc['crossfit_sens_ci95_hi']*100:.1f}%] ({int(rc['cf_TP'])}/157)",
            f"{rc['crossfit_spec']*100:.1f}% [{rc['crossfit_spec_ci95_lo']*100:.1f}%, {rc['crossfit_spec_ci95_hi']*100:.1f}%] ({int(rc['cf_TN'])}/341)",
        ])
    ro_av  = df_op[(df_op["arch"] == "2.5D") & (df_op["arm"] == "AV")].iloc[0]
    ro_avd = df_op[(df_op["arch"] == "2.5D") & (df_op["arm"] == "AVD")].iloc[0]
    rc_av  = df_cf[df_cf["model_id"] == "2.5D_AV"].iloc[0]
    rc_avd = df_cf[df_cf["model_id"] == "2.5D_AVD"].iloc[0]
    recl_25 = df_rc[(df_rc["arch"] == "2.5D") & (df_rc["comparison"] == "AVD-AV")].iloc[0]
    t2c_rows.append({
        "values": [
            "2.5D AVD − AV (Net HCC Gain)",
            f"{fmt_pp(recl_25['delta_sensitivity']*100.0, recl_25['ci95_lo']*100.0, recl_25['ci95_hi']*100.0)} (+{int(recl_25['HCC_net_gain'])} HCC)",
            "0.00 pp (equal specificity)",
            f"+{(rc_avd['crossfit_sens']-rc_av['crossfit_sens'])*100:.1f} pp (+{int(rc_avd['cf_TP']-rc_av['cf_TP'])} HCC)",
            f"+{(rc_avd['crossfit_spec']-rc_av['crossfit_spec'])*100:.1f} pp ({rc_avd['crossfit_spec']*100:.1f}% vs {rc_av['crossfit_spec']*100:.1f}%)",
        ],
        "bold": True,
        "top_rule": True,
    })
    build_styled_table(doc, t2c_headers, t2c_rows, col_widths_cm=[4.2, 5.7, 4.4, 6.1, 6.1], align_left_cols=(0,), font_pt=7.6, pad_v=20)
    add_footnote(
        doc,
        "Note.—*Part B shows selected core phase comparisons (complete 5-comparison decomposition, auxiliary models, cross-architecture 2.5D − 3D AV−V = +0.0385 [+0.0022, +0.0759], "
        "and raw weighted differences are in Tables S3–S5). C_{easy} = q × Δ_{Hem/Cyst} and C_{other} = (1 − q) × Δ_{Other} sum to total ΔAUROC; "
        "for 2.5D AV − A, hemangioma/cyst contributed 69.5% (+0.0241/+0.0347) of total gain. D_{cond} = Δ_{Hem/Cyst} − Δ_{Other}; for 3D AV − V, the upper 95% CI bound is shown to five decimals (−0.00004) to preserve sign. "
        "OOF = out-of-fold, pp = percentage points. All 95% CIs are patient-cluster bootstrap percentiles (B = 2,000).",
        size_pt=7.4,
        space_before=2,
    )

    # =========================================================================
    # TABLE 3A (Page 3, Landscape — Dedicated Page for Part A)
    # =========================================================================
    sec3a = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section(sec3a, landscape=True, tight_v=False)
    add_table_title(doc, "Table 3. External Validation, Internal-to-External Phase Gain Differences, and Spatial Preprocessing Comparison on OpenSwissHCC")

    t3a_headers = [
        "Model / Phase Comparison",
        "External AUROC (95% CI)*",
        "Locked-Threshold\nSensitivity",
        "Locked-Threshold\nSpecificity",
        "External ΔAUROC\n(95% CI)*",
        "Internal-to-External\nΔΔAUROC (95% CI)^{†}",
    ]
    t3a_rows = [{"section": "Part A. Pre-Specified Frozen-Model External Validation on OpenSwissHCC (All 140 Lesions; 97 HCC vs 43 Controls)"}]
    ext_all = df_ext[df_ext["stratum"] == "all_140"]
    ref_full = df_ref[df_ref["subset"] == "1_Full_97_vs_43"]
    for mid, label in [("2.5D_A", "2.5D A"), ("2.5D_V", "2.5D V"), ("2.5D_AV", "2.5D AV"), ("2.5D_AVD", "2.5D AVD"),
                       ("3D_A", "3D A"), ("3D_V", "3D V"), ("3D_AV", "3D AV"), ("3D_AVD", "3D AVD")]:
        rext = ext_all[ext_all["model_id"] == mid]
        rref = ref_full[ref_full["model"] == mid]
        assert len(rext) == 1 and len(rref) == 1, f"Missing Gate 3 ext row: {mid}"
        rext, rref = rext.iloc[0], rref.iloc[0]
        t3a_rows.append([
            label,
            fmt_ci(rext["auroc"], rext["ci95_lo"], rext["ci95_hi"]),
            f"{rref['sens_at_locked_thr']*100:.1f}%",
            f"{rref['spec_at_locked_thr']*100:.1f}%",
            "—",
            "—",
        ])

    # Paired comparisons: AV-A, AV-V, AVD-AV (both 2.5D & 3D) with original Gate 3 CIs + exploratory ΔΔAUROC
    pc_all = df_ext_p[df_ext_p["stratum"] == "all_140"]
    for idx_c, (arch, comp_pc, comp_dd) in enumerate([
        ("2.5D", "AV - A", "AV-A"),
        ("2.5D", "AV - V", "AV-V"),
        ("2.5D", "AVD - AV", "AVD-AV"),
        ("3D", "AV - A", "AV-A"),
        ("3D", "AV - V", "AV-V"),
        ("3D", "AVD - AV", "AVD-AV"),
    ]):
        rp = pc_all[(pc_all["tier"] == arch) & (pc_all["comparison"] == comp_pc)]
        rd = df_dd[(df_dd["arch"] == arch) & (df_dd["comparison"] == comp_dd)]
        assert len(rp) == 1 and len(rd) == 1, f"Missing external paired row: {arch} {comp_pc}"
        rp, rd = rp.iloc[0], rd.iloc[0]
        t3a_rows.append({
            "values": [
                f"{arch} {comp_dd.replace('-', ' − ')}",
                "—",
                "—",
                "—",
                fmt_ci(rp["delta_auroc"], rp["ci95_lo"], rp["ci95_hi"], signed=True),
                fmt_ci(rd["ddAUROC_foldwt"], rd["ddAUROC_lo"], rd["ddAUROC_hi"], signed=True),
            ],
            "top_rule": (idx_c == 0),
        })
    build_styled_table(doc, t3a_headers, t3a_rows, col_widths_cm=[4.2, 5.2, 3.2, 3.2, 5.3, 5.4], align_left_cols=(0,), font_pt=8.2, pad_v=36)
    add_footnote(
        doc,
        "Note.—*External AUROC, locked-threshold sensitivity/specificity, and external paired ΔAUROC (with patient-cluster bootstrap 95% CIs) are from the pre-specified frozen-model external evaluation; "
        "within-liver vs cross-patient ranking decomposition is detailed in Figure 3A and Table S7B. "
        "^{†}Internal-to-external phase gain difference (ΔΔAUROC = External ΔAUROC − Internal ΔAUROC) is a post-lock exploratory analysis (Table S2, Table S6D).",
        size_pt=8.0,
    )

    # =========================================================================
    # TABLE 3B (Page 4, Landscape — Clean Natural Page Break for Part B)
    # =========================================================================
    sec3b = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section(sec3b, landscape=True, tight_v=False)
    add_table_title(doc, "Table 3 (Continued). Exploratory Spatial Preprocessing Comparison on OpenSwissHCC")

    t3b_headers = [
        "Nested Cohort Subset\n(Patients Contributing Control Lesions)",
        "Model / Interaction",
        "Baseline P0",
        "Registered / Unified P1",
        "Paired P1 − P0 (95% CI)",
    ]
    t3b_rows = [{"section": "Part B. Exploratory Spatial Preprocessing Comparison (Baseline P0 vs Elastix-Registered & Unified-Center P1)"}]
    cohort_labels = [
        (140, "All Lesions (n = 140; 27 patients contributing controls)"),
        (115, "A/V Mask-Complete* (n = 115; 16 patients contributing controls)"),
        (103, "A/V/D Mask-Complete (n = 103; 10 patients contributing controls)"),
    ]
    s9b_targets = [
        ("2.5D_AV", "2.5D AV"),
        ("2.5D_AVD", "2.5D AVD"),
        ("2.5D AVD minus AV", "2.5D AVD − AV Interaction (Δ_{interaction})"),
        ("3D_AV", "3D AV"),
        ("3D_AVD", "3D AVD"),
        ("3D AVD minus AV", "3D AVD − AV Interaction (Δ_{interaction})"),
    ]
    for n_les, clab in cohort_labels:
        for idx_m, (m_key, m_lab) in enumerate(s9b_targets):
            rs = df_s9b[(df_s9b["病灶数"] == n_les) & (df_s9b["模型或比较"] == m_key)]
            assert len(rs) == 1, f"Missing S9B row: {n_les} {m_key}"
            rs = rs.iloc[0]
            is_inter = "Interaction" in m_lab
            t3b_rows.append({
                "values": [
                    clab if idx_m == 0 else "",
                    m_lab,
                    fmt_f(rs["Gate3归档P0"], signed=is_inter),
                    fmt_f(rs["P1"], signed=is_inter),
                    fmt_ci(rs["以Gate3为基线的P1减P0"], rs["配对95%CI下限"], rs["配对95%CI上限"], signed=True),
                ],
                "bold": is_inter,
                "top_rule": (idx_m == 0 and n_les != 140),
            })
    build_styled_table(doc, t3b_headers, t3b_rows, col_widths_cm=[7.5, 6.2, 3.0, 3.6, 6.2], align_left_cols=(0, 1), font_pt=8.1, pad_v=30)
    add_footnote(
        doc,
        "Note.—Part B subsets are nested (103 ⊂ 115 ⊂ 140). *In the A/V mask-complete 115-lesion subset, 12 lesions lacked delayed-phase masks and received portal-venous-centered crops in P1; "
        "extending AVD evaluation to this subset is exploratory. P1 simultaneously applies official Elastix inter-phase registration and a unified portal-venous crop center. "
        "Δ_{interaction} = (AUROC_{AVD} − AUROC_{AV})_{P1} − (AUROC_{AVD} − AUROC_{AV})_{P0}. All 95% CIs are patient-cluster bootstrap percentiles (B = 2,000).",
        size_pt=8.0,
    )

    # =========================================================================
    # TABLE 4 (Page 5, Landscape — Larger Font, Clean Non-Defensive Footnotes)
    # =========================================================================
    sec4 = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section(sec4, landscape=True, tight_v=False)
    add_table_title(doc, "Table 4. Portal Venous Washout-Related Counterfactual Responses and 3D Equal-L2 Analysis on OpenSwissHCC")

    t4a_headers = [
        "Model",
        "W+ A+ Expected\n(Δz < 0, n = 66)",
        "W+ A− Expected\n(Δz > 0, n = 66)",
        "W+ Net Response r_{net}\nMean (95% CI)",
        "W+ Median\n|Δz(A+)|",
        "W− A+ Expected^{†}\n(Δz < 0, n = 17)",
        "W+ − W− A+ Diff^{†}\n(95% CI)",
    ]
    t4a_rows = [{"section": "Part A. Primary-Dose (0.5σ) Portal Venous Counterfactuals in Core APHE+ W+ HCC (n = 66) and Exploratory W+ vs W− Comparison (n = 66 vs 17)"}]
    h3_wpos = df_h3s[(df_h3s["dose_mult"] == 0.5) & (df_h3s["n_lesions"] == 66)]
    for mid, label in [("2.5D_V", "2.5D V"), ("2.5D_AV", "2.5D AV"), ("2.5D_AVD", "2.5D AVD"), ("3D_AV", "3D AV"), ("3D_AVD", "3D AVD")]:
        rh = h3_wpos[h3_wpos["model_id"] == mid].iloc[0]
        rw = df_w[df_w["model_id"] == mid].iloc[0]
        t4a_rows.append([
            label,
            fmt_pct(rh["p_dAp_lt_0"]),
            fmt_pct(rh["p_dAm_gt_0"]),
            fmt_ci(rh["r_net_mean"], rh["r_net_ci95_lo"], rh["r_net_ci95_hi"], signed=True),
            fmt_f(rh["med_abs_A"]),
            fmt_pct(rw["Wneg_p_aplus_neg"]),
            fmt_pp(rw["diff_p_aplus_neg"]*100.0, rw["diff_p_aplus_neg_lo"]*100.0, rw["diff_p_aplus_neg_hi"]*100.0),
        ])
    build_styled_table(doc, t4a_headers, t4a_rows, col_widths_cm=[2.6, 3.4, 3.4, 5.4, 2.8, 3.5, 5.4], align_left_cols=(0,), font_pt=8.5, pad_v=42)

    p_g4 = doc.add_paragraph()
    p_g4.paragraph_format.space_before = Pt(6)
    p_g4.paragraph_format.space_after = Pt(2)

    l2_res = cluster_bootstrap_l2_table4b(df_l2, df_h3c, B=2000, seed=20261208)
    t4b_headers = [
        "3D Model",
        "Unmatched A+\n(Δz < 0)",
        "Unmatched A−\n(Δz > 0)",
        "Unmatched (A+ − A−)\nAsymmetry (95% CI)",
        "Equal-L2 A+\n(Δz < 0)",
        "Equal-L2 A−\n(Δz > 0)",
        "Equal-L2 (A+ − A−)\nAsymmetry (95% CI)",
        "Equal-L2 − Unmatched\nChange (95% CI)",
    ]
    t4b_rows = [{"section": "Part B. Exploratory 3D Equal-L2 Energy-Matched Directional Asymmetry on Core APHE+ W+ HCC (n = 66)^{†}"}]
    for r in l2_res:
        t4b_rows.append([
            r["model"],
            r["ap_pre"],
            r["am_pre"],
            r["asym_pre"],
            r["ap_post"],
            r["am_post"],
            r["asym_post"],
            r["change"],
        ])
    build_styled_table(doc, t4b_headers, t4b_rows, col_widths_cm=[2.1, 2.8, 2.8, 4.6, 2.8, 2.8, 4.6, 4.0], align_left_cols=(0,), font_pt=8.3, pad_v=42)
    add_footnote(
        doc,
        "Note.—In Part A, natural washout enhancement proxy W_{proxy} medians were 0.1718 in W+ (n = 70) vs 0.1246 in W− (n = 17) APHE+ HCC lesions; "
        "counterfactual editing was restricted to editable lesions (n = 66 W+, n = 17 W−). Net response r_{net} contrasts lesion brightening (A+) against intra-lesion texture disruption (T); "
        "directional asymmetry is defined as the paired difference between A+ (Δz < 0) and A− (Δz > 0) expected-direction rates. "
        "^{†}W+ vs W− subgroup comparisons and 3D equal-L2 matching are exploratory post-lock analyses. Part B uses an independent unified clamping implementation for both unmatched and equal-L2 conditions (Method S5, Table S11C). "
        "pp = percentage points. All 95% CIs are patient-cluster bootstrap percentiles (B = 2,000).",
        size_pt=8.1,
        space_before=4,
    )

    os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Successfully generated: {OUT_DOCX}")

if __name__ == "__main__":
    build_all_main_tables()
