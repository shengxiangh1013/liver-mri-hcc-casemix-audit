import os
import re
import docx
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

OUT_DOCX = r"D:\codex\mrihcc\manuscript_drafts\v2_submission_pack\Figure_Legends_v2.5.docx"

def set_run(run, cn_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=False, italic=False, color=RGBColor(0, 0, 0)):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)

def add_rich_runs(p, text, cn_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=False, italic=False, color=RGBColor(0, 0, 0)):
    """Support _{sub}, ^{sup}, and **bold** inline markup."""
    parts = re.split(r"(\*\*[^*]+\*\*|_\{[^}]+\}|\^\{[^}]+\})", str(text))
    for tok in parts:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            set_run(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=True, italic=italic, color=color)
        elif tok.startswith("_{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            set_run(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=bold, italic=italic, color=color)
            r.font.subscript = True
        elif tok.startswith("^{") and tok.endswith("}"):
            r = p.add_run(tok[2:-1])
            set_run(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=bold, italic=italic, color=color)
            r.font.superscript = True
        else:
            r = p.add_run(tok)
            set_run(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=bold, italic=italic, color=color)

def add_footer_page_num(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)

def add_section_heading(doc, text, page_break=False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    add_rich_runs(p, text, cn_font="黑体", en_font="Times New Roman", size_pt=13.5, bold=True)
    # Bottom rule under section heading
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="4" w:color="333333"/></w:pBdr>')
    pPr.append(pBdr)
    return p

def add_sub_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    add_rich_runs(p, text, cn_font="黑体", en_font="Times New Roman", size_pt=11.5, bold=True, color=RGBColor(30, 60, 110))
    return p

def add_legend_block(doc, fig_label, title, body):
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(8)
    p_title.paragraph_format.space_after = Pt(3)
    p_title.paragraph_format.line_spacing = 1.35
    p_title.paragraph_format.keep_with_next = True
    add_rich_runs(p_title, f"**{fig_label}. {title}**", cn_font="黑体", en_font="Times New Roman", size_pt=10.5)

    p_body = doc.add_paragraph()
    p_body.paragraph_format.space_before = Pt(0)
    p_body.paragraph_format.space_after = Pt(8)
    p_body.paragraph_format.line_spacing = 1.4
    p_body.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich_runs(p_body, body, cn_font="宋体", en_font="Times New Roman", size_pt=10.0)

def build_legends():
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.4)
    sec.bottom_margin = Cm(2.4)
    sec.left_margin = Cm(2.4)
    sec.right_margin = Cm(2.4)
    add_footer_page_num(sec)

    # Document Header
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(4)
    add_rich_runs(tp, "**Figure Legends**", en_font="Times New Roman", size_pt=15.0, bold=True)

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp.paragraph_format.space_after = Pt(10)
    add_rich_runs(
        sp,
        "Incremental Value, Case-Mix Dependence, and External Transferability of Multi-Phase Liver MRI Deep Learning for HCC Classification",
        en_font="Times New Roman", size_pt=10.0, italic=True, color=RGBColor(70, 70, 70)
    )

    # ==================== PART I: ENGLISH SUBMISSION LEGENDS ====================
    add_section_heading(doc, "Part I. English Submission Figure Legends")

    add_sub_heading(doc, "Main Figures (Figures 1–4)")

    add_legend_block(
        doc, "Figure 1",
        "Study design, cohort selection, and analytical workflow.",
        "Three-stage study flow illustrating internal development, pre-specified zero-recalibration external evaluation, and post-lock exploratory analyses. "
        "**Stage 1 (Internal Development):** Single-center LLD-MMRI cohort (n = 498 patients / 498 lesions: 157 hepatocellular carcinomas [HCCs] and 341 non-HCC lesions, comprising 79 hemangiomas, 53 cysts, and 209 other non-HCC lesions). "
        "2.5D ConvNeXt-Tiny and 3D ResNet-18 models were trained with 5-fold patient-stratified cross-validation across three random seeds, calibrated via within-fold temperature scaling, and locked at a 90% target-specificity threshold prior to external inference (protocol archived on OSF: https://osf.io/79gqm). "
        "**Stage 2 (Pre-Specified External Evaluation):** Primary external OpenSwissHCC v2 cohort screened from 132 to 63 patients (140 lesions: 97 HCCs [37 biopsy-proven, 57 LI-RADS 5, 3 tumor in vein] and 43 non-proven controls from 27 patients contributing control lesions), evaluating frozen-model discrimination, paired phase differences, locked-threshold operating points, and six-arm portal venous counterfactual perturbations in 66 editable APHE+ W+ HCC lesions. "
        "**Stage 3 (Post-Lock Exploratory Analyses):** Internal case-mix conditional decomposition and fixed-score standardization, nested cross-fitted operating points, within-liver (66 pairs) versus cross-patient (4,105 pairs; total 4,171 pairs) ranking decomposition, spatial preprocessing comparison (baseline P0 vs registered/unified-center P1), training case-mix retraining comparison (T0–T3), and 3D equal-L2 perturbation analysis. "
        "Supportive positive-only external cohorts (WAW-TACE-2: 195 patients / 307 lesions [302 with complete delayed phase]; LiverHccSeg: 14 patients / 16 lesions) are summarized at the bottom."
    )

    add_legend_block(
        doc, "Figure 2",
        "Internal case-mix conditional gains, fixed-score standardization, and operating-point sensitivity on LLD-MMRI (n = 498).",
        "**(A)** Conditional phase gain (ΔAUROC) stratified by non-HCC lesion subgroup—hemangioma/cyst (n = 132, pair weight q = 0.3871) versus other non-HCC lesions (n = 209, 1 − q = 0.6129)—and their direct conditional difference (D_{conditional}) across five paired phase comparisons for 2.5D ConvNeXt-Tiny and 3D ResNet-18. "
        "Error bars represent patient-cluster bootstrap 95% confidence intervals (B = 2,000). For 2.5D AV − A, D_{conditional} was +0.0450 (95% CI: +0.0068, +0.0838). "
        "**(B)** Fixed-score case-mix standardization curves for 2.5D (top) and 3D (bottom) showing apparent ΔAUROC(w) with 95% CI bands as the non-HCC hemangioma/cyst share w varies from 0% to 100%. "
        "Curves reflect analytical reweighting of fixed out-of-fold (OOF) model scores rather than retrained performance; vertical dashed lines indicate the observed LLD-MMRI hemangioma/cyst share (38.7%). "
        "**(C)** Operating-point sensitivity comparison at 90% target specificity for 2.5D AV versus 2.5D AVD. Under locked OOF thresholds (actual specificity 90.03%, 307/341), AVD yielded +15.9 percentage points (+25 HCCs, 114/157 vs 89/157); under nested cross-fitted thresholds, the difference was +5.7 percentage points (+9 HCCs, 102/157 vs 93/157; actual specificity 91.5% for AVD vs 89.1% for AV). "
        "Error bars depict patient-cluster bootstrap 95% CIs for nested cross-fitted sensitivity."
    )

    add_legend_block(
        doc, "Figure 3",
        "External within-liver versus cross-patient ranking decomposition and spatial preprocessing effects on OpenSwissHCC.",
        "**(A)** Exact ranking decomposition of all 4,171 HCC–control lesion pairs in OpenSwissHCC across core single- and multi-phase models, separating within-liver pairs (66 pairs, pair-weighted circles; 27 patients contributing control lesions, patient-equal diamonds with independent 95% CIs), coexisting cross-patient pairs (1,697 pairs), HCC-only versus control-patient cross-patient pairs (2,408 pairs, 57.7% of total), and overall AUROC (4,171 pairs). "
        "**(B)** Exploratory spatial preprocessing comparison (baseline P0 vs official Elastix inter-phase registration with unified portal venous crop center P1) showing paired P1 − P0 AUROC changes and delayed-phase interaction differences (Δ_{interaction} = [AUROC_{AVD} − AUROC_{AV}]_{P1} − [AUROC_{AVD} − AUROC_{AV}]_{P0}) for 2.5D (B1) and 3D (B2) across three nested subsets: all 140 lesions (27 patients contributing controls), A/V mask-complete 115 lesions (16 patients contributing controls; asterisk denotes exploratory extension of AVD to 12 lesions lacking delayed-phase masks), and A/V/D mask-complete 103 lesions (10 patients contributing controls). "
        "Error bars indicate patient-cluster bootstrap 95% CIs (B = 2,000)."
    )

    add_legend_block(
        doc, "Figure 4",
        "Portal venous washout-related counterfactual responses, representative MRI case, and 3D equal-L2 directional asymmetry on OpenSwissHCC.",
        "**(A)** Representative APHE-positive, washout-positive HCC showing central axial 2.5D model input slices (top row) and 2.5× zoomed lesion insets (bottom row) across native arterial (A), portal venous (V), and delayed (D) phases together with primary-dose (0.5σ) portal venous lesion brightening (A+) and darkening (A−) inputs displayed on a unified portal venous window/level. "
        "Right bar chart shows calibrated log-odds shifts (Δz) for the same lesion across four multi-phase models (note that 3D models used separate volumetric feathering and clamping; see Method S5). "
        "**(B)** Expected-direction response rates to portal venous brightening (A+, Δz < 0) at 0.5σ comparing washout-positive (W+, n = 66) versus washout-negative (W−, n = 17) editable APHE+ HCC lesions (patient-cluster bootstrap 95% CIs); the dashed 50% line is shown solely as a descriptive directional reference. "
        "Median natural enhancement proxy W_{proxy} was 0.1718 in W+ (n = 70) versus 0.1246 in W− (n = 17) APHE+ HCCs. "
        "**(C)** Expected-direction rates for A+ (Δz < 0) and A− (Δz > 0) in core APHE+ W+ HCC lesions (n = 66) under the supplemental unified clamping implementation before (unmatched) and after 3D equal-L2 matching (patient-cluster bootstrap 95% CIs, B = 2,000). "
        "Under equal-L2 matching, paired directional asymmetry (A+ − A−) was +39.4 percentage points (95% CI: +23.6, +53.6) for 3D AVD, +13.6 percentage points (−4.1, +29.5) for 3D AV, and +10.6 percentage points (−4.8, +24.6) for 3D V."
    )

    add_sub_heading(doc, "Supplementary Figures (Figures S1–S3)")

    add_legend_block(
        doc, "Figure S1",
        "Per-class non-HCC conditional phase gain decomposition on LLD-MMRI (n = 498).",
        "Conditional ΔAUROC and weighted contributions across all six non-HCC diagnostic classes (cyst, hemangioma, focal nodular hyperplasia [FNH], metastasis, abscess, and intrahepatic cholangiocarcinoma [ICC]) for 2.5D ConvNeXt-Tiny and 3D ResNet-18 across AV − A, AVD − A, and AVD − AV comparisons. "
        "Error bars indicate patient-cluster bootstrap 95% CIs (B = 2,000)."
    )

    add_legend_block(
        doc, "Figure S2",
        "Exact LI-RADS 4 combinatorial relabeling range and training case-mix retraining comparison on OpenSwissHCC.",
        "**(A)** Deterministic external AUROC range across all 2^{19} = 524,288 combinatorial relabelings of the 19 LI-RADS 4 control lesions in OpenSwissHCC, stratified by the number k (0 to 19) of LI-RADS 4 lesions reclassified as HCC. "
        "Shaded envelopes depict exact minimum-to-maximum combinatorial bounds (solid lines denote medians at each k); 2.5D AV remained below 0.50 across all combinations (global maximum 0.4922). "
        "**(B)** OpenSwissHCC external AUROC for 2.5D A, V, and AV across four training regimes: T0 (frozen 7-class baseline, n = 498), T1 (binary HCC vs non-HCC, n = 498), T2 (binary excluding hemangiomas and cysts, n = 366), and T3 (binary matched sample size across all six non-HCC classes; three independent random draws shown individually with mean)."
    )

    add_legend_block(
        doc, "Figure S3",
        "Inter-phase spatial centroid alignment and dual-reader model prediction agreement in external cohorts.",
        "**(A)** Paired arterial-to-portal-venous lesion centroid shift before (baseline P0) and after official Elastix registration (P1) across 115 paired OpenSwissHCC lesions (median shift reduced from 3.56 mm to 2.56 mm; 73 lesions decreased, 42 increased or unchanged). "
        "**(B)** Frozen-model predicted HCC probability agreement between independent dual-reader lesion masks in supportive external cohorts: WAW-TACE-2 (n = 307, 2.5D A Spearman ρ = 0.969; complete delayed-phase n = 302 reported in Table S12C) and LiverHccSeg (n = 16, 2.5D AV Spearman ρ = 0.929). Dashed lines denote identity."
    )

    # ==================== PART II: CHINESE REFERENCE LEGENDS ====================
    add_section_heading(doc, "第二部分：中文参考版图题与图注（与英文投稿版一一对应）", page_break=True)

    add_sub_heading(doc, "主图（图 1–4）")

    add_legend_block(
        doc, "图 1",
        "研究设计、队列纳排与分析流程。",
        "三阶段研究流程图，依次展示内部开发、预设零重校准外部验证及锁后探索性分析。"
        "**阶段 1（内部开发）：** 单中心 LLD-MMRI 队列（498 例患者/498 个病灶：157 个肝细胞癌 [HCC] 及 341 个非 HCC 病灶，含 79 例血管瘤、53 例囊肿及 209 例其余非 HCC 病变）；采用 5 折患者分层交叉验证 × 3 随机种子训练 2.5D ConvNeXt-Tiny 与 3D ResNet-18 模型，经折内温度缩放校准并在 90% 目标特异度下锁定阈值，首次外部推理前于 OSF（https://osf.io/79gqm）公开存档。"
        "**阶段 2（预设外部验证）：** 主外部验证队列 OpenSwissHCC v2 由 132 例筛选至 63 例患者（140 个病灶：97 个 HCC [37 例病理活检、57 例 LI-RADS 5 类、3 例血管内瘤栓] 及 43 个未证实为 HCC 的对照病灶，来自 27 例伴发 HCC 患者），评估冻结模型判别性能、配对期相比较、锁定阈值表现及 66 例 APHE+ W+ 核心 HCC 的门脉期六臂反事实扰动。"
        "**阶段 3（锁后探索性分析）：** 内部病种条件增量分解与病例谱标准化、嵌套交叉拟合工作点、同肝患者内（66 对）对比跨患者（4,105 对，合计 4,171 对）排序分解、空间预处理比较（基线 P0 对比配准/统一中心 P1）、训练病例谱重训比较（T0–T3）及 3D 等 L2 能量匹配分析。"
        "底部列示支持性外部阳性队列 WAW-TACE-2（195 例/307 灶，其中 302 灶具完整延迟期）与 LiverHccSeg（14 例/16 灶）。"
    )

    add_legend_block(
        doc, "图 2",
        "LLD-MMRI 内部病种条件增量、固定评分病例谱标准化与工作点敏感性（n = 498）。",
        "**（A）** 2.5D ConvNeXt-Tiny 与 3D ResNet-18 在五项期相配对比较中，血管瘤/囊肿组（n = 132，配对权重 q = 0.3871）与其余非 HCC 组（n = 209，1 − q = 0.6129）的条件增量（ΔAUROC）及两组条件增量直接差（D_{conditional}）；误差棒为患者整簇 Bootstrap 95% 置信区间（B = 2,000），2.5D AV − A 的 D_{conditional} 为 +0.0450（95% CI：+0.0068 至 +0.0838）。"
        "**（B）** 固定模型评分下的病例谱连续标准化曲线（上为 2.5D，下为 3D），展示非 HCC 中血管瘤/囊肿权重 w 由 0% 升至 100% 时表观 ΔAUROC(w) 及其 95% CI 阴影；曲线基于固定折外（OOF）评分的权重重算，而非模型重训后的实测表现，竖虚线标示 LLD-MMRI 实际占比（38.7%）。"
        "**（C）** 90% 目标特异度下 2.5D AV 与 2.5D AVD 的工作点对比：锁定 OOF 阈值（实际特异度 90.03%，307/341）下 AVD 较 AV 净增检出 25 例 HCC（+15.9 个百分点，114/157 对比 89/157）；嵌套交叉拟合阈值下差值为 +5.7 个百分点（+9 例 HCC，102/157 对比 93/157；AVD 与 AV 实际特异度分别为 91.5% 与 89.1%）。误差棒仅对应嵌套交叉拟合灵敏度的患者整簇 Bootstrap 95% 置信区间。"
    )

    add_legend_block(
        doc, "图 3",
        "OpenSwissHCC 外部患者内外排序分解与空间预处理效应。",
        "**（A）** OpenSwissHCC 全部 4,171 对阳性–阴性病灶的精确排序分解，分别展示核心单期与多期相模型的同肝患者内排序（66 对配对加权圆点及 27 例对照贡献患者的患者等权菱形均值，各附独立 95% CI）、共存患者间跨患者排序（1,697 对）、仅含 HCC 病灶患者与对照病灶患者间跨患者排序（2,408 对，占全部配对 57.7%）及总体 AUROC（4,171 对）。"
        "**（B）** 探索性空间预处理比较（基线 P0 对比官方 Elastix 跨期配准联合统一门脉期裁剪中心 P1）在三个相互嵌套队列中的配对 AUROC 变化（P1 − P0）及延迟期交互差（Δ_{interaction} = [AUROC_{AVD} − AUROC_{AV}]_{P1} − [AUROC_{AVD} − AUROC_{AV}]_{P0}），B1 为 2.5D、B2 为 3D：全队列 140 灶（27 例对照贡献患者）、A/V 掩码完整 115 灶（16 例对照贡献患者；*其中 12 灶缺延迟期掩码，扩展至 AVD 为探索性分析）及 A/V/D 掩码完整 103 灶（10 例对照贡献患者）。误差棒为患者整簇 Bootstrap 95% 置信区间（B = 2,000）。"
    )

    add_legend_block(
        doc, "图 4",
        "OpenSwissHCC 门脉期洗脱相关反事实响应、代表性 MRI 病例与 3D 等 L2 方向不对称性。",
        "**（A）** 代表性 APHE 阳性、洗脱阳性 HCC 病例的 2.5D 中心轴位输入切片（上排）及 2.5 倍局部放大视图（下排），展示原始动脉期（A）、门脉期（V）、延迟期（D）以及主剂量（0.5σ）门脉期病灶提亮（A+）与变暗（A−）扰动图像（门脉期原图与扰动图采用统一窗宽窗位）；右侧柱状图展示同一病灶在四种多期相模型中的校准后对数几率变化（Δz；3D 模型采用独立的三维羽化与限幅实现，详见补充方法 S5）。"
        "**（B）** 0.5σ 门脉期提亮（A+，Δz < 0）预期方向响应率在洗脱阳性（W+，n = 66）与洗脱阴性（W−，n = 17）可编辑 APHE+ HCC 间的比较（患者整簇 Bootstrap 95% CI）；50% 虚线仅作描述性方向参考线。自然强化代理 W_{proxy} 在 W+（n = 70）与 W−（n = 17）病灶中的中位数分别为 0.1718 与 0.1246。"
        "**（C）** 66 例 APHE+ W+ 核心 HCC 在统一限幅实现下未匹配与 3D 等 L2 能量匹配条件下的 A+（Δz < 0）及 A−（Δz > 0）预期方向响应率（患者整簇 Bootstrap 95% CI，B = 2,000）；等 L2 条件下配对方向不对称差（A+ − A−）在 3D AVD 为 +39.4 个百分点（95% CI：+23.6 至 +53.6），3D AV 为 +13.6 个百分点（−4.1 至 +29.5），3D V 为 +10.6 个百分点（−4.8 至 +24.6）。"
    )

    add_sub_heading(doc, "补充图（附图 S1–S3）")

    add_legend_block(
        doc, "附图 S1",
        "LLD-MMRI 单病种非 HCC 条件期相增量分解（n = 498）。",
        "2.5D ConvNeXt-Tiny 与 3D ResNet-18 在 AV − A、AVD − A 及 AVD − AV 三项比较中，针对六类非 HCC 病变（囊肿、血管瘤、局灶性结节增生 [FNH]、转移瘤、肝脓肿及肝内胆管癌 [ICC]）的条件 ΔAUROC 与加权贡献；误差棒为患者整簇 Bootstrap 95% 置信区间（B = 2,000）。"
    )

    add_legend_block(
        doc, "附图 S2",
        "OpenSwissHCC LI-RADS 4 精确组合重标范围与训练病例谱重训比较。",
        "**（A）** OpenSwissHCC 中 19 个 LI-RADS 4 类对照病灶按全部 2^{19} = 524,288 种可能重标为 HCC 的组合（k = 0 至 19）计算得到的外部 AUROC 精确组合枚举范围（阴影为确定性极值包络，实线为各 k 值中位数；2.5D AV 在全部组合下均低于 0.50，全局最高 0.4922）。"
        "**（B）** 2.5D A、V、AV 在四种训练方案（T0 原始七分类 498 例、T1 二分类 498 例、T2 排除血管瘤与囊肿二分类 366 例、T3 匹配规模六类非 HCC 随机抽样二分类 [展示 3 次独立抽样点及均值]）下的外部 OpenSwissHCC AUROC 比较。"
    )

    add_legend_block(
        doc, "附图 S3",
        "外部队列跨期空间质心对齐与双医师分割掩码下的模型预测一致性。",
        "**（A）** OpenSwissHCC 配对 115 个病灶在基线 P0 与官方 Elastix 配准 P1 下的动脉期–门脉期质心欧氏位移变化斜率图（中位数由 3.56 mm 降至 2.56 mm；73 灶位移减小，42 灶增大或不变）。"
        "**（B）** 支持性外部队列中两位医师独立分割掩码下的冻结模型预测 HCC 概率散点图：WAW-TACE-2（n = 307，2.5D A Spearman ρ = 0.969；延迟期完整 n = 302 详见附表 S12C）与 LiverHccSeg（n = 16，2.5D AV Spearman ρ = 0.929），虚线为恒等参考线。"
    )

    os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Successfully generated: {OUT_DOCX}")

if __name__ == "__main__":
    build_legends()
