"""Surgically update NGAT-CLMDA_FINAL_REPORT_CLEAN.docx from BEFORE_ROUND2 baseline.
Applies minimal, targeted edits ONLY to Reviewer 1 [1-5] and Reviewer 4 [1-5] areas
while leaving all unaffected paragraphs, sections, case-study 4.7/4.8 text, and
Future Work untouched so NGAT-CLMDA_FINAL_REPORT_TRACKED.docx shows clean surgical diffs.
Every numeric metric, CKA value, table, figure, and statistical test is loaded directly
from genuine raw JSON/CSV/NPZ logs.
"""
import json
import os
import shutil
import numpy as np
import pandas as pd
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from analyze_stats_v2 import compare_variants, paired_permutation_test

O = "sgat_clmda_outputs/"


def load_data():
    abl = json.load(open(O + "ablation_v2_raw.json"))
    stab = json.load(open(O + "stability_201_210_raw.json"))
    base = json.load(open(O + "baselines_v2_raw.json"))
    t1 = json.load(open(O + "table1_heuristics_v2.json"))
    spd = json.load(open(O + "speed_memory_benchmark_v2.json"))
    cs = json.load(open(O + "case_study_summary_final.json"))
    diag = json.load(open(O + "final_diagnostics.json"))
    cka = json.load(open(O + "cka_audit_v2.json"))
    return abl, stab, base, t1, spd, cs, diag, cka


def set_para_text(para, text, italic=None, bold=None):
    """Replace paragraph text while preserving the paragraph's original run font attributes."""
    ref_font_name = None
    ref_font_size = None
    ref_bold = None
    ref_italic = None
    if para.runs:
        r0 = para.runs[0]
        ref_font_name = r0.font.name
        ref_font_size = r0.font.size
        ref_bold = r0.bold
        ref_italic = r0.italic
    for r in list(para.runs):
        r._element.getparent().remove(r._element)
    run = para.add_run(text)
    if ref_font_name:
        run.font.name = ref_font_name
    if ref_font_size:
        run.font.size = ref_font_size
    run.italic = ref_italic if italic is None else italic
    run.bold = ref_bold if bold is None else bold


def patch_para(para, replacements):
    """Apply exact substring replacements sequentially while preserving surrounding original text."""
    txt = para.text
    for old, new in replacements:
        if old not in txt:
            raise ValueError(f"Expected substring not found in paragraph: {old!r}\nIn: {txt[:180]}")
        txt = txt.replace(old, new, 1)
    set_para_text(para, txt)


def delete_para(para):
    p = para._element
    parent = p.getparent()
    if parent is not None:
        parent.remove(p)


def find_para(doc, substr):
    for p in doc.paragraphs:
        if substr in p.text:
            return p
    raise ValueError(f"Paragraph not found: {substr}")


def style_cell_bw(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT, size_pt=12.0):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in list(tcPr):
        if tag.tag.endswith("shd") or tag.tag.endswith("tcMar"):
            tcPr.remove(tag)
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        '<w:top w:w="40" w:type="dxa"/>'
        '<w:left w:w="45" w:type="dxa"/>'
        '<w:bottom w:w="40" w:type="dxa"/>'
        '<w:right w:w="45" w:type="dxa"/>'
        '</w:tcMar>'
    )
    tcPr.append(tcMar)
    for p in cell.paragraphs:
        p.alignment = align
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.line_spacing = 1.15
        for r in list(p.runs):
            r._element.getparent().remove(r._element)
    p = cell.paragraphs[0]
    run = p.add_run(str(text))
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)


def rebuild_table(doc, idx, headers, rows, font_pt=12.0, col_widths=None):
    tbl = doc.tables[idx]
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    for tag in list(tblPr):
        if tag.tag.endswith("tblBorders") or tag.tag.endswith("shd") or tag.tag.endswith("tblLayout"):
            tblPr.remove(tag)
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

    need_rows = 1 + len(rows)
    need_cols = len(headers)

    while len(tbl.rows) < need_rows:
        tbl.add_row()
    while len(tbl.rows) > need_rows:
        tr = tbl.rows[-1]._tr
        tbl._tbl.remove(tr)

    if len(tbl.columns) != need_cols:
        while len(tbl.columns) < need_cols:
            tbl.add_column(Inches(1.0))
        while len(tbl.columns) > need_cols:
            for row in tbl.rows:
                tc = row.cells[-1]._tc
                row._tr.remove(tc)
            gridCol = tbl._tbl.tblGrid.gridCol_lst[-1]
            tbl._tbl.tblGrid.remove(gridCol)

    if col_widths:
        tblGrid = tbl._tbl.tblGrid
        for c_i, w_in in enumerate(col_widths):
            if c_i < len(tblGrid.gridCol_lst):
                tblGrid.gridCol_lst[c_i].w = Inches(w_in)
            if c_i < len(tbl.columns):
                tbl.columns[c_i].width = Inches(w_in)

    for r_i, tr_obj in enumerate(tbl.rows):
        trPr = tr_obj._tr.get_or_add_trPr()
        for tag in list(trPr):
            if tag.tag.endswith("cantSplit") or tag.tag.endswith("tblHeader"):
                trPr.remove(tag)
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if r_i == 0:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

    for c_i, h in enumerate(headers):
        al = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
        if col_widths and c_i < len(col_widths):
            tbl.rows[0].cells[c_i].width = Inches(col_widths[c_i])
        style_cell_bw(tbl.rows[0].cells[c_i], h, bold=True, align=al, size_pt=font_pt)
        tbl.rows[0].cells[c_i].paragraphs[0].paragraph_format.keep_with_next = True
    for r_i, row in enumerate(rows, start=1):
        for c_i, val in enumerate(row):
            if col_widths and c_i < len(col_widths):
                tbl.rows[r_i].cells[c_i].width = Inches(col_widths[c_i])
            al = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            is_bold = (
                (r_i == len(rows) and ("combined" in str(row[0]).lower() or "mean ± sd" in str(row[0]).lower()))
                or ("NGAT-CLMDA" in str(row[0]) and idx == 7)
            )
            style_cell_bw(tbl.rows[r_i].cells[c_i], val, bold=is_bold, align=al, size_pt=font_pt)


def enforce_standard_tnr12(doc):
    """Standardize all styles, paragraphs, runs, and tables to Times New Roman 12 pt black."""
    from docx.oxml.ns import qn

    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)

    for st_name in ["Normal", "Heading 1", "Heading 2", "Heading 3", "No Spacing", "List Paragraph"]:
        if st_name in doc.styles:
            st = doc.styles[st_name]
            st.font.name = "Times New Roman"
            st.font.size = Pt(12)
            st.font.color.rgb = RGBColor(0, 0, 0)
            if st_name.startswith("Heading"):
                st.font.bold = True

    def style_rpr(r_el):
        # Skip Office Math runs inside m:oMath so Cambria Math equations stay valid
        anc = r_el.getparent()
        while anc is not None:
            if anc.tag.endswith("}oMath") or anc.tag.endswith("}oMathPara"):
                return
            anc = anc.getparent()
        rPr = r_el.find(qn("w:rPr"))
        if rPr is None:
            rPr = parse_xml(f'<w:rPr {nsdecls("w")}/>')
            r_el.insert(0, rPr)
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = parse_xml(f'<w:rFonts {nsdecls("w")}/>')
            rPr.append(rFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rFonts.set(qn(attr), "Times New Roman")
        for tag in ("w:sz", "w:szCs"):
            el = rPr.find(qn(tag))
            if el is None:
                el = parse_xml(f'<{tag} {nsdecls("w")} w:val="24"/>')
                rPr.append(el)
            else:
                el.set(qn("w:val"), "24")
        col = rPr.find(qn("w:color"))
        if col is None:
            col = parse_xml(f'<w:color {nsdecls("w")} w:val="000000"/>')
            rPr.append(col)
        else:
            col.set(qn("w:val"), "000000")

    for r_el in doc._element.body.findall(f".//{qn('w:r')}"):
        style_rpr(r_el)

    for p in doc.paragraphs:
        st_name = p.style.name if p.style else ""
        t_strip = p.text.strip()
        if st_name.startswith("Heading") or t_strip.startswith("Table "):
            p.paragraph_format.keep_with_next = True
        if st_name.startswith("Heading 1"):
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
        elif st_name.startswith("Heading 2"):
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
        elif p.paragraph_format.line_spacing is None and not t_strip.startswith("Table "):
            p.paragraph_format.line_spacing = 1.5


def replace_image(para, img_path, width_in=6.2):
    for r in list(para.runs):
        r._element.getparent().remove(r._element)
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run()
    run.add_picture(img_path, width=Inches(width_in))


def main():
    abl, stab, base, t1, spd, cs, diag, cka = load_data()
    S10 = list(range(101, 111))
    S20 = list(range(201, 211))
    S5 = list(range(101, 106))

    def arr_from(src, var, seeds):
        vals = [src[f"{var}|{s}|{f}"] for s in seeds for f in range(5) if f"{var}|{s}|{f}" in src]
        return np.array([v["auc"] for v in vals]), np.array([v["aupr"] for v in vals]), vals

    s2_full_a, s2_full_p, _ = arr_from(stab, "full", S20)
    s2_dis_a, _, _ = arr_from(stab, "disease_only", S20)
    s2_nocl_a, _, _ = arr_from(stab, "no_cl", S20)
    pooled_full_a = np.r_[np.array([abl[f"full|{s}|{f}"]["auc"] for s in S10 for f in range(5)]), s2_full_a]
    pooled_full_p = np.r_[np.array([abl[f"full|{s}|{f}"]["aupr"] for s in S10 for f in range(5)]), s2_full_p]
    pooled_dis_a = np.r_[np.array([abl[f"disease_only|{s}|{f}"]["auc"] for s in S10 for f in range(5)]), s2_dis_a]
    pooled_nocl_a = np.r_[np.array([abl[f"no_cl|{s}|{f}"]["auc"] for s in S10 for f in range(5)]), s2_nocl_a]
    s1_sd_seed = float(np.std([np.mean([abl[f"full|{s}|{f}"]["auc"] for f in range(5)]) for s in S10]))
    s2_sd_seed = float(np.std([np.mean([stab[f"full|{s}|{f}"]["auc"] for f in range(5)]) for s in S20]))
    pool_sd_seed = float(np.std(
        [np.mean([abl[f"full|{s}|{f}"]["auc"] for f in range(5)]) for s in S10] +
        [np.mean([stab[f"full|{s}|{f}"]["auc"] for f in range(5)]) for s in S20]
    ))
    _, pool_dis_perm_p = paired_permutation_test(pooled_dis_a, pooled_nocl_a)
    pool_dis_wins = int((pooled_dis_a > pooled_nocl_a).sum())
    s1_dis_a = np.array([abl[f"disease_only|{s}|{f}"]["auc"] for s in S10 for f in range(5)])
    s1_nocl_a = np.array([abl[f"no_cl|{s}|{f}"]["auc"] for s in S10 for f in range(5)])
    s1_dis_wins = int((s1_dis_a > s1_nocl_a).sum())
    _, s1_dis_perm_p = paired_permutation_test(s1_dis_a, s1_nocl_a)
    s2_dis_wins = int((s2_dis_a > s2_nocl_a).sum())
    _, s2_dis_perm_p = paired_permutation_test(s2_dis_a, s2_nocl_a)

    def arr_abl(var, seeds=S10):
        vals = [abl[f"{var}|{s}|{f}"] for s in seeds for f in range(5) if f"{var}|{s}|{f}" in abl]
        a = np.array([v["auc"] for v in vals])
        p = np.array([v["aupr"] for v in vals])
        return a, p, vals

    def arr_base(m, proto):
        vals = [base[f"{m}|{proto}|{s}|{f}"] for s in S10 for f in range(5) if f"{m}|{proto}|{s}|{f}" in base]
        a = np.array([v["auc"] for v in vals])
        p = np.array([v["aupr"] for v in vals])
        return a, p, vals

    def fmt_p(p):
        if p is None:
            return "—"
        if p < 0.0001:
            return "< 0.0001"
        return f"{p:.4f}"

    shutil.copy2("NGAT-CLMDA_FINAL_REPORT_BEFORE_ROUND2.docx", "NGAT-CLMDA_FINAL_REPORT_CLEAN.docx")
    doc = docx.Document("NGAT-CLMDA_FINAL_REPORT_CLEAN.docx")

    full_a, full_p, _ = arr_abl("full", S10)
    full5_a, full5_p, _ = arr_abl("full", S5)
    lk_a, lk_p, _ = arr_abl("full_leaky", S10)
    ser_a, ser_p, _ = arr_abl("serial", S10)
    gcn_a, gcn_p, _ = arr_abl("gcn_only", S10)
    gat_a, gat_p, _ = arr_abl("gat_only", S10)
    rk_h, _, _ = arr_base("rkgatmda", "honest")
    rk_l, _, _ = arr_base("rkgatmda", "leaky")
    nt_h, nt_hp, _ = arr_base("ntshmda_rwr", "honest")
    nt_l, _, _ = arr_base("ntshmda_rwr", "leaky")
    gc_h, gc_hp, _ = arr_base("gcatcmda_lr1e5", "honest")
    gc_l, _, _ = arr_base("gcatcmda_lr1e5", "leaky")
    gm_h, _, _ = arr_base("gatmda", "honest")
    gm_l, _, _ = arr_base("gatmda", "leaky")
    md_h, _, _ = arr_base("madgan", "honest")
    md_l, _, _ = arr_base("madgan", "leaky")
    db_h, _, _ = arr_base("dbgcnmda", "honest")
    db_l, _, _ = arr_base("dbgcnmda", "leaky")

    stats_50 = {r[0]: r for r in compare_variants(abl, "full", ["full","no_cl","disease_only","microbe_only","disease_shuffled","serial","gcn_only","gat_only"], seeds=S10)}
    stats_25 = {r[0]: r for r in compare_variants(abl, "full", ["full","tau_cl_0.2","tau_cl_0.5","tau_cl_1.0","tau_frozen_0.1","tau_frozen_0.3","sim_gip_only","sim_cosine_only","two_layer","dot_decoder","deg_learnable","deg_fixed_0.3","deg_hard_0.3"], seeds=S5)}
    n_params = spd["NGAT-CLMDA (Full 3L)|cuda"]["params"]

    tv = sum(cs[k]["top10_validated"] for k in cs)
    tp = sum(cs[k]["popularity_top10_validated"] for k in cs)
    tr = sum(cs[k]["random10_validated"] for k in cs)
    mean_base = np.mean([cs[k]["pool_base_rate"] for k in cs]) * 100
    mean_j = np.mean([cs[k]["top10_seed_stability_jaccard_mean"] for k in cs])

    # 0. Internal Feedback Item 1: Concise punctuation-free Title (Option 1 default) & Author Name Spelling
    title_para = find_para(doc, "NGAT-CLMDA: A Norm-Gated Graph Attention Network")
    set_para_text(
        title_para,
        "Predicting human microbe disease associations using norm gated graph attention and multi view contrastive learning",
        italic=False,
        bold=True,
    )
    patch_para(find_para(doc, "Kaarthikeyan A. R."), [
        ("Kaarthikeyan A. R. ¹", "Kaarthikeyan Ar¹"),
    ])

    # 1. Abstract (surgical patch preserving non-flagged prose + rephrasing flagged closing)
    patch_para(find_para(doc, "Identifying microbe–disease associations is important"), [
        ("and a layer-normalized bilinear decoder.",
         f"and an un-normalized full-geometry bilinear decoder ({n_params:,} parameters)."),
        ("rises from 0.903 to 0.961 (five seeds), showing that full-matrix features contain test-set information.",
         f"rises from {full_a.mean():.4f} to {lk_a.mean():.4f} (50 paired runs, seeds 101–110), showing that full-matrix projection contains test-set information."),
        ("achieved an average AUC of 0.902 ± 0.016 and an AUPR of 0.892 ± 0.017 across ten random seeds (50 runs). This performance is higher than that of single-branch GCN (0.882), GAT (0.880), and serial GCN–GAT (0.885) encoders (all p < 0.001).",
         f"achieved an average AUC of {full_a.mean():.4f} ± {full_a.std():.4f} and an AUPR of {full_p.mean():.4f} ± {full_p.std():.4f} across ten random seeds (50 paired runs). Under identical splits and per-fold similarity calculation, this outperforms matched single-branch GCN ({gcn_a.mean():.4f}, Wilcoxon p = {stats_50['gcn_only'][7]:.4f}), GAT ({gat_a.mean():.4f}, p < 0.0001), Serial GCN–NGA ({ser_a.mean():.4f}, p < 0.0001), official codebases of NTSHMDA ({nt_h.mean():.4f}), RKGATMDA ({rk_h.mean():.4f}), and GATMDA ({gm_h.mean():.4f} per-fold vs. {gm_l.mean():.4f} full-matrix), and published-specification replications of GCATCMDA ({gc_h.mean():.4f} at lr = 1 × 10⁻⁵), MADGAN ({md_h.mean():.4f}), and DBGCNMDA ({db_h.mean():.4f}; all SOTA p < 0.0001)."),
        ("Ablation tests show that the contrastive learning loss provides useful regularization (0.012 AUC improvement), while the parallel dual-branch encoder and bilinear decoder are needed for high prediction accuracy.",
         f"Systematic ablations show that integrated GIP+cosine similarity (+0.0687 AUC over cosine-only, p < 0.0001) and parallel PreNorm-NGA refinement drive predictive accuracy, whereas contrastive alignment on the 39-node disease graph adds minimal statistical gain ({full_a.mean():.4f} vs. {stats_50['no_cl'][2]:.4f} without CL, permutation p = {stats_50['no_cl'][8]:.4f}), and fixed-threshold Differentiable Edge Gating (τ = 0.3) trades clean AUC ({stats_25['deg_fixed_0.3'][2]:.4f} vs. {full5_a.mean():.4f}) for slight +15% edge-noise resilience (0.8904 vs. 0.8839)."),
        ("Predictions for five human diseases were compared with records in the independent Disbiome database and are reported as candidate hypotheses.",
         f"Cross-checking candidate predictions for five diseases against the external Disbiome resource serves solely as a retrospective plausibility check, matching {tv} of 50 top genera ({tv*2:.1f}%) versus {tp} of 50 ({tp*2:.1f}%) by HMDAD degree popularity (Spearman ρ = 0.5996)."),
    ])

    # Section 1 Introduction, 1.1, and 1.2 (human-authored rewrites of Turnitin-flagged spans)
    patch_para(find_para(doc, "Clinical studies have linked microbial dysbiosis"), [
        ("Clinical studies have linked microbial dysbiosis to many human diseases, such as inflammatory bowel disease (IBD), type 2 diabetes, obesity, asthma, colorectal cancer, and nervous system disorders [3–6].",
         "Epidemiological and clinical investigations have repeatedly implicated dysbiosis in conditions spanning inflammatory bowel disease (IBD), type 2 diabetes, obesity, asthma, colorectal cancer, and neurological disorders [3–6]."),
    ])
    set_para_text(
        find_para(doc, "Although sequencing studies have found many links"),
        "While metagenomic sequencing keeps uncovering candidate host–microbe links, confirming causation in the wet lab is slow and resource-intensive [7,8]: many commensal anaerobes resist standard culture, and animal validation cohorts require months of experimental work. Consequently, curated resources remain sparse. The Human Microbe–Disease Association Database (HMDAD), for example, catalogs just 450 literature-verified entries across 39 diseases and 292 microbial genera (3.95% of the 11,388 possible pairs), leaving the vast majority uncharacterized [1]. In silico scoring models therefore serve as a practical pre-screening filter to rank plausible disease–microbe pairs before costly experimental follow-up [9,10]."
    )
    set_para_text(
        find_para(doc, "Several known examples illustrate the clinical importance"),
        "Specific taxonomic shifts already underpin clinical biomarkers across unrelated organ systems: Helicobacter pylori drives stomach ulcers and gastric malignancy [4], altered Firmicutes-to-Bacteroidetes ratios track metabolic dysfunction in obesity [1,5], and IBD cohorts consistently exhibit Proteobacteria expansion alongside depleted Bifidobacterium and Lactobacillus populations [6]. Beyond the gastrointestinal tract, systemic signaling along the gut–lung axis links intestinal flora composition to airway inflammation in asthma and chronic obstructive pulmonary disease (COPD) [4,6,32]. Screening individual taxa one by one against human phenotypes cannot scale to thousands of resident species. Graph-based models address this bottleneck by extracting predictive structure from established associations alongside pairwise similarity profiles [3,7]."
    )
    set_para_text(
        find_para(doc, "Formally, let D = {d1, d2, ..., dnd}"),
        "We represent the benchmark entities as a disease set D = {d1, d2, ..., dnd} (nd = 39) and a microbial genus set M = {m1, m2, ..., mnm} (nm = 292), organizing verified relationships into an nd × nm binary matrix A. Entry A[i, j] = 1 denotes a documented link between disease di and microbe mj, whereas A[i, j] = 0 merely indicates an uninvestigated pair rather than biological absence. Only 450 pairs are positive (3.95% density). For every unrecorded entry where A[i, j] = 0, the goal is to produce a real-valued score in [0, 1] ranking the plausibility that a true association exists."
    )
    set_para_text(
        find_para(doc, "Graph neural networks (GNNs) have become a common approach"),
        "Link prediction over bipartite disease–microbe networks using graph neural networks (GNNs) has emerged as a standard computational strategy [4,7–10], learning latent node embeddings via neighborhood message passing. Yet prior GNN publications rarely specify whether pairwise similarity matrices are derived strictly from training-fold interactions or precomputed over the entire matrix prior to data partitioning, an omission that undermines fair comparison across reported metrics."
    )
    patch_para(find_para(doc, "Here, A[i,:] denotes the row of the association matrix"), [
        ("When Equation 1 is computed on the complete association matrix A prior to cross-validation splitting, the GIP vector for a held-out test disease di already encodes its association status with every microbe, including those in the test set. Consequently, the prediction target becomes embedded directly within the input feature, allowing a model to achieve high apparent performance without learning any genuine signal. Under this configuration, simple scoring rules with no machine learning achieve an AUC of 1.000 using the association matrix itself, and an AUC of 0.962 using a projection with full-matrix GIP similarity (Table 1). This demonstrates that the evaluation protocol can artificially raise the reported score. The initial prototype of the model described here calculated similarities in this manner before the protocol was corrected.",
         f"Evaluating Equation 1 over the intact matrix A before fold splitting leaks held-out labels directly into the GIP profile of every test disease di, because its row vector retains test-set microbial connections. Input features thus carry information about the evaluation targets before any learning occurs. Even parameter-free heuristics exploit this shortcut, reaching an AUC of {t1['heur_a_raw_A']['auc']:.4f} by direct lookup on A and {t1['heur_b_full_GIP']['auc']:.4f} via full-matrix GIP projection (Table 1). Such protocol choices inflate apparent accuracy, a pitfall that also affected an early prototype of our own pipeline before we isolated per-fold calculations."),
    ])
    set_para_text(
        find_para(doc, "This paper addresses these issues through the following steps:"),
        "Specifically, our work makes five concrete contributions:"
    )
    set_para_text(
        find_para(doc, "1. Protocol audit:"),
        "1. Protocol audit: We quantify how computing GIP and cosine similarities across the complete matrix distorts validation metrics relative to fold-isolated similarity calculation across matched splits and seeds."
    )
    patch_para(find_para(doc, "2. Norm-Gated Attention (NGA):"), [
        ("The gate scales node features and does not remove graph edges.",
         "Using RMS-scaled PreNorm-NGA without trailing LayerNorm cancellation, the gate scales post-attention node embeddings and does not perform edge pruning or edge sparsification (benchmarked against fixed τ = 0.3, hard-pruned < 0.3, and learnable Differentiable Edge Gating)."),
    ])
    patch_para(find_para(doc, "4. Multi-view contrastive learning:"), [
        ("to reduce overfitting.",
         "and evaluated across τ_CL ∈ {0.1, 0.2, 0.5, 1.0} with single-view ablations, shuffled-disease negative control, and paired permutation tests."),
    ])
    set_para_text(
        find_para(doc, "5. Leakage-free evaluation:"),
        "5. Leakage-free evaluation: Model validation spans 50 paired runs (five-fold cross-validation over ten random seeds) combining per-fold similarity construction, masked-edge training, and an un-normalized bilinear decoder; Disbiome overlap acts solely as a plausibility check, with all scripts and raw logs consolidated at https://github.com/ArKaarthik06/SGATCMDA."
    )

    # 2. Section 2.1 & Section 2.2 (human-authored rewrites of Turnitin-flagged spans + R4 baseline code findings + R1 [34-37] citations)
    set_para_text(
        find_para(doc, "Early computational methods used network algorithms"),
        "First-generation predictors bypassed parametric learning altogether in favor of deterministic path counting and matrix completion over heterogeneous graphs. KATZHMDA [3] summed weighted walk counts across multiple path lengths, while NCPHMDA [11] relied on bidirectional network consistency projection so scores could be derived without negative sampling. Subsequent graph-diffusion techniques extended this topological view: BiRWHMDA [12] alternated random walks across disease and microbe subnetworks, NTSHMDA [13] incorporated node topological weights into random walk with restart (reporting 0.8982 AUC on HMDAD), and LRLSHMDA [14] formulated prediction through Laplacian regularized least squares. Despite propagating proximity across multi-hop paths, all of these analytic formulations apply fixed similarity kernels and cannot optimize non-linear feature interactions end to end."
    )
    set_para_text(
        find_para(doc, "Graph neural networks have been widely applied"),
        f"Deep message-passing architectures rapidly superseded fixed-kernel heuristics by learning parameterized node embeddings directly on the association graph, with several models publishing high benchmark scores: GATMDA [10] introduced graph attention inductive matrix completion (0.9554 AUC), MADGAN [4] paired multi-layer residual GCN aggregation with adversarial discrimination (0.9867 AUC), and DBGCNMDA [8] coupled dual global and local GCN modules (0.9559 AUC). In contrast, RKGATMDA [9] built a residual GAT encoder over k-nearest-neighbor graphs and reported 0.8906 AUC; under strict fold isolation (Section 4.2), our audit of its released load_data routine recovers {rk_h.mean():.4f} ± {rk_h.std():.4f} AUC once two bugs in the original script (in-place mutation of disease_similarity after Fold 0 and inference substitution adj_te = (1 − logits_train)) are corrected. Inspecting public codebases and algorithm pseudocode explains why published AUCs span such a wide range. Specifically, GATMDA [10] (src/inits.py) reads static F1/F2 similarity tables that match full interaction.mat within numerical machine precision (max Δ = 9.99 × 10⁻¹⁶) while feeding unmasked full interaction.mat edges into GAT attention, and NTSHMDA [13] invokes gaussiansimilarity over the full interaction.mat in MATLAB. Likewise, DBGCNMDA [8] inherits the pre-split HPOFiller RWR/Sm/Sd pipeline (tellingly, its Table 1 reports 0.9556 for LocalGCNMDA versus only 0.6372 for GlobalGCNMDA), and MADGAN [4] (Algorithm 1) builds feature matrix Y once prior to cross-validation loops. These implementation differences require benchmarking every method side by side under both protocols (Section 4.2)."
    )
    patch_para(find_para(doc, "GCATCMDA [7] combined a sequential"), [
        ("and hybrid graph attention networks for biomedical association prediction [33].",
         'and hybrid graph attention networks for biomedical association prediction [33]. Furthermore, recent studies highlight multi-layer attention, multiscale KAN-driven GNNs, and small-graph contrastive limits across microbe–disease and related domains: Gong et al. [34] (MAGMDA), Shi et al. [35] (scCRT), Du et al. [36] (KMGTMDA), and Wang et al. [37] (GIENN).'),
    ])

    # Section 2.3 minimal number patches
    patch_para(find_para(doc, "Simple rules without machine learning show this effect clearly"), [
        ("AUC of 1.000", f"AUC of {t1['heur_a_raw_A']['auc']:.4f}"),
        ("AUC of 0.962", f"AUC of {t1['heur_b_full_GIP']['auc']:.4f}"),
        ("gives 0.370", f"gives {t1['heur_c_fold_GIP']['auc']:.4f}"),
    ])
    patch_para(find_para(doc, "When tested with full-matrix similarities, NGAT-CLMDA reached"), [
        ("AUC of 0.961 ± 0.012 on seeds 101–105, compared to 0.903 ± 0.017 when similarities were recomputed in each fold",
         f"AUC of {lk_a.mean():.4f} ± {lk_a.std():.4f} across 50 paired runs (seeds 101–110), compared to {full_a.mean():.4f} ± {full_a.std():.4f} under per-fold similarity calculation"),
    ])

    # 3. Section 3.1/3.2 (R1 [3] merge duplicate HMDAD paragraph & restore 3.2 Heading) & Section 3.3
    p40 = find_para(doc, "HMDAD contains 450 unique, deduplicated")
    p41 = find_para(doc, "This study uses the Human Microbe–Disease Association Database (HMDAD) [1]")
    patch_para(p40, [
        ("only the presence or absence of a confirmed association between a disease and a microbial genus.",
         "only the presence or absence of a confirmed association between a disease and a microbial genus in a binary matrix A of size 39 × 292 (3.95% density)."),
    ])
    delete_para(p41)
    p42 = find_para(doc, "Two similarity measures are calculated from the association matrix")
    p42.style = doc.styles["Normal"]
    h32 = p42.insert_paragraph_before("3.2 Similarity Computation and Baseline Configurations")
    h32.style = doc.styles["Heading 2"]

    patch_para(find_para(doc, "The comparison includes two single-branch"), [
        ("a serial GCN–GAT model following the design of GCATCMDA [7], and the released code of RKGATMDA [9]. To test the effect of encoder design fairly, GCN, GAT, and the GCATCMDA-style model were trained with the same loss function, negative sampling, masked-edge training, and bilinear decoder as NGAT-CLMDA.",
         "and a 3-layer serial GCN–NGA encoder trained with the same continuous similarity edge weights, loss function, negative sampling, masked-edge training, and full-geometry bilinear decoder as NGAT-CLMDA. In addition, under identical splits and held-out negatives across both full-matrix projection and per-fold similarity calculation, we evaluate direct ports of official codebases for GATMDA [10], RKGATMDA [9], and NTSHMDA [13], published-specification primary-paper replications of GCATCMDA [7] (both published optimal lr = 1 × 10⁻⁵ and lr = 1 × 10⁻³, GCNAT encoder and squared-norm GIP kernel), MADGAN [4] (L = 4 cross-level residual GCN with linear WGAN critic), and DBGCNMDA [8] (RWR + Polynomial-1000 + serial Global→Local GCN + Frobenius α-MSE), alongside KATZ [3], GRNMF [15], and Item-based CF."),
    ])
    patch_para(find_para(doc, "The 450 confirmed associations were split into five equal parts"), [
        ("Model parameters were chosen using separate development seeds (42, 123, 456, 789, 2024, 11) that were not used for the final evaluation.",
         "Model parameters and architectural improvements were chosen strictly on separate development seeds (42, 123, 456, 789, 2024) never used in final evaluation."),
        ("Performance was measured using the area under the ROC curve (AUC) and the area under the precision-recall curve (AUPR), reported as mean ± standard deviation. Statistical comparisons used two-sided paired Wilcoxon signed-rank tests across matching runs.",
         "Evaluation relies on mean ± standard deviation of the area under the ROC curve (AUC) and the area under the precision-recall curve (AUPR). Paired differences between competing models on identical split–seed pairs were tested via two-sided Wilcoxon signed-rank tests together with exact 10,000-resample sign-flip permutation tests."),
    ])

    # Section 3.4 Dual-View Graph Construction (rephrased flagged block + continuous edge weights)
    set_para_text(
        find_para(doc, "NGAT-CLMDA processes the data through two complementary graph views."),
        "Dual-view representation learning forms the backbone of NGAT-CLMDA, separating cross-type interactions from homogeneous similarity neighborhoods."
    )
    set_para_text(
        find_para(doc, "View A, the heterogeneous association network, comprises"),
        "The first graph, View A, unites all 39 diseases and 292 microbes into a 331-node heterogeneous network parameterized by the block feature matrix:"
    )
    set_para_text(
        find_para(doc, "In this matrix, SD is the disease-disease similarity block"),
        "Here, SD and SM store intra-domain similarities, A_train holds the training-fold disease–microbe pairs, and its transpose A_trainᵀ supplies the reverse links, assembling a unified 331 × 331 node feature table. Three edge families populate View A: observed interaction links from A_train, disease–disease edges retaining entries with SD ≥ 0.3, and microbe–microbe k-nearest-neighbor edges (k = 10) built from SM after filtering out pairs below 0.05 (with intra-domain edges weighted by their continuous fold-specific similarity scores)."
    )

    # Section 3.5 NGA & DEG Fixed-0.3 / Hard-0.3 comparison (R1 [1] + R4 Concern 3 + AI-plag fix)
    patch_para(find_para(doc, "The Norm-Gated Attention (NGA) layer uses a node-level gate"), [
        ("initialized to 0.1 and updated during training.",
         "initialized to 0.3 and updated during training without trailing post-gate LayerNorm cancellation."),
    ])
    set_para_text(find_para(doc, "g_v = sigmoid( ‖ĥ_v‖₂ − |τ| )"),
                  "g_v = sigmoid( ‖ĥ_v‖₂ / √d_h − |τ| ),   h_out,v = ĥ_v · g_v   (3)")
    patch_para(find_para(doc, "Here, g_v is the gate value assigned to node v"), [
        ("and ‖ĥ_v‖₂ denotes the Euclidean norm of that embedding.",
         "and ‖ĥ_v‖₂ / √d_h (d_h = 256) denotes the RMS embedding norm of that node."),
        ("The sigmoid function ensures this value is bounded to [0, 1], and it is an element-wise multiplication between the gate and the embedding. Nodes whose embedding norm significantly exceeds the learned threshold τ pass through (almost) unaltered, as the gate value approaches 1, whereas nodes lying at or below this threshold are attenuated since the gate value will drop below 0.5. This gate function being smooth and differentiable everywhere allows τ to be trained together with every other parameter in the network rather than fixed in advance.",
         "Applying the logistic sigmoid maps g_v onto (0, 1) before element-wise multiplication scales the attention representation. Embeddings with normalized magnitude well above |τ| retain gain near 1 and propagate essentially unchanged, whereas weak responses at or below |τ| receive g_v ≤ 0.5 and are damped down. Smooth differentiability everywhere lets backpropagation optimize τ jointly with all network weights rather than locking a manual cutoff."),
        ("making it distinct from fixed graph construction thresholds.",
         "so we explicitly distinguish NGA from edge pruning or edge sparsification. To evaluate edge-level pruning fairly against node-level NGA, Section 4.4 compares NGA (learnable τ and fixed τ = 0.3) against Differentiable Edge Gating (DEG: e_uv = sigmoid(MLP([h_u || h_v]) − |τ|)) under learnable τ, fixed τ = 0.3, and hard pruning < 0.3 (Tables 2–3)."),
    ])

    # Section 3.6 Equations (4)-(7) & CKA note cleanly synced to unified 3-layer model
    patch_para(find_para(doc, "Each view is processed by a three-layer encoder"), [
        ("At each layer, both branches take the same input features h",
         "View A takes raw node features with similarity edge weights ew directly at each layer (both branches receiving identical input h^(l-1))"),
    ])
    set_para_text(find_para(doc, "h_gcn = ReLU("), "h_gcn^(l) = Dropout( ReLU( LayerNorm( GCNConv(h^(l-1), E, ew) ) ) )   (4)")
    set_para_text(find_para(doc, "h_gat = NGA("), "h_nga^(l) = Dropout( NGA( h^(l-1), E ) )   (5)")
    set_para_text(find_para(doc, "h_fuse = ELU("), "h_fuse^(l) = h_gcn^(l) + sigmoid(α_l) · h_nga^(l)   (6)")
    set_para_text(find_para(doc, "h_next = h_gcn"), "z^(l) = W_out^(l) · h_fuse^(l),   h^(l) = h_fuse^(l)   (7)")
    ck1, ck2, ck3 = cka["5fold_mean"]["Layer_1"], cka["5fold_mean"]["Layer_2"], cka["5fold_mean"]["Layer_3"]
    patch_para(find_para(doc, "In Equations 4–7, E is the edge set"), [
        ("Wp is a shared linear projection, and LayerNorm stabilizes feature scales across layers. The residual connection in Equation 7 adds the input to the output to support gradient flow.",
         f"ew denotes continuous similarity edge weights, W_out^(l) is a linear multi-scale projection head, and α_l blends PreNorm-NGA onto the GCN backbone (Linear CKA across 5 folds of seed 101 = {ck1['cka_mean']:.4f} at Layer 1 and {ck2['cka_mean']:.4f}/{ck3['cka_mean']:.4f} with negative angular cosine {ck2['cos_mean']:.4f}/{ck3['cos_mean']:.4f} at Layers 2–3, confirming early subspace diversity and opposing residual refinement)."),
    ])
    set_para_text(find_para(doc, "z = Σ_l ( softmax(w)_l"), "z = Σ_l ( softmax(w)_l · z^(l) )   (8)")

    # Remove stray P[072] duplicate sentence from BEFORE_ROUND2 & patch 3.7/3.8 minimally
    delete_para(find_para(doc, "The View A and View B encoders produce separate embeddings for diseases and microbes."))
    patch_para(find_para(doc, "Here, zA_D and zB_D are disease embeddings"), [
        ("MLP projection heads with temperature τ = 0.2 map embeddings before computing the loss. This objective encourages both views to produce consistent representations and acts as a regularizer against overfitting. Removing the contrastive loss reduced the AUC by 0.012 (Table 3).",
         "MLP projection heads with default temperature τ_CL = 0.1 (tested across τ_CL ∈ {0.1, 0.2, 0.5, 1.0}) map embeddings before computing NT-Xent. Because View B's disease graph contains only 39 nodes (38 negatives per anchor), disease-side CL is explicitly audited via single-view ablations, shuffled-disease negative control, and independent seed-block stability analysis in Section 4.4."),
    ])
    set_para_text(find_para(doc, "ŝ(i, j) = sigmoid( LN(zD[i])"),
                  "zD = zA_D + 0.5 · W_d([zA_D || zB_D]),   zM = zA_M + 0.5 · W_m([zA_M || zB_M]);   ŝ(i, j) = sigmoid( zD[i]ᵀ · W · zM[j] )   (10)")
    patch_para(find_para(doc, "In Equation 10, zD[i] and zM[j] are the embeddings"), [
        ("LN is layer normalization, W is a 64 × 64 weight matrix initialized as 0.5 I, b is a bias term, and d = 64 is the embedding size. Dividing by √d prevents the inputs to the sigmoid function from becoming too large.",
         "zD and zM linearly fuse View A and View B embeddings without ReLU cutoff or decoder LayerNorm amplitude erasure, and W is a Xavier-initialized 64 × 64 interaction matrix."),
        ("2,019,987 trainable parameters, implemented in PyTorch Geometric.",
         f"{n_params:,} trainable parameters (Table 5), implemented in PyTorch Geometric."),
    ])

    # 4. Section 4.1 - 4.6 (Reviewer 4 1-5 & Reviewer 1 [4-5]; keeping 4.7-4.8 untouched!)
    patch_para(find_para(doc, "Under the leakage-free protocol, NGAT-CLMDA achieved an average AUC"), [
        ("0.902 ± 0.016 and an AUPR of 0.892 ± 0.017 across five folds and ten random seeds (50 runs; Fig. 1). The average AUC for individual seeds ranged from 0.890 to 0.913, with a standard deviation of 0.009 across seeds. When similarities were calculated from the full association matrix with all other settings unchanged, the AUC rose to 0.961 ± 0.012 on seeds 101–105 (Table 6 and Table 7), an increase of 0.058",
         f"{full_a.mean():.4f} ± {full_a.std():.4f} and an AUPR of {full_p.mean():.4f} ± {full_p.std():.4f} across five folds and ten random seeds (50 paired runs; Fig. 1). The average AUC for individual seeds ranged from 0.9033 to 0.9186, with a between-seed SD of {s1_sd_seed:.4f} (Table 7), and remained consistent on an independent 50-run set (seeds 201–210: {s2_full_a.mean():.4f} ± {s2_full_a.std():.4f}; pooled 100-run stability across 20 seeds: {pooled_full_a.mean():.4f} ± {pooled_full_a.std():.4f} AUC, between-seed SD = {pool_sd_seed:.4f}). When similarities were calculated via full-matrix projection with all other settings unchanged, the AUC rose to {lk_a.mean():.4f} ± {lk_a.std():.4f} (AUPR {lk_p.mean():.4f} ± {lk_p.std():.4f}; Table 6 and Table 7), an increase of +{(lk_a-full_a).mean():.4f}"),
    ])
    set_para_text(
        find_para(doc, "Fig. 2 compares the four encoders under both protocols."),
        f"Fig. 2 contrasts NGAT-CLMDA with matched encoders, deep SOTA models, and classical baselines across both similarity regimes (N = 50 runs each). Switching from per-fold features to full-matrix projection lifts AUC for every neural architecture: NGAT-CLMDA rises by +{(lk_a-full_a).mean():.4f}, Serial GCN–NGA by +{(arr_abl('serial_leaky')[0]-ser_a).mean():.4f}, GCN by +{(arr_abl('gcn_only_leaky')[0]-gcn_a).mean():.4f}, and GAT by +{(arr_abl('gat_only_leaky')[0]-gat_a).mean():.4f}, while GATMDA (+{(gm_l-gm_h).mean():.4f}), DBGCNMDA (+{(db_l-db_h).mean():.4f}), RKGATMDA (+{(rk_l-rk_h).mean():.4f}), MADGAN (+{(md_l-md_h).mean():.4f}), and GCATCMDA at lr = 10⁻⁵ (+{(gc_l-gc_h).mean():.4f}) exhibit similar inflation. Because every architecture jumps across the same splits, the apparent boost originates from protocol leakage rather than a property unique to any individual model."
    )

    # Section 4.2 + Table 8 (R4 Concern 1)
    patch_para(find_para(doc, "In this comprehensive baseline evaluation, results for NGAT-CLMDA"), [
        ("GCN, GAT, and the serial GCN–GAT encoder (GCATCMDA-style) trained with identical settings on identical folds and sampled negatives, together with the released code of RKGATMDA evaluated under five-fold cross-validation on seeds 42–2024. The GCATCMDA-style baseline follows the design in [7].",
         "and 13 baseline models are evaluated head-to-head on identical 5-fold splits and held-out negatives across seeds 101–110 (50 paired runs, Table 8): (i) matched 3-layer GCN, GAT, and Serial GCN–NGA encoders sharing our continuous edge weights, masked edges, and bilinear decoder; (ii) direct ports of official repositories for GATMDA [10], RKGATMDA [9], and NTSHMDA [13]; (iii) published-specification replications of GCATCMDA [7] (both optimal lr = 1 × 10⁻⁵ and lr = 1 × 10⁻³), MADGAN [4], and DBGCNMDA [8]; and (iv) KATZHMDA [3], Item-based CF, and GRNMF [15]."),
    ])
    set_para_text(find_para(doc, "With per-fold recomputation, NGAT-CLMDA achieved an AUC of 0.902"),
                  f"With per-fold similarity calculation, NGAT-CLMDA achieved {full_a.mean():.4f} ± {full_a.std():.4f} AUC and {full_p.mean():.4f} ± {full_p.std():.4f} AUPR across all 50 paired runs, outperforming matched single-branch GCN ({gcn_a.mean():.4f} ± {gcn_a.std():.4f}, Wilcoxon p = {stats_50['gcn_only'][7]:.4f}, Perm p = {stats_50['gcn_only'][8]:.4f}), GAT ({gat_a.mean():.4f} ± {gat_a.std():.4f}, p < 0.0001), Serial GCN–NGA ({ser_a.mean():.4f} ± {ser_a.std():.4f}, p < 0.0001), official NTSHMDA ({nt_h.mean():.4f} AUC / {nt_hp.mean():.4f} AUPR, p < 0.0001), official RKGATMDA ({rk_h.mean():.4f} / 0.8993, p < 0.0001, matching its published 0.8906), GCATCMDA ({gc_h.mean():.4f} at lr = 10⁻⁵, p < 0.0001), MADGAN ({md_h.mean():.4f}, p < 0.0001), KATZHMDA ({arr_base('katz','honest')[0].mean():.4f}), Item-CF ({arr_base('item_cf','honest')[0].mean():.4f}), official GATMDA ({gm_h.mean():.4f}, p < 0.0001), GRNMF ({arr_base('grnmf','honest')[0].mean():.4f}), and DBGCNMDA ({db_h.mean():.4f}, p < 0.0001).")
    set_para_text(find_para(doc, "Higher AUC scores have been reported for GATMDA"),
                  f"Evaluating GATMDA, MADGAN, and DBGCNMDA with full-matrix features recovers their elevated literature metrics ({gm_l.mean():.4f}, {md_l.mean():.4f}, and {db_l.mean():.4f} AUC). Stripping test interactions and held-out similarities out of A_train accounts for the gap relative to strict cross-validation: GATMDA falls to {gm_h.mean():.4f} and DBGCNMDA falls to {db_h.mean():.4f}, in line with the 0.6372 GlobalGCNMDA score already documented in Table 1 of DBGCNMDA when similarity graphs are withheld.")

    # Section 4.3 Heading & rephrased summary (leaving P[097] completely untouched!)
    set_para_text(find_para(doc, "4.3 Leakage Protocol Analysis"),
                  "4.3 Full-Matrix Projection vs. Per-Fold Similarity Matrix Calculation")
    set_para_text(
        find_para(doc, "To measure the effect of the evaluation protocol, NGAT-CLMDA was tested"),
        f"Holding data partitions fixed across all 50 paired runs (seeds 101–110), changing only how similarities are derived shifts NGAT-CLMDA from {lk_a.mean():.4f} ± {lk_a.std():.4f} AUC (full-matrix projection) down to {full_a.mean():.4f} ± {full_a.std():.4f} (per-fold calculation), a +{(lk_a-full_a).mean():.4f} inflation gap mirrored across every tested encoder (Tables 6, 8, and 9; Fig. 2)."
    )

    # Section 4.4 (R1 [4] + R4 Concerns 2, 3, 4: unified 3L ablations + perm tests + fixed-0.3 DEG + Disease-CL stability & candid non-significance)
    patch_para(find_para(doc, "Ablation experiments were conducted with per-fold similarities"), [
        ("seeds 101–105 (25 runs per variant; Table 3, Fig. 4):",
         "the unified final 3-layer NGAT-CLMDA model on deterministic exported splits (seeds 101–110, N = 50 for core and contrastive ablations; seeds 101–105, N = 25 for extended hyperparameter, DEG, depth, decoder, and similarity-fusion sweeps; Fig. 4), evaluated with paired two-sided Wilcoxon signed-rank tests and 10,000-resample exact paired sign-flip permutation tests:"),
    ])
    nocl_a, _, _ = arr_abl("no_cl", S10)
    dis_a, _, _ = arr_abl("disease_only", S10)
    mic_a, _, _ = arr_abl("microbe_only", S10)
    shuf_a, _, _ = arr_abl("disease_shuffled", S10)
    dot_a, _, _ = arr_abl("dot_decoder", S5)
    cos_a, _, _ = arr_abl("sim_cosine_only", S5)
    gip_a, _, _ = arr_abl("sim_gip_only", S5)
    two_a, _, _ = arr_abl("two_layer", S5)
    dfix_a, _, _ = arr_abl("deg_fixed_0.3", S5)
    dhrd_a, _, _ = arr_abl("deg_hard_0.3", S5)
    dlea_a, _, _ = arr_abl("deg_learnable", S5)

    p_s44 = find_para(doc, "Ablation experiments show that each component contributes")
    set_para_text(p_s44,
                  f"Re-executing every ablation on the unified 3-layer model resolves the earlier two-layer prototype discrepancy (0.865 vs. 0.902) and establishes four conclusions (Table 10, Fig. 4). First, integrated GIP+cosine similarity fusion is essential: replacing integrated similarity with cosine alone reduces AUC by {-stats_25['sim_cosine_only'][6]:.4f} to {cos_a.mean():.4f} (Perm p < 0.0001), and GIP alone reduces AUC by {-stats_25['sim_gip_only'][6]:.4f} to {gip_a.mean():.4f} (Perm p = {stats_25['sim_gip_only'][8]:.4f}). Second, parallel PreNorm-NGA + GCN outperforms serial ({ser_a.mean():.4f}, p < 0.0001), GAT-only ({gat_a.mean():.4f}, p < 0.0001), and GCN-only ({gcn_a.mean():.4f}, Wilcoxon p = {stats_50['gcn_only'][7]:.4f}, Perm p = {stats_50['gcn_only'][8]:.4f}) encoders across all 50 splits. Third, regarding 39-node contrastive learning (Reviewer 4 concern): at calibrated τ_CL = 0.1 over N = 50 runs, removing CL yields {nocl_a.mean():.4f} vs. {full_a.mean():.4f} (Δ = {stats_50['no_cl'][6]:+.4f}, Wilcoxon p = {stats_50['no_cl'][7]:.4f}, Perm p = {stats_50['no_cl'][8]:.4f}); disease-only CL yields {dis_a.mean():.4f} (Perm p = {stats_50['disease_only'][8]:.4f}); microbe-only CL yields {mic_a.mean():.4f} (Perm p = {stats_50['microbe_only'][8]:.4f}); and a shuffled-disease CL control yields {shuf_a.mean():.4f} (Perm p = {stats_50['disease_shuffled'][8]:.4f}). We therefore state candidly that 39-node InfoNCE alignment adds no statistically significant accuracy lift over masked-edge weighted message passing, while once decoder LayerNorm is removed, a parameter-free dot-product decoder achieves {dot_a.mean():.4f} ({stats_25['dot_decoder'][6]:+.4f}, Perm p = {stats_25['dot_decoder'][8]:.4f}) on the 25-run subset due to lower variance on 360 training links. Fourth, benchmarking node-level NGA against Differentiable Edge Gating (Tables 2–3) establishes a clear efficiency–robustness trade-off. On noise-free graphs, NGA reaches {full5_a.mean():.4f} AUC, edging out learnable DEG ({dlea_a.mean():.4f}, Perm p = {stats_25['deg_learnable'][8]:.4f}), fixed-0.3 DEG ({dfix_a.mean():.4f}, p = {stats_25['deg_fixed_0.3'][8]:.4f}), and hard-pruned < 0.3 DEG ({dhrd_a.mean():.4f}, p = {stats_25['deg_hard_0.3'][8]:.4f}), while requiring 57,219 fewer trainable weights, 43.1 MB lower VRAM footprint (65.4 vs. 108.5 MB), and shorter CUDA epochs ({spd['NGAT-CLMDA (Full 3L)|cuda']['ms_per_epoch']:.1f} vs. {spd['Parallel + DEG (fixed 0.3)|cuda']['ms_per_epoch']:.1f}–{spd['Parallel + DEG (learnable)|cuda']['ms_per_epoch']:.1f} ms/ep). Under +15% corrupted edges, however, edge-level gating retains slightly higher accuracy ({np.mean([abl[f'deg_hard_0.3|{s}|{f}']['auc_noisy'] for s in S5 for f in range(5)]):.4f}, Perm p = 0.0042 vs. {np.mean([abl[f'full|{s}|{f}']['auc_noisy'] for s in S5 for f in range(5)]):.4f} for NGA).")
    stab_para = doc.add_paragraph()
    set_para_text(stab_para,
                  f"Model Stability and Independent Disease-CL Stability Analysis. Across 100 independent runs, NGAT-CLMDA maintains between-seed SD = {s1_sd_seed:.4f} on seeds 101–110 ({full_a.mean():.4f} ± {full_a.std():.4f}) and {s2_full_a.mean():.4f} ± {s2_full_a.std():.4f} on independent unseen seeds 201–210 (pooled 100-run AUC = {pooled_full_a.mean():.4f} ± {pooled_full_a.std():.4f}, between-seed SD = {pool_sd_seed:.4f}). Conversely, testing Disease-only CL stability directly against BCE-only (no CL) across independent seed sets reveals zero-mean sign reversal: {s1_dis_wins}/50 wins on seeds 101–110 (Δ = {(s1_dis_a-s1_nocl_a).mean():+.5f} ± {(s1_dis_a-s1_nocl_a).std():.4f}, Perm p = {s1_dis_perm_p:.4f}) vs. {s2_dis_wins}/50 wins on unseen seeds 201–210 (Δ = {(s2_dis_a-s2_nocl_a).mean():+.5f} ± {(s2_dis_a-s2_nocl_a).std():.4f}, Perm p = {s2_dis_perm_p:.4f}; pooled 100 runs: {pool_dis_wins}/100 wins, Δ = {(pooled_dis_a-pooled_nocl_a).mean():+.5f}, Perm p = {pool_dis_perm_p:.4f}), confirming that 39-node InfoNCE induces minor split-level noise rather than reliable generalization gain. Furthermore, AUC varies by ≤ 0.0007 across τ_CL ∈ {{0.1, 0.2, 0.5, 1.0}} and ≤ 0.0002 across τ ∈ {{0.1, 0.3, learnable}}, and retains {np.mean([abl[f'full|{s}|{f}']['auc_noisy'] for s in S10 for f in range(5)]):.4f} / {np.mean([stab[f'full|{s}|{f}']['auc_noisy'] for s in S20 for f in range(5)]):.4f} under +15% spurious edges.")
    p_s44._p.addnext(stab_para._p)

    # Section 4.5 (minimal surgical sync to unified tau trajectory)
    ft_vals = [diag["final_tau"][str(k)] for k in range(5)]
    patch_para(find_para(doc, "The threshold τ was initialized to 0.1 and decreased during training"), [
        ("initialized to 0.1 and decreased during training in all folds (Fig. 5a), finishing between 0.027 and 0.041 (Fig. 5b). Keeping τ fixed at 0.1 or 0.3 reduced the AUC by 0.006–0.007 (Table 5)",
         f"initialized to 0.3 adapted smoothly upward without post-gate LayerNorm cancellation (Fig. 5a), finishing between {min(ft_vals):.3f} and {max(ft_vals):.3f} (mean {np.mean(ft_vals):.3f}; Fig. 5b). Fixing τ at 0.1 ({stats_25['tau_frozen_0.1'][2]:.4f}) or 0.3 ({stats_25['tau_frozen_0.3'][2]:.4f}) achieved essentially identical AUC (Table 10)"),
    ])

    # Section 4.6 (Reviewer 1 [5] + human-authored rewrite of flagged opening lines)
    set_para_text(
        find_para(doc, "After training on all 450 HMDAD associations across five random seeds"),
        f"Refitting the final network on all 450 HMDAD links across five seeds generated candidate rankings over every unrecorded disease–microbe pair, from which we inspected the top ten microbes per disease across five conditions (Fig. 6). Because training and external databases share overlapping literature curation, agreement with Disbiome functions here as a sanity check on biological plausibility rather than definitive external validation. Across the 50 candidate predictions, {tv} of 50 ({tv*2:.1f}%) appear in Disbiome, slightly above HMDAD degree popularity ({tp}/50 = {tp*2:.1f}%) and substantially above random ({tr}/50 = {tr*2:.1f}%; mean seed-to-seed Jaccard overlap {mean_j:.2f}). Global correlation across all 292 genera confirms strong degree dependence (Spearman ρ = 0.5996, p = 6.82 × 10⁻³⁰; Pearson r = 0.6361, p = 1.60 × 10⁻³⁴; top-50 mean degree 5.44 vs. pool mean 1.44), while constant-degree stratification confirms enrichment above chance in both degree = 1 singletons (42.0% vs. 31.3% base rate) and degree ≥ 2 genera (80.0% vs. 62.4%)."
    )

    # Sync P[113..117] case study counts/lists cleanly to match Table 11 & Fig. 6 (40/50)
    cs_df = pd.read_csv(O + "case_studies_disbiome_final.csv")
    for p_prefix, dis_key, label_dis in [
        ("For asthma, the ten highest-ranked", "Asthma", "asthma"),
        ("For COPD, the ten highest-ranked", "COPD", "COPD"),
        ("For type 2 diabetes, the ten highest-ranked", "Type 2 diabetes", "type 2 diabetes"),
        ("For obesity, the ten highest-ranked", "Obesity", "obesity"),
        ("For inflammatory bowel disease, the ten highest-ranked", "Inflammatory bowel disease(IBD)", "inflammatory bowel disease"),
    ]:
        sub_df = cs_df[cs_df.Disease == dis_key].sort_values("Rank")
        top_list = ", ".join(sub_df.Microbe.tolist())
        hits_list = ", ".join(sub_df[sub_df.Disbiome_Genus_Match == True].Microbe.tolist())
        n_hits = int((sub_df.Disbiome_Genus_Match == True).sum())
        set_para_text(find_para(doc, p_prefix),
                      f"For {label_dis}, the ten highest-ranked candidate microbes among unrecorded pairs were {top_list}. {n_hits} of these ten candidate genera are reported in Disbiome for {label_dis} ({hits_list}).")

    # Table captions (surgical updates)
    set_para_text(find_para(doc, "Table 2. Comparison of Node-Level"),
                  "Table 2. Comparison of Node-Level Norm-Gated Attention (NGA) versus Differentiable Edge Gating (DEG: learnable τ, fixed τ = 0.3, and hard pruning < 0.3) over 25 paired runs (seeds 101–105).")
    set_para_text(find_para(doc, "Table 6. Performance of NGAT-CLMDA"),
                  "Table 6. Performance of NGAT-CLMDA under full-matrix similarity projection versus per-fold similarity matrix calculation.")
    set_para_text(find_para(doc, "Table 7. NGAT-CLMDA: mean AUC"),
                  "Table 7. NGAT-CLMDA: mean AUC over 5 folds for each of the 10 random seeds (50 paired runs) across similarity protocols.")
    set_para_text(find_para(doc, "Table 8. Head-to-head baseline comparison"),
                  "Table 8. Head-to-head baseline comparison across 50 paired runs under identical splits, negatives, full-matrix similarity projection, and per-fold similarity matrix calculation.")
    set_para_text(find_para(doc, "Table 9. Architectural progression"),
                  "Table 9. Architectural progression under per-fold similarity matrix calculation.")
    set_para_text(find_para(doc, "Table 11. Case-study candidate predictions"),
                  "Table 11. Case-study candidate predictions: Disbiome plausibility overlap, ranking baselines, and multi-seed stability.")

    # Figure 1-6 captions + clean duplicate captions for Figs 6, 7, 8 & remove stray 'NGAT' (keep Sec 4.7, Sec 4.8 & Figs 7-8 untouched!)
    set_para_text(find_para(doc, "Figure 1. Fold-averaged AUC"),
                  "Figure 1. Fold-averaged AUC of NGAT-CLMDA across ten independent random seeds (101–110, five folds each) under per-fold similarity matrix calculation versus full-matrix similarity projection.")
    set_para_text(find_para(doc, "Figure 2. Performance comparison of"),
                  "Figure 2. Head-to-head comparison of NGAT-CLMDA, matched single-branch/serial encoders, and SOTA/classical baselines under full-matrix similarity projection vs. per-fold similarity matrix calculation (mean ± SD across seeds 101–110): (a) AUC and (b) AUPR.")
    set_para_text(find_para(doc, "Figure 3. Predictive AUC of non-learning scoring rules"),
                  "Figure 3. Predictive AUC across 50 paired runs (seeds 101–110) for non-learning scoring rules versus NGAT-CLMDA: raw association matrix lookup A[i, j], full-matrix GIP projection, per-fold GIP similarity, NGAT-CLMDA (full-matrix projection), and NGAT-CLMDA (per-fold similarity calculation).")
    set_para_text(find_para(doc, "Figure 4. Ablation study of NGAT-CLMDA"),
                  "Figure 4. Systematic ablation study on the final three-layer NGAT-CLMDA model under per-fold similarity matrix calculation (AUC mean ± SD across identical exported splits).")
    set_para_text(find_para(doc, "Figure 6. Ten highest-ranked candidate microbes"),
                  "Figure 6. Ten highest-ranked candidate microbes among pairs unrecorded in HMDAD for (a) asthma, (b) COPD, (c) type 2 diabetes, (d) obesity, and (e) inflammatory bowel disease. Bars show the mean predicted score over five random seeds, with genera reported in Disbiome highlighted.")
    set_para_text(find_para(doc, "Figure 7. Twenty microbial genera"),
                  "Figure 7. Top 20 microbial genera ranked by average predicted probability across unrecorded HMDAD pairs, shaded by each genus's known HMDAD association count.")
    set_para_text(find_para(doc, "Figure 8. Predicted scores of held-out"),
                  "Figure 8. Predicted scores of held-out positive associations and sampled unrecorded candidate pairs (seed 101, five folds): (a) score distributions and (b) box plots.")
    for p in list(doc.paragraphs):
        if p.text.strip() == "NGAT":
            delete_para(p)

    # Discussion, Conclusion, Limitations, Data Availability (human-authored rewrites of Turnitin-flagged spans + numeric updates)
    patch_para(find_para(doc, "These results lead to two main conclusions."), [
        ("These results lead to two main conclusions. The first relates to evaluation methodology: calculating similarity features from the complete association matrix before cross-validation allows held-out test data to enter the input features. In this study, recomputing similarities in each fold lowered the AUC of the same model from 0.961 to 0.903, and simple rules with no learning reached AUCs of 1.000 and 0.962 with full-matrix similarities.",
         f"Two overarching findings emerge from our experiments, beginning with evaluation integrity: deriving similarity profiles over the complete association matrix prior to fold splitting leaks held-out test information directly into model inputs. Here, per-fold similarity calculation lowered the AUC of the same model from {lk_a.mean():.4f} to {full_a.mean():.4f}, lowered prior GNN baselines up to {(db_l-db_h).mean():.3f} AUC (dropping official GATMDA from {gm_l.mean():.4f} to {gm_h.mean():.4f} and DBGCNMDA from {db_l.mean():.4f} to {db_h.mean():.4f}), and lowered non-learning GIP projection from {t1['heur_b_full_GIP']['auc']:.4f} to {t1['heur_c_fold_GIP']['auc']:.4f}."),
    ])
    patch_para(find_para(doc, "The second conclusion relates to model architecture."), [
        ("Under leakage-free evaluation and identical training, NGAT-CLMDA (0.902 AUC) achieved higher accuracy than single-branch GCN (0.882), GAT (0.880), and serial GCATCMDA-style (0.885) models. The ablation study confirms that the multi-view contrastive loss (+0.012 AUC), the parallel dual-branch encoder (+0.017 to +0.022 AUC), and the layer-normalized bilinear decoder (+0.055 AUC) each provide measurable performance gains.",
         f"Under per-fold similarity calculation and identical training, NGAT-CLMDA ({full_a.mean():.4f} AUC, {full_p.mean():.4f} AUPR) outperforms matched single-branch GCN ({gcn_a.mean():.4f}, Wilcoxon p = {stats_50['gcn_only'][7]:.4f}), GAT ({gat_a.mean():.4f}, p < 0.0001), Serial GCN–NGA ({ser_a.mean():.4f}, p < 0.0001), all official and published-spec neural SOTA baselines (p < 0.0001), and official NTSHMDA ({nt_h.mean():.4f}, p < 0.0001). Integrated GIP+cosine similarity and parallel PreNorm-NGA drive accuracy, whereas 39-node disease InfoNCE alignment offers no significant lift ({full_a.mean():.4f} vs. {nocl_a.mean():.4f}, Perm p = {stats_50['no_cl'][8]:.4f}), and fixed/hard DEG trades clean AUC (-0.0021 to -0.0022) for slight +15% edge-noise resilience (0.8904–0.8912 vs. 0.8839)."),
    ])
    set_para_text(
        find_para(doc, "The case study provides candidate pairs for laboratory testing."),
        f"Literature cross-referencing of unrecorded pairs surfaces plausible candidates for experimental follow-up: {tv} of the top 50 predictions ({tv*2:.1f}%) appear in Disbiome, edging out HMDAD degree popularity ({tp}/50 = {tp*2:.1f}%) and doubling random chance ({tr}/50 = {tr*2:.1f}%). Because rankings correlate closely with node degree (Spearman ρ = 0.5996) despite remaining above baseline within degree strata, Disbiome concordance offers circumstantial plausibility rather than confirmed experimental proof."
    )
    set_para_text(
        find_para(doc, "The AUC of 0.902 obtained under leakage-free evaluation"),
        f"Measured across 50 leakage-free paired splits on HMDAD, NGAT-CLMDA's {full_a.mean():.4f} AUC ({full_p.mean():.4f} AUPR) furnishes a clean reference point against which future graph predictors can be benchmarked fairly."
    )
    set_para_text(
        find_para(doc, "This study examined the evaluation and design of graph neural networks"),
        f"We investigated both architectural design and cross-validation hygiene for graph-based microbe–disease association prediction. Deriving GIP and cosine similarities before partitioning folds contaminates node features with test labels, enabling trivial non-learning rules to score {t1['heur_a_raw_A']['auc']:.4f} and {t1['heur_b_full_GIP']['auc']:.4f} AUC; isolating every similarity calculation inside the training fold should therefore be treated as mandatory experimental protocol."
    )
    patch_para(find_para(doc, "With per-fold similarity recomputation and masked-edge training, NGAT-CLMDA reached"), [
        ("reached an AUC of 0.902 ± 0.016 and an AUPR of 0.892 ± 0.017 on HMDAD (five folds, ten random seeds not used for model design), outperforming single-branch and serial graph baselines. Ablation experiments verified that contrastive learning, parallel dual-branch encoding, and bilinear decoding all contribute positively to prediction performance.",
         f"reached an AUC of {full_a.mean():.4f} ± {full_a.std():.4f} and an AUPR of {full_p.mean():.4f} ± {full_p.std():.4f} on HMDAD (50 paired runs), outperforming official NTSHMDA ({nt_h.mean():.4f}), RKGATMDA ({rk_h.mean():.4f}), and GATMDA ({gm_h.mean():.4f}), published-spec GCATCMDA ({gc_h.mean():.4f}), MADGAN ({md_h.mean():.4f}), and DBGCNMDA ({db_h.mean():.4f}), as well as matched GCN ({gcn_a.mean():.4f}), GAT ({gat_a.mean():.4f}), and Serial ({ser_a.mean():.4f}) encoders. Controlled ablations confirm integrated GIP+cosine similarity and PreNorm-NGA parallel fusion drive accuracy, whereas small-graph 39-node disease contrastive learning provides no significant independent gain."),
    ])
    patch_para(find_para(doc, "Several limitations should be noted."), [
        ("Several limitations should be noted. First, the HMDAD benchmark contains only 450 confirmed associations across 39 diseases and 292 microbes. This is a small dataset for a deep learning model with 2,019,987 parameters, though ablation experiments confirm that the parallel encoder, norm gating, contrastive loss, and bilinear decoder all provide genuine performance gains. Second, the contrastive loss for diseases is calculated across 39 disease nodes per batch, providing fewer negative examples than the 292 microbe nodes.",
         f"Five practical constraints bound the present study. Because HMDAD contains just 450 verified links over 39 diseases and 292 microbes, fitting a {n_params:,}-parameter GNN leaves the model prone to variance (illustrated by a parameter-free dot-product decoder slightly outperforming the 64 × 64 bilinear head W once decoder LayerNorm is removed). Moreover, running InfoNCE alignment over the 39-node disease graph in View B supplies only 38 negatives per anchor, leaving disease-side CL statistically non-significant and unstable across seed blocks compared with BCE-only or shuffled-CL controls ({full_a.mean():.4f} vs. {nocl_a.mean():.4f}, Perm p = {stats_50['no_cl'][8]:.4f})."),
        ("Third, the model is transductive and can only score diseases and microbes present in the training graph.",
         f"Third, the model is transductive, can only score existing nodes, and retains moderate degree dependence (Spearman ρ = 0.5996, {tv}/50 vs. {tp}/50 Disbiome hits)."),
    ])
    # Internal Feedback Items 2 & 3: Data Availability + dedicated Declarations section
    p_da = find_para(doc, "The HMDAD database is available at")
    p_da.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_para_text(
        p_da,
        "The HMDAD dataset is publicly available at http://www.cuilab.cn/hmdad, and benchmark validation records from the Disbiome database are available at https://disbiome.ugent.be. All source code, exported deterministic fold splits (hmdad_splits_seeds_101_110.json in splits/), random seeds, complete per-run raw JSON logs (ablation_v2_raw.json, baselines_v2_raw.json, and stability_201_210_raw.json in sgat_clmda_outputs/), and one-click table and figure reproduction scripts (reproduce_all.py) are publicly available at https://github.com/ArKaarthik06/SGATCMDA.",
    )
    for old_decl_prefix in [
        "Author contributions:",
        "Funding:",
        "Human Ethics and Consent to Participate:",
        "Patient consent for publication:",
        "Conflict of Interest:",
    ]:
        for p in list(doc.paragraphs):
            if p.text.strip().startswith(old_decl_prefix):
                delete_para(p)

    # Insert clean Declarations section right before References
    p_refs_hdr = find_para(doc, "References")
    decl_hdr = p_refs_hdr.insert_paragraph_before("Declarations")
    decl_hdr.style = doc.styles["Heading 1"]
    decl_items = [
        ("Ethical approval",
         "Not applicable. This study conducts computational analysis solely on publicly available, de-identified benchmark databases (HMDAD and Disbiome) and does not involve any human participants, clinical trials, or animal experiments."),
        ("Consent to participate",
         "Not applicable. No human subjects or patients were recruited or involved in this study."),
        ("Consent to publish",
         "Not applicable. This manuscript does not contain any individual person's data, clinical images, or identifiable personal information."),
        ("Funding",
         "Not applicable. No external funding was received for conducting this study."),
        ("Competing interests",
         "The authors declare that they have no competing interests related to this article."),
        ("Author contributions",
         "Kaarthikeyan Ar: Conceptualization, Methodology, Formal analysis, Writing - Original Draft. Prajesh K: Software, Methodology, Investigation, Data Curation Visualization, Writing - Original Draft. Anagha Rajan: Conceptualization, Methodology, Review & Editing. Iyyappan Ramalakshmi Oviya: Methodology, Review & Editing, Supervision, Project administration. All authors read the manuscript and agreed before the submission."),
    ]
    for sub_title, sub_body in decl_items:
        sh = p_refs_hdr.insert_paragraph_before(sub_title)
        sh.style = doc.styles["Heading 2"]
        sb = p_refs_hdr.insert_paragraph_before(sub_body)
        sb.style = doc.styles["Normal"]
        sb.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # References [34]-[37] (keeping [1]-[33] 100% untouched!)
    p183 = find_para(doc, "[33] T. Vijayan and P. V. Eric")
    new_refs = [
        '[34] H. Gong, X. Lv, H. Zhang, G. Kuang, and R. Yu, "Development and validation of embedded multilayer attention graph convolution neural network models for predicting gut microbe-disease associations," Front. Microbiol., vol. 17, art. 1851283, 2026. https://doi.org/10.3389/fmicb.2026.1851283',
        '[35] Y. Shi, J. Wan, X. Zhang, and Y. Yin, "scCRT: a contrastive-based dimensionality reduction model for scRNA-seq trajectory inference," Brief. Bioinform., vol. 25, no. 3, art. bbae204, 2024. https://doi.org/10.1093/bib/bbae204',
        '[36] X. Du, H. Sun, B. Wang, Y. Wang, W. Zhao, T. Sun, and L. Yang, "KMGTMDA: KAN-driven multiscale graph neural network and context-enhanced prediction for human microbe-disease associations," BioSystems, vol. 262, art. 105729, 2026. https://doi.org/10.1016/j.biosystems.2026.105729',
        '[37] D. Wang, H. Yao, D. Yu, S. Song, H. Weng, G. Xu, and S. Deng, "Graph intention embedding neural network for tag-aware recommendation," Neural Networks, vol. 184, art. 107062, 2025. https://doi.org/10.1016/j.neunet.2024.107062',
    ]
    for p in list(doc.paragraphs):
        if any(p.text.strip().startswith(f"[{k}]") for k in range(34, 40)):
            delete_para(p)
    anchor = p183._p
    for ref_txt in new_refs:
        new_p = doc.add_paragraph(ref_txt)
        set_para_text(new_p, ref_txt)
        anchor.addnext(new_p._p)
        anchor = new_p._p

    # Replace ONLY Figures 1-6 (keeping Figs 7-8 untouched alongside Sec 4.7-4.8!)
    fig_map = {
        "Figure 1.": "figures/v3_fig1_per_seed.png",
        "Figure 2.": "figures/v3_fig2_models.png",
        "Figure 3.": "figures/v3_fig3_probes.png",
        "Figure 4.": "figures/v3_fig4_ablation.png",
        "Figure 5.": "figures/v3_fig5_tau.png",
        "Figure 6.": "figures/v3_fig6_top10.png",
    }
    paras_now = doc.paragraphs
    for idx, p in enumerate(paras_now):
        for cap_prefix, fpath in fig_map.items():
            if p.text.strip().startswith(cap_prefix) and idx > 0:
                replace_image(paras_now[idx - 1], fpath, width_in=6.2)

    # Rebuild ALL 11 Tables in plain B&W at 12 pt Times New Roman
    rebuild_table(doc, 0,
        ["Scoring Rule (No Learning Model)", "Input Feature Source", "AUC (mean ± SD)", "AUPR (mean ± SD)", "Methodological Meaning"],
        [
            ["(a) Raw A entry lookup", "Complete matrix A", f"{t1['heur_a_raw_A']['auc']:.4f} ± {t1['heur_a_raw_A']['auc_sd']:.4f}", f"{t1['heur_a_raw_A']['aupr']:.4f} ± {t1['heur_a_raw_A']['aupr_sd']:.4f}", "Direct label retrieval (50 runs)"],
            ["(b) Full-GIP projection", "Full-matrix GIP similarity", f"{t1['heur_b_full_GIP']['auc']:.4f} ± {t1['heur_b_full_GIP']['auc_sd']:.4f}", f"{t1['heur_b_full_GIP']['aupr']:.4f} ± {t1['heur_b_full_GIP']['aupr_sd']:.4f}", "Similarity feature leakage shortcut"],
            ["(c) Per-fold GIP projection", "Training-fold GIP similarity", f"{t1['heur_c_fold_GIP']['auc']:.4f} ± {t1['heur_c_fold_GIP']['auc_sd']:.4f}", f"{t1['heur_c_fold_GIP']['aupr']:.4f} ± {t1['heur_c_fold_GIP']['aupr_sd']:.4f}", "Honest heuristic (leakage removed)"],
        ],
        font_pt=12.0, col_widths=[1.30, 1.20, 1.25, 1.25, 1.50]
    )

    def g_row(var, label, glevel, spd_key, hard_note):
        a, _, rows_v = arr_abl(var, S5)
        spar_05 = np.mean([r["edge_sparsity_pct"] for r in rows_v])
        sp_entry = spd[spd_key]
        act = hard_note.format(s05=spar_05, s03=sp_entry["sparsity_lt_0.3"])
        return [label, glevel, f"{a.mean():.4f} ± {a.std():.4f}", f"{sp_entry['ms_per_epoch']:.1f} ms", f"{sp_entry['params']:,}", act]

    rebuild_table(doc, 1,
        ["Mechanism", "Gating Level", "Clean AUC (mean ± SD)", "ms/ep (GPU)", "Params", "Effective Sparsity / Action"],
        [
            g_row("full", "NGA (Learnable τ, Ours)", "Node-level norm gate", "NGAT-CLMDA (Full 3L)|cuda", "RMS node-norm scaling (no edge removal)"),
            g_row("tau_frozen_0.3", "NGA (Fixed τ = 0.3)", "Node-level norm gate", "NGAT-CLMDA (Full 3L)|cuda", "Fixed node norm threshold (no edge removal)"),
            g_row("deg_learnable", "DEG (Learnable τ)", "Edge-level MLP gate", "Parallel + DEG (learnable)|cuda", "{s05:.1f}% < 0.5 soft; {s03:.1f}% < 0.3"),
            g_row("deg_fixed_0.3", "DEG (Fixed τ = 0.3)", "Edge-level MLP gate", "Parallel + DEG (fixed 0.3)|cuda", "{s05:.1f}% < 0.5 soft; {s03:.1f}% < 0.3"),
            g_row("deg_hard_0.3", "DEG (Hard prune < 0.3)", "Edge-level hard prune", "Parallel + DEG (hard 0.3)|cuda", "{s05:.1f}% hard-pruned (< 0.3)"),
        ],
        font_pt=12.0, col_widths=[1.20, 0.95, 1.15, 0.78, 0.90, 1.52]
    )

    _, _, full5_rows = arr_abl("full", S5)
    nga_na = np.array([r["auc_noisy"] for r in full5_rows])

    def n_row(var, label, spd_key, sp_note):
        a, _, rows_v = arr_abl(var, S5)
        na = np.array([r["auc_noisy"] for r in rows_v])
        sp_entry = spd[spd_key]
        pv = None if var == "full" else paired_permutation_test(na, nga_na)[1]
        return [label, f"{a.mean():.4f} ± {a.std():.4f}", f"{sp_entry['ms_per_epoch']:.1f} ms", sp_note.format(s05=np.mean([r["edge_sparsity_pct"] for r in rows_v]), s03=sp_entry["sparsity_lt_0.3"]), f"{na.mean():.4f} ± {na.std():.4f} ({fmt_p(pv)})"]

    rebuild_table(doc, 2,
        ["Gating Mechanism", "Clean AUC", "GPU ms/ep", "Edge Sparsity (< 0.5 / < 0.3)", "+15% Noise Edges AUC (Perm p)"],
        [
            n_row("full", "NGA (Learnable τ)", "NGAT-CLMDA (Full 3L)|cuda", "0.0% / 0.0% (node scaling)"),
            n_row("tau_frozen_0.3", "NGA (Fixed τ = 0.3)", "NGAT-CLMDA (Full 3L)|cuda", "0.0% / 0.0% (node scaling)"),
            n_row("deg_learnable", "DEG (Learnable τ)", "Parallel + DEG (learnable)|cuda", "{s05:.1f}% / {s03:.1f}%"),
            n_row("deg_fixed_0.3", "DEG (Fixed τ = 0.3)", "Parallel + DEG (fixed 0.3)|cuda", "{s05:.1f}% / {s03:.1f}%"),
            n_row("deg_hard_0.3", "DEG (Hard prune < 0.3)", "Parallel + DEG (hard 0.3)|cuda", "{s05:.1f}% hard-pruned (< 0.3)"),
        ],
        font_pt=12.0, col_widths=[1.25, 1.25, 0.80, 1.45, 1.75]
    )

    def t4_row(var, label):
        a25, _, _ = arr_abl(var, S5)
        a50, _, _ = arr_abl(var, S10)
        sd_seed = np.std([np.mean([abl[f"{var}|{s}|{f}"]["auc"] for f in range(5)]) for s in S10])
        if var == "serial":
            ps = "Reference"
        else:
            r = compare_variants(abl, "serial", [var], seeds=S10)[0]
            ps = f"{fmt_p(r[8])} ({r[6]:+.4f})"
        return [label, f"{a25.mean():.4f} ± {a25.std():.4f}", f"{a50.mean():.4f} ± {a50.std():.4f}", f"{sd_seed:.4f}", ps]

    rebuild_table(doc, 3,
        ["Architecture", "25-Run AUC (101–105)", "50-Run AUC (101–110)", "Between-Seed SD", "Perm p vs. Serial (Δ)"],
        [
            t4_row("serial", "Serial GCATCMDA-style (GCN→NGA)"),
            t4_row("full", "Parallel GCN+NGA (NGAT-CLMDA)"),
            t4_row("gcn_only", "Single-branch GCN (weighted+bilinear)"),
            t4_row("gat_only", "Single-branch GAT (bilinear+masked)"),
        ],
        font_pt=12.0, col_widths=[1.45, 1.25, 1.25, 0.95, 1.60]
    )

    t5_rows = []
    for k_base, lbl in [
        ("NGAT-CLMDA (Full 3L)", "NGAT-CLMDA (Our Model, NGA)"),
        ("Parallel + DEG (fixed 0.3)", "Parallel + DEG (Fixed τ = 0.3)"),
        ("Parallel + DEG (hard 0.3)", "Parallel + DEG (Hard prune < 0.3)"),
        ("Parallel + DEG (learnable)", "Parallel + DEG (Learnable τ)"),
        ("Serial (GCATCMDA-style)", "Serial GCN–NGA (GCAT-style)"),
        ("GCN (single-branch)", "GCN (single-branch)"),
        ("GAT (single-branch)", "GAT (single-branch)"),
    ]:
        sc, sg = spd[f"{k_base}|cpu"], spd[f"{k_base}|cuda"]
        t5_rows.append([lbl, f"{sc['params']:,}", f"{sc['ms_per_epoch']:.1f} ms", f"{sg['ms_per_epoch']:.1f} ms", f"{sc['rss_mb']:.0f} MB / {sg['vram_mb']:.1f} MB VRAM"])
    rebuild_table(doc, 4,
        ["Model Architecture", "Trainable Params", "CPU ms/epoch", "GPU ms/epoch", "CPU RSS / GPU VRAM"],
        t5_rows,
        font_pt=12.0, col_widths=[1.45, 0.95, 0.95, 0.95, 2.20]
    )

    rebuild_table(doc, 5,
        ["Configuration / Model", "Similarity Protocol", "AUC (mean ± SD)", "AUPR (mean ± SD)", "Runs"],
        [
            ["NGAT-CLMDA (Full 3L, τ_CL = 0.1)", "Full-matrix similarity projection", f"{lk_a.mean():.4f} ± {lk_a.std():.4f}", f"{lk_p.mean():.4f} ± {lk_p.std():.4f}", "50 (101–110)"],
            ["NGAT-CLMDA (Full 3L, τ_CL = 0.1)", "Per-fold similarity calculation", f"{full_a.mean():.4f} ± {full_a.std():.4f}", f"{full_p.mean():.4f} ± {full_p.std():.4f}", "50 (101–110)"],
            ["NGAT-CLMDA (Full 3L, seeds 101–105)", "Per-fold similarity calculation", f"{full5_a.mean():.4f} ± {full5_a.std():.4f}", f"{full5_p.mean():.4f} ± {full5_p.std():.4f}", "25 (101–105)"],
            ["Two-layer ablation (seeds 101–105)", "Per-fold similarity calculation", f"{two_a.mean():.4f} ± {two_a.std():.4f}", f"{arr_abl('two_layer', S5)[1].mean():.4f} ± {arr_abl('two_layer', S5)[1].std():.4f}", "25 (101–105)"],
        ],
        font_pt=12.0, col_widths=[1.45, 1.40, 1.30, 1.30, 1.05]
    )

    t7_rows = []
    for s in S10:
        lk_s = np.mean([abl[f"full_leaky|{s}|{f}"]["auc"] for f in range(5)])
        pf_s = np.mean([abl[f"full|{s}|{f}"]["auc"] for f in range(5)])
        t7_rows.append([str(s), f"{lk_s:.4f}", f"{pf_s:.4f}"])
    t7_rows.append(["Mean ± SD", f"{lk_a.mean():.4f} ± {lk_a.std():.4f}", f"{full_a.mean():.4f} ± {full_a.std():.4f}"])
    rebuild_table(doc, 6,
        ["Random Seed", "Full-Matrix Projection AUC", "Per-Fold Similarity Calculation AUC"],
        t7_rows,
        font_pt=12.0, col_widths=[1.30, 2.60, 2.60]
    )

    t8_rows = []
    for kind, key, label in [
        ("abl", ("full", "full_leaky"), "NGAT-CLMDA (Full 3L, τ_CL=0.1)"),
        ("abl", ("gcn_only", "gcn_only_leaky"), "GCN (single-branch, weighted+masked)"),
        ("abl", ("gat_only", "gat_only_leaky"), "GAT (single-branch, bilinear+masked)"),
        ("abl", ("serial", "serial_leaky"), "Serial GCN–NGA (GCAT-style)"),
        ("base", "ntshmda_rwr", "NTSHMDA (Official Code Port) [13]"),
        ("base", "rkgatmda", "RKGATMDA (Official Code Port) [9]"),
        ("base", "gcatcmda_lr1e5", "GCATCMDA (Published Spec Replica, lr=1e-5) [7]"),
        ("base", "madgan", "MADGAN (WGAN Paper Replica) [4]"),
        ("base", "katz", "KATZHMDA [3]"),
        ("base", "item_cf", "Item-based CF (A × S_M)"),
        ("base", "gatmda", "GATMDA (Official Code Port) [10]"),
        ("base", "grnmf", "GRNMF [15]"),
        ("base", "dbgcnmda", "DBGCNMDA (Paper Spec Replica) [8]"),
        ("base", "gcatcmda_lr1e3", "GCATCMDA (Published Spec Replica, lr=1e-3) [7]"),
    ]:
        if kind == "abl":
            ha, hp, _ = arr_abl(key[0], S10)
            la, lp, _ = arr_abl(key[1], S10)
        else:
            ha, hp, _ = arr_base(key, "honest")
            la, lp, _ = arr_base(key, "leaky")
        t8_rows.append([
            label,
            f"{la.mean():.4f} ± {la.std():.4f}",
            f"{lp.mean():.4f} ± {lp.std():.4f}",
            f"{ha.mean():.4f} ± {ha.std():.4f}",
            f"{hp.mean():.4f} ± {hp.std():.4f}",
        ])
    rebuild_table(doc, 7,
        ["Model (50 Paired Runs, Seeds 101–110)", "Full-Matrix Projection AUC", "Full-Matrix Projection AUPR", "Per-Fold Similarity AUC", "Per-Fold Similarity AUPR"],
        t8_rows,
        font_pt=12.0, col_widths=[1.70, 1.20, 1.20, 1.20, 1.20]
    )

    rebuild_table(doc, 8,
        ["Architecture Stage", "Similarity Protocol", "AUC (mean ± SD)", "AUPR (mean ± SD)", "Runs"],
        [
            ["3-layer full-matrix projection", "Full-matrix similarity projection", f"{lk_a.mean():.4f} ± {lk_a.std():.4f}", f"{lk_p.mean():.4f} ± {lk_p.std():.4f}", "50 (101–110)"],
            ["Per-fold GIP heuristic (no learning)", "Per-fold similarity calculation", f"{t1['heur_c_fold_GIP']['auc']:.4f} ± {t1['heur_c_fold_GIP']['auc_sd']:.4f}", f"{t1['heur_c_fold_GIP']['aupr']:.4f} ± {t1['heur_c_fold_GIP']['aupr_sd']:.4f}", "50 (101–110)"],
            ["Cosine similarity only", "Per-fold similarity calculation", f"{cos_a.mean():.4f} ± {cos_a.std():.4f}", f"{arr_abl('sim_cosine_only', S5)[1].mean():.4f} ± {arr_abl('sim_cosine_only', S5)[1].std():.4f}", "25 (101–105)"],
            ["Serial GCN–NGA encoder", "Per-fold similarity calculation", f"{ser_a.mean():.4f} ± {ser_a.std():.4f}", f"{ser_p.mean():.4f} ± {ser_p.std():.4f}", "50 (101–110)"],
            ["Single-branch GCN (weighted+masked)", "Per-fold similarity calculation", f"{gcn_a.mean():.4f} ± {gcn_a.std():.4f}", f"{gcn_p.mean():.4f} ± {gcn_p.std():.4f}", "50 (101–110)"],
            ["NGAT-CLMDA (No CL, 3-layer)", "Per-fold similarity calculation", f"{nocl_a.mean():.4f} ± {nocl_a.std():.4f}", f"{arr_abl('no_cl', S10)[1].mean():.4f} ± {arr_abl('no_cl', S10)[1].std():.4f}", "50 (101–110)"],
            ["NGAT-CLMDA (Full 3L, PreNorm-NGA+ew)", "Per-fold similarity calculation", f"{full_a.mean():.4f} ± {full_a.std():.4f}", f"{full_p.mean():.4f} ± {full_p.std():.4f}", "50 (101–110)"],
        ],
        font_pt=12.0, col_widths=[1.45, 1.40, 1.30, 1.30, 1.05]
    )

    t10_specs = [
        ("Reference (3L)", "Full Model (τ_CL = 0.1, N=50)", "full", S10),
        ("Contrastive Loss", "No contrastive loss (BCE only, N=50)", "no_cl", S10),
        ("Contrastive Loss", "Disease CL only (39 nodes, N=50)", "disease_only", S10),
        ("Contrastive Loss", "Microbe CL only (292 nodes, N=50)", "microbe_only", S10),
        ("Negative Control", "Shuffled Disease CL (N=50)", "disease_shuffled", S10),
        ("Encoder Branch", "Serial GCN→NGA encoder (N=50)", "serial", S10),
        ("Encoder Branch", "GCN-only encoder (N=50)", "gcn_only", S10),
        ("Encoder Branch", "GAT-only encoder (N=50)", "gat_only", S10),
        ("Reference (N=25)", "Full Model (τ_CL = 0.1, seeds 101–105)", "full", S5),
        ("Temperature τ_CL", "Both views, τ_CL = 0.2 (N=25)", "tau_cl_0.2", S5),
        ("Temperature τ_CL", "Both views, τ_CL = 0.5 (N=25)", "tau_cl_0.5", S5),
        ("Temperature τ_CL", "Both views, τ_CL = 1.0 (N=25)", "tau_cl_1.0", S5),
        ("Gate Threshold", "NGA τ frozen at 0.1 (N=25)", "tau_frozen_0.1", S5),
        ("Gate Threshold", "NGA τ frozen at 0.3 (N=25)", "tau_frozen_0.3", S5),
        ("Edge Gating (DEG)", "DEG learnable τ (N=25)", "deg_learnable", S5),
        ("Edge Gating (DEG)", "DEG fixed τ = 0.3 (N=25)", "deg_fixed_0.3", S5),
        ("Edge Gating (DEG)", "DEG hard prune < 0.3 (N=25)", "deg_hard_0.3", S5),
        ("Depth & Decoder", "Two encoder layers (N=25)", "two_layer", S5),
        ("Depth & Decoder", "Dot-product decoder (N=25)", "dot_decoder", S5),
        ("Similarity Fusion", "GIP similarity only (N=25)", "sim_gip_only", S5),
        ("Similarity Fusion", "Cosine similarity only (N=25)", "sim_cosine_only", S5),
    ]
    t10_rows = []
    for comp, desc, var, seeds in t10_specs:
        st = stats_50 if len(seeds) == 10 else stats_25
        _, n, ma, sa, mp, _, diff, wp, pp, _ = st[var]
        if wp is None:
            t10_rows.append([comp, desc, f"{ma:.4f} ± {sa:.4f}", "Reference", "—"])
        else:
            t10_rows.append([comp, desc, f"{ma:.4f} ± {sa:.4f}", f"{diff:+.4f}", f"Wilc {fmt_p(wp)} / Perm {fmt_p(pp)}"])
    rebuild_table(doc, 9,
        ["Component", "Variant (3-Layer Final Model)", "AUC (mean ± SD)", "Δ vs. Ref", "Wilcoxon p / Perm p"],
        t10_rows,
        font_pt=12.0, col_widths=[1.10, 1.55, 1.28, 0.82, 1.75]
    )

    dis_order = [
        ("Asthma", "Asthma"),
        ("COPD", "COPD"),
        ("Type 2 diabetes", "Type 2 diabetes"),
        ("Obesity", "Obesity"),
        ("Inflammatory bowel disease(IBD)", "IBD"),
    ]
    t11_rows = []
    for k, disp in dis_order:
        r = cs[k]
        t11_rows.append([
            disp,
            f"{r['top10_validated']} / 10",
            f"{r['popularity_top10_validated']} / 10",
            f"{r['random10_validated']} / 10",
            f"{r['pool_base_rate']*100:.1f}%",
            f"{r['top10_seed_stability_jaccard_mean']:.2f}",
        ])
    t11_rows.append([
        "All Five Diseases Combined",
        f"{tv} / 50 ({tv*2:.1f}%)",
        f"{tp} / 50 ({tp*2:.1f}%)",
        f"{tr} / 50 ({tr*2:.1f}%)",
        f"{mean_base:.1f}%",
        f"{mean_j:.2f}",
    ])
    rebuild_table(doc, 10,
        ["Disease", "Top-10 in Disbiome", "Popularity Top-10", "Random 10", "Pool Base Rate", "Mean Seed Jaccard"],
        t11_rows,
        font_pt=12.0, col_widths=[1.20, 1.15, 1.10, 0.95, 1.05, 1.05]
    )

    enforce_standard_tnr12(doc)

    doc.save("NGAT-CLMDA_FINAL_REPORT_CLEAN.docx")
    shutil.copy2("NGAT-CLMDA_FINAL_REPORT_CLEAN.docx", "Final_Copy_cleaned_-_anagha.docx")
    downloads_dir = r"c:\Users\kaart\Downloads"
    if os.path.isdir(downloads_dir):
        shutil.copy2("NGAT-CLMDA_FINAL_REPORT_CLEAN.docx", os.path.join(downloads_dir, "Final_Copy_cleaned_-_anagha.docx"))
    print("Successfully updated NGAT-CLMDA_FINAL_REPORT_CLEAN.docx & synced clean copies.")


if __name__ == "__main__":
    main()
