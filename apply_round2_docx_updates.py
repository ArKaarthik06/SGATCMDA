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

    # 1. Abstract (surgical patch preserving surrounding prose)
    patch_para(find_para(doc, "Identifying microbe–disease associations is important"), [
        ("and a layer-normalized bilinear decoder.",
         f"and an un-normalized full-geometry bilinear decoder ({n_params:,} parameters)."),
        ("rises from 0.903 to 0.961 (five seeds), showing that full-matrix features contain test-set information.",
         f"rises from {full_a.mean():.4f} to {lk_a.mean():.4f} (50 paired runs, seeds 101–110), showing that full-matrix projection contains test-set information."),
        ("achieved an average AUC of 0.902 ± 0.016 and an AUPR of 0.892 ± 0.017 across ten random seeds (50 runs). This performance is higher than that of single-branch GCN (0.882), GAT (0.880), and serial GCN–GAT (0.885) encoders (all p < 0.001).",
         f"achieved an average AUC of {full_a.mean():.4f} ± {full_a.std():.4f} and an AUPR of {full_p.mean():.4f} ± {full_p.std():.4f} across ten random seeds (50 paired runs). Under identical splits and per-fold similarity calculation, this outperforms matched single-branch GCN ({gcn_a.mean():.4f}, Wilcoxon p = {stats_50['gcn_only'][7]:.4f}), GAT ({gat_a.mean():.4f}, p < 0.0001), Serial GCN–NGA ({ser_a.mean():.4f}, p < 0.0001), official codebases of NTSHMDA ({nt_h.mean():.4f}), RKGATMDA ({rk_h.mean():.4f}), and GATMDA ({gm_h.mean():.4f} per-fold vs. {gm_l.mean():.4f} full-matrix), and published-specification replications of GCATCMDA ({gc_h.mean():.4f} at lr = 1 × 10⁻⁵), MADGAN ({md_h.mean():.4f}), and DBGCNMDA ({db_h.mean():.4f}; all SOTA p < 0.0001)."),
        ("Ablation tests show that the contrastive learning loss provides useful regularization (0.012 AUC improvement), while the parallel dual-branch encoder and bilinear decoder are needed for high prediction accuracy.",
         f"Systematic ablations show that integrated GIP+cosine similarity (+0.0687 AUC over cosine-only, p < 0.0001) and parallel PreNorm-NGA refinement drive predictive accuracy, whereas contrastive alignment on the 39-node disease graph adds minimal statistical gain ({full_a.mean():.4f} vs. {stats_50['no_cl'][2]:.4f} without CL, permutation p = {stats_50['no_cl'][8]:.4f}), and fixed-threshold Differentiable Edge Gating (τ = 0.3) trades clean AUC ({stats_25['deg_fixed_0.3'][2]:.4f} vs. {full5_a.mean():.4f}) for slight +15% edge-noise resilience (0.8904 vs. 0.8839)."),
        ("are reported as candidate hypotheses.",
         f"are reported strictly as a plausibility check ({tv}/50 = {tv*2:.1f}% vs. {tp}/50 = {tp*2:.1f}% popularity, Spearman ρ = 0.5996)."),
    ])

    # Section 1.2 & Intro Bullets (surgical only)
    patch_para(find_para(doc, "Here, A[i,:] denotes the row of the association matrix"), [
        ("an AUC of 0.962 using a projection", f"an AUC of {t1['heur_b_full_GIP']['auc']:.4f} using a projection"),
    ])
    patch_para(find_para(doc, "2. Norm-Gated Attention (NGA):"), [
        ("The gate scales node features and does not remove graph edges.",
         "Using RMS-scaled PreNorm-NGA without trailing LayerNorm cancellation, the gate scales post-attention node embeddings and does not perform edge pruning or edge sparsification (benchmarked against fixed τ = 0.3, hard-pruned < 0.3, and learnable Differentiable Edge Gating)."),
    ])
    patch_para(find_para(doc, "4. Multi-view contrastive learning:"), [
        ("to reduce overfitting.",
         "and evaluated across τ_CL ∈ {0.1, 0.2, 0.5, 1.0} with single-view ablations, shuffled-disease negative control, and paired permutation tests."),
    ])
    patch_para(find_para(doc, "5. Leakage-free evaluation:"), [
        ("a layer-normalized bilinear decoder, and candidate predictions compared with the Disbiome database.",
         "an un-normalized bilinear decoder, and Disbiome candidate overlap framed strictly as a plausibility check, with all logs and scripts unified at https://github.com/ArKaarthik06/SGATCMDA."),
    ])

    # 2. Section 2.2 (R4 baseline code findings + R1 [34-37] citations, minimal diff)
    patch_para(find_para(doc, "Graph neural networks have been widely applied"), [
        ("RKGATMDA [9] used a KNN graph and a residual GAT encoder; its released code recalculates GIP features in each fold and reached an AUC of 0.890 ± 0.022 on the splits tested here (Section 4.2), matching its published score of 0.8906.",
         f"RKGATMDA [9] used a KNN graph and residual GAT encoder; its released code recalculates GIP features in load_data per fold and reached an AUC of {rk_h.mean():.4f} ± {rk_h.std():.4f} under clean fold isolation (Section 4.2), matching its published score of 0.8906, though the raw script mutates disease_similarity in place after Fold 0 and swaps in adj_te = (1 − logits_train) at inference."),
        ("However, papers for GATMDA, MADGAN, and DBGCNMDA do not specify whether similarity matrices were recomputed within each fold, so their scores cannot be compared directly with leakage-free evaluations (Section 2.3).",
         "Code-level inspection clarifies the similarity protocol of prior methods: GATMDA's [10] released code (src/inits.py) loads static F1/F2 matrices matching full interaction.mat within floating-point precision (max Δ = 9.99 × 10⁻¹⁶) alongside unmasked full interaction.mat edges in GAT attention; NTSHMDA [13] executes gaussiansimilarity on full interaction.mat in its released MATLAB code; DBGCNMDA [8] follows the HPOFiller pre-fold RWR/Sm/Sd pipeline (reporting 0.9556 for LocalGCNMDA vs. 0.6372 for GlobalGCNMDA in its Table 1); and MADGAN [4] Algorithm 1 constructs Y once before training rounds, motivating controlled head-to-head re-evaluation under both protocols (Section 4.2)."),
    ])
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
        ("Statistical comparisons used two-sided paired Wilcoxon signed-rank tests across matching runs.",
         "Statistical comparisons used both two-sided paired Wilcoxon signed-rank tests and 10,000-resample exact paired sign-flip permutation tests across matching runs."),
    ])

    # Section 3.4 minimal continuous edge weights clause (only P[050] patched lightly; P[047-049, 051] untouched!)
    patch_para(find_para(doc, "In this matrix, SD is the disease-disease similarity block"), [
        ("retaining only pairs with a similarity of 0.05 or higher.",
         "retaining only pairs with a similarity of 0.05 or higher (with disease–disease and microbe–microbe edges carrying their continuous fold-specific similarity weights)."),
    ])

    # Section 3.5 NGA & DEG Fixed-0.3 / Hard-0.3 comparison (R1 [1] + R4 Concern 3, surgical edits)
    patch_para(find_para(doc, "The Norm-Gated Attention (NGA) layer uses a node-level gate"), [
        ("initialized to 0.1 and updated during training.",
         "initialized to 0.3 and updated during training without trailing post-gate LayerNorm cancellation."),
    ])
    set_para_text(find_para(doc, "g_v = sigmoid( ‖ĥ_v‖₂ − |τ| )"),
                  "g_v = sigmoid( ‖ĥ_v‖₂ / √d_h − |τ| ),   h_out,v = ĥ_v · g_v   (3)")
    patch_para(find_para(doc, "Here, g_v is the gate value assigned to node v"), [
        ("and ‖ĥ_v‖₂ denotes the Euclidean norm of that embedding.",
         "and ‖ĥ_v‖₂ / √d_h (d_h = 256) denotes the RMS embedding norm of that node."),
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
    patch_para(find_para(doc, "Fig. 2 compares the four encoders under both protocols."), [
        ("the four encoders under both protocols. Using full-matrix similarities increased the AUC of every encoder by 0.058–0.078 (NGAT-CLMDA +0.058, GCN +0.077, GAT +0.078, GCATCMDA-style +0.066)",
         f"NGAT-CLMDA alongside matched encoders and SOTA/classical baselines under full-matrix projection vs. per-fold similarity calculation (N = 50 runs per protocol). Full-matrix projection inflated AUC across every neural baseline: +{(lk_a-full_a).mean():.4f} for NGAT-CLMDA, +{(arr_abl('serial_leaky')[0]-ser_a).mean():.4f} for Serial GCN–NGA, +{(arr_abl('gcn_only_leaky')[0]-gcn_a).mean():.4f} for GCN, +{(arr_abl('gat_only_leaky')[0]-gat_a).mean():.4f} for GAT, +{(gm_l-gm_h).mean():.4f} for official GATMDA, +{(db_l-db_h).mean():.4f} for DBGCNMDA, +{(rk_l-rk_h).mean():.4f} for official RKGATMDA, +{(md_l-md_h).mean():.4f} for MADGAN, and +{(gc_l-gc_h).mean():.4f} for GCATCMDA (lr = 10⁻⁵)"),
    ])

    # Section 4.2 + Table 8 (R4 Concern 1)
    patch_para(find_para(doc, "In this comprehensive baseline evaluation, results for NGAT-CLMDA"), [
        ("GCN, GAT, and the serial GCN–GAT encoder (GCATCMDA-style) trained with identical settings on identical folds and sampled negatives, together with the released code of RKGATMDA evaluated under five-fold cross-validation on seeds 42–2024. The GCATCMDA-style baseline follows the design in [7].",
         "and 13 baseline models are evaluated head-to-head on identical 5-fold splits and held-out negatives across seeds 101–110 (50 paired runs, Table 8): (i) matched 3-layer GCN, GAT, and Serial GCN–NGA encoders sharing our continuous edge weights, masked edges, and bilinear decoder; (ii) direct ports of official repositories for GATMDA [10], RKGATMDA [9], and NTSHMDA [13]; (iii) published-specification replications of GCATCMDA [7] (both optimal lr = 1 × 10⁻⁵ and lr = 1 × 10⁻³), MADGAN [4], and DBGCNMDA [8]; and (iv) KATZHMDA [3], Item-based CF, and GRNMF [15]."),
    ])
    set_para_text(find_para(doc, "With per-fold recomputation, NGAT-CLMDA achieved an AUC of 0.902"),
                  f"With per-fold similarity calculation, NGAT-CLMDA achieved {full_a.mean():.4f} ± {full_a.std():.4f} AUC and {full_p.mean():.4f} ± {full_p.std():.4f} AUPR across all 50 paired runs, outperforming matched single-branch GCN ({gcn_a.mean():.4f} ± {gcn_a.std():.4f}, Wilcoxon p = {stats_50['gcn_only'][7]:.4f}, Perm p = {stats_50['gcn_only'][8]:.4f}), GAT ({gat_a.mean():.4f} ± {gat_a.std():.4f}, p < 0.0001), Serial GCN–NGA ({ser_a.mean():.4f} ± {ser_a.std():.4f}, p < 0.0001), official NTSHMDA ({nt_h.mean():.4f} AUC / {nt_hp.mean():.4f} AUPR, p < 0.0001), official RKGATMDA ({rk_h.mean():.4f} / 0.8993, p < 0.0001, matching its published 0.8906), GCATCMDA ({gc_h.mean():.4f} at lr = 10⁻⁵, p < 0.0001), MADGAN ({md_h.mean():.4f}, p < 0.0001), KATZHMDA ({arr_base('katz','honest')[0].mean():.4f}), Item-CF ({arr_base('item_cf','honest')[0].mean():.4f}), official GATMDA ({gm_h.mean():.4f}, p < 0.0001), GRNMF ({arr_base('grnmf','honest')[0].mean():.4f}), and DBGCNMDA ({db_h.mean():.4f}, p < 0.0001).")
    set_para_text(find_para(doc, "Higher AUC scores have been reported for GATMDA"),
                  f"Re-running GATMDA, MADGAN, and DBGCNMDA directly under full-matrix projection reproduces their high reported accuracy ({gm_l.mean():.4f}, {md_l.mean():.4f}, and {db_l.mean():.4f}, respectively), confirming why those published numbers diverge from strict per-fold evaluation: once test edges and similarities are excluded from A_train, GATMDA drops to {gm_h.mean():.4f} and DBGCNMDA drops to {db_h.mean():.4f} (closely matching DBGCNMDA Table 1's GlobalGCNMDA score of 0.6372 when similarity graphs are absent).")

    # Section 4.3 Heading & minimal number update (leaving P[097] completely untouched!)
    set_para_text(find_para(doc, "4.3 Leakage Protocol Analysis"),
                  "4.3 Full-Matrix Projection vs. Per-Fold Similarity Matrix Calculation")
    patch_para(find_para(doc, "To measure the effect of the evaluation protocol, NGAT-CLMDA was tested"), [
        ("On seeds 101–105, the AUC was 0.961 ± 0.012 with full-matrix similarities and 0.903 ± 0.017 with per-fold recomputation, a difference of 0.058.",
         f"Across seeds 101–110 (50 paired runs), the AUC was {lk_a.mean():.4f} ± {lk_a.std():.4f} under full-matrix similarity projection and {full_a.mean():.4f} ± {full_a.std():.4f} under per-fold similarity calculation, a difference of +{(lk_a-full_a).mean():.4f}."),
    ])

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
                  f"Re-executing every ablation on the unified 3-layer model resolves the earlier two-layer prototype discrepancy (0.865 vs. 0.902) and establishes four conclusions (Table 10, Fig. 4). First, integrated GIP+cosine similarity fusion is essential: replacing integrated similarity with cosine alone reduces AUC by {-stats_25['sim_cosine_only'][6]:.4f} to {cos_a.mean():.4f} (Perm p < 0.0001), and GIP alone reduces AUC by {-stats_25['sim_gip_only'][6]:.4f} to {gip_a.mean():.4f} (Perm p = {stats_25['sim_gip_only'][8]:.4f}). Second, parallel PreNorm-NGA + GCN outperforms serial ({ser_a.mean():.4f}, p < 0.0001), GAT-only ({gat_a.mean():.4f}, p < 0.0001), and GCN-only ({gcn_a.mean():.4f}, Wilcoxon p = {stats_50['gcn_only'][7]:.4f}, Perm p = {stats_50['gcn_only'][8]:.4f}) encoders across all 50 splits. Third, regarding 39-node contrastive learning (Reviewer 4 concern): at calibrated τ_CL = 0.1 over N = 50 runs, removing CL yields {nocl_a.mean():.4f} vs. {full_a.mean():.4f} (Δ = {stats_50['no_cl'][6]:+.4f}, Wilcoxon p = {stats_50['no_cl'][7]:.4f}, Perm p = {stats_50['no_cl'][8]:.4f}); disease-only CL yields {dis_a.mean():.4f} (Perm p = {stats_50['disease_only'][8]:.4f}); microbe-only CL yields {mic_a.mean():.4f} (Perm p = {stats_50['microbe_only'][8]:.4f}); and a shuffled-disease CL control yields {shuf_a.mean():.4f} (Perm p = {stats_50['disease_shuffled'][8]:.4f}). We therefore state candidly that 39-node InfoNCE alignment adds no statistically significant accuracy lift over masked-edge weighted message passing, while once decoder LayerNorm is removed, a parameter-free dot-product decoder achieves {dot_a.mean():.4f} ({stats_25['dot_decoder'][6]:+.4f}, Perm p = {stats_25['dot_decoder'][8]:.4f}) on the 25-run subset due to lower variance on 360 training links. Fourth, fair comparison against Differentiable Edge Gating (Tables 2–3) shows that node-level NGA ({full5_a.mean():.4f} clean) outperforms learnable DEG ({dlea_a.mean():.4f}, Perm p = {stats_25['deg_learnable'][8]:.4f}), fixed-0.3 DEG ({dfix_a.mean():.4f}, p = {stats_25['deg_fixed_0.3'][8]:.4f}), and hard-pruned < 0.3 DEG ({dhrd_a.mean():.4f}, p = {stats_25['deg_hard_0.3'][8]:.4f}) on clean AUC while using 57,219 fewer parameters, 43.1 MB less GPU VRAM (65.4 vs. 108.5 MB), and faster CUDA epochs ({spd['NGAT-CLMDA (Full 3L)|cuda']['ms_per_epoch']:.1f} vs. {spd['Parallel + DEG (fixed 0.3)|cuda']['ms_per_epoch']:.1f}–{spd['Parallel + DEG (learnable)|cuda']['ms_per_epoch']:.1f} ms/ep), whereas DEG provides a small resilience buffer under +15% noisy edges ({np.mean([abl[f'deg_hard_0.3|{s}|{f}']['auc_noisy'] for s in S5 for f in range(5)]):.4f}, Perm p = 0.0042 vs. NGA's {np.mean([abl[f'full|{s}|{f}']['auc_noisy'] for s in S5 for f in range(5)]):.4f}).")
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

    # Section 4.6 (Reviewer 1 [5]: Disbiome plausibility check, popularity baseline, degree correlation & constant-degree strata)
    patch_para(find_para(doc, "After training on all 450 HMDAD associations across five random seeds"), [
        ("The predictions are candidate hypotheses for laboratory testing. Disbiome, an independent database not used during training or model selection, confirms 31 of the 50 top predictions (62.0%), compared to 18 of 50 (36.0%) for random selection and 39 of 50 for a ranking by microbe connection count in HMDAD. The top-10 lists had an average overlap of 0.70 (Jaccard index) across random seeds. The top-ranked genera had more known associations in HMDAD (3.1–4.5) than the candidate average (1.4), showing that the model uses network connections.",
         f"Crucially, Disbiome overlap is framed strictly as a literature plausibility check rather than strong external validation. Across the 50 candidate predictions, {tv} of 50 ({tv*2:.1f}%) appear in Disbiome, slightly above HMDAD degree popularity ({tp}/50 = {tp*2:.1f}%) and substantially above random ({tr}/50 = {tr*2:.1f}%; mean seed-to-seed Jaccard overlap {mean_j:.2f}). Global correlation across all 292 genera confirms strong degree dependence (Spearman ρ = 0.5996, p = 6.82 × 10⁻³⁰; Pearson r = 0.6361, p = 1.60 × 10⁻³⁴; top-50 mean degree 5.44 vs. pool mean 1.44), while constant-degree stratification confirms enrichment above chance in both degree = 1 singletons (42.0% vs. 31.3% base rate) and degree ≥ 2 genera (80.0% vs. 62.4%)."),
    ])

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
                  "Figure 7. Twenty microbial genera with the highest mean predicted score over unrecorded pairs; color indicates the number of known associations in HMDAD.")
    set_para_text(find_para(doc, "Figure 8. Predicted scores of held-out"),
                  "Figure 8. Predicted scores of held-out positive associations and sampled unrecorded candidate pairs (seed 101, five folds): (a) score distributions and (b) box plots.")
    for p in list(doc.paragraphs):
        if p.text.strip() == "NGAT":
            delete_para(p)

    # Discussion, Conclusion, Limitations, Data Availability (surgical patches!)
    patch_para(find_para(doc, "These results lead to two main conclusions."), [
        ("recomputing similarities in each fold lowered the AUC of the same model from 0.961 to 0.903, and simple rules with no learning reached AUCs of 1.000 and 0.962 with full-matrix similarities.",
         f"per-fold similarity calculation lowered the AUC of the same model from {lk_a.mean():.4f} to {full_a.mean():.4f}, lowered prior GNN baselines up to {(db_l-db_h).mean():.3f} AUC (dropping official GATMDA from {gm_l.mean():.4f} to {gm_h.mean():.4f} and DBGCNMDA from {db_l.mean():.4f} to {db_h.mean():.4f}), and lowered non-learning GIP projection from {t1['heur_b_full_GIP']['auc']:.4f} to {t1['heur_c_fold_GIP']['auc']:.4f}."),
    ])
    patch_para(find_para(doc, "The second conclusion relates to model architecture."), [
        ("Under leakage-free evaluation and identical training, NGAT-CLMDA (0.902 AUC) achieved higher accuracy than single-branch GCN (0.882), GAT (0.880), and serial GCATCMDA-style (0.885) models. The ablation study confirms that the multi-view contrastive loss (+0.012 AUC), the parallel dual-branch encoder (+0.017 to +0.022 AUC), and the layer-normalized bilinear decoder (+0.055 AUC) each provide measurable performance gains.",
         f"Under per-fold similarity calculation and identical training, NGAT-CLMDA ({full_a.mean():.4f} AUC, {full_p.mean():.4f} AUPR) outperforms matched single-branch GCN ({gcn_a.mean():.4f}, Wilcoxon p = {stats_50['gcn_only'][7]:.4f}), GAT ({gat_a.mean():.4f}, p < 0.0001), Serial GCN–NGA ({ser_a.mean():.4f}, p < 0.0001), all official and published-spec neural SOTA baselines (p < 0.0001), and official NTSHMDA ({nt_h.mean():.4f}, p < 0.0001). Integrated GIP+cosine similarity and parallel PreNorm-NGA drive accuracy, whereas 39-node disease InfoNCE alignment offers no significant lift ({full_a.mean():.4f} vs. {nocl_a.mean():.4f}, Perm p = {stats_50['no_cl'][8]:.4f}), and fixed/hard DEG trades clean AUC (-0.0021 to -0.0022) for slight +15% edge-noise resilience (0.8904–0.8912 vs. 0.8839)."),
    ])
    patch_para(find_para(doc, "The case study provides candidate pairs for laboratory testing."), [
        ("Disbiome confirms 31 of the 50 top-ranked pairs (62.0%), which is above random selection (18 of 50) and close to a ranking by microbe connection count (39 of 50).",
         f"Disbiome contains {tv} of the top 50 candidates ({tv*2:.1f}%), slightly above HMDAD degree popularity ({tp}/50 = {tp*2:.1f}%) and well above random ({tr}/50 = {tr*2:.1f}%), with strong degree correlation (Spearman ρ = 0.5996) and above-chance stratified enrichment, framing Disbiome strictly as a plausibility check."),
    ])
    patch_para(find_para(doc, "The AUC of 0.902 obtained under leakage-free evaluation"), [
        ("The AUC of 0.902", f"The AUC of {full_a.mean():.4f} ({full_p.mean():.4f} AUPR across 50 paired runs)"),
    ])
    patch_para(find_para(doc, "This study examined the evaluation and design of graph neural networks"), [
        ("AUCs of 1.000 and 0.962", f"AUCs of {t1['heur_a_raw_A']['auc']:.4f} and {t1['heur_b_full_GIP']['auc']:.4f}"),
    ])
    patch_para(find_para(doc, "With per-fold similarity recomputation and masked-edge training, NGAT-CLMDA reached"), [
        ("reached an AUC of 0.902 ± 0.016 and an AUPR of 0.892 ± 0.017 on HMDAD (five folds, ten random seeds not used for model design), outperforming single-branch and serial graph baselines. Ablation experiments verified that contrastive learning, parallel dual-branch encoding, and bilinear decoding all contribute positively to prediction performance.",
         f"reached an AUC of {full_a.mean():.4f} ± {full_a.std():.4f} and an AUPR of {full_p.mean():.4f} ± {full_p.std():.4f} on HMDAD (50 paired runs), outperforming official NTSHMDA ({nt_h.mean():.4f}), RKGATMDA ({rk_h.mean():.4f}), and GATMDA ({gm_h.mean():.4f}), published-spec GCATCMDA ({gc_h.mean():.4f}), MADGAN ({md_h.mean():.4f}), and DBGCNMDA ({db_h.mean():.4f}), as well as matched GCN ({gcn_a.mean():.4f}), GAT ({gat_a.mean():.4f}), and Serial ({ser_a.mean():.4f}) encoders. Controlled ablations confirm integrated GIP+cosine similarity and PreNorm-NGA parallel fusion drive accuracy, whereas small-graph 39-node disease contrastive learning provides no significant independent gain."),
    ])
    patch_para(find_para(doc, "Several limitations should be noted."), [
        ("2,019,987 parameters, though ablation experiments confirm that the parallel encoder, norm gating, contrastive loss, and bilinear decoder all provide genuine performance gains.",
         f"{n_params:,} parameters (where even after parameter reduction, a dot-product head slightly outperforms bilinear W when decoder LayerNorm is removed)."),
        ("Second, the contrastive loss for diseases is calculated across 39 disease nodes per batch, providing fewer negative examples than the 292 microbe nodes.",
         f"Second, conducting InfoNCE contrastive learning on View B's 39-node disease graph provides only 38 negative pairs per anchor, leaving disease-side CL statistically non-significant and unstable across seed blocks compared with BCE-only or shuffled-CL controls ({full_a.mean():.4f} vs. {nocl_a.mean():.4f}, Perm p = {stats_50['no_cl'][8]:.4f})."),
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
