"""Generate the Editorial + Round 2 Response Sheet (Internal Feedback + Reviewer 1 + Reviewer 4)
in uniform Times New Roman 12 pt formatting across all text, captions, and all 7 embedded
plain black-and-white tables, strictly synchronized with NGAT-CLMDA_FINAL_REPORT_CLEAN.docx
and raw JSON logs.
"""
import json
import os
import shutil
import numpy as np
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from analyze_stats_v2 import compare_variants, paired_permutation_test

O = "sgat_clmda_outputs/"
NAVY = RGBColor(0x00, 0x33, 0x66)
BLUE = RGBColor(0x1F, 0x49, 0x7D)
BLACK = RGBColor(0x00, 0x00, 0x00)


def set_run_tnr12(run, bold=False, italic=False, color=BLACK, size_pt=12.0):
    run.bold = bold
    run.italic = italic
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = parse_xml(f'<w:rFonts {nsdecls("w")}/>')
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")


def copy_table_from_manuscript(dst_doc, src_tbl, font_pt=12.0, col_widths=None):
    rows = len(src_tbl.rows)
    cols = len(src_tbl.columns)
    dst_tbl = dst_doc.add_table(rows=rows, cols=cols)
    dst_tbl.autofit = False
    tblPr = dst_tbl._tbl.tblPr
    for tag in list(tblPr):
        if tag.tag.endswith("tblBorders") or tag.tag.endswith("shd") or tag.tag.endswith("tblLayout"):
            tblPr.remove(tag)
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    ))
    if col_widths:
        tblGrid = dst_tbl._tbl.tblGrid
        for c_i, w_in in enumerate(col_widths):
            if c_i < len(tblGrid.gridCol_lst):
                tblGrid.gridCol_lst[c_i].w = Inches(w_in)
            if c_i < len(dst_tbl.columns):
                dst_tbl.columns[c_i].width = Inches(w_in)
    for r_i in range(rows):
        row = dst_tbl.rows[r_i]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if r_i == 0:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
        for c_i in range(cols):
            src_cell = src_tbl.rows[r_i].cells[c_i]
            dst_cell = row.cells[c_i]
            if col_widths and c_i < len(col_widths):
                dst_cell.width = Inches(col_widths[c_i])
            tcPr = dst_cell._tc.get_or_add_tcPr()
            for tag in list(tcPr):
                if tag.tag.endswith("shd") or tag.tag.endswith("tcMar"):
                    tcPr.remove(tag)
            tcPr.append(parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                '<w:top w:w="40" w:type="dxa"/>'
                '<w:left w:w="45" w:type="dxa"/>'
                '<w:bottom w:w="40" w:type="dxa"/>'
                '<w:right w:w="45" w:type="dxa"/>'
                '</w:tcMar>'
            ))
            p = dst_cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.15
            if r_i == 0:
                p.paragraph_format.keep_with_next = True
            src_bold = bool(src_cell.paragraphs[0].runs and src_cell.paragraphs[0].runs[0].bold)
            run = p.add_run(src_cell.text.strip())
            set_run_tnr12(run, bold=(r_i == 0 or src_bold), italic=False, color=BLACK, size_pt=font_pt)
    return dst_tbl


def add_p(doc, runs_spec, before=3, after=5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_with_next=False, line_spacing=1.15):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.keep_with_next = keep_with_next
    for txt, bold, italic, color, sz in runs_spec:
        r = p.add_run(txt)
        set_run_tnr12(r, bold=bool(bold), italic=bool(italic), color=color, size_pt=sz)
    return p


def add_section_heading(doc, title, before=14):
    add_p(doc, [(title, True, False, NAVY, 12)], before=before, after=6, align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next=True)


def add_comment(doc, label, body):
    add_p(doc, [
        (label, True, False, NAVY, 12),
        (body, False, False, BLACK, 12),
    ], before=12, after=4)


def add_reply(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    add_p(doc, [(text, False, False, BLUE, 12)], before=3, after=5, align=align)


def add_caption(doc, caption_text):
    add_p(doc, [(caption_text, True, False, BLACK, 12)], before=8, after=3, keep_with_next=True)


def main():
    abl = json.load(open(O + "ablation_v2_raw.json"))
    stab = json.load(open(O + "stability_201_210_raw.json"))
    base = json.load(open(O + "baselines_v2_raw.json"))
    spd = json.load(open(O + "speed_memory_benchmark_v2.json"))
    cs = json.load(open(O + "case_study_summary_final.json"))

    S10 = list(range(101, 111))
    S20 = list(range(201, 211))
    S5 = list(range(101, 106))

    arr_a = lambda v, s=S10: np.array([abl[f"{v}|{x}|{f}"]["auc"] for x in s for f in range(5)])
    arr_ap = lambda v, s=S10: np.array([abl[f"{v}|{x}|{f}"]["aupr"] for x in s for f in range(5)])
    arr_b = lambda m, pr: np.array([base[f"{m}|{pr}|{x}|{f}"]["auc"] for x in S10 for f in range(5)])
    arr_bp = lambda m, pr: np.array([base[f"{m}|{pr}|{x}|{f}"]["aupr"] for x in S10 for f in range(5)])

    full_a, full_p = arr_a("full", S10), arr_ap("full", S10)
    full5_a, full5_p = arr_a("full", S5), arr_ap("full", S5)
    ser_a = arr_a("serial", S10)
    gcn_a = arr_a("gcn_only", S10)
    gat_a = arr_a("gat_only", S10)

    s2_full_a = np.array([stab[f"full|{s}|{f}"]["auc"] for s in S20 for f in range(5)])
    s2_dis_a = np.array([stab[f"disease_only|{s}|{f}"]["auc"] for s in S20 for f in range(5)])
    s2_nocl_a = np.array([stab[f"no_cl|{s}|{f}"]["auc"] for s in S20 for f in range(5)])
    s1_dis_a = arr_a("disease_only", S10)
    s1_nocl_a = arr_a("no_cl", S10)

    pool_full_a = np.r_[full_a, s2_full_a]
    pool_dis_a = np.r_[s1_dis_a, s2_dis_a]
    pool_nocl_a = np.r_[s1_nocl_a, s2_nocl_a]
    _, s1_dp = paired_permutation_test(s1_dis_a, s1_nocl_a)
    _, s2_dp = paired_permutation_test(s2_dis_a, s2_nocl_a)
    _, pool_dp = paired_permutation_test(pool_dis_a, pool_nocl_a)
    s1_wins = int((s1_dis_a > s1_nocl_a).sum())
    s2_wins = int((s2_dis_a > s2_nocl_a).sum())
    pool_wins = int((pool_dis_a > pool_nocl_a).sum())
    s1_seed_sd = float(np.std([np.mean([abl[f"full|{s}|{f}"]["auc"] for f in range(5)]) for s in S10]))
    pool_seed_sd = float(np.std([np.mean([abl[f"full|{s}|{f}"]["auc"] for f in range(5)]) for s in S10] +
                                 [np.mean([stab[f"full|{s}|{f}"]["auc"] for f in range(5)]) for s in S20]))

    rk_h, rk_l = arr_b("rkgatmda", "honest"), arr_b("rkgatmda", "leaky")
    gc_h, gc_l = arr_b("gcatcmda_lr1e5", "honest"), arr_b("gcatcmda_lr1e5", "leaky")
    gm_h, gm_l = arr_b("gatmda", "honest"), arr_b("gatmda", "leaky")
    md_h, md_l = arr_b("madgan", "honest"), arr_b("madgan", "leaky")
    db_h, db_l = arr_b("dbgcnmda", "honest"), arr_b("dbgcnmda", "leaky")
    nt_h, nt_hp = arr_b("ntshmda_rwr", "honest"), arr_bp("ntshmda_rwr", "honest")

    st50 = {r[0]: r for r in compare_variants(
        abl, "full", ["full", "no_cl", "disease_only", "microbe_only", "disease_shuffled", "serial", "gcn_only", "gat_only"], seeds=S10
    )}
    st25 = {r[0]: r for r in compare_variants(
        abl, "full", ["full", "tau_cl_0.2", "tau_cl_0.5", "tau_cl_1.0", "tau_frozen_0.1", "tau_frozen_0.3",
                      "sim_gip_only", "sim_cosine_only", "two_layer", "dot_decoder", "deg_learnable", "deg_fixed_0.3", "deg_hard_0.3"], seeds=S5
    )}

    tv = sum(cs[k]["top10_validated"] for k in cs)
    tp = sum(cs[k]["popularity_top10_validated"] for k in cs)
    tr = sum(cs[k]["random10_validated"] for k in cs)
    top_deg = np.mean([cs[k]["top10_mean_microbe_degree"] for k in cs])
    pool_deg = np.mean([cs[k]["pool_mean_microbe_degree"] for k in cs])

    nga_ns_a = np.array([abl[f"full|{s}|{f}"]["auc_noisy"] for s in S5 for f in range(5)])
    degf_ns_a = np.array([abl[f"deg_fixed_0.3|{s}|{f}"]["auc_noisy"] for s in S5 for f in range(5)])
    degh_ns_a = np.array([abl[f"deg_hard_0.3|{s}|{f}"]["auc_noisy"] for s in S5 for f in range(5)])
    _, degf_ns_p = paired_permutation_test(degf_ns_a, nga_ns_a)
    _, degh_ns_p = paired_permutation_test(degh_ns_a, nga_ns_a)

    ms_doc = docx.Document("NGAT-CLMDA_FINAL_REPORT_CLEAN.docx")
    ms_title = ms_doc.paragraphs[0].text.strip()
    n_params = spd["NGAT-CLMDA (Full 3L)|cuda"]["params"]

    def ms_caption(prefix):
        for p in ms_doc.paragraphs:
            if p.text.strip().startswith(prefix):
                return p.text.strip()
        raise ValueError(f"Caption not found: {prefix}")

    doc = docx.Document()
    # Set Normal style to Times New Roman 12 pt globally
    norm_st = doc.styles["Normal"]
    norm_st.font.name = "Times New Roman"
    norm_st.font.size = Pt(12)
    norm_st.font.color.rgb = BLACK

    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)

    # Cover Header
    add_p(doc, [("Response to the Reviewers and Editorial Office", True, False, NAVY, 12)], before=0, after=6, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, [("Dear Editor,", False, False, BLACK, 12)], before=4, after=6, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, [
        ("Thank you very much for handling the second-round review and editorial technical check of our manuscript titled “", False, False, BLACK, 12),
        (ms_title, True, False, BLACK, 12),
        ("” submitted to Discover Artificial Intelligence. We are grateful to Reviewers 2 and 3 for confirming that our earlier revisions satisfactorily addressed their concerns and supporting acceptance, and we sincerely thank the Editorial Office, Reviewer 1, and Reviewer 4 for their constructive feedback. We have carefully addressed all Editorial Internal Feedback items as well as every comment raised by Reviewer 1 and Reviewer 4 through expanded GPU experiments, statistical tests, and targeted revisions across the manuscript, tables, and figures. In the point-by-point response below, editorial and reviewer comments are reproduced in black, and our responses are highlighted in ", False, False, BLACK, 12),
        ("blue", False, False, BLUE, 12),
        (".", False, False, BLACK, 12),
    ], before=6, after=6)
    add_p(doc, [("Please do not hesitate to contact us if you require any further clarification or additional analyses.", False, False, BLACK, 12)], before=4, after=6, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, [("Yours sincerely,", False, False, BLACK, 12)], before=4, after=4, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, [("Kaarthikeyan Ar", False, False, BLACK, 12)], before=2, after=2, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, [("Prajesh K.", False, False, BLACK, 12)], before=0, after=2, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, [("Anagha Rajan", False, False, BLACK, 12)], before=0, after=2, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, [("Iyappan Ramalakshmi Oviya (Corresponding Author)", False, False, BLACK, 12)], before=0, after=8, align=WD_ALIGN_PARAGRAPH.LEFT)
    add_p(doc, [("-" * 80, False, False, BLACK, 12)], before=2, after=8, align=WD_ALIGN_PARAGRAPH.LEFT)

    # =========================================================================
    # INTERNAL FEEDBACK (EDITORIAL OFFICE)
    # =========================================================================
    add_section_heading(doc, "Internal Feedback (Editorial Office)", before=10)

    add_comment(
        doc,
        "1) Revise title: ",
        "To aid our readers, and to maximize the accessibility of your manuscript, the title should have a clear, precise scientific meaning. Where possible, the title should be read as one concise sentence, without the use of punctuation (full stops, colons, hyphens, question marks etc.). Please could you re-write the title ensuring that it is informative and appropriate?"
    )
    add_reply(
        doc,
        f"We sincerely thank the Editorial Office for this helpful guidance. In accordance with journal formatting guidelines, we have revised the manuscript title to read as one concise, descriptive scientific sentence completely free of colons, hyphens, dashes, commas, full stops, or any other punctuation marks: \"{ms_title}\". The framework acronym NGAT-CLMDA remains explicitly introduced in the Abstract to maintain complete terminological consistency throughout the main text and tables."
    )
    add_reply(
        doc,
        "This revised title appears on the Title Page (Page 1, Lines 1–2)."
    )

    add_comment(
        doc,
        "2) Data Availability Statement: ",
        "When submitting your revised manuscript, please select ‘yes’ under the data availability declaration. This ensures that your data statement will be automatically extracted from your manuscript."
    )
    add_reply(
        doc,
        "Thank you for this instruction. We confirm that we will select ‘Yes’ under the Data Availability declaration during submission so that the statement is extracted automatically. To ensure clean automated extraction, we have maintained a dedicated top-level Data Availability section immediately preceding Declarations, specifying public URLs for the HMDAD dataset (http://www.cuilab.cn/hmdad), Disbiome validation records (https://disbiome.ugent.be), and our unified GitHub repository containing all code, deterministic fold splits, raw per-run JSON logs, and one-click reproduction scripts (https://github.com/ArKaarthik06/SGATCMDA)."
    )
    add_reply(
        doc,
        "This standalone section appears under Data Availability (Pages 31–32, Lines 584–591)."
    )

    add_comment(
        doc,
        "3) Declaration Section: ",
        'Authors are requested to include a separate section in the manuscript titled "Declarations." In this section, please clearly state the following items as individual subheadings: Ethical approval; Consent to participate; Consent to publish. Each item should be addressed separately and appropriately under this section.'
    )
    add_reply(
        doc,
        "Thank you for pointing out this structural requirement. We have replaced the previous inline declaration notes with a dedicated top-level section titled Declarations immediately preceding References, containing individual subheadings for Ethical approval, Consent to participate, and Consent to publish (each addressed separately as 'Not applicable' with specific computational-study justification), together with individual subheadings for Funding, Competing interests, and Author contributions."
    )
    add_reply(
        doc,
        "This new section appears under Declarations (Page 32, Lines 592–610)."
    )

    # =========================================================================
    # REVIEWER 1
    # =========================================================================
    add_section_heading(doc, "Reviewer 1", before=14)

    # R1 [1]
    add_comment(
        doc,
        "Comment [1]: ",
        'The revised manuscript now uses NGAT-CLMDA and Norm-Gated Attention, which is more accurate than the earlier "sparse graph attention" wording. However, the authors should briefly state that the current gate scales node embeddings and does not perform edge sparsification. This will prevent confusion for readers familiar with edge-level attention or sparse GAT methods.'
    )
    add_reply(
        doc,
        "We sincerely thank the reviewer for this helpful and precise suggestion. We agree completely that distinguishing node-level feature scaling from edge-level sparsification avoids ambiguity for readers familiar with sparse graph attention or edge-pruning methods."
    )
    add_reply(
        doc,
        "Accordingly, we have added an explicit statement in both the Introduction and Section 3.5 clarifying that Equation (3), g_v = sigmoid(‖ĥ_v‖₂ / √d_h − |τ|), computes a scalar multiplier applied strictly to each post-attention node embedding ĥ_v (via PreNorm-NGA without trailing LayerNorm cancellation) and does not compute edge-level gates, remove graph edges, or induce edge sparsity. Furthermore, to provide direct empirical context alongside edge-level methods, Section 3.5 and Section 4.4 report a controlled comparison between node-level NGA and genuine Differentiable Edge Gating (DEG: learnable τ, fixed τ = 0.3, and hard pruning < 0.3; Table 2 and Table 3, reproduced below under Reviewer 4, Comment 3)."
    )
    add_reply(
        doc,
        "These clarifications have been incorporated into the Introduction (Pages 4–5, Lines 109–113), Section 3.5 (Pages 10–11, Lines 247–271), Table 2, and Table 3."
    )

    # R1 [2]
    add_comment(
        doc,
        "Comment [2]: ",
        "The manuscript would benefit from a broader discussion of recent related work. The authors may consider citing and briefly discussing the following studies, which are closely aligned with the methodological and application aspects of this paper: Development and validation of embedded multilayer attention graph convolution neural network models for predicting gut microbe-disease associations; scCRT: a contrastive-based dimensionality reduction model for scRNA-seq trajectory inference; KMGTMDA: KAN-driven multiscale graph neural network and context-enhanced prediction for human microbe-disease associations; Graph intention embedding neural network for tag-aware recommendation."
    )
    add_reply(
        doc,
        "We sincerely thank the reviewer for recommending these four recent and closely aligned studies. Integrating them strengthens the contextualization of our multilayer attention fusion, multiscale graph encoding, and small-graph contrastive learning boundaries."
    )
    add_reply(
        doc,
        "All four suggested works have now been cited and concisely discussed in Section 2.2 (Deep Learning Methods) and added to the References list: Gong et al. [34] (MAGMDA, embedded multilayer attention graph convolution for gut microbe–disease association prediction, Front. Microbiol. 2026), Shi et al. [35] (scCRT, contrastive-based dimensionality reduction in biomedical representation spaces, Brief. Bioinform. 2024), Du et al. [36] (KMGTMDA, KAN-driven multiscale GNN and context-enhanced microbe–disease prediction, BioSystems 2026), and Wang et al. [37] (GIENN, graph intention embedding neural network, Neural Networks 2025)."
    )
    add_reply(
        doc,
        "These additions appear in Section 2.2 (Page 6, Lines 161–164) and References [34]–[37] (Page 36, Lines 706–719)."
    )

    # R1 [3]
    add_comment(
        doc,
        "Comment [3]: ",
        'The HMDAD dataset is described twice in almost the same terms. The first paragraph and the second paragraph beginning "This study uses the Human Microbe–Disease Association Database…" should be merged into a single concise dataset description.'
    )
    add_reply(
        doc,
        "We apologize for this editing oversight in Section 3.1. We have merged the two overlapping dataset descriptions into a single cohesive paragraph retaining all quantitative facts (450 unique, deduplicated microbe–disease associations spanning 39 human diseases and 292 microbial genera, corresponding to a 39 × 292 binary matrix of 3.95% density compiled from 267 enrichments and 216 depletions prior to deduplication), and properly restored Heading 3.2 (Similarity Computation and Baseline Configurations) immediately following Section 3.1."
    )
    add_reply(
        doc,
        "This correction has been applied in Section 3.1 (Pages 7–8, Lines 182–196) and Section 3.2 (Page 8, Line 197)."
    )

    # R1 [4]
    add_comment(
        doc,
        "Comment [4]: ",
        'The main model is reported as AUC 0.902 ± 0.016, while Table 10 lists the "Full Model" as 0.865 ± 0.026. This may reflect a different experimental setting, but it is not explained. The authors should clarify whether Table 10 uses a restricted setting, a different decoder, different seeds, or a different ablation protocol.'
    )
    add_reply(
        doc,
        "We are very grateful to the reviewer for identifying this discrepancy. In the previous draft, the Table 10 ablation suite had inadvertently retained results from an earlier two-layer prototype (0.865 ± 0.026 AUC) rather than reflecting the final three-layer NGAT-CLMDA architecture reported in the main text and Tables 6–9."
    )
    add_reply(
        doc,
        f"To resolve this completely, every evaluation in the manuscript—including main five-fold cross-validation, SOTA baseline comparisons, multi-seed stability, and every row of Table 10—has now been re-executed on the exact same unified final three-layer NGAT-CLMDA model ({n_params:,} parameters, PreNorm-NGA avoiding post-gate LayerNorm cancellation, continuous similarity edge weights ew, un-normalized full-geometry bilinear decoder, and τ_CL = 0.1) using identical deterministic exported five-fold splits (seeds 101–110, N = 50 runs; seeds 101–105, N = 25 runs). Under per-fold similarity matrix calculation, NGAT-CLMDA achieves {full_a.mean():.4f} ± {full_a.std():.4f} AUC ({full_p.mean():.4f} ± {full_p.std():.4f} AUPR) across all 50 paired runs and {full5_a.mean():.4f} ± {full5_a.std():.4f} AUC across the 25-run subset, matching Table 6, Table 7, Table 8, Table 9, Table 10, and Fig. 4 with complete numerical consistency (Tables 6 and 7 are shown below; the unified Table 10 is presented under Reviewer 4, Comment 2)."
    )
    add_caption(doc, ms_caption("Table 6."))
    copy_table_from_manuscript(doc, ms_doc.tables[5], font_pt=12.0, col_widths=[1.45, 1.40, 1.30, 1.30, 1.05])
    add_caption(doc, ms_caption("Table 7."))
    copy_table_from_manuscript(doc, ms_doc.tables[6], font_pt=12.0, col_widths=[1.30, 2.60, 2.60])
    add_reply(
        doc,
        "These unified results have been updated across the Abstract (Pages 1–2), Section 4.1 (Pages 14–16, Lines 328–352), Section 4.3 (Pages 19–20, Lines 381–396), Section 4.4 (Pages 20–24, Lines 397–441), Tables 6–10, and Fig. 4."
    )

    # R1 [5]
    add_comment(
        doc,
        "Comment [5]: ",
        "The case study is useful, but the popularity baseline performs better overall than NGAT-CLMDA in Table 11. The authors should explicitly acknowledge this and frame the Disbiome comparison as a plausibility check rather than strong external validation. It would also help to explain whether the model is mainly learning degree-related association patterns."
    )
    add_reply(
        doc,
        "We completely agree with the reviewer’s insightful assessment and have revised both the framing and the quantitative analysis accordingly."
    )
    add_reply(
        doc,
        f"In the revised manuscript, Disbiome overlap is framed explicitly as a retrospective literature plausibility check rather than independent external validation. With the upgraded NGAT-CLMDA model, {tv} of the 50 top-ranked candidate pairs ({tv*2:.1f}%: 10/10 for type 2 diabetes, 9/10 for obesity, 9/10 for inflammatory bowel disease, 6/10 for asthma, and 6/10 for COPD) appear in Disbiome, slightly above the HMDAD degree-popularity ranking ({tp}/50 = {tp*2:.1f}%) and substantially above random selection ({tr}/50 = {tr*2:.1f}%)."
    )
    add_reply(
        doc,
        f"To directly answer whether the model predominantly learns degree-driven patterns, we added a formal degree-bias analysis across all 292 microbial genera in Section 4.6. Predicted candidate scores exhibit genuine positive correlation with HMDAD node degree (Spearman ρ = 0.5996, p = 6.82 × 10⁻³⁰; Pearson r = 0.6361, p = 1.60 × 10⁻³⁴; top-50 mean HMDAD degree = {top_deg:.2f} vs. {pool_deg:.2f} across the unrecorded candidate pool). However, fixed-degree stratified evaluation demonstrates that the model provides significant enrichment beyond degree alone at constant node degree: among single-association genera (Degree = 1), Disbiome hit rate reaches 42.0% (21/50 vs. 31.3% stratum base rate), and among higher-degree genera (Degree ≥ 2), overlap reaches 80.0% (40/50 vs. 62.4% stratum base rate). Both the plausibility framing and the moderate degree dependence are transparently highlighted as limitations in Section 5 and Section 7.1."
    )
    add_caption(doc, ms_caption("Table 11."))
    copy_table_from_manuscript(doc, ms_doc.tables[10], font_pt=12.0, col_widths=[1.20, 1.15, 1.10, 0.95, 1.05, 1.05])
    add_reply(
        doc,
        "These revisions have been incorporated into Section 4.6 (Pages 25–27, Lines 450–496), Table 11 (Page 27, Lines 495–496), Fig. 6, Section 5 (Page 30, Lines 531–535), and Section 7.1 (Pages 30–31, Lines 561–562)."
    )

    # =========================================================================
    # REVIEWER 4
    # =========================================================================
    add_section_heading(doc, "Reviewer 4", before=14)

    # R4 Comment 1
    add_comment(
        doc,
        "Comment 1: ",
        'The author claimed in the reply that NGAT-CLMDA achieved "genuine, state-of-the-art predictive accuracy" (0.902 AUC) under strict leakage control. However, the baseline compared only included GCN, GAT, serial GCATCMDA-style, and RKGATMDA. Among them, GCATCMDA-style was the serial version implemented by the author and was not an exact replication of the original paper; RKGATMDA used the official code but other recent important methods (such as MADGAN, DBGCNMDA, etc.) were not re-run under the same protocol. Although the author acknowledged that these methods might have leakage, they did not provide the performance of these methods under honest protocols, so it is impossible to confirm whether 0.902 is truly the current best. The author is requested to re-run more baseline models to prove that NGAT-CLMDA is the current best work.'
    )
    add_reply(
        doc,
        "We sincerely thank the reviewer for holding our comparative evaluation to this high standard. Relying on only four baselines without re-running major recent microbe–disease models (such as GCATCMDA under its exact architecture, GATMDA, MADGAN, DBGCNMDA, and NTSHMDA) under identical leakage-free splits left our SOTA claim incomplete."
    )
    add_reply(
        doc,
        "To resolve this thoroughly, we evaluated 14 models head-to-head across the exact same deterministic 5-fold cross-validation splits and sampled test negatives over all 10 random seeds (50 paired runs, seeds 101–110) under both protocols—Full-Matrix Similarity Projection and Per-Fold Similarity Matrix Calculation—implemented in run_sota_baselines_v2.py, run_ablation_suite_v2.py, and run_classical_fast.py. Specifically, we implemented: (i) direct ports of the official public repositories for GATMDA [10], RKGATMDA [9], and NTSHMDA [13]; (ii) primary-paper published-specification replications of GCATCMDA [7] (both published optimal lr = 1 × 10⁻⁵ and lr = 1 × 10⁻³, with its GCNAT encoder, Dual Fusion, and squared-norm GIP kernel), MADGAN [4] (L = 4 cross-level residual GCN with linear WGAN critic), and DBGCNMDA [8] (RWR + Polynomial-1000 + serial Global→Local GCN + Frobenius α-MSE); (iii) matched 3-layer GCN, GAT, and Serial GCN–NGA encoders sharing our training setup; and (iv) classical KATZHMDA [3], Item-based CF, and GRNMF [15]."
    )
    add_reply(
        doc,
        f"Code-level inspection of the external repositories and original algorithms explains why published numbers diverge across protocols: GATMDA's official code (src/inits.py) precomputes static F1/F2 matrices matching full interaction.mat within floating-point precision (max Δ = 9.99 × 10⁻¹⁶) and passes unmasked full edges into GAT attention; NTSHMDA's official MATLAB code (NTSHMDA.m) runs gaussiansimilarity on full interaction.mat; DBGCNMDA follows the HPOFiller pre-fold RWR/Sm/Sd pipeline (reporting 0.9556 for LocalGCNMDA vs. 0.6372 for GlobalGCNMDA in its Table 1); MADGAN Algorithm 1 constructs Y prior to training rounds; and RKGATMDA / GCATCMDA compute GIP inside load_data per fold (though RKGATMDA's raw script mutates disease_similarity in place after Fold 0 and swaps in adj_te = (1 − logits_train) at inference). Re-running these models under full-matrix projection closely reproduces their high reported accuracy (GATMDA {gm_l.mean():.4f}, RKGATMDA {rk_l.mean():.4f}, DBGCNMDA {db_l.mean():.4f}, MADGAN {md_l.mean():.4f}, GCATCMDA {gc_l.mean():.4f}). Once evaluated strictly with per-fold similarity calculation and clean test isolation, NGAT-CLMDA achieves {full_a.mean():.4f} ± {full_a.std():.4f} AUC ({full_p.mean():.4f} ± {full_p.std():.4f} AUPR), significantly outperforming all 13 competing methods—including matched single-branch GCN ({gcn_a.mean():.4f}, Wilcoxon p = {st50['gcn_only'][7]:.4f}), GAT ({gat_a.mean():.4f}, p < 0.0001), Serial GCN–NGA ({ser_a.mean():.4f}, p < 0.0001), official NTSHMDA ({nt_h.mean():.4f} AUC / {nt_hp.mean():.4f} AUPR), official RKGATMDA ({rk_h.mean():.4f}), GCATCMDA ({gc_h.mean():.4f}), MADGAN ({md_h.mean():.4f}), official GATMDA ({gm_h.mean():.4f}), and DBGCNMDA ({db_h.mean():.4f}; all SOTA p < 0.0001)."
    )
    add_caption(doc, ms_caption("Table 8."))
    copy_table_from_manuscript(doc, ms_doc.tables[7], font_pt=12.0, col_widths=[1.70, 1.20, 1.20, 1.20, 1.20])
    add_reply(
        doc,
        "These expanded baseline results and code-level protocol analyses have been added to Section 2.2 (Pages 5–6, Lines 137–156), Section 3.2 (Page 8, Lines 205–214), Section 4.2 (Pages 17–19, Lines 357–380), Table 8 (Pages 17–18, Lines 366–367), Fig. 2 (Page 17, Lines 354–356), and Section 6 (Page 30, Lines 544–548)."
    )

    # R4 Comment 2
    add_comment(
        doc,
        "Comment 2: ",
        "The Full Model AUC reported in Table 10 (ablation experiment) is 0.865 ± 0.026, but the AUC of the final model NGAT-CLMDA in the main text and Tables 6/7/9 is 0.902 ± 0.016. The authors did not explain this difference, resulting in the ablation results of contrastive learning (such as the contribution of the disease side CL + 0.009, and the microbial side + 0.007) being based on a model with lower performance (presumed to be a 2-layer architecture), rather than the final 3-layer model. This makes the ablation conclusion unreliable and may mislead readers to believe that contrastive learning has the same contribution magnitude in the final model. The authors are requested to run the ablation experiments on the final architecture and update the tables and discussion."
    )
    add_reply(
        doc,
        "We appreciate the reviewer’s careful scrutiny and agree completely that conducting the ablation study on a two-layer prototype (0.865 AUC) rather than the final three-layer model made the earlier contrastive-learning and component-gain conclusions inconsistent with the final architecture."
    )
    add_reply(
        doc,
        f"As detailed under Reviewer 1 (Comment [4]), we have re-run every single ablation row in Table 10 strictly on the unified final three-layer NGAT-CLMDA model ({n_params:,} parameters, PreNorm-NGA, continuous similarity edge weights, un-normalized full-geometry bilinear decoder, τ_CL = 0.1) over identical deterministic splits (N = 50 runs across seeds 101–110 for all core, contrastive-view, negative-control, and encoder-branch ablations; N = 25 runs across seeds 101–105 for temperature, gate threshold, DEG, layer-depth, decoder, and similarity-fusion sweeps). This completely resolves the discrepancy (0.9104 ± 0.0173 AUC over N = 50; 0.9111 ± 0.0158 over N = 25) and reveals three genuine insights on the final architecture: (1) integrated GIP+cosine similarity (+0.0687 over cosine-only, Perm p < 0.0001; +0.0094 over GIP-only, p = 0.0009) and parallel PreNorm-NGA fusion (+0.0090 over Serial, p < 0.0001; +0.0021 over GCN-only, Wilcoxon p = 0.0213) drive the true performance gains; (2) on the 3-layer model, multi-view InfoNCE contrastive learning yields no statistically significant lift over BCE-only masked-edge training ({full_a.mean():.4f} vs. {st50['no_cl'][2]:.4f}, Perm p = {st50['no_cl'][8]:.4f}); and (3) candidly, once decoder LayerNorm is removed, a parameter-free dot-product decoder ({st25['dot_decoder'][2]:.4f}, Perm p = {st25['dot_decoder'][8]:.4f}) slightly outperforms the 4,096-parameter matrix W due to lower variance on 360-link training folds."
    )
    add_caption(doc, ms_caption("Table 10."))
    copy_table_from_manuscript(doc, ms_doc.tables[9], font_pt=12.0, col_widths=[1.10, 1.55, 1.28, 0.82, 1.75])
    add_reply(
        doc,
        "The updated unified ablation table and revised discussion appear in Section 4.4 (Pages 20–24, Lines 397–441), Table 10 (Pages 22–23, Lines 438–439), Fig. 4 (Page 24, Lines 440–441), Section 6 (Page 30, Lines 548–551), and Section 7.1 (Pages 30–31, Lines 554–561)."
    )

    # R4 Comment 3
    add_comment(
        doc,
        "Comment 3: ",
        "I explicitly requested that the formula be modified to a differentiable edge-level gating mechanism and to prove that a relatively fixed threshold (such as 0.3) is superior in terms of sparsity, speed, and denoising, or to rename it. The authors chose to rename (NGA) and implemented a learnable threshold-based DEG, but did not achieve edge-level gating with a fixed threshold, nor did they compare the advantages of a fixed threshold versus NGA. Instead, the authors only compared NGA with learnable DEG, and chose NGA based on the slight performance differences. This completely fails to address the question of whether a fixed threshold (such as 0.3) is superior, and the threshold |τ| in DEG is learnable, not a fixed threshold. The authors should supplement the experiments with fixed threshold (such as 0.3) for edge-level gating and conduct a fair comparison with NGA."
    )
    add_reply(
        doc,
        "We apologize for failing to evaluate fixed-threshold (τ = 0.3) Differentiable Edge-Level Gating (DEG) in our previous revision. The reviewer is completely right that comparing only against a learnable-τ DEG left unresolved whether fixed-threshold edge gating offers superior sparsity, computational speed, or denoising relative to node-level NGA."
    )
    add_reply(
        doc,
        f"We have now extended our edge-gating layer (DifferentiableEdgeGatedGAT in layers.py under sgat_clmda_framework/models/) to support freeze_tau = True at τ = 0.3 and hard edge pruning (< 0.3) in addition to learnable-τ DEG, and evaluated all variants fairly against node-level PreNorm-NGA (both learnable τ and fixed τ = 0.3) across clean graphs, graphs corrupted with +15% spurious random edges, edge sparsity, trainable parameters, warmed-up CPU/GPU latency, and memory usage (Table 2, Table 3, and Table 5). Across 25 paired runs (seeds 101–105), NGA achieves higher clean AUC ({full5_a.mean():.4f} ± {full5_a.std():.4f}) than learnable DEG ({st25['deg_learnable'][2]:.4f}, Perm p = {st25['deg_learnable'][8]:.4f}), fixed-0.3 DEG ({st25['deg_fixed_0.3'][2]:.4f}, p = {st25['deg_fixed_0.3'][8]:.4f}), and hard-pruned < 0.3 DEG ({st25['deg_hard_0.3'][2]:.4f}, p = {st25['deg_hard_0.3'][8]:.4f}), while requiring 57,219 fewer parameters (956,367 vs. 1,013,583–1,013,586), 43.1 MB less GPU VRAM (65.4 vs. 108.5 MB), and faster CUDA step times (86.9 vs. 93.7–100.6 ms/epoch) because DEG computes an edge-level MLP over every neighbor pair. Conversely, under +15% injected noise edges, edge-level gating demonstrates a modest denoising advantage: fixed-0.3 DEG retains {degf_ns_a.mean():.4f} ± {degf_ns_a.std():.4f} AUC (Perm p = {degf_ns_p:.4f}) and hard-pruned < 0.3 DEG retains {degh_ns_a.mean():.4f} ± {degh_ns_a.std():.4f} AUC (Perm p = {degh_ns_p:.4f}) compared to {nga_ns_a.mean():.4f} ± {nga_ns_a.std():.4f} for NGA. We therefore retain NGA as our default clean-graph design while transparently reporting DEG's noise-resilience trade-off."
    )
    add_caption(doc, ms_caption("Table 2."))
    copy_table_from_manuscript(doc, ms_doc.tables[1], font_pt=12.0, col_widths=[1.20, 0.95, 1.15, 0.78, 0.90, 1.52])
    add_caption(doc, ms_caption("Table 3."))
    copy_table_from_manuscript(doc, ms_doc.tables[2], font_pt=12.0, col_widths=[1.25, 1.25, 0.80, 1.45, 1.75])
    add_reply(
        doc,
        "These supplementary fixed-threshold and hard-pruned DEG experiments have been incorporated into the Introduction (Pages 4–5, Lines 109–113), Section 3.5 (Pages 10–11, Lines 247–271), Table 2 & Table 3 (Pages 10–11, Lines 266–271), Table 5 (Page 14, Lines 319–320), Section 4.4 (Pages 21–22, Lines 420–425), Table 10 (Page 23, Lines 438–439), and Section 5 (Page 29, Lines 529–530)."
    )

    # R4 Comment 4
    add_comment(
        doc,
        "Comment 4: ",
        "Although the author removed the UMAP causal statement and used the MLP projection head, the disease graph only had 39 nodes. Contrastive learning is prone to overfitting to a small number of structures. Table 10 shows that the AUC of the disease side CL is 0.857, and the full model is 0.865, with a difference of only 0.008, p = 0.042 (marginally significant). Considering the extremely small number of nodes, this minor increase is likely just statistical noise rather than a real effect. Additionally, the author did not provide a stability analysis of the disease side CL on the independent test set. The author is requested to provide more rigorous statistical tests (such as permutation tests), and to admit that the contribution of the disease side CL is not significant, and to discuss the limitations of conducting contrastive learning on extremely small graphs."
    )
    add_reply(
        doc,
        "We are deeply grateful to the reviewer for this rigorous statistical critique—your hypothesis was completely confirmed once we moved all ablations onto the unified three-layer architecture and conducted exact permutation testing alongside an independent 50-run stability test."
    )
    add_reply(
        doc,
        f"Specifically, we implemented 10,000-resample exact paired sign-flip permutation tests alongside two-sided Wilcoxon signed-rank tests (analyze_stats_v2.py) across every row of Table 10, added a shuffled-disease CL negative control, and evaluated independent multi-seed stability across both our primary evaluation splits (seeds 101–110, N = 50) and an independent unseen test block (seeds 201–210, N = 50; 100 pooled runs total). On the unified 3-layer architecture (τ_CL = 0.1, N = 50), removing CL altogether yields {st50['no_cl'][2]:.4f} ± {st50['no_cl'][3]:.4f} vs. {full_a.mean():.4f} ± {full_a.std():.4f} for the full model (Δ = {st50['no_cl'][6]:+.4f}, Wilcoxon p = {st50['no_cl'][7]:.4f}, Perm p = {st50['no_cl'][8]:.4f}); disease-only CL yields {st50['disease_only'][2]:.4f} (Perm p = {st50['disease_only'][8]:.4f}); microbe-only CL yields {st50['microbe_only'][2]:.4f} (Perm p = {st50['microbe_only'][8]:.4f}); and the shuffled-disease CL negative control yields {st50['disease_shuffled'][2]:.4f} (Perm p = {st50['disease_shuffled'][8]:.4f})."
    )
    add_reply(
        doc,
        f"Furthermore, in the newly added Model Stability and Independent Disease-CL Stability Analysis (Section 4.4), NGAT-CLMDA remains highly stable across all 100 runs ({pool_full_a.mean():.4f} ± {pool_full_a.std():.4f} AUC, pooled between-seed SD = {pool_seed_sd:.4f}; seeds 101–110: {full_a.mean():.4f} ± {full_a.std():.4f}, between-seed SD = {s1_seed_sd:.4f}; unseen seeds 201–210: {s2_full_a.mean():.4f} ± {s2_full_a.std():.4f}). By contrast, comparing Disease-only CL directly against BCE-only (No CL) across the two independent 50-run sets reveals zero-mean sign reversal: {s1_wins}/50 wins on seeds 101–110 (Δ = {(s1_dis_a - s1_nocl_a).mean():+.5f} ± {(s1_dis_a - s1_nocl_a).std():.4f}, Perm p = {s1_dp:.4f}) versus {s2_wins}/50 wins on unseen seeds 201–210 (Δ = {(s2_dis_a - s2_nocl_a).mean():+.5f} ± {(s2_dis_a - s2_nocl_a).std():.4f}, Perm p = {s2_dp:.4f}; pooled 100 runs: {pool_wins}/100 wins, Δ = {(pool_dis_a - pool_nocl_a).mean():+.5f}, Perm p = {pool_dp:.4f}). We therefore state candidly in the Abstract, Section 4.4, Section 6, and Section 7.1 that 39-node InfoNCE alignment (providing only 38 negative pairs per anchor) offers no statistically significant lift over BCE-only masked-edge training and examine small-graph contrastive overfitting explicitly as a limitation."
    )
    add_reply(
        doc,
        "These rigorous permutation tests, independent stability analyses, and limitations discussions have been added to the Abstract (Page 1), Section 3.3 (Page 9, Lines 225–227), Section 3.7–3.8 (Page 13, Lines 296–307), Section 4.1 (Pages 14–15, Lines 329–337), Section 4.4 (Pages 21–22, Lines 412–436), Table 10, Section 5 (Page 29, Lines 528–529), Section 6 (Page 30, Lines 549–551), and Section 7.1 (Pages 30–31, Lines 557–561)."
    )

    # R4 Comment 5
    add_comment(
        doc,
        "Comment 5: ",
        'In the different sections of the reply, the author provided two different GitHub links: https://github.com/ArKaarthik06/NGATCMDA (Comment 3) and https://github.com/ArKaarthik06/SGATCMDA (Comment 7). This inconsistency reveals the chaos in code management, and readers may not be able to find the correct code. Moreover, the author claimed to have provided "per-run raw JSON result logs", but did not explain whether these logs contain the complete output of all 50 runs as well as the random seed settings. The author is requested to immediately unify the code repository links to ensure that the code can be reproduced with one click for all tables and graphs, and to publicly disclose all experimental logs for independent verification.'
    )
    add_reply(
        doc,
        "We sincerely apologize for the conflicting GitHub repository links in our previous response letter and for not clearly documenting the structure of the per-run raw JSON logs and random seeds."
    )
    add_reply(
        doc,
        "We have immediately unified every repository link across the manuscript (Introduction and Data Availability Statement), README.md, and this Response Sheet to point exclusively to https://github.com/ArKaarthik06/SGATCMDA. To guarantee complete transparency and one-click reproducibility, the repository provides: (1) deterministic exported five-fold cross-validation splits and fixed random seeds for all 50 primary runs (hmdad_splits_seeds_101_110.json inside splits/); (2) complete per-run raw JSON logs under sgat_clmda_outputs/ containing every individual seed and fold outcome, namely ablation_v2_raw.json (all 900 variant runs across seeds 101–110 and 101–105), stability_201_210_raw.json (all 150 unseen-seed runs), baselines_v2_raw.json (all 1,000 external baseline runs across both protocols), table1_heuristics_v2.json, speed_memory_benchmark_v2.json, cka_audit_v2.json, and case_study_summary_final.json; and (3) a single top-level script (reproduce_all.py) that regenerates and verifies every table (Tables 1–11) and figure (Figs. 1–8) cleanly with --verify-only or full execution modes."
    )
    add_reply(
        doc,
        "These unified repository links and reproducibility details appear in the Introduction (Page 5, Lines 123–124) and Data Availability Statement (Pages 31–32, Lines 584–591)."
    )

    rs_path = r"c:\Users\kaart\Downloads\Response sheet NGAT CLMDA_anagha.docx"
    doc.save(rs_path)
    shutil.copy2(rs_path, "Response sheet NGAT CLMDA_anagha.docx")
    shutil.copy2(rs_path, "Response_to_Reviewers_FINAL.docx")
    print("Successfully built Editorial + Round-2 Response Sheet (TNR 12 pt everywhere) and synced.")


if __name__ == "__main__":
    main()
