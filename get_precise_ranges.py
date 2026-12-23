import fitz, re

doc = fitz.open("clean_final_rendered.pdf")

all_numbered_lines = []

for page_idx, page in enumerate(doc):
    pg = page_idx + 1
    words = page.get_text("words")
    margin_nums = []
    body_words = []
    for w in words:
        x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], w[4]
        if x0 < 70 and re.match(r"^\d+$", text) and int(text) < 1000:
            margin_nums.append((y0, int(text)))
        else:
            body_words.append((x0, y0, x1, y1, text))
            
    margin_nums.sort(key=lambda item: item[0])
    
    lines_by_y = []
    curr_line = []
    curr_y = None
    for w in sorted(body_words, key=lambda item: (item[1], item[0])):
        if curr_y is None or abs(w[1] - curr_y) < 5:
            curr_line.append(w[4])
            curr_y = w[1]
        else:
            lines_by_y.append((curr_y, " ".join(curr_line)))
            curr_line = [w[4]]
            curr_y = w[1]
    if curr_line:
        lines_by_y.append((curr_y, " ".join(curr_line)))
        
    for line_y, line_text in lines_by_y:
        closest_num = None
        min_dist = 999
        for m_y, m_num in margin_nums:
            dist = abs(m_y - line_y)
            if dist < min_dist and dist < 15:
                min_dist = dist
                closest_num = m_num
        if closest_num is not None:
            all_numbered_lines.append((pg, closest_num, line_text))

def get_range(start_pat, end_pat):
    s_idx = None
    for i, (pg, ln, txt) in enumerate(all_numbered_lines):
        if re.search(start_pat, txt, re.IGNORECASE):
            s_idx = i
            break
    if s_idx is None:
        return None
    e_idx = None
    for i in range(s_idx + 1, len(all_numbered_lines)):
        if re.search(end_pat, all_numbered_lines[i][2], re.IGNORECASE):
            e_idx = i - 1
            break
    if e_idx is None:
        e_idx = len(all_numbered_lines) - 1
        
    start_pg, start_ln, _ = all_numbered_lines[s_idx]
    end_pg, end_ln, _ = all_numbered_lines[e_idx]
    pg_str = f"Page {start_pg}" if start_pg == end_pg else f"Pages {start_pg}–{end_pg}"
    ln_str = f"Lines {start_ln}–{end_ln}" if start_ln != end_ln else f"Line {start_ln}"
    return f"{pg_str}, {ln_str}"

queries = [
    ("Section 2.3", r"^2\.3\s+Evaluation", r"^(Table 1|3\.1\s+Dataset)"),
    ("Section 2.3 + Table 1", r"^2\.3\s+Evaluation", r"^3\.1\s+Dataset"),
    ("Section 3.1", r"^3\.1\s+Dataset", r"^3\.3\s+Evaluation"),
    ("Section 3.3", r"^3\.3\s+Evaluation", r"^3\.4\s+Dual-View"),
    ("Section 3.5", r"^3\.5\s+Norm-Gated", r"^(Table 2|3\.6\s+Cross)"),
    ("Section 3.5 + Tables 2-3", r"^3\.5\s+Norm-Gated", r"^3\.6\s+Cross"),
    ("Section 3.6", r"^3\.6\s+Cross", r"^(Table 4|3\.7\s+Dual)"),
    ("Section 3.6 + Table 4", r"^3\.6\s+Cross", r"^3\.7\s+Dual"),
    ("Section 3.7", r"^3\.7\s+Dual", r"^3\.8\s+Decoder"),
    ("Section 3.8", r"^3\.8\s+Decoder", r"^(Table 5|3\.9\s+Masked)"),
    ("Section 3.8 + Table 5", r"^3\.8\s+Decoder", r"^3\.9\s+Masked"),
    ("Section 4.1", r"^4\.1\s+Five-Fold", r"^(Table 6|4\.2\s+Comparison)"),
    ("Section 4.1 + Tables 6-7", r"^4\.1\s+Five-Fold", r"^4\.2\s+Comparison"),
    ("Section 4.2", r"^4\.2\s+Comparison", r"^(Table 8|4\.3\s+Full-Matrix)"),
    ("Section 4.2 + Table 8", r"^4\.2\s+Comparison", r"^4\.3\s+Full-Matrix"),
    ("Section 4.3", r"^4\.3\s+Full-Matrix", r"^(Table 9|4\.4\s+Ablation)"),
    ("Section 4.3 + Table 9", r"^4\.3\s+Full-Matrix", r"^4\.4\s+Ablation"),
    ("Section 4.4", r"^4\.4\s+Ablation", r"^(Table 10|4\.5\s+Adaptive)"),
    ("Section 4.4 + Table 10", r"^4\.4\s+Ablation", r"^4\.5\s+Adaptive"),
    ("Section 4.5", r"^4\.5\s+Adaptive", r"^4\.6\s+Case Studies"),
    ("Section 4.6", r"^4\.6\s+Case Studies", r"^(Table 11|4\.7\s+Microbe)"),
    ("Section 4.6 + Table 11", r"^4\.6\s+Case Studies", r"^4\.7\s+Microbe"),
    ("Section 4.7", r"^4\.7\s+Microbe", r"^4\.8\s+Score"),
    ("Section 6", r"^6\.\s+Conclusion", r"^7\.\s+Limitations"),
    ("Section 7.1", r"^7\.1\s+Limitations", r"^7\.2\s+Future"),
    ("Section 7.2", r"^7\.2\s+Future", r"^Data Availability"),
    ("Data Availability", r"^Data Availability", r"^Author contributions"),
    ("Data and Code Availability (full block)", r"^Data Availability", r"^References"),
]

for label, s_pat, e_pat in queries:
    r = get_range(s_pat, e_pat)
    print(f"{label:35s}: {r}")
