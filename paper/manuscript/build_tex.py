#!/usr/bin/env python3
"""Assemble the markdown drafts into one LaTeX preprint (paper/manuscript/tex/paper.tex).

Converts the small markdown subset the drafts use (headings, nested bullet and
numbered lists, pipe tables, bold/italic/code, indented display lines) and turns
parenthetical author-year citations into natbib \\citep/\\citealp keys from
references.bib. Figures come from paper/results/figures with captions taken from
FIGURES.md. Targets pdflatex (arXiv default); unicode symbols are mapped in the
preamble.

    python manuscript/build_tex.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "results" / "figures"
OUT = HERE / "tex"
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------------------- citations
CITE = [  # (regex on a citation fragment, bib key)
    (r"Adams", "adams2007bocpd"), (r"Wilson", "wilson2010hazard"), (r"Glaze", "glaze2015normative"),
    (r"Piet", "piet2018rats"), (r"Orhan", "orhan2017efficient"), (r"Schaeffer", "schaeffer2020reverse"),
    (r"Sussillo", "sussillo2013opening"), (r"Mante", "mante2013context"),
    (r"Mastrogiuseppe", "mastrogiuseppe2018linking"), (r"Dubreuil", "dubreuil2022role"),
    (r"Langdon", "langdon2025latent"), (r"Kornblith", "kornblith2019similarity"),
    (r"Geiger", "geiger2021causal"), (r"Foucault", "foucault2021gated"), (r"Zhang", "zhang2026saddle"),
    (r"Haputhanthri", "haputhanthri2025memory"), (r"Dinc", "dinc2025ghost"), (r"Ger & Barak", "ger2025closed"),
    (r"^Barak 2017", "barak2017recurrent"), (r"Rivkind", "rivkind2017local"), (r"Schuessler", "schuessler2020interplay"),
    (r"Molano", "molanomazon2023recurrent"), (r"Hocker", "hocker2025compositional"),
]


def keys_for(fragment):
    out = []
    for pat, key in CITE:
        if re.search(pat, fragment):
            out.append(key)
    if "Saxe" in fragment:
        if "2014" in fragment:
            out.append("saxe2014exact")
        if "2019" in fragment:
            out.append("saxe2019semantic")
    return out


AUTH = r"(?:Adams|Wilson|Glaze|Piet|Orhan|Schaeffer|Sussillo|Mante|Mastrogiuseppe|Dubreuil|Langdon|Kornblith|Geiger|Saxe|Foucault|Zhang|Haputhanthri|Dinc|Ger|Barak|Rivkind|Schuessler|Molano|Hocker)"


def cite_paren(m):
    inner = m.group(1)
    # split "prefix; Author year; Author year" -> keep non-citation prefix text
    parts = [p.strip() for p in inner.split(";")]
    pre, keys = [], []
    for p in parts:
        k = keys_for(p) if re.search(AUTH, p) and re.search(r"\d{4}", p) else []
        if k:
            keys += k
        else:
            pre.append(p)
    if not keys:
        return m.group(0)
    c = ",".join(dict.fromkeys(keys))
    if pre:
        return "(" + "; ".join(pre) + "; \\citealp{" + c + "})"
    return "\\citep{" + c + "}"


def cite_text(s):
    # "Orhan & Ma (2017)" style
    s = re.sub(r"(Orhan & Ma|Schaeffer et al\.) \((\d{4})\)", lambda m: "\\citet{" + keys_for(m.group(1) + m.group(2))[0] + "}", s)
    # inline "(Glaze et al. 2015)" mid-sentence variants with prefix text
    s = re.sub(r"\(([^()]*\d{4}[^()]*)\)", cite_paren, s)
    return s


# ----------------------------------------------------------------- inline
def esc(s):
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"), ("$", "\\$")):
        s = s.replace(a, b)
    return s


def inline(s):
    codes = []

    def keep(m):
        codes.append("\\texttt{" + esc(m.group(1)).replace("{", "\\{").replace("}", "\\}").replace("/", "/\\allowbreak{}") + "}")
        return f"\x00{len(codes) - 1}\x00"

    s = re.sub(r"`([^`]+)`", keep, s)

    def mathkeep(m):
        codes.append("$" + m.group(1) + "_{" + m.group(2).replace("−", "-") + "}$")
        return f"\x00{len(codes) - 1}\x00"

    s = re.sub(r"(?<![\w\\])([A-Za-zλπ])_\{([^}]+)\}", mathkeep, s)
    s = re.sub(r"(?<![\w\\])([A-Za-zλπ])_([A-Za-z0-9])(?![\w{])", mathkeep, s)
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = s.replace('"', "''")
    s = re.sub(r"(^|[\s(])''", r"\1``", s)
    s = cite_text(s.replace("\\&", "&")).replace(" & ", " \\& ")
    s = re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], s)
    return s


# ----------------------------------------------------------------- blocks
def convert(md, level_offset=0, drop_title=True):
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    # a lone indented line between blank lines is a displayed equation
    md = re.sub(r"(?<=\n\n)  (\S[^\n]*)(?=\n\n)", r"DISPLAYEQ \1", md)
    lines = md.splitlines()
    out, i = [], 0
    stack = []  # (indent, env)

    def close_lists(to_indent=-1):
        while stack and stack[-1][0] > to_indent:
            out.append("\\end{%s}" % stack.pop()[1])

    para = []

    def flush():
        if para:
            out.append(inline(" ".join(x.strip() for x in para)))
            out.append("")
            para.clear()

    while i < len(lines):
        ln = lines[i]
        h = re.match(r"^(#+)\s+(.*)", ln)
        li = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", ln)
        if h:
            flush(); close_lists()
            lev = len(h.group(1))
            if lev == 1 and drop_title:
                i += 1
                continue
            cmd = {1: "section", 2: "section", 3: "subsection", 4: "subsubsection"}[min(4, lev + level_offset)]
            title = re.sub(r"^\d+\.\s+", "", h.group(2))
            out.append(f"\\{cmd}{{{inline(title)}}}")
        elif ln.strip().startswith("|"):
            flush(); close_lists()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            n = len(rows[0])
            out.append("\\begin{center}\\small\\begin{tabular}{l" + "c" * (n - 1) + "}\\toprule")
            out.append(" & ".join(inline(c) for c in rows[0]) + " \\\\\\midrule")
            for r in rows[1:]:
                out.append(" & ".join(inline(c) for c in r) + " \\\\")
            out.append("\\bottomrule\\end{tabular}\\end{center}")
            continue
        elif li:
            flush()
            ind = len(li.group(1))
            env = "enumerate" if li.group(2)[0].isdigit() else "itemize"
            if not stack or ind > stack[-1][0]:
                stack.append((ind, env))
                out.append("\\begin{%s}" % env)
            else:
                close_lists(ind)
                if not stack or stack[-1][0] < ind:
                    stack.append((ind, env)); out.append("\\begin{%s}" % env)
            text = [li.group(3)]
            j = i + 1
            while j < len(lines) and lines[j].strip() and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[j]) \
                    and not lines[j].strip().startswith("|") and (len(lines[j]) - len(lines[j].lstrip())) > ind:
                text.append(lines[j].strip()); j += 1
            out.append("\\item " + inline(" ".join(text)))
            i = j
            continue
        elif re.match(r"^ {4,}\S", ln) and not stack:
            flush()
            out.append("\\begin{center}" + inline(ln.strip()) + "\\end{center}")
        elif re.match(r"^ {4,}\S", ln) and stack and not lines[i - 1].strip():
            out.append("\\begin{center}" + inline(ln.strip()) + "\\end{center}")
        elif not ln.strip():
            flush()
            # blank line ends a list only if the next non-blank line is not indented/list
            k = i + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
            if stack and (k >= len(lines) or not (re.match(r"^\s*([-*]|\d+\.)\s+", lines[k]) or lines[k].startswith("  "))):
                close_lists()
        else:
            if stack and not ln.startswith(" "):
                close_lists()
            if stack:
                out.append(inline(ln.strip()))
            else:
                para.append(ln)
        i += 1
    flush(); close_lists()
    return re.sub(r"^DISPLAYEQ (.*)$", r"\\begin{center}\1\\end{center}", "\n".join(out), flags=re.M)


def read(name):
    return (HERE / name).read_text(encoding="utf-8")


# ----------------------------------------------------------------- figures
FIGS = {1: "fig1_task", 2: "fig2_learning_sigma_1", 3: "fig3_stage_order", 4: "fig4_geometry_sigma_1",
        5: "fig5_gating", 6: "fig6_size", 7: "fig7_formation_sigma_1", 8: "fig8_controls_sigma_1",
        9: "fig9_mechanism_sigma_1", 10: "fig10_selfsupervised_nextpred_sigma_1",
        11: "fig11_pretrain_sigma_1"}
fig_md = read("FIGURES.md")
caps = {}
for m in re.finditer(r"\*\*Fig (\d+)\. (.+?)\*\*\n(.*?)(?=\n\*\*Fig \d+\.|\n\*\*Supplement)", fig_md, re.S):
    body = re.sub(r"^Script:.*?\.\n", "", m.group(3).strip(), flags=re.S | re.M)
    body = re.sub(r"(?m)^(Script|To do):.*(\n(?!\n).*)*", "", body).strip()
    caps[int(m.group(1))] = (m.group(2), body)
figtex = []
for n, stem in FIGS.items():
    title, body = caps.get(n, ("", ""))
    cap = convert(body).replace("\\begin{itemize}", "").replace("\\end{itemize}", "").replace("\\item ", " ")
    cap = re.sub(r"\s+", " ", cap).strip()
    src = FIG / f"{stem}.pdf"
    (OUT / "figures").mkdir(exist_ok=True)
    if src.exists():
        (OUT / "figures" / src.name).write_bytes(src.read_bytes())
    figtex.append(f"\\begin{{figure}}[p]\\centering\n\\includegraphics[width=\\textwidth]{{figures/{stem}.pdf}}\n"
                  f"\\caption{{\\textbf{{{inline(title)}}} {cap}}}\\label{{fig:{n}}}\n\\end{{figure}}\n")

# ----------------------------------------------------------------- assemble
abstract = convert(read("abstract.md"))
abstract = re.sub(r"\\textbf\{([^}]*)\}\s*", r"\\textbf{\1} ", abstract)
abstract = re.sub(r"\\begin\{itemize\}|\\end\{itemize\}", "", abstract).replace("\\item ", "\n")
UNI = {"°": "\\ensuremath{^\\circ}", "±": "\\ensuremath{\\pm}", "²": "\\ensuremath{^2}", "³": "\\ensuremath{^3}",
       "⁴": "\\ensuremath{^4}", "⁻": "\\ensuremath{^-}", "·": "\\ensuremath{\\cdot}", "×": "\\ensuremath{\\times}",
       "Δ": "\\ensuremath{\\Delta}", "Σ": "\\ensuremath{\\Sigma}", "λ": "\\ensuremath{\\lambda}",
       "μ": "\\ensuremath{\\mu}", "π": "\\ensuremath{\\pi}", "ρ": "\\ensuremath{\\rho}", "⊙": "\\ensuremath{\\odot}", "∂": "\\ensuremath{\\partial}", "κ": "\\ensuremath{\\kappa}", "σ": "\\ensuremath{\\sigma}", "–": "--",
       "…": "\\ldots{}", "→": "\\ensuremath{\\rightarrow}", "∈": "\\ensuremath{\\in}", "−": "\\ensuremath{-}",
       "≈": "\\ensuremath{\\approx}", "≤": "\\ensuremath{\\leq}", "≥": "\\ensuremath{\\geq}"}
preamble = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,microtype,graphicx,booktabs,amsmath,amssymb,enumitem}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[hidelinks]{hyperref}
\usepackage{newunicodechar}
""" + "".join(f"\\newunicodechar{{{k}}}{{{v}}}\n" for k, v in UNI.items()) + r"""
\setlist{itemsep=1pt,topsep=3pt}
\title{From hazard-blind integration to hazard-gated inference:\\how recurrent networks learn change-point inference}
\author{AUTHOR NAME\\\small AFFILIATION}
\date{Draft, \today}
\begin{document}
\maketitle
\begin{abstract}
""" + abstract + r"""
\end{abstract}
"""
body = "\n\n".join([
    "\\section{Introduction}\n" + convert(read("intro.md")),
    "\\section{Results}\n" + convert(read("results.md"), level_offset=1),
    "\\section{Discussion}\n" + convert(read("discussion.md"), level_offset=1),
    "\\section{Methods}\n" + convert(read("methods.md"), level_offset=1),
])
# results.md "## n. Title" -> subsections
tex = preamble + body + "\n\n\\bibliographystyle{plainnat}\n\\bibliography{references}\n" + \
    "\n\\clearpage\n" + "\n".join(figtex).replace("\\begin{figure}[p]", "\\begin{figure}[p!]") + "\n\\end{document}\n"
(OUT / "paper.tex").write_text(tex, encoding="utf-8")
(OUT / "references.bib").write_text(read("references.bib"), encoding="utf-8")
missing = [k for k in re.findall(r"\\cite\w*\{([^}]*)\}", tex) for k in k.split(",")
           if k not in read("references.bib")]
left = re.findall(r"\([^()]*(?:19|20)\d\d[^()]*\)", tex)
print("wrote", OUT / "paper.tex", "| missing keys:", missing, "| unconverted parenthetical years:", len(left))
for x in left[:20]:
    print("  ", x[:100])
