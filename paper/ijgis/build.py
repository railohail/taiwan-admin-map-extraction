"""Assemble the shortened IJGIS manuscript and its supplement from
  src/*.tex      condensed prose written for the short version
  ../sections/   the full paper (tables, figures and moved text are taken from
                 here verbatim, so no number is retyped)
Run:  python3 build.py && ./make.sh
"""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(HERE, "..", "sections")
rd = lambda p: open(p, encoding="utf-8").read()
full = {n: rd(os.path.join(FULL, n)) for n in sorted(os.listdir(FULL)) if n.endswith(".tex")}
ALL = "\n".join(full.values())
strip_comments = lambda s: re.sub(r"(?m)^%.*\n", "", s)


def block(label):
    """The table/figure environment that contains \\label{label}."""
    i = ALL.index("\\label{%s}" % label)
    starts = [(ALL.rfind("\\begin{%s}" % e, 0, i), e) for e in ("table", "figure")]
    a, env = max(starts)
    b = ALL.index("\\end{%s}" % env, i) + len("\\end{%s}" % env)
    return ALL[a:b]


def between(text, start, end=None):
    a = text.index(start)
    b = text.index(end, a + len(start)) if end else len(text)
    return text[a:b]


def drop_blocks(text, labels):
    for l in labels:
        text = text.replace(block(l), "")
    return text


R, M, E = full["06_results.tex"], full["04_method.tex"], full["05_experiments.tex"]

# ------------------------------------------------------------------ main
pipeline = block("fig:pipeline")
cap_a = pipeline.index("\\caption{"); cap_b = pipeline.index("\\label{fig:pipeline}")
pipeline = pipeline[:cap_a] + r"""\caption{Pipeline overview, as a schematic (top) and as its effect on one
held-out edition at township level (bottom). A fine-tuned detection transformer
produces county ($L_0$) and township ($L_1$) masks. A vision-language model
applies three ordered operations over rendered overlays of that output and
returns only structured decisions. A deterministic projection then enforces
parent--child containment exactly. Bottom row: (a) input, (b) detector output,
(c) after filtering, which is deliberately aggressive, (d) after overlap
resolution, (e) after gap filling, which also instantiates one district the
detector never proposed, (f) ground truth.}
""" + pipeline[cap_b:]

real = between(R, "\\subsection{Transfer to Published Figures", "\\subsection{Qualitative Results}")
real = real.replace("Appendix~", "Supplement~")

os.makedirs(os.path.join(HERE, "sections"), exist_ok=True)
for n in sorted(os.listdir(os.path.join(HERE, "src"))):
    s = rd(os.path.join(HERE, "src", n))
    s = s.replace("%%REALSECTION%%", real)
    s = s.replace("%%BLOCK:fig:pipeline%%", pipeline)
    s = re.sub(r"%%BLOCK:([^%]+)%%", lambda m: block(m.group(1)), s)
    open(os.path.join(HERE, "sections", n), "w", encoding="utf-8").write(s)

top = rd(os.path.join(HERE, "..", "main.tex"))
pre = top[:top.index("\\begin{document}")]
pre = pre.replace("\\usepackage{hyperref}", "\\usepackage{xr-hyper}\n\\usepackage{hyperref}")
pre = pre.replace("\\usepackage{graphicx}", "\\usepackage{graphicx}\n\\graphicspath{{../}}")
abstract = between(top, "\\begin{abstract}", "\\end{abstract}") + "\\end{abstract}\n"
keywords = between(top, "\\vspace{1em}\n\\noindent\\textbf{Keywords:}", "% -----")
back = between(top, "\\section*{Data and code availability}", "\\bibliographystyle")
main = pre + "\\externaldocument{supplement}\n\n\\begin{document}\n\\maketitle\n\n" + abstract + "\n" + keywords + "\n"
for n in sorted(os.listdir(os.path.join(HERE, "src"))):
    main += "\\input{sections/%s}\n\n" % n[:-4]
main += back + "\\bibliographystyle{apalike}\n\\bibliography{../references}\n\n\\end{document}\n"
open(os.path.join(HERE, "main.tex"), "w", encoding="utf-8").write(main)

# ------------------------------------------------------------------ supplement
sec = lambda s: re.sub(r"\\subsection\{", r"\\section{", s, count=1)
parts = []
parts.append("\\section{Style-variant augmentation}\n\\label{sec:res:augment}\n" +
             between(R, "To test whether the abstracted style variants", "\\subsection{Comparison: VLM-only"))
vlm = between(R, "\\subsection{Comparison: VLM-only", "\\subsection{A Same-Class Baseline")
vlm = drop_blocks(vlm, ["tab:compare", "tab:compare-twn"])
vlm = vlm.replace("\\subsection{Comparison: VLM-only vs.\\ Detector vs.\\ Full Pipeline}\n\\label{sec:res:refine}",
                  "\\section{VLM-only baseline and refinement: full account}\n\\label{sec:supp:vlmonly}\n"
                  "This section gives the complete text condensed in Section~\\ref{sec:res:refine} of the paper, "
                  "including the coordinate-convention handling and a worked example.\n")
parts.append(vlm)
parts.append(sec(between(R, "\\subsection{A Same-Class Baseline", "\\subsection{Does the VLM-Only Result Depend")))
parts.append(sec(between(R, "\\subsection{Does the VLM-Only Result Depend", "\\subsection{Is the VLM Doing the Work?")))
parts.append(sec(between(R, "\\subsection{Per-Stage Behaviour and Containment}", "\\subsection{Hierarchical Containment}"))
             .replace("\\section{Per-Stage Behaviour and Containment}", "\\section{Per-stage behaviour}"))
parts.append(sec(between(R, "\\subsection{Which VLM Should Perform the Refinement?}", "\\subsection{Does This Support the Retrieval")))
ret = between(R, "\\subsection{Does This Support the Retrieval Application?}", "\\subsection{Transfer to Published Figures")
ret = drop_blocks(ret, ["tab:retrieval"])
ret = ret.replace("\\subsection{Does This Support the Retrieval Application?}\n\\label{sec:res:retrieval}",
                  "\\section{Retrieval evaluation: full account}\n\\label{sec:supp:retrieval}\n"
                  "This section gives the complete text condensed in Section~\\ref{sec:res:retrieval} of the paper, "
                  "including the sensitivity of the oracle baseline to its threshold and the replication on all $476$ images.\n")
parts.append(ret)
parts.append(sec(between(R, "\\subsection{Qualitative Results}")))
parts.append("\\section{Optional VLM boundary redrawing}\n\\label{sec:method:refine:redraw}\n" +
             between(M, "We also implemented a VLM-based alternative", "\\subsection{Area-Proportional Ranking}"))
parts.append("\\section{Detector training}\n" + between(M, "The detector is trained with the standard set-prediction losses",
                                                          "\\subsection{VLM Hierarchical Refinement}"))
parts.append("\\section{Matched subsets, API reliability, and inference cost}\n" +
             between(E, "\\paragraph{Why the township subset is smaller", "The detector uses a confidence threshold"))
parts.append(full["08_appendix.tex"])
body = strip_comments("\n\n".join(parts)).replace("Appendix~", "Supplement~").replace("in the appendix", "in this Supplement")
body = re.sub(r"\\begin\{(table|figure)\}\[[a-z]+\]", r"\\begin{\1}[htbp]", body)

sup = pre.replace("\\title{", "\\title{Supplementary Material for: ")
sup = re.sub(r"\\author\{.*?\n\}\n", "\\\\author{}\n", sup, flags=re.S)
sup += r"""\externaldocument{main}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}

\begin{document}
\maketitle
\noindent This supplement contains the experiments and details that the paper
summarises: results that bound two competing designs, the per-stage and backend
analyses, the full accounts of two condensed sections, qualitative examples,
and reproducibility material. Section, table, and figure numbers without an
``S'' refer to the paper.

""" + body + "\n\n\\bibliographystyle{apalike}\n\\bibliography{../references}\n\n\\end{document}\n"
open(os.path.join(HERE, "supplement.tex"), "w", encoding="utf-8").write(sup)
print("assembled main.tex and supplement.tex")
