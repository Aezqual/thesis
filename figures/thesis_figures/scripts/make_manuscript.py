"""Manuscript skeleton: every figure and table of thesis_figures/ placed in a thesis-like LaTeX document, compiled with Tectonic, and
checked on the rendered pages (integration test of the figure package).

Writes manuscript/main.tex, manuscript/chapters/{method,results,appendix}.tex, compiles manuscript/main.pdf and writes
manuscript/integration_report.md and manuscript/pages/ (PNG of every page, 80 dpi). Captions are taken verbatim from captions.md
(written by make_figures.py); formulas are set as math, file names as typewriter text, and the IDs of other figures and tables
(F9b, Table T1, ...) become cross-references. The body text is a placeholder that only names what each figure or table shows.

Layout: A4, 2.5 cm margins (text width 16.0 cm), 11 pt Times (newtxtext and newtxmath), captions 10 pt; figures included at
100% (no scaling), so their text prints at the size they were made for (8 pt labels, 7 pt ticks).

Checks: compile without errors; no undefined or multiply defined reference; no overfull box; no float too large; no "??" in the
text; every figure and table label referenced in the text; each float on the page of its first mention or at most 2 pages later
and never before it; every figure no wider than the text; every font embedded.

usage: python make_manuscript.py [--tectonic PATH]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TF = HERE.parent
MS = TF / "manuscript"

FIG_FILES = {"F0": "F0_pairhgt_architecture", "F1": "F1_validation_curves", "F2": "F2_paired_differences", "F3": "F3_ablation_test_ap",
             "F4": "F4_training_dynamics", "F5": "F5_ema_effect", "F6": "F6_roc_pr", "F7": "F7_calibration", "F8": "F8_per_task_gain",
             "F9": "F9_pair_channel", "F9b": "F9b_pair_channel_per_head", "F9c": "F9c_pair_channel_seed_sd", "F10": "F10_cost",
             "F11": "F11_power", "F12a": "F12a_validation_curves_per_seed_raw", "F12b": "F12b_validation_curves_per_seed_ema"}
TAB_FILES = {"T1": "../tables/T1_per_seed_results.tex", "T2": "../tables/T2_mean_sd.tex", "T3": "../tables/T3_paired_differences.tex",
             "T4": "../tables/T4_ablation_rule.tex", "T5": "../tables/T5_cost.tex", "S": "../environment/setup_table.tex"}
TAB_LABELS = {"T1": "tab:t1_per_seed", "T2": "tab:t2_mean_sd", "T3": "tab:t3_paired", "T4": "tab:t4_ablation_rule", "T5": "tab:t5_cost",
              "S": "tab:setup"}


def read_captions() -> dict:
    txt = (TF / "captions.md").read_text()
    out = {}
    for m in re.finditer(r"^## (F\d+[a-c]?|T\d)\. (.+?)\n\n(.+?)\n(?=\n## |\Z)", txt, re.S | re.M):
        out[m.group(1)] = (m.group(2).strip(), m.group(3).strip())
    return out


def latex_caption(txt: str) -> str:
    keep: list[str] = []

    def protect(s: str) -> str:
        keep.append(s)
        return f"\x00{len(keep) - 1}\x00"
    formulas = [
        (r"gamma_ij = sigmoid\(W_g LN\(p_ij\)\)", r"$\\gamma_{ij} = \\sigma(W_g\\,\\mathrm{LN}(p_{ij}))$"),
        (r"b_ij = W_b LN\(p_ij\)", r"$b_{ij} = W_b\\,\\mathrm{LN}(p_{ij})$"),
        (r"sigmoid\(W_g LN\(p_ij\)\)", r"$\\sigma(W_g\\,\\mathrm{LN}(p_{ij}))$"),
        (r"W_b LN\(p_ij\)", r"$W_b\\,\\mathrm{LN}(p_{ij})$"),
        (r"sigmoid\(2\) = 0\.88", r"$\\sigma(2) = 0.88$"),
        (r"\balpha_ij\b", r"$\\alpha_{ij}$"), (r"\bs_ij\b", r"$s_{ij}$"), (r"\bp_ij\b", r"$p_{ij}$"),
        (r"\bd_h = (\d+)", r"$d_h = \1$"), (r"\bW_s\b", r"$W_s$"), (r"\bFFN_p\b", r"$\\mathrm{FFN}_p$"), (r"\(i, j\)", r"$(i, j)$"),
        (r"\bdf n minus 1\b", r"df $n - 1$"), (r"\bseeds n\b", r"seeds $n$"), (r"\bif i and j are bonded\b", r"if $i$ and $j$ are bonded"),
    ]
    for pat, rep in formulas:
        txt = re.sub(pat, lambda m: protect(m.expand(rep)), txt)

    def tt(s: str) -> str:
        return protect(r"\texttt{" + s.replace("_", r"\_").replace("<", r"\textless{}").replace(">", r"\textgreater{}") + "}")
    # file paths, file names and constants in capitals with underscores -> typewriter
    txt = re.sub(r"(?<![\w/])(?:[\w.-]+/)+[\w.*-]+|\b[\w-]+\.(?:py|json|csv|md|npz|tex|pt)\b|\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b",
                 lambda m: tt(m.group(0)), txt)
    # cross-references to other figures and tables
    txt = re.sub(r"\bF12a raw weights, F12b EMA weights\.", lambda m: protect(r"raw weights here, EMA weights in Figure~\ref{fig:F12b}."), txt)
    txt = re.sub(r"\b(?:[Aa]ppendix )?(F\d{1,2}[a-c]?)\b(?!_)", lambda m: protect(rf"Figure~\ref{{fig:{m.group(1)}}}"), txt)
    txt = re.sub(r"\bTable (T[1-5])\b", lambda m: protect(rf"Table~\ref{{{TAB_LABELS[m.group(1)]}}}"), txt)
    # escape the rest
    txt = (txt.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
           .replace(">", r"$>$").replace("<", r"$<$").replace("~", r"\textasciitilde{}"))
    txt = re.sub(r"(?<![\w.])-(?=\d)", r"$-$", txt)
    txt = re.sub(r"(?<![\w.])\+(?=\d)", r"$+$", txt)
    txt = txt.replace("\u2212", "$-$")
    return re.sub("\x00(\\d+)\x00", lambda m: keep[int(m.group(1))], txt)


def figure_env(fid: str, title: str, caption: str, place: str = "tbp") -> str:
    return "\n".join([rf"\begin{{figure}}[{place}]", r"\centering", rf"\includegraphics{{{FIG_FILES[fid]}.pdf}}",
                      rf"\caption[{title}]{{{caption}}}", rf"\label{{fig:{fid}}}", r"\end{figure}", ""])


def mention(kind: str, key: str, first: set) -> str:
    """Reference in the text; the first mention also gets a label, so the check can compare its page with the float's page."""
    lab = f"fig:{key}" if kind == "fig" else TAB_LABELS[key]
    word = "Figure" if kind == "fig" else "Table"
    out = rf"{word}~\ref{{{lab}}}"
    if lab not in first:
        first.add(lab)
        out += rf"\label{{mention:{lab}}}"
    return out


def build(caps: dict) -> None:
    first: set = set()
    F = lambda k: mention("fig", k, first)              # noqa: E731
    T = lambda k: mention("tab", k, first)              # noqa: E731
    cap = {k: latex_caption(v[1]) for k, v in caps.items()}
    title = {k: v[0] for k, v in caps.items()}
    f12 = cap["F12"]
    cap["F12a"], title["F12a"] = f12, "Validation curves per seed, raw weights (appendix)"
    cap["F12b"] = r"As Figure~\ref{fig:F12a}, with the EMA weights: validation AP per epoch for each seed and all four arms."
    title["F12b"] = "Validation curves per seed, EMA weights (appendix)"
    (MS / "chapters").mkdir(parents=True, exist_ok=True)
    method = [r"\chapter{Method}", r"\label{chap:method}", "",
              "% Placeholder text: replace with the thesis text. It only names what the figure shows.",
              rf"{F('F0')} shows the architecture of PairHGT: the input encoders, the stack of layers and the readout in panel (a), "
              r"and one layer with its pair channel in panel (b).", "", figure_env("F0", title["F0"], cap["F0"], "tbp")]
    res = [r"\chapter{Results on ogbg-molpcba}", r"\label{chap:results}", "",
           "% Placeholder text: replace with the thesis text. Each paragraph only names what the figure or table it introduces shows.",
           r"\section{Setup}", rf"{T('S')} lists the hardware, the software and the frozen training settings of the 20 runs.", "",
           rf"\input{{{TAB_FILES['S']}}}", "",
           r"\section{Main comparison}",
           rf"{F('F1')} shows the validation AP of GPS + EMA and PairHGT over the 100 epochs, for raw and EMA weights. "
           rf"{T('T1')} gives the per-seed results of all four arms and {T('T2')} their mean and SD. "
           rf"{F('F2')} and {T('T3')} give the paired differences between PairHGT and each comparator.", "",
           figure_env("F1", title["F1"], cap["F1"]), rf"\input{{{TAB_FILES['T1']}}}", "", rf"\input{{{TAB_FILES['T2']}}}", "",
           figure_env("F2", title["F2"], cap["F2"]), rf"\input{{{TAB_FILES['T3']}}}", "",
           r"\section{Ablation}",
           rf"{F('F3')} shows the test AP of the four arms; {T('T4')} applies the pre-registered ablation rule to the validation AP.", "",
           figure_env("F3", title["F3"], cap["F3"]), rf"\input{{{TAB_FILES['T4']}}}", "",
           r"\section{Training dynamics and weight averaging}",
           rf"{F('F4')} shows the training and validation loss and the learning rate; {F('F5')} the effect of the weight average.", "",
           figure_env("F4", title["F4"], cap["F4"]), figure_env("F5", title["F5"], cap["F5"]),
           r"\section{Exploratory analyses}",
           "The analyses of this section were not pre-registered; one subsection per figure.", "",
           r"\subsection{Ranking quality}", rf"{F('F6')} shows the ROC and precision-recall curves on the test set.", "",
           figure_env("F6", title["F6"], cap["F6"]), r"\FloatBarrier",
           r"\subsection{Calibration}", rf"{F('F7')} shows the calibration of the predicted probabilities.", "",
           figure_env("F7", title["F7"], cap["F7"]), r"\FloatBarrier",
           r"\subsection{Gain per task}", rf"{F('F8')} shows the difference in test AP per task.", "",
           figure_env("F8", title["F8"], cap["F8"]), r"\FloatBarrier",
           r"\subsection{Pair channel}", rf"{F('F9')} shows the value gate and the attention bias of the pair channel.", "",
           figure_env("F9", title["F9"], cap["F9"]),
           r"\section{Cost and number of seeds}",
           rf"{F('F10')} and {T('T5')} give the cost of the four arms; {F('F11')} the smallest difference that a given number of seeds detects.", "",
           figure_env("F10", title["F10"], cap["F10"]), rf"\input{{{TAB_FILES['T5']}}}", "", figure_env("F11", title["F11"], cap["F11"])]
    app = [r"\chapter{Additional figures}", r"\label{chap:appendix}", "",
           rf"{F('F12a')} and {F('F12b')} show the validation curves of every seed; {F('F9b')} and {F('F9c')} the pair channel per head and "
           "its seed-to-seed SD.", "",
           figure_env("F12a", title["F12a"], cap["F12a"]), figure_env("F12b", title["F12b"], cap["F12b"]),
           figure_env("F9b", title["F9b"], cap["F9b"]), figure_env("F9c", title["F9c"], cap["F9c"])]
    (MS / "chapters" / "method.tex").write_text("\n".join(method) + "\n")
    (MS / "chapters" / "results.tex").write_text("\n".join(res) + "\n")
    (MS / "chapters" / "appendix.tex").write_text("\n".join(app) + "\n")
    main = r"""% Manuscript skeleton for the PairHGT molpcba figures (written by scripts/make_manuscript.py). Compile: tectonic main.tex
\documentclass[11pt,a4paper,oneside]{report}
\usepackage[a4paper,margin=2.5cm]{geometry}           % text width 16.0 cm, the width the figures are made for
\usepackage{newtxtext,newtxmath}                      % Times, as in the figures
\usepackage{graphicx}
\usepackage{booktabs}                                 % the tables use \toprule, \midrule, \bottomrule
\usepackage[font=small,labelfont=bf,skip=5pt]{caption}
\captionsetup[table]{position=top}
\usepackage[section]{placeins}                       % the floats of a section are placed before the next section starts
\usepackage[hidelinks]{hyperref}
\graphicspath{{../report/}{../appendix/}}
\setcounter{topnumber}{2}\setcounter{totalnumber}{3}
\renewcommand{\topfraction}{0.9}\renewcommand{\textfraction}{0.07}\renewcommand{\floatpagefraction}{0.75}
\title{PairHGT on ogbg-molpcba: figures and tables}
\author{}
\date{}
\begin{document}
\maketitle
\listoffigures
\listoftables
\setcounter{chapter}{2}                               % so that the chapters are numbered 3 (method) and 4 (results)
\input{chapters/method}
\input{chapters/results}
\appendix
\input{chapters/appendix}
\end{document}
"""
    (MS / "main.tex").write_text(main)


def check(tectonic: str) -> tuple[bool, list[str]]:
    for p in (MS / "main.pdf", MS / "main.log", MS / "main.aux"):
        p.unlink(missing_ok=True)
    r = subprocess.run([tectonic, "--keep-logs", "--keep-intermediates", "main.tex"], cwd=MS, capture_output=True, text=True, timeout=1800)
    rows, ok = [], True

    def flag(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        rows.append(f"| {name} | {'PASS' if good else 'FAIL'} | {detail} |")
    flag("compiles with Tectonic (XeTeX)", r.returncode == 0 and (MS / "main.pdf").exists(), (r.stderr or "")[-300:].replace("\n", " ") if r.returncode else "")
    if r.returncode != 0:
        return False, rows
    log = (MS / "main.log").read_text(errors="replace")
    und = re.findall(r"Reference `([^']+)' on page \d+ undefined", log)
    flag("no undefined reference", not und, ", ".join(sorted(set(und))))
    flag("no multiply defined label", "multiply defined" not in log)
    over = re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log)
    flag("no overfull box", not over, f"{len(over)} boxes, up to {max(map(float, over)):.1f} pt" if over else "")
    flag("no float too large", "Float too large" not in log)
    miss = re.findall(r"Missing character: There is no (.+?) in font", log)
    flag("no missing glyph", not miss, ", ".join(sorted(set(miss)))[:200])
    txt = subprocess.run(["pdftotext", "-layout", "main.pdf", "-"], cwd=MS, capture_output=True, text=True).stdout
    flag("no '??' on the pages", "??" not in txt)
    aux = "".join(p.read_text(errors="replace") for p in MS.glob("*.aux"))
    labels = dict((m.group(1), (m.group(2), int(m.group(3)))) for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{(\d+)\}", aux))
    body = "".join((MS / "chapters" / f).read_text() for f in ("method.tex", "results.tex", "appendix.tex"))
    floats = [f"fig:{k}" for k in FIG_FILES] + list(TAB_LABELS.values())
    unref = [f for f in floats if rf"\ref{{{f}}}" not in body]
    flag(f"all {len(floats)} figures and tables are referenced in the text", not unref, ", ".join(unref))
    place = []
    for f in floats:
        if f not in labels or f"mention:{f}" not in labels:
            place.append(f"{f}: label missing")
            continue
        num, pg = labels[f]
        mpg = labels[f"mention:{f}"][1]
        rows_extra.append((f, num, pg, mpg))
        if not (0 <= pg - mpg <= 2):
            place.append(f"{f} ({num}) on page {pg}, first mention on page {mpg}")
    flag("each float on the page of its first mention or at most 2 pages later", not place, "; ".join(place))
    wide = []
    for fid, name in FIG_FILES.items():
        pdf = next(p for p in (TF / "report" / f"{name}.pdf", TF / "appendix" / f"{name}.pdf") if p.exists())
        w = float(re.search(r"Page size:\s+([\d.]+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1)) / 72 * 2.54
        widths[fid] = w
        if w > 16.0 + 1e-6:
            wide.append(f"{fid} {w:.2f} cm")
    flag("every figure fits the 16.0 cm text width at 100%", not wide, ", ".join(wide) or f"widest {max(widths.values()):.2f} cm")
    fonts = subprocess.run(["pdffonts", "main.pdf"], cwd=MS, capture_output=True, text=True).stdout.splitlines()[2:]
    noemb = [ln.split()[0] for ln in fonts if ln.strip() and ln.split()[-5] != "yes"]
    flag(f"all {len(fonts)} fonts of main.pdf embedded", not noemb, ", ".join(noemb))
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", "main.pdf"], cwd=MS, capture_output=True, text=True).stdout).group(1))
    rows.append(f"| pages | info | {pages} |")
    return ok, rows


rows_extra: list = []
widths: dict = {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tectonic", default=str(Path.home() / "miniconda3" / "envs" / "latex" / "bin" / "tectonic"))
    a = ap.parse_args()
    caps = read_captions()
    need = [k for k in ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F9b", "F9c", "F10", "F11", "F12") if k not in caps]
    if need:
        raise SystemExit(f"captions.md lacks {need}: run make_figures.py (and make_architecture.py before it) first")
    MS.mkdir(exist_ok=True)
    build(caps)
    ok, rows = check(a.tectonic)
    pg = MS / "pages"
    if pg.exists():
        shutil.rmtree(pg)
    pg.mkdir()
    if (MS / "main.pdf").exists():
        subprocess.run(["pdftoppm", "-png", "-r", "80", str(MS / "main.pdf"), str(pg / "page")], check=True)
    for p in MS.glob("main.*"):                         # keep main.tex, main.pdf and main.log; drop the other intermediates
        if p.suffix not in (".tex", ".pdf", ".log"):
            p.unlink()
    L = ["# Manuscript integration check", "",
         "manuscript/main.tex places every figure and table of the package in a thesis-like document (A4, 2.5 cm margins, text width 16.0 cm, "
         "11 pt Times, captions 10 pt) and is compiled with Tectonic; figures are included at 100%. Written by scripts/make_manuscript.py.", "",
         "| Check | Result | Detail |", "|---|---|---|", *rows, "",
         "## Where each float landed", "", "| Label | Number | Page of the float | Page of the first mention |", "|---|---|---|---|",
         *[f"| {f} | {n} | {p} | {m} |" for f, n, p, m in rows_extra], "",
         "## Figure widths at 100%", "", "| Figure | Width (cm) |", "|---|---|", *[f"| {k} | {v:.2f} |" for k, v in widths.items()], "",
         f"**{'All checks passed.' if ok else 'Some checks FAILED (see above).'}** Page images: manuscript/pages/.", ""]
    (MS / "integration_report.md").write_text("\n".join(L))
    print("\n".join(rows))
    print("manuscript:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
