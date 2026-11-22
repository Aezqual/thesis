"""Compile every LaTeX table of thesis_figures/ (tables/*.tex and environment/setup_table.tex) with Tectonic and check its width.

Each table is wrapped in a 10 pt A4 article and compiled with Computer Modern (LaTeX default; Latin Modern under Tectonic's XeTeX)
and with Times (newtxtext and newtxmath: TeX Gyre Termes, close to the Times New Roman of the figures; mathptmx is not used because
under XeTeX it silently falls back to Latin Modern). For each, the smallest text width (from 16.0 cm down in 0.5 cm steps) that gives no
"Overfull \\hbox" warning is reported; a table "fits" if it compiles without overfull boxes at 16.0 cm (A4 with 2.5 cm margins).
PDF and PNG previews (Times version at 16.0 cm) go to tables/compiled/; the report to tables/compiled/compile_report.md.

usage: python compile_tables.py [--tectonic PATH]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TF = HERE.parent
WIDTHS = [16.0, 15.5, 15.0, 14.5, 14.0, 13.5, 13.0, 12.5, 12.0]
WRAP = r"""\documentclass[10pt,a4paper]{article}
\usepackage{booktabs}
\makeatletter   %% a table compiled alone: references to the other tables print their IDs (T1 ...), as in captions.md
\newcommand\tblid[2]{\@ifundefined{r@#1}{\@namedef{r@#1}{{#2}{}}}{}}   %% only labels the table itself does not define
\AtBeginDocument{\tblid{tab:t1_per_seed}{T1}\tblid{tab:t2_mean_sd}{T2}\tblid{tab:t3_paired}{T3}\tblid{tab:t4_ablation_rule}{T4}\tblid{tab:t5_cost}{T5}}
\makeatother
\usepackage[a4paper,textwidth=%(w).1fcm,top=2.5cm,bottom=2.5cm]{geometry}
%(font)s
\begin{document}
\input{%(table)s}
\end{document}
"""


def compile_one(tectonic, table: Path, width: float, font: str, outdir: Path) -> tuple[bool, str, Path]:
    with tempfile.TemporaryDirectory(prefix="tbl_") as td:
        td = Path(td)
        shutil.copyfile(table, td / table.name)
        main = td / "main.tex"
        main.write_text(WRAP % dict(w=width, font=("\\usepackage{newtxtext,newtxmath}" if font == "times" else ""), table=table.name))
        r = subprocess.run([tectonic, "--keep-logs", "--outdir", str(td), str(main)], capture_output=True, text=True, timeout=600)
        log = (td / "main.log").read_text(errors="replace") if (td / "main.log").exists() else r.stdout + r.stderr
        ok = r.returncode == 0
        over = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)
        pdf = outdir / f"{table.stem}__{font}_{width:.1f}cm.pdf"
        if ok and (td / "main.pdf").exists():
            shutil.copyfile(td / "main.pdf", pdf)
        return ok and not over, ("compile error: " + (r.stderr or r.stdout)[-500:] if not ok else (f"overfull by {max(map(float, over)):.1f} pt" if over else "")), pdf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tectonic", default=str(Path.home() / "miniconda3" / "envs" / "latex" / "bin" / "tectonic"))
    a = ap.parse_args()
    outdir = TF / "tables" / "compiled"
    outdir.mkdir(parents=True, exist_ok=True)
    tables = sorted((TF / "tables").glob("*.tex")) + [TF / "environment" / "setup_table.tex"]
    lines = ["# LaTeX tables: compile and width check", "",
             "Each table wrapped in `\\documentclass[10pt,a4paper]{article}`; compiled with Tectonic. 'Fits' = no `Overfull \\hbox` at a text width of 16.0 cm "
             "(A4, 2.5 cm margins). 'Narrowest' = the smallest width tried (0.5 cm steps) without an overfull box.", "",
             "| Table | Computer Modern: fits 16 cm / narrowest | Times: fits 16 cm / narrowest | Note |", "|---|---|---|---|"]
    all_ok = True
    for t in tables:
        res = {}
        for font in ("cm", "times"):
            fits16, note16, pdf16 = compile_one(a.tectonic, t, 16.0, font, outdir)
            narrow = None
            if fits16:
                narrow = 16.0
                for w in WIDTHS[1:]:
                    ok, _, p = compile_one(a.tectonic, t, w, font, outdir)
                    p.unlink(missing_ok=True)
                    if not ok:
                        break
                    narrow = w
            res[font] = (fits16, narrow, note16, pdf16)
            if font == "cm":
                pdf16.unlink(missing_ok=True)
        pdf = res["times"][3]
        if pdf.exists():
            subprocess.run(["pdftoppm", "-png", "-r", "110", "-singlefile", str(pdf), str(pdf.with_suffix(""))], check=False)
        all_ok &= res["cm"][0] and res["times"][0]
        fmt = lambda r: f"{'yes' if r[0] else 'NO'} / {r[1]:.1f} cm" if r[0] else f"NO ({r[2]})"
        lines.append(f"| {t.relative_to(TF)} | {fmt(res['cm'])} | {fmt(res['times'])} | {'' if res['cm'][0] and res['times'][0] else 'too wide'} |")
        print(lines[-1], flush=True)
    lines += ["", f"**All tables fit a 16 cm text width: {'yes' if all_ok else 'NO'}.** Previews (Times, 16 cm): tables/compiled/*.png."]
    (outdir / "compile_report.md").write_text("\n".join(lines) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
