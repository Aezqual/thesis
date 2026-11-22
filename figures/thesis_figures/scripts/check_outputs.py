"""Format check of every figure file of thesis_figures/ (no numbers are checked here; audit.py does that).

For each figure (report/, appendix/, slides/):
  PDF  fonts all embedded (pdffonts); raster images inside (pdfimages) and their resolution; page size
  PNG  resolution tag; pixel size equal to the PDF page size at that resolution (so the PNG is the figure at its print size)
  SVG  present; text kept as text (matplotlib) or not (F0, converted from the compiled PDF: edit its .tex source instead)
  text smallest font size used in the figure (from the matplotlib SVG, where 1 unit = 1 pt; F0 from the .tex source)
  size report and appendix figures at most 16.0 cm wide (A4 text width), so they are included at 100%
Plus: tables/compiled/compile_report.md and manuscript/integration_report.md must report success.
Writes format_check.md and data/format_check.json. Exit 1 if anything fails.

usage: python check_outputs.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TF = HERE.parent
sys.path.insert(0, str(HERE))
import runs as R  # noqa: E402

MIN_PT = {"report": 6.5, "appendix": 6.5, "slides": 12.0}       # smallest text allowed at print size (slides: on a 13.33 in slide)
DPI = {"report": 600, "appendix": 600, "slides": 300}
TICK_PT = {"report": 7.0, "appendix": 7.0, "slides": 16.0}      # tick-label size; exponents of 10^k are 70% of it


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def pdf_size_in(pdf: Path) -> tuple[float, float]:
    w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", run(["pdfinfo", str(pdf)])).groups())
    return w / 72, h / 72


def main() -> int:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    rows, out, ok = [], [], True
    for sub in ("report", "appendix", "slides"):
        for pdf in sorted((TF / sub).glob("F*.pdf"), key=lambda p: (int(re.match(r"F(\d+)", p.name).group(1)), p.name)):
            name = pdf.stem
            fid = name.split("_")[0]
            r = dict(file=f"{sub}/{name}", problems=[])
            w_in, h_in = pdf_size_in(pdf)
            r["pdf_cm"] = f"{w_in * 2.54:.2f} x {h_in * 2.54:.2f}"
            fonts = [ln.split() for ln in run(["pdffonts", str(pdf)]).splitlines()[2:] if ln.strip()]
            r["fonts"] = sorted({re.sub(r"^[A-Z]{6}\+", "", f[0]).split("-Identity")[0] for f in fonts})
            if not fonts or any(f[-5] != "yes" for f in fonts):
                r["problems"].append("font not embedded")
            imgs = [ln.split() for ln in run(["pdfimages", "-list", str(pdf)]).splitlines()[2:] if ln.strip()]
            r["raster_images"] = len(imgs)
            low = [int(i[12]) for i in imgs if int(i[12]) < DPI[sub]]
            if low:
                r["problems"].append(f"raster image below {DPI[sub]} dpi ({min(low)})")
            if sub != "slides" and w_in * 2.54 > 16.0 + 1e-6:
                r["problems"].append(f"wider than 16.0 cm ({w_in * 2.54:.2f})")
            png = pdf.with_suffix(".png")
            if not png.exists():
                r["problems"].append("PNG missing")
            else:
                im = Image.open(png)
                dpi = im.info.get("dpi", (0, 0))[0]
                r["png_px"], r["png_dpi"] = f"{im.size[0]} x {im.size[1]}", round(dpi)
                if sub != "slides" or name.startswith("F0"):
                    want = DPI[sub] if sub != "slides" else im.size[0] / w_in       # F0 on slides: 3600 px wide, any print size
                    if sub != "slides" and abs(round(dpi) - DPI[sub]) > 1:
                        r["problems"].append(f"PNG tagged {dpi:.0f} dpi, not {DPI[sub]}")
                    if abs(im.size[0] - w_in * want) > 2 or abs(im.size[1] - h_in * want) > 2:
                        r["problems"].append(f"PNG {im.size} is not the PDF page at {want:.0f} dpi ({w_in * want:.0f} x {h_in * want:.0f})")
                else:
                    if abs(round(dpi) - DPI[sub]) > 1:
                        r["problems"].append(f"PNG tagged {dpi:.0f} dpi, not {DPI[sub]}")
                    if abs(im.size[0] - w_in * DPI[sub]) > 2:
                        r["problems"].append(f"PNG width {im.size[0]} px is not the PDF width at {DPI[sub]} dpi")
            svg = pdf.with_suffix(".svg")
            if sub != "slides" or not name.startswith("F0"):
                if not svg.exists():
                    if sub != "slides":
                        r["problems"].append("SVG missing")
                    r["svg"] = "none" if sub == "slides" else "missing"
                else:
                    t = svg.read_text(errors="replace")
                    n_text = len(re.findall(r"<text\b", t))
                    r["svg"] = f"text as text ({n_text} text elements)" if n_text else "text as outlines"
                    sizes, sups = [], []
                    for blk in re.findall(r"<text\b.*?</text>", t, re.S):   # one text object; mathtext puts its glyphs in tspans
                        sz = [float(x) for x in re.findall(r"font-size:\s*([\d.]+)px", blk)]
                        if not sz:
                            continue
                        top = max(sz)
                        for x in sz:                    # exponents of 10^k: 70% of the label size (the TeX and mathtext convention)
                            (sups if abs(x - 0.7 * top) < 0.05 else sizes).append(x)
                    if sizes:
                        r["min_text_pt"] = min(sizes)
                    if sups:
                        r["min_exponent_pt"] = min(sups)
            if name.startswith("F0"):                    # TikZ: sizes are set in the source (8 pt text, 7 pt labels, 6.5 pt dims)
                src = (TF / "architecture" / "F0_pairhgt_architecture.tex").read_text()
                r["min_text_pt"] = min(float(x) for x in re.findall(r"\\fontsize\{([\d.]+)\}", src))
                r["svg"] = r.get("svg", "") + "; edit architecture/F0_pairhgt_architecture.tex" if sub != "slides" else "PDF and PNG only"
                if sub == "slides":
                    r["min_text_pt"] = round(r["min_text_pt"] * (12.0 / w_in), 1)   # scaled to a 12 in wide slide area
            if "min_text_pt" in r and r["min_text_pt"] + 1e-9 < MIN_PT[sub]:
                r["problems"].append(f"text below {MIN_PT[sub]} pt ({r['min_text_pt']})")
            if "min_exponent_pt" in r and r["min_exponent_pt"] + 0.05 < 0.7 * TICK_PT[sub]:
                r["problems"].append(f"exponent below 70% of the {TICK_PT[sub]} pt tick labels ({r['min_exponent_pt']})")
            ok &= not r["problems"]
            out.append(r)
            rows.append(f"| {r['file']} | {r['pdf_cm']} | {', '.join(r['fonts'])} | {r['raster_images']} | {r.get('png_px', '')} @ {r.get('png_dpi', '')} | "
                        f"{r.get('svg', '')} | {r.get('min_text_pt', '')}{' (exponents ' + format(r['min_exponent_pt'], 'g') + ')' if 'min_exponent_pt' in r else ''} | {'PASS' if not r['problems'] else 'FAIL: ' + '; '.join(r['problems'])} |")
    big = [(f.stat().st_size / 2**20, str(f.relative_to(TF))) for f in TF.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
    largest = max(big)
    size_ok = largest[0] < 5.0
    ok &= size_ok
    comp = (TF / "tables" / "compiled" / "compile_report.md").read_text()
    t_ok = "All tables fit a 16 cm text width: yes" in comp
    m_ok = (TF / "manuscript" / "integration_report.md").exists() and "All checks passed." in (TF / "manuscript" / "integration_report.md").read_text()
    f0 = json.loads((TF / "data" / "F0_architecture_check.json").read_text())
    ok &= t_ok and m_ok and f0["all_pass"]
    L = ["# Format check of the figure files", "", f"Written {time.strftime('%Y-%m-%d %H:%M')} by `scripts/check_outputs.py`. Numbers are checked by "
         "audit.py (audit.md); this file checks the files themselves.", "",
         "| File | PDF size (cm) | Fonts (all embedded) | Raster images in the PDF | PNG (px @ dpi) | SVG | Smallest text (pt) | Result |",
         "|---|---|---|---|---|---|---|---|", *rows, "",
         "* Raster images in a PDF: the continuous colour bars of the heat maps (F9, F9b, F9c), embedded at 600 dpi as matplotlib does to avoid "
         "seams between the colour steps; the heat-map cells, lines, markers and text are vector.",
         "* PNG: report and appendix at 600 dpi, slides at 300 dpi; the pixel size equals the PDF page at that resolution, so the PNG prints at "
         "the size of the figure. F0 on slides: 3600 px wide (12 in at 300 dpi).",
         "* Smallest text: from the SVG of each matplotlib figure (1 unit = 1 pt at print size); F0 from its TikZ source. Exponents of the "
         "powers of ten on log axes (F7, F8) are listed apart: they are 70% of the tick-label size, the TeX and mathtext convention.", "",
         f"Tables (tables/compiled/compile_report.md): {'all fit a 16 cm text width' if t_ok else 'NOT all fit'}. "
         f"Manuscript (manuscript/integration_report.md): {'all checks passed' if m_ok else 'checks FAILED'}. "
         f"F0 against code, configuration and parameter counts (architecture/verification.md): {sum(c['passed'] for c in f0['checks'])}/{len(f0['checks'])}. "
         f"Largest file: {largest[1]}, {largest[0]:.2f} MB ({'below' if size_ok else 'NOT below'} 5 MB, so no Git LFS is needed); {len(big)} files.", "",
         f"**{'All format checks passed.' if ok else 'Some format checks FAILED.'}**", ""]
    R.write_text(TF / "format_check.md", "\n".join(L))
    R.write_text(TF / "data" / "format_check.json", json.dumps(dict(files=out, tables_fit=t_ok, manuscript_ok=m_ok, f0_ok=f0["all_pass"],
                                                                     largest_file=dict(path=largest[1], mb=round(largest[0], 2)), all_pass=ok), indent=1))
    print(f"{len(out)} figure files checked; tables {'ok' if t_ok else 'FAIL'}; manuscript {'ok' if m_ok else 'FAIL'}; F0 {'ok' if f0['all_pass'] else 'FAIL'}")
    for r in out:
        if r["problems"]:
            print("FAIL", r["file"], r["problems"])
    print("format check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
