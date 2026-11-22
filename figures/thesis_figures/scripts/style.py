"""Figure style for the PairHGT thesis figures: restrained colour-blind-safe palette (Okabe and Ito), serif, print sizes,
one fixed encoding per arm. Every arm also has its own line style and marker, so a grayscale print stays readable.

Report figures: full width 6.3 in, half width 3.1 in (A4, 10 pt text), text 8 pt, ticks 7 pt; PDF (vector, fonts embedded),
PNG at 600 dpi at print size, SVG (text kept as text, editable). Slide figures: drawn on a 12.0 x 5.6 in area of a
13.33 x 7.5 in (16:9) slide, text 16 to 20 pt, lines 2 pt; PNG at 300 dpi (screen).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

FULL, HALF = 6.3, 3.1
SLIDE_W, SLIDE_H = 12.0, 5.6

# Okabe and Ito colour-blind-safe palette (Wong, Nature Methods 8:441, 2011).
OKABE_ITO = dict(black="#000000", orange="#E69F00", sky_blue="#56B4E9", bluish_green="#009E73", yellow="#F0E442",
                 blue="#0072B2", vermillion="#D55E00", reddish_purple="#CC79A7", gray="#7F7F7F")
# One encoding for the whole thesis: the baseline in black, the proposed model in blue, the two ablations in orange and green.
# Raw weights: hollow markers; EMA weights: filled markers.
ENC = {
    "GPS_ema": dict(color=OKABE_ITO["black"], ls="-", marker="o"),
    "PairHGT": dict(color=OKABE_ITO["blue"], ls="--", marker="s"),
    "A_nogate_notrip": dict(color=OKABE_ITO["orange"], ls=":", marker="^"),
    "A_gateonly_nobias": dict(color=OKABE_ITO["bluish_green"], ls="-.", marker="D"),
}
BAND = dict(facecolor="0.55", alpha=0.18, linewidth=0)   # neutral band (not tied to an arm)
CMAP_SEQ = "Blues"          # sequential values (value gate, seed SD): light to dark blue
CMAP_DIV = "PuOr_r"         # signed values centred on 0 (attention bias): purple (negative) to orange (positive), colour-blind safe


def band(arm: str, alpha: float = 0.16) -> dict:
    """Min-to-max band in the arm's colour."""
    return dict(facecolor=ENC[arm]["color"], alpha=alpha, linewidth=0)


def serif_font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Times New Roman" if "Times New Roman" in names else "STIXGeneral"


FONT = serif_font()


def setup(mode: str = "report") -> dict:
    """Set rcParams from scratch. Returns the size dict (fs, ticks, lw, ms, panel)."""
    plt.rcdefaults()
    s = dict(report=dict(fs=8, ticks=7, lw=1.1, ms=3.5, panel=9, legend=7, thin=0.5),
             slide=dict(fs=18, ticks=16, lw=2.0, ms=8.0, panel=18, legend=16, thin=1.0))[mode]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [FONT, "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": s["fs"],
        "axes.labelsize": s["fs"], "axes.titlesize": s["fs"], "xtick.labelsize": s["ticks"], "ytick.labelsize": s["ticks"],
        "legend.fontsize": s["legend"], "legend.frameon": False, "legend.handlelength": 2.6, "legend.borderaxespad": 0.3,
        "lines.linewidth": s["lw"], "lines.markersize": s["ms"], "lines.markeredgewidth": 0.8 if mode == "report" else 1.5,
        "axes.linewidth": 0.6 if mode == "report" else 1.2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "0.0", "axes.labelcolor": "0.0", "xtick.color": "0.0", "ytick.color": "0.0",
        "xtick.major.width": 0.6 if mode == "report" else 1.2, "ytick.major.width": 0.6 if mode == "report" else 1.2,
        "xtick.major.size": 3 if mode == "report" else 6, "ytick.major.size": 3 if mode == "report" else 6,
        "axes.prop_cycle": matplotlib.cycler(color=[OKABE_ITO[k] for k in ("black", "blue", "orange", "bluish_green", "vermillion", "sky_blue")]),
        "axes.grid": False, "axes.formatter.useoffset": False, "axes.formatter.use_mathtext": True,
        "image.cmap": CMAP_SEQ, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 100,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })
    return s


def panel_label(ax, text: str, s: dict, x: float = -0.16, y: float = 1.02) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=s["panel"], fontweight="bold", va="bottom", ha="left")


MINUS = "\u2212"   # typographic minus sign (not a dash)


def num(v: float, decimals: int, sign: bool = False) -> str:
    s = f"{v:+.{decimals}f}" if sign else f"{v:.{decimals}f}"
    if float(s.replace("+", "")) == 0:
        s = s.replace("-", "").replace("+", "")
    return s.replace("-", MINUS)


def num_fmt(decimals: int) -> FuncFormatter:
    """Fixed-decimal tick labels with a true minus sign. Ticks must be placed so that `decimals` shows them exactly."""
    f = FuncFormatter(lambda v, _: num(v, decimals))
    f.decimals = decimals
    return f


def check_ticks(fig) -> None:
    """Refuse a figure whose fixed-decimal tick labels would misstate a tick position (for example 0.25 shown as 0.2)."""
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            f = axis.get_major_formatter()
            d = getattr(f, "decimals", None)
            if d is None or axis.get_scale() != "linear":
                continue
            lo, hi = min(lim), max(lim)
            for v in axis.get_majorticklocs():
                if lo - 1e-12 <= v <= hi + 1e-12 and abs(round(v, d) - v) > 1e-9:
                    raise ValueError(f"tick {v!r} cannot be shown exactly with {d} decimals")


def ap_axis(ax, which: str = "y", decimals: int = 3) -> None:
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(num_fmt(decimals))


def hgrid(ax, s: dict) -> None:
    """Light horizontal grid, only where values must be read."""
    ax.yaxis.grid(True, linewidth=0.3 if s["fs"] < 10 else 0.6, color="0.85")
    ax.set_axisbelow(True)


def marker_kw(arm: str, ema: bool, s: dict, size: float | None = None) -> dict:
    e = ENC[arm]
    return dict(marker=e["marker"], markersize=size or s["ms"], markeredgecolor=e["color"],
                markerfacecolor=(e["color"] if ema else "white"), linestyle="none")


def png_from_pdf(pdf: Path, png: Path, dpi: int) -> bool:
    """Rasterise the PDF page with poppler's pdftoppm, so the PNG is exactly the PDF at `dpi` (same crop, same print size)."""
    import shutil
    import subprocess
    exe = shutil.which("pdftoppm")
    if not exe:
        return False
    r = subprocess.run([exe, "-png", "-r", str(dpi), "-singlefile", str(pdf), str(png.with_suffix(""))], capture_output=True)
    if r.returncode != 0 or not png.exists():
        return False
    try:                                                # pdftoppm writes no resolution tag
        from PIL import Image
        im = Image.open(png)
        im.load()
        im.save(png, dpi=(dpi, dpi))
    except ImportError:
        pass
    return True


def save(fig, out: Path, sub: str, name: str) -> list[Path]:
    """PDF (vector, TrueType fonts embedded), PNG at print size (600 dpi for report and appendix, 300 dpi for slides; rasterised from
    the PDF, so both have the same crop) and an editable SVG (text kept as text)."""
    d = out / sub
    d.mkdir(parents=True, exist_ok=True)
    paths = [d / f"{name}.pdf", d / f"{name}.png", d / f"{name}.svg"]
    dpi = 300 if sub == "slides" else 600
    fig.canvas.draw()
    check_ticks(fig)
    fig.savefig(paths[0])
    if not png_from_pdf(paths[0], paths[1], dpi):      # fallback without poppler: matplotlib's own raster (crop may differ by a few px)
        fig.savefig(paths[1], dpi=dpi)
    fig.savefig(paths[2])
    plt.close(fig)
    return paths
