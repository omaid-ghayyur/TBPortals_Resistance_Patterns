from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, GREEN, VIOLET, RED = "#e87ba4", "#008300", "#6250d6", "#e34948"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ef8a89", "#a32b2b"])


def apply_style():
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.6, "savefig.dpi": 300,
        "figure.dpi": 150, "pdf.fonttype": 42})


MIN_PT, MAX_PT = 8.0, 12.0   


def _clamp_fonts(fig):
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        if t.get_text():
            t.set_fontsize(min(max(t.get_fontsize(), MIN_PT), MAX_PT))


def save(fig, stem, tight=True):
    """TIFF: 300 dpi, RGB (no alpha channel), LZW, fonts clamped to 8-12 pt; plus PNG preview and PDF."""
    import io
    from PIL import Image
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True)
    _clamp_fonts(fig)
    if tight:
        fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=300, facecolor="white"); buf.seek(0)
    im = Image.open(buf).convert("RGB")
    assert im.size[0] <= 2250 and im.size[1] <= 2625, f"{stem.name}: {im.size} exceeds PLOS limits"
    im.save(stem.with_suffix(".tif"), dpi=(300, 300), compression="tiff_lzw")
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
