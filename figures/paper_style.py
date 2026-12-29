"""Style shared by the figure scripts: ``apply``, the column widths and the ASOC colours."""
import matplotlib as mpl

# two-column journal geometry (inches)
COLW = 3.40   # single column
PAGEW = 7.05  # full width

# colour of each ASOC bond dimension
ASOC = {128: "#D64537", 256: "#E7A212", 512: "#80AD30", 1024: "#009CBB",
        2048: "#2858BD", 2896: "#6342B5", 4096: "#921D89"}


def apply():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        # Times New Roman to match the RevTeX caption font (Nimbus Roman is the
        # metric-compatible URW clone, used where Times New Roman is missing). Math
        # letters and digits in Times New Roman too; STIX only for glyphs
        # Times lacks, e.g. the angle brackets
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral",
                       "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.fallback": "stix",
        # embed figure fonts as TrueType (Type 42), not Type 3 -- pdf.js
        # (VSCode built-in viewer) chokes on some Type 3 embeddings
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": 1.2,
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })
