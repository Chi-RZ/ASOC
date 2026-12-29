#!/usr/bin/env bash
# Regenerate every figure of the paper from the data files in each figure's folder. No simulation
# runs.
#   bash figures/make_figures.sh [OUT_DIR]        (OUT_DIR defaults to figures/out)
#   PYTHON=/path/to/python bash figures/make_figures.sh
# Needs python3 with numpy, scipy and matplotlib (requirements-figures.txt).
# Do not set MPLBACKEND=Agg: the scripts choose their backend, and forcing Agg changes the text
# layout of Figs. S3, S5 and S9.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-$HERE/out}"
PY="${PYTHON:-python3}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
export PYTHONDONTWRITEBYTECODE=1

# figN/figN.py writes figN.pdf (figS9 also a .png, fig5 asoc_extrapolation.csv, fig6 chain_analysis_rms.csv);
# figS13/figS13.py writes figS13b.pdf and figS13/figS13a.py figS13a.pdf.
for fig in fig2 fig3 fig4 fig5 fig6 figS2 figS3 figS5 figS7 figS8 figS9 figS10 figS12 figS13; do
    echo "== $fig/$fig.py"
    "$PY" "$HERE/$fig/$fig.py" --out "$OUT"
done
echo "== figS13/figS13a.py"
"$PY" "$HERE/figS13/figS13a.py" --out "$OUT"      # figS13a.pdf, a drawing without data

# The diagrams are PDFs in their folders: figN/figN.pdf.
for fig in fig1 figS1 figS4 figS6 figS11; do
    cp "$HERE/$fig/$fig.pdf" "$OUT/"
done

echo "figures written to $OUT"
