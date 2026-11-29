#!/bin/bash
# Build the paper PDF (pdfLaTeX + BibTeX, as AAAI requires).
#   bash paper/build.sh            # regenerate numbers/figures from results, then compile
#   bash paper/build.sh --no-assets
#   ASSETS=full bash paper/build.sh   # use the full Brain Treebank results
# Writes paper/main.pdf and paper/main_flat.tex (a single-file source with every
# \input inlined, for venues that want one .tex file).
set -euo pipefail
P="$(cd "$(dirname "$0")" && pwd)"
TEX=${TEXBIN:-/storage/project/r-crozell3-0/wxu397/texlive/bin/x86_64-linux}
if [ "${1:-}" != "--no-assets" ]; then
  ( cd "$P/../spatialResolutionTesting" && source slurm/activate_env.sh && python "$P/make_assets.py" --set "${ASSETS:-lite}" >/dev/null )
fi
cd "$P"
"$TEX/pdflatex" -interaction=nonstopmode -halt-on-error main.tex >/dev/null
"$TEX/bibtex" main >/dev/null
"$TEX/pdflatex" -interaction=nonstopmode -halt-on-error main.tex >/dev/null
"$TEX/pdflatex" -interaction=nonstopmode -halt-on-error main.tex | grep -E "Output written|Warning.*undefined" || true
python3 - <<'E'
import re
src = open("main.tex").read()
src = re.sub(r"\\input\{([^}]+)\}", lambda m: open(m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex").read(), src)
open("main_flat.tex", "w").write(src)
E
echo "built $P/main.pdf"
