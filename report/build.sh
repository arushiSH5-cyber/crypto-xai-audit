#!/usr/bin/env bash
# Build report/report.pdf from report/report.md through the LaTeX source in paper/.
# Needs pandoc and a TeX distribution with pdflatex and bibtex.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf figures && mkdir figures && cp ../results/figures/*.png figures/
python3 ../paper/build_tex.py
tmp="$(mktemp -d)"
cp -R ../paper/main.tex ../paper/refs.bib ../paper/figures "$tmp/"
here="$(pwd)"
cd "$tmp"
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
cp main.pdf "$here/report.pdf" && cp main.log "${BUILD_LOG:-/dev/null}"
rm -rf "$tmp"
echo "wrote report/report.pdf"
