# LaTeX source of the paper

* `main.tex`, `refs.bib`, `figures/`: the paper.
* `overleaf-project.zip`: the same files. In Overleaf choose **New Project → Upload Project** and select it.
  The compiler is pdfLaTeX and the main file is `main.tex`.
* `build_tex.py`: regenerates everything from `report/report.md`. It **overwrites** `main.tex`, so
  stop using it once editing moves to Overleaf.
