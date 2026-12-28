# TFG_DOC

LaTeX source for my Bachelor's Thesis (TFG) at FIB-UPC, supervised by Javier Béjar Alonso (BSC HPAI): *Generative Models for Image-to-Image Translation Applied to Polyp Detection in Colonoscopies*. Companion documentation to the `TFG` code repo; the compiled artifact is [main.pdf](main.pdf).

## Architecture
- Entry point: [main.tex](main.tex) (`report` class, Spanish + English via `babel`).
- Chapters: [tex/](tex/) — `abstract`, `alcance`, `planificacion`, `presupuesto`, `sostenibilidad`, `segmentacion`, `aumentacion`, `analisis_datos`, `experimentacion`, `conclusiones`, `trabajo_futuro`.
- Bibliography: [bibliography.bib](bibliography.bib) via `biber` + `biblatex` (numeric style).
- Figures: [png/](png/), [svg/](svg/), [svg-inkscape/](svg-inkscape/); data tables in [tsv/](tsv/); cover page in [pdf/portada.pdf](pdf/portada.pdf).

## Build and Test
No Makefile. Requires a LaTeX distribution with `biber` and `inkscape` (for the `svg` package):
```bash
pdflatex main.tex && biber main && pdflatex main.tex && pdflatex main.tex
```

## Conventions
- The thesis is graded, submitted work; [main.pdf](main.pdf) is its compiled version.
- Preserve existing chapter order, section numbering, and bibliography keys.

## Pitfalls
- Do not regenerate figures or re-export SVGs unless fixing a clear rendering bug.
- Do not commit `main.pdf` changes from unrelated edits.

See [README.md](README.md) for full setup.
