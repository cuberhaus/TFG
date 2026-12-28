# TFG Documentation

LaTeX source for the Bachelor's Thesis (Treball de Fi de Grau) at FIB-UPC, supervised by Javier Béjar Alonso in collaboration with the BSC HPAI research group.

## Topic

**Generative Models for Image-to-Image Translation Applied to Polyp Detection in Colonoscopies**

The thesis researches and develops generative deep learning models (CycleGAN, pix2pixHD, SPADE) for image-to-image translation, with the goal of generating realistic synthetic colonoscopy images to augment the LDPolypVideo dataset. The synthetic data is then used to improve the training of object detection models (Faster R-CNN, RetinaNet, SSD) for polyp detection, reducing false positives and false negatives.

## Structure

```
├── main.tex                # Main document (report class)
├── main.pdf                # Compiled thesis
├── bibliography.bib        # BibTeX references
├── pdf/
│   ├── portada.pdf         # Cover page
│   └── TFG.pdf             # Final compiled PDF
├── tex/                    # Chapter sources
│   ├── abstract.tex        # Abstract (English & Spanish)
│   ├── alcance.tex         # Scope and context
│   ├── planificacion.tex   # Project planning
│   ├── presupuesto.tex     # Budget
│   ├── sostenibilidad.tex  # Sustainability report
│   ├── segmentacion.tex    # Segmentation techniques
│   ├── aumentacion.tex     # Data augmentation / generative models
│   ├── analisis_datos.tex  # Data analysis
│   ├── experimentacion.tex # Experiments and results
│   ├── conclusiones.tex    # Conclusions
│   └── trabajo_futuro.tex  # Future work
├── png/                    # Figures and diagrams
│   ├── data/               # Data analysis plots (clustering, density)
│   └── *.png               # Architecture diagrams (GAN, R-CNN, SPADE, etc.)
├── svg/                    # Vector diagrams
├── svg-inkscape/           # Inkscape exports
└── tsv/                    # Data tables for budget, hours, costs, and F-scores
```

## Building

Requires a LaTeX distribution with `biber`, `inkscape` (for SVG support), and standard packages.

```bash
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex
```

## Keywords

Machine Learning, Computer Vision, Generative Models, Image-to-Image Translation, Polyp Detection
