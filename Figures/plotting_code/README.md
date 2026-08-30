# Manuscript figures

Select the **Python (escaper_env)** kernel and run the authoritative notebook in each figure folder:

- `Figures/figure_1/figure_1.ipynb`
- `Figures/figure_2/figure_2.ipynb`
- `Figures/figure_3/figure_3.ipynb`
- `Figures/figure_4/figure_4.ipynb`

Every notebook writes four individual 300-DPI panels and one tightly cropped 2×2 composite to `Figures/generated/`. Its final cell prints a LaTeX-ready caption.

The notebooks load authoritative sci-Plex, MIX-Seq, patient, robustness, signature, and perturbation outputs directly from `cell_lines_analysis/code/results/`, including the five seeded result directories. They do not transcribe values from the manuscript or create synthetic observations.
