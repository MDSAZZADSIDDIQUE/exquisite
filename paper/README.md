# EXQUISITE: paper sources

IEEE conference format (two-column, A4, 6-page hard limit, inline
bibliography, so no BibTeX run is needed).

## Which file is which

| File | What it is |
|---|---|
| `exquisite_10seed.tex` | **Current ICCIT 2026 camera-ready candidate** (paper 3551): ten-seed results, novelty controls, learned-QUBO prior ablation |
| `response_letter_10seed.tex` | Point-by-point response to the ICCIT reviewers, matching the 10-seed paper |
| `exquisite_10seed_diff.tex` | latexdiff of `exquisite_submitted.tex` → `exquisite_10seed.tex` (highlighted changes; generated) |
| `exquisite_submitted.tex` | Version originally submitted to ICCIT 2026 (the diff baseline; do not edit) |
| `exquisite.tex` | Earlier three-seed ICCIT revision (kept for reference) |
| `response_letter.tex`, `exquisite_diff.tex` | Response letter and diff for the three-seed revision |
| `exquisite.pdf` | Older committed build (RAAICON 2026 camera-ready) |
| `figures/` | Vector figures, Type-3-free (`pdf.fonttype=42`); `*_10seed.pdf` are the ten-seed versions |
| `IEEEtran.cls` | IEEE conference class |
| `ieee_template/` | Untouched IEEE template and IEEEtran bib styles, for reference |
| `build/` | pdflatex output (gitignored) |

Conference emails, reviews, and the uploaded camera-ready PDFs are in
`../admin/` (gitignored).

## Build (from this folder)

```bash
pdflatex -interaction=nonstopmode -output-directory=build exquisite_10seed.tex   # run twice
pdflatex -interaction=nonstopmode -output-directory=build response_letter_10seed.tex   # run twice

# Highlighted-changes version. The default latexdiff options break on the tables.
latexdiff --math-markup=whole --config="PICTUREENV=(?:picture|DIFnomarkup|tabular)[\w\d*@]*" \
    exquisite_submitted.tex exquisite_10seed.tex > exquisite_10seed_diff.tex
pdflatex -interaction=nonstopmode -output-directory=build exquisite_10seed_diff.tex   # run twice

# CMT upload: clean paper + (response letter followed by highlighted diff)
D=../admin/iccit2026/camera_ready/draft_10seed
cp build/exquisite_10seed.pdf $D/3551_final_clean_10seed.pdf
qpdf --empty --pages build/response_letter_10seed.pdf build/exquisite_10seed_diff.pdf -- \
    $D/3551_response_and_highlighted_10seed.pdf
```

Checks before upload: the clean paper is 6 pages, `pdffonts` shows no Type 3
fonts, and the PDF passes IEEE PDF eXpress.

If you regenerate figures, use the project `.venv` (it has `shap`); the font
fix is in `src/plots.py` and `src/explain.py`.

## Where the numbers come from

All runs are under `../results/` (gitignored):

- `kaggle_10seed/`: main ten-seed matrix, ablation, and stats (Tables I and III, Fig. 1)
- `novelty_controls/`: candidate-source controls (Table II)
- `closed_loop/`: learned-QUBO prior ablation (Sec. V-C)
- `iccit_backup/cross_local/`: cross-dataset transfer
- `20261129_001208_repro_c_3seed/`: three-seed reproduction of the submitted paper
