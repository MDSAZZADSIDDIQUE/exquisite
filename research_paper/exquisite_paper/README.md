# EXQUISITE — IEEE RAAICON 2026 paper

Self-contained IEEE-conference-format paper (two-column, A4, **double-blind**).
Compiled output: `exquisite.pdf` (6 pages = the hard maximum, 0.31 MB).

Target venue: **IEEE RAAICON 2026** — IEEE Int. Conf. on Robotics, Automation,
Artificial-Intelligence and Internet-of-Things, Jashore Univ. of Science and
Technology (JUST), Jashore, Bangladesh, 18–19 Sep 2026 (IEEE record #72212).
Topical fit: "Cybersecurity in Automation Systems" / "AI and Machine Learning
for IoT".

## Verified against the official submission rules
(https://raaicon.org/online-paper-submission/)
- **Max 6 pages**, IEEE double-column, *including figures, tables, and references* — draft is exactly 6.
- **IEEE template**, **US Letter or A4** — set to A4 (`\documentclass[conference,a4paper]{IEEEtran}`).
- **Double-blind** — "authors SHOULD NOT include their names, affiliations, postal addresses, and email addresses in the paper." Done: the PDF shows "Anonymous Author(s)"; the real author block is kept as a comment in `exquisite.tex` for the camera-ready.
- **PDF, ≤ 2 MB, all fonts embedded, NO Type 3 fonts.** ✅ Verified: `exquisite.pdf` is 0.31 MB, 18 fonts, **0 Type 3, 0 unembedded** (the matplotlib figures were regenerated with `pdf.fonttype=42`).
- **Submit via Microsoft CMT:** https://cmt3.research.microsoft.com/RAAICON2026
- Plagiarism: conference "will strictly follow IEEE policies" (no numeric threshold published).

## Deadlines (from raaicon.org/important-dates)
- Paper submission: **08 July 2026** · Acceptance: 18 Aug 2026 · Camera-ready: 30 Aug 2026.

## Files
- `exquisite.tex` — paper source (inline bibliography; no .bib/bibtex needed).
- `IEEEtran.cls` — IEEE conference class.
- `figures/*.pdf` — vector figures (Type-3-free). `f1_vs_latency.pdf` is included but not used in the text.

## Compile
```bash
pdflatex exquisite.tex
pdflatex exquisite.tex   # second pass resolves cross-references
```
Or open `exquisite.tex` on Overleaf. **If you regenerate the figures**, do it with
the project `.venv` (has `shap`); the font fix lives in `src/plots.py` and
`src/explain.py` (`pdf.fonttype=42`).

## BEFORE SUBMITTING (CMT)
1. **Keep it anonymous** — upload `exquisite.pdf` as-is; do NOT add author names to the PDF (double-blind; violation = rejection).
2. **Enter author/affiliation in the CMT web form** (not the PDF).
3. **Run the PDF through IEEE PDF eXpress** (RAAICON will provide a conference ID) to get the Xplore-compliant stamped PDF for the camera-ready. The font check already passes locally.
4. **Camera-ready only (after acceptance):** uncomment the real author block at the top of `exquisite.tex`, complete the affiliation, recompile.

## Honesty notes (kept deliberately in the paper)
- Inference latency / model size are ~unchanged vs. all-features (classifier fixed); the efficiency win is the **67.4% feature reduction** (Table III, Sec. V-C).
- High-budget (k≥20) results are SA-seed-sensitive; robust wins are at k≤15 (Sec. V-G).
- "Quantum-inspired" = classical simulated annealing over a QUBO; no quantum-hardware claim.

Every numeric claim is reproduced by `results/20260629_044233_exquisite/` (passing
run) and `results/20260628_214051_exquisite/` (baseline/ablation).
