# DefenderToM manuscript, main-v0

| File | Content |
|---|---|
| `main-v0.tex`, `main-v0.pdf` | the manuscript: 16 pages, plus references and appendices, 20 in all |
| `references.bib`, `llncs.cls`, `splncs04.bst` | bibliography, official LNCS class 2.24 and style, unchanged |
| `figures/` | figures as vector PDF |
| `scripts/make_figures.py` | draws all figures: `python make_figures.py REPO OUTPUT_FOLDER` |
| `scripts/audit_numbers.py`, `scripts/audit_extra.py` | recompute every reported result from the result files: `python audit_numbers.py REPO PAPER_FOLDER` |
| `number_audit.csv` | the last audit: claim, printed value, source file, recomputed value |
| `PENDING_LLM_RESULTS.md` | what is missing from the language-model runs, where it goes, how to phrase it |
| `INTERNAL_REVIEW.md` | three reviewer perspectives, what was changed, what stays open |

Overleaf: upload the ZIP as a new project, main document `main-v0.tex`, compiler pdfLaTeX. Local: `sh scripts/build.sh`.
