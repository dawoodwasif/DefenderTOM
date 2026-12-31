# DefenderToM, ESORICS 2027 manuscript, version 1

- `main-v1.tex`: compile with pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX (Overleaf: set `main-v1.tex` as main document). Class and style are Springer's `llncs.cls` and `splncs04.bst`, unchanged.
- `figures/`: six vector figures. `scripts/make_figures.py REPO OUT` redraws them from the result files.
- `scripts/audit_numbers.py REPO PAPER_DIR -v`: recomputes every reported number and lists the numbers that are parameters or symbols. Needs `PYTHONPATH=REPO:REPO/scripts`.
- `CONSISTENCY_AUDIT.md`: check of numbers and theory against code and results.

New post-hoc analyses use stored results only: `scripts/v1_paper_analyses.py`, `v1_llm_matched.py`, `v1_context.py`, `v1_identifiability.py`, `v1_theory_check.py` output in `results/v6/analysis`. `scripts/build.sh` compiles the paper. Version 0 is in `paper/`.
