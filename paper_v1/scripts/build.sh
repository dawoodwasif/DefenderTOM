#!/bin/sh
# Compile: pdflatex, bibtex, pdflatex twice. Shell escape stays off.
cd "$(dirname "$0")/.." && for i in 1 2 3; do pdflatex -no-shell-escape -interaction=nonstopmode main-v1.tex >/dev/null; [ $i = 1 ] && bibtex main-v1 >/dev/null; done; grep -E "^!|Overfull|undefined|Output written" main-v1.log
