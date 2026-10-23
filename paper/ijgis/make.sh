#!/bin/bash
# Builds supplement.pdf and main.pdf; they cross-reference each other, hence the passes.
cd "$(dirname "$0")"
X="xelatex -interaction=nonstopmode -halt-on-error"
$X supplement.tex >/dev/null 2>&1 || { echo "supplement failed"; grep -n "^!" -A4 supplement.log | head -20; exit 1; }
$X main.tex >/dev/null 2>&1 || { echo "main failed"; grep -n "^!" -A4 main.log | head -20; exit 1; }
bibtex supplement >/dev/null 2>&1; bibtex main >/dev/null 2>&1
for i in 1 2; do $X supplement.tex >/dev/null 2>&1; $X main.tex >/dev/null 2>&1; done
for f in main supplement; do
  echo "$f: $(grep -o 'Output written on .*' $f.log)  undefined refs: $(grep -c 'Reference.*undefined\|Citation.*undefined' $f.log)  overfull: $(grep -c Overfull $f.log)"
done
