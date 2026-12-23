#!/bin/bash
# Compile one folder with pdflatex and bibtex (run inside WSL): latex_sqj.sh FOLDER
cd "$1" || exit 1
for s in "pdflatex -interaction=nonstopmode certgate_sqj" "bibtex certgate_sqj" "pdflatex -interaction=nonstopmode certgate_sqj" "pdflatex -interaction=nonstopmode certgate_sqj"; do $s > /dev/null 2>&1; done
grep -E "^!|Output written|undefined|Missing number|multiply defined" certgate_sqj.log | sort | uniq -c | head -20; grep -E "Overfull .hbox \(([5-9]|[0-9]{2,})" certgate_sqj.log | head -20; grep -iE "warning|error" certgate_sqj.blg | head
