#!/bin/bash
# Journal version: numbers, tables, figures, the working PDF and the one-file submission folder. Run: bash src/build_sqj.sh
cd "$(dirname "$0")/.." || exit 1
python src/make_sqj_figures.py | cut -c1-60 || exit 1
python src/flatten_sqj.py || exit 1
W=$(cygpath -m "$PWD" | sed -E 's#^([A-Za-z]):#/mnt/\L\1#')
MSYS_NO_PATHCONV=1 wsl.exe bash "$W/src/latex_sqj.sh" "$W/paper/sqj" & MSYS_NO_PATHCONV=1 wsl.exe bash "$W/src/latex_sqj.sh" "$W/paper/sqj/submission" & wait
