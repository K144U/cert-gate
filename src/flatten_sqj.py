"""Write the one-file version that Springer asks for: numbers and tables placed in the text -> paper/sqj/submission/

python src/flatten_sqj.py   (after the figures and tables are built)
"""
import re, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; S, G = ROOT / "paper/sqj", ROOT / "paper/generated"; O = S / "submission"; O.mkdir(exist_ok=True)
num = {k: v for f in ("numbers", "numbers_sqj") for k, v in re.findall(r"val@([^\\]+)\\endcsname\{(.*)\}", (G / f"{f}.tex").read_text(encoding="utf-8"))}
t = (S / "certgate_sqj.tex").read_text(encoding="utf-8")
t = re.sub(r"^% Journal version.*?\n% Numbers and tables.*?\n", "", t, flags=re.S); t = re.sub(r"\\input\{\.\./generated/numbers(_sqj)?\}\n", "", t); t = re.sub(r"\\newcommand\{\\(val|gentable)\}.*\n", "", t)
t = re.sub(r"\\gentable\{(\w+)\}", lambda m: (G / f"tab_{m[1]}.tex").read_text(encoding="utf-8").strip().replace("\\scriptsize", "\\footnotesize"), t); t = re.sub(r"\\val\{([^}]+)\}", lambda m: num[m[1]], t)
assert "\\input" not in t and "\\val{" not in t
(O / "certgate_sqj.tex").write_text(t, encoding="utf-8")
for f in ["sn-jnl.cls", "sn-apacite.bst", "apacite.sty", "english.apc", "references_sqj.bib"] + [f"Fig{i}.pdf" for i in range(1, 16)]: shutil.copy2(S / f, O / f)
print("flat file:", len(t.split()), "words of source,", len(num), "numbers available, open TODO marks:", t.count("\\todo{") - 1)
