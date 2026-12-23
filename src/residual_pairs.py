"""Fix-pair test after the length trend is removed from the encoder vectors (recipe of build_v4_colab.py) -> results/v6/residual__NAME.json

python src/residual_pairs.py codebert|vulberta|unixcoder1024
"""
import json, sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import v5_audit_suite as v5
from fit_scorers import ROOT, emb, meta


def design(sp):
    l = np.log1p(meta(sp, ["chars"]).chars.to_numpy().astype(np.float64)); return np.column_stack([np.ones_like(l), l, l ** 2, l ** 3])


e = sys.argv[1]; X = emb(e, "train"); Z = design("train"); beta, *_ = np.linalg.lstsq(Z, X, rcond=None); r = (X - Z @ beta).astype(np.float32); sc = StandardScaler().fit(r)
clf = LogisticRegression(C=.05, max_iter=500, solver="lbfgs").fit(sc.transform(r), meta("train", ["y"]).y.to_numpy())
p = clf.predict_proba(sc.transform((emb(e, "paired") - design("paired") @ beta).astype(np.float32)))[:, 1]
o = v5.eval_paired_exact(p.astype(np.float64), meta("paired", ["y"]).y.to_numpy()); (ROOT / f"results/v6/residual__{e}.json").write_text(json.dumps(o, default=lambda v: v.item())); print(e, o)
