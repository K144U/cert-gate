"""Fit one scorer on Clean PrimeVul train (same recipe as cell 4 of build_v5_colab.py) and save model and scores.

python src/fit_scorers.py fit NAME      -> data/models/NAME.joblib and data/scores/NAME__{valid,test,paired}.npy
python src/fit_scorers.py score_mv NAME -> data/scores/NAME__{mv_valid,mv_test}.npy
"""
import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sps
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

EMB = {"CodeBERT_512_PlusLen": ["codebert"], "VulBERTa_512_PlusLen": ["vulberta"], "CB_VB_PlusLen_Lin": ["codebert", "vulberta"],
       "UniXcoder_1024_PlusLen": ["unixcoder1024"], "UniXcoder_512_PlusLen": ["unixcoder512"],
       "Fusion_3Backbone_Lin": ["codebert", "vulberta", "unixcoder1024"],
       "UniXcoder_1024_PlusLen_MLP5": ["unixcoder1024"], "Fusion_3Backbone_MLP5": ["codebert", "vulberta", "unixcoder1024"]}
PV = {"train": "train", "valid": "valid", "test": "test", "paired": "test_paired"}
MV = {"mv_valid": "valid", "mv_test": "test"}


def meta(split, cols):
    p = f"pv_{PV[split]}" if split in PV else f"mv_{MV[split]}"
    return pd.read_parquet(ROOT / f"data/cache/{p}.parquet", columns=cols)


def emb(enc, split):
    if split in MV:
        tag = {"codebert": "codebert_L512", "vulberta": "vulberta_L512"}.get(enc) or f"unixcoder_L{enc[9:]}"
        return np.load(ROOT / f"data/embeddings/mv_{tag}_{MV[split]}.npy")
    if enc.startswith("unixcoder"):
        return np.load(ROOT / f"data/embeddings/pv_unixcoder_L{enc[9:]}_{PV[split]}.npy")
    sub = "vulberta/" if enc == "vulberta" else ""
    z = np.load(ROOT / f"data/primevul/{sub}{PV[split]}.npz")
    m = meta(split, ["row", "idx"])
    assert (z["idxs"][m.row] == m.idx).all()
    return z["embeddings"][m.row]


def loglen(split):
    return np.log1p(meta(split, ["chars"]).chars.to_numpy()).reshape(-1, 1)


def dense(name, split):
    return np.hstack([emb(e, split) for e in EMB[name]] + [loglen(split)])


def score(name, model, split):
    if name.startswith("BoW"):
        X = model["vec"].transform(meta(split, ["func"]).func)
        if "len_scaler" in model:
            X = sps.hstack([X, sps.csr_matrix(model["len_scaler"].transform(loglen(split)))])
        return model["clf"].predict_proba(X)[:, 1]
    if name.endswith("MLP5"):
        return mlp_predict(model, dense(name, split))
    return model["clf"].predict_proba(model["scaler"].transform(dense(name, split)))[:, 1]


def net(d):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35), nn.Linear(256, 64),
                         nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))


def mlp_predict(model, X):
    import torch
    X = model["scaler"].transform(X).astype(np.float32)
    out = []
    for st in model["states"]:
        m = net(X.shape[1]); m.load_state_dict(st); m.cuda().eval()
        with torch.inference_mode():
            out.append(np.concatenate([torch.sigmoid(m(torch.from_numpy(X[i:i + 4096]).cuda())).squeeze(-1).cpu().numpy()
                                       for i in range(0, len(X), 4096)]).astype(np.float64))
    return np.mean(out, axis=0)


def fit_mlp(name, y):
    """Same training loop as v5.fit_5seed_gpu_mlp, but it keeps the five networks."""
    import torch, torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedShuffleSplit
    sc = StandardScaler()
    X = sc.fit_transform(dense(name, "train")).astype(np.float32)
    states = []
    for seed in (42, 43, 44, 45, 46):
        torch.manual_seed(seed); np.random.seed(seed)
        tr, es = next(StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed).split(X, y))
        m = net(X.shape[1]).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
        lf = nn.BCEWithLogitsLoss()
        Xi, yi = X[tr], y[tr].astype(np.float32)
        Xe = torch.from_numpy(X[es])
        best, st = -1.0, None
        for _ in range(18):
            m.train()
            perm = np.random.permutation(len(Xi))
            for i in range(0, len(Xi), 1024):
                k = perm[i:i + 1024]
                opt.zero_grad(set_to_none=True)
                lf(m(torch.from_numpy(Xi[k]).cuda()).squeeze(-1), torch.from_numpy(yi[k]).cuda()).backward()
                opt.step()
            sched.step()
            m.eval()
            with torch.inference_mode():
                p = np.concatenate([torch.sigmoid(m(Xe[i:i + 4096].cuda())).squeeze(-1).cpu().numpy() for i in range(0, len(Xe), 4096)])
            a = roc_auc_score(y[es], p)
            if a > best:
                best, st = a, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        states.append(st)
        print(name, "seed", seed, "early-stop AUROC", round(best, 4), flush=True)
    return {"scaler": sc, "states": states}


def fit(name):
    y = meta("train", ["y"]).y.to_numpy()
    if name.startswith("BoW"):
        vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]*", max_features=30000, sublinear_tf=True, dtype=np.float32)
        X, model = vec.fit_transform(meta("train", ["func"]).func), {"vec": vec}
        if name.endswith("PlusLen"):
            model["len_scaler"] = StandardScaler().fit(loglen("train"))
            X = sps.hstack([X, sps.csr_matrix(model["len_scaler"].transform(loglen("train")))])
        model["clf"] = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs").fit(X, y)
        return model
    if name.endswith("MLP5"):
        return fit_mlp(name, y)
    X = dense(name, "train")
    sc = StandardScaler(copy=False).fit(X)
    return {"scaler": sc, "clf": LogisticRegression(C=0.05, max_iter=500, solver="lbfgs").fit(sc.transform(X), y)}


if __name__ == "__main__":
    mode, name = sys.argv[1:3]
    (ROOT / "data/models").mkdir(parents=True, exist_ok=True); (ROOT / "data/scores").mkdir(parents=True, exist_ok=True)
    mp, t0 = ROOT / f"data/models/{name}.joblib", time.time()
    if mode == "fit":
        model = fit(name)
        joblib.dump(model, mp)
    else:
        model = joblib.load(mp)
    if "scaler" in model:
        model["scaler"].copy = True
    for sp in (("valid", "test", "paired") if mode == "fit" else MV):
        np.save(ROOT / f"data/scores/{name}__{sp}.npy", score(name, model, sp).astype(np.float64))
    print(f"{mode} {name} done in {time.time() - t0:.0f}s", flush=True)
