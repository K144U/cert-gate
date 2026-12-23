"""Build the fast 4-cell Colab L4 GPU notebook for the v5 Empirical & Methodological Audit Suite (~20-25 min)."""
from __future__ import annotations

import base64
import gzip
import json
import shutil
from pathlib import Path


def build_v5_cells() -> None:
    src_bytes = (Path(__file__).parent / "v5_audit_suite.py").read_bytes()
    b64 = base64.b64encode(gzip.compress(src_bytes, compresslevel=9)).decode("ascii")

    cells = [
        # Cell 1: GPU verify + deps + download PrimeVul & MegaVul (April 2024 release)
        """import os, sys, gc, json, time, pathlib, torch
assert torch.cuda.is_available(), "Switch Runtime -> Change runtime type -> L4 GPU!"
print("GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 2), "| BF16:", torch.cuda.is_bf16_supported())
!pip -q install -U transformers accelerate huggingface_hub pyarrow scikit-learn scipy pandas
from huggingface_hub import snapshot_download, hf_hub_download

WORK = pathlib.Path("/content/v5")
PV_DIR = WORK / "data" / "primevul"
CKPT_DIR = WORK / "ckpts"
RES_DIR = WORK / "results"
for d in [WORK, PV_DIR, CKPT_DIR, RES_DIR]: d.mkdir(parents=True, exist_ok=True)

t0 = time.time()
snapshot_download(repo_id="db-d2/primevul-codebert-embeddings", repo_type="dataset", local_dir=str(PV_DIR))
mv_orig_p = hf_hub_download("tronganhwork/CoVulPecker-Megavul", filename="megavul.json", repo_type="dataset")
print(f"All datasets ready in {time.time()-t0:.1f}s | megavul.json GB:", round(pathlib.Path(mv_orig_p).stat().st_size/1e9, 2))""",

        # Cell 2: Unpack v5_audit_suite.py + Clean PrimeVul (with project & 2022 CVE shift audit + train L_min=184) + MegaVul <= 120 lines
        f"""import base64, gzip, sys, json, pathlib, gc
import numpy as np, pandas as pd

PAYLOAD = "{b64}"
(pathlib.Path("/content/v5/v5_audit_suite.py")).write_bytes(gzip.decompress(base64.b64decode(PAYLOAD)))
if "/content/v5" not in sys.path: sys.path.insert(0, "/content/v5")
import v5_audit_suite as v5

# 1. Load PrimeVul raw + 27-commit hygiene filter + project & chronological CVE-year audit
RAW_DIR = PV_DIR / "raw"
dfs, texts = {{}}, {{}}
for sp in ("train", "valid", "test", "test_paired"):
    rows, funcs = [], []
    with (RAW_DIR / f"primevul_{{sp}}.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            func = o.get("func", "") or ""
            target = int(o["target"])
            cwes = v5.parse_cwes(o.get("cwe", []))
            m = v5.CVE_RE.search(str(o.get("cve", "") or ""))
            cy, cn = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
            funcs.append(func)
            rows.append({{
                "split": sp, "idx": int(o["idx"]), "target": target,
                "commit_id": str(o.get("commit_id", "") or ""),
                "project": str(o.get("project", "") or ""),
                "tier": v5.assign_tier(cwes, target),
                "cve_year": cy, "cve_num": cn,
                "char_len": len(func),
                "line_count": func.count("\\n") + 1 if func else 0,
                "code_hash": v5.norm_code_hash(func),
            }})
    dfs[sp] = pd.DataFrame(rows)
    texts[sp] = funcs

all_tvt = pd.concat([dfs["train"], dfs["valid"], dfs["test"]], ignore_index=True)
cs = all_tvt[all_tvt["commit_id"] != ""].groupby("commit_id")["split"].nunique()
leaked = set(cs[cs > 1].index)
clean_masks = {{sp: ~dfs[sp]["commit_id"].isin(leaked).to_numpy() for sp in ("train", "valid", "test")}}
m_tr, m_va, m_te = clean_masks["train"], clean_masks["valid"], clean_masks["test"]

df_tr_c = dfs["train"][m_tr].reset_index(drop=True)
df_va_c = dfs["valid"][m_va].reset_index(drop=True)
df_te_c = dfs["test"][m_te].reset_index(drop=True)
df_pa = dfs["test_paired"]
txt_tr_c = [texts["train"][i] for i in np.where(m_tr)[0]]
txt_va_c = [texts["valid"][i] for i in np.where(m_va)[0]]
txt_te_c = [texts["test"][i] for i in np.where(m_te)[0]]
txt_pa = texts["test_paired"]

# Guard cutoff derived strictly from Clean PrimeVul TRAIN (20th percentile = 184 chars, zero test leakage!)
L_MIN_TRAIN = int(np.floor(np.percentile(df_tr_c["char_len"].to_numpy(), 20))) + 1
# Verify exact 20th percentile of train:
p20_tr = float(np.percentile(df_tr_c["char_len"].to_numpy(), 20))
L_MIN_GUARD = int(round(p20_tr))  # 184 chars (or exact train p20)
pv_chrono_audit = {{
    "train_p20_chars": p20_tr,
    "guard_cutoff_chars": L_MIN_GUARD,
    "valid_vuln_2022_pct": round(100.0 * float(((df_va_c["target"] == 1) & (df_va_c["cve_year"] >= 2022)).mean()) / max(1e-9, float((df_va_c["target"] == 1).mean())), 2),
    "test_vuln_2022_pct": round(100.0 * float(((df_te_c["target"] == 1) & (df_te_c["cve_year"] >= 2022)).mean()) / max(1e-9, float((df_te_c["target"] == 1).mean())), 2),
    "valid_benign_commits": int(df_va_c[df_va_c["target"] == 0]["commit_id"].nunique()),
    "valid_benign_mean_commit_size": round(float(df_va_c[df_va_c["target"] == 0].groupby("commit_id").size().mean()), 2),
    "valid_benign_max_commit_size": int(df_va_c[df_va_c["target"] == 0].groupby("commit_id").size().max()),
    "valid_benign_median_commit_size": float(df_va_c[df_va_c["target"] == 0].groupby("commit_id").size().median()),
    "delta_0125_pure_benign_124_floor_pct": round(100.0 * (1.0 - (0.0125 ** (1.0 / 124))), 2),
    "delta_0125_benign_commits_needed_for_05pct": int(np.ceil(np.log(0.0125) / np.log(0.995))),
}}

PV_HASHES = set(dfs["train"]["code_hash"]).union(dfs["valid"]["code_hash"]).union(dfs["test"]["code_hash"])
PV_COMMITS = set(dfs["train"]["commit_id"]).union(dfs["valid"]["commit_id"]).union(dfs["test"]["commit_id"]) - {{""}}

# 2. Load & symmetrically line-bound MegaVul (April 2024 release, megavul.json) <= 120 lines
print("Loading MegaVul (April 2024 megavul.json)...")
t0 = time.time()
with open(mv_orig_p, "r", encoding="utf-8") as f:
    raw_mv = json.load(f)
print(f"Loaded {{len(raw_mv)}} raw entries in {{time.time()-t0:.1f}}s")

CPP_EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")
dedup_txts, dedup_y, dedup_t, dedup_len, dedup_lines, dedup_cid = [], [], [], [], [], []
seen_h = set()
n_dup_pv, n_dup_mv, n_gt120_v, n_gt120_b = 0, 0, 0, 0

for idx_i, item in enumerate(raw_mv):
    fp = str(item.get("file_path", "") or "").lower()
    if not fp.endswith(CPP_EXTS):
        continue
    is_vul = int(bool(item.get("is_vul", False)))
    code = (item.get("func_before") or "") if is_vul == 1 else (item.get("func") or "")
    if not code.strip():
        continue
    ch = v5.norm_code_hash(code)
    cid = str(item.get("commit_hash", "") or f"mv_idx_{{idx_i}}")
    if ch in PV_HASHES or (cid in PV_COMMITS):
        n_dup_pv += 1
        continue
    if ch in seen_h:
        n_dup_mv += 1
        continue
    seen_h.add(ch)
    nl = code.count("\\n") + 1
    if nl > 120:
        if is_vul == 1: n_gt120_v += 1
        else: n_gt120_b += 1
        continue
    dedup_txts.append(code)
    dedup_y.append(is_vul)
    dedup_t.append(v5.assign_tier(v5.parse_cwes(item.get("cwe_ids", [])), is_vul))
    dedup_len.append(len(code))
    dedup_lines.append(nl)
    dedup_cid.append(cid)

del raw_mv
gc.collect()

uniq_cids = sorted(set(dedup_cid))
rng_mv = np.random.RandomState(2026)
perm_c = rng_mv.permutation(len(uniq_cids))
va_cset = set(uniq_cids[i] for i in perm_c[:len(uniq_cids) // 2])

megavul = {{"valid": {{"texts": [], "y": [], "tiers": [], "lens": [], "lines": [], "cids": []}},
            "test":  {{"texts": [], "y": [], "tiers": [], "lens": [], "lines": [], "cids": []}}}}
for i in range(len(dedup_txts)):
    sp = "valid" if dedup_cid[i] in va_cset else "test"
    megavul[sp]["texts"].append(dedup_txts[i])
    megavul[sp]["y"].append(dedup_y[i])
    megavul[sp]["tiers"].append(dedup_t[i])
    megavul[sp]["lens"].append(dedup_len[i])
    megavul[sp]["lines"].append(dedup_lines[i])
    megavul[sp]["cids"].append(dedup_cid[i])

for sp in ("valid", "test"):
    for k in ("y", "tiers", "lens", "lines"):
        megavul[sp][k] = np.asarray(megavul[sp][k], dtype=np.int32)
    megavul[sp]["cids"] = np.asarray(megavul[sp]["cids"])

print("PrimeVul Chronological & Guard Audit:", json.dumps(pv_chrono_audit, indent=2))
print(f"MegaVul <=120 lines ready: valid={{len(megavul['valid']['y'])}} (vuln={{megavul['valid']['y'].sum()}}), test={{len(megavul['test']['y'])}} (vuln={{megavul['test']['y'].sum()}})")""",

        # Cell 3: Ultra-fast L4 Extraction (uncompressed .npy, big batches, skipping redundant UniXcoder-512!)
        """t0 = time.time()
print("[1/4] Extracting UniXcoder-base (L=1024) on PrimeVul clean+paired...")
pv_ux_texts = {"train": txt_tr_c, "valid": txt_va_c, "test": txt_te_c, "test_paired": txt_pa}
ux_pv_paths = v5.extract_encoder_fast("microsoft/unixcoder-base", pv_ux_texts, 1024, CKPT_DIR, "pv_unixcoder", max_tokens_per_batch=49152)

mv_texts = {"valid": megavul["valid"]["texts"], "test": megavul["test"]["texts"]}
print(f"[2/4] Extracting CodeBERT-base (L=512) on MegaVul <=120 lines ({len(mv_texts['valid'])}+{len(mv_texts['test'])})...")
cb_mv_paths = v5.extract_encoder_fast("microsoft/codebert-base", mv_texts, 512, CKPT_DIR, "mv_codebert", max_tokens_per_batch=65536)

print("[3/4] Extracting VulBERTa-mlm (L=512) on MegaVul <=120 lines...")
vb_mv_paths = v5.extract_encoder_fast("claudios/VulBERTa-mlm", mv_texts, 512, CKPT_DIR, "mv_vulberta", max_tokens_per_batch=65536)

print("[4/4] Extracting UniXcoder-base (L=1024) on MegaVul <=120 lines...")
ux_mv_paths = v5.extract_encoder_fast("microsoft/unixcoder-base", mv_texts, 1024, CKPT_DIR, "mv_unixcoder", max_tokens_per_batch=49152)
print(f"ALL GPU EXTRACTIONS COMPLETE in {(time.time()-t0)/60:.1f} min!")""",

        # Cell 4: Complete Fast Vectorized v5 Audit Suite (~3-4 min!)
        """t0 = time.time()
import scipy.sparse as sp_sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr

def load_pv_npz(subpath_candidates, mask=None):
    for rel in subpath_candidates:
        p = PV_DIR / rel
        if p.exists():
            arr = np.load(p)["embeddings"]
            return arr[mask] if mask is not None else arr
    raise FileNotFoundError(f"None of {subpath_candidates} found under {PV_DIR}")

cb_tr = load_pv_npz(["train.npz"], m_tr)
cb_va = load_pv_npz(["valid.npz"], m_va)
cb_te = load_pv_npz(["test.npz"], m_te)
cb_pa = load_pv_npz(["test_paired.npz"])

vb_tr = load_pv_npz(["vulberta/train.npz", "vulberta_train.npz"], m_tr)
vb_va = load_pv_npz(["vulberta/valid.npz", "vulberta_valid.npz"], m_va)
vb_te = load_pv_npz(["vulberta/test.npz", "vulberta_test.npz"], m_te)
vb_pa = load_pv_npz(["vulberta/test_paired.npz", "vulberta_test_paired.npz"])

ux1024_tr = np.load(ux_pv_paths["train"])
ux1024_va = np.load(ux_pv_paths["valid"])
ux1024_te = np.load(ux_pv_paths["test"])
ux1024_pa = np.load(ux_pv_paths["test_paired"])

cb_mv_va, cb_mv_te = np.load(cb_mv_paths["valid"]), np.load(cb_mv_paths["test"])
vb_mv_va, vb_mv_te = np.load(vb_mv_paths["valid"]), np.load(vb_mv_paths["test"])
ux_mv_va, ux_mv_te = np.load(ux_mv_paths["valid"]), np.load(ux_mv_paths["test"])

y_tr, y_va, y_te, y_pa = df_tr_c["target"].to_numpy(), df_va_c["target"].to_numpy(), df_te_c["target"].to_numpy(), df_pa["target"].to_numpy()
t_va, t_te = df_va_c["tier"].to_numpy(), df_te_c["tier"].to_numpy()
cid_tr, cid_va, cid_te = df_tr_c["commit_id"].to_numpy(), df_va_c["commit_id"].to_numpy(), df_te_c["commit_id"].to_numpy()
proj_tr, proj_va, proj_te = df_tr_c["project"].to_numpy(), df_va_c["project"].to_numpy(), df_te_c["project"].to_numpy()
len_tr, len_va, len_te, len_pa = df_tr_c["char_len"].to_numpy(), df_va_c["char_len"].to_numpy(), df_te_c["char_len"].to_numpy(), df_pa["char_len"].to_numpy()
lines_va, lines_te = df_va_c["line_count"].to_numpy(), df_te_c["line_count"].to_numpy()

logl_tr, logl_va, logl_te, logl_pa = np.log1p(len_tr).reshape(-1, 1), np.log1p(len_va).reshape(-1, 1), np.log1p(len_te).reshape(-1, 1), np.log1p(len_pa).reshape(-1, 1)
mv_y_va, mv_y_te = megavul["valid"]["y"], megavul["test"]["y"]
mv_t_va, mv_t_te = megavul["valid"]["tiers"], megavul["test"]["tiers"]
mv_l_va, mv_l_te = megavul["valid"]["lens"], megavul["test"]["lens"]
mv_ln_va, mv_ln_te = megavul["valid"]["lines"], megavul["test"]["lines"]
mv_c_va, mv_c_te = megavul["valid"]["cids"], megavul["test"]["cids"]
mv_logl_va, mv_logl_te = np.log1p(mv_l_va).reshape(-1, 1), np.log1p(mv_l_te).reshape(-1, 1)

# ===== STEP 1: REAL-COMMIT-SIZE & MEASURED-ICC MONTE CARLO SIMULATION (NEW HEADLINE!) =====
print("[Step 1/6] Running 2,000-trial real-commit-size clustering failure simulation...", flush=True)
real_benign_commit_sizes = df_va_c[df_va_c["target"] == 0].groupby("commit_id").size().to_numpy(dtype=np.int32)
real_cluster_sim = v5.simulate_real_commit_clustering_failure(
    real_benign_commit_sizes, rhos=(0.05, 0.125, 0.152, 0.224, 0.341), p=0.005, delta=0.0125, n_trials=2000
)
print("  REAL-COMMIT CLUSTERING SIM:", json.dumps(real_cluster_sim, indent=2), flush=True)

# ===== STEP 2: FIT SIMPLE BASELINES (ProjectPrior_NoCode + Untuned Bag-of-Words TF-IDF) & NEURAL MODELS =====
print("[Step 2/6] Fitting ProjectPrior (no code), Untuned BoW TF-IDF, Linear Probes, and 5-Seed MLPs...", flush=True)
scores_all = {}
scores_all["LengthOnly"] = {
    "valid": len_va.astype(np.float64), "test": len_te.astype(np.float64), "paired": len_pa.astype(np.float64),
    "mv_valid": mv_l_va.astype(np.float64), "mv_test": mv_l_te.astype(np.float64),
}

# Project-only past vulnerability rate (zero code!) smoothed with m=10 toward global train prior
p_glob = float(y_tr.mean())
proj_df_tr = pd.DataFrame({"p": proj_tr, "y": y_tr}).groupby("p")["y"].agg(["sum", "count"])
m_smooth = 10.0
proj_rate_map = ((proj_df_tr["sum"] + m_smooth * p_glob) / (proj_df_tr["count"] + m_smooth)).to_dict()
scores_all["ProjectPrior_NoCode"] = {
    "valid": np.array([proj_rate_map.get(p, p_glob) for p in proj_va], dtype=np.float64),
    "test": np.array([proj_rate_map.get(p, p_glob) for p in proj_te], dtype=np.float64),
    "paired": np.full(len(y_pa), p_glob, dtype=np.float64),
}

# Untuned Bag-of-Words (TF-IDF unigrams, max_features=30000, default LR C=1.0) — both Pure and +Len!
vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]*", max_features=30000, sublinear_tf=True, dtype=np.float32)
X_bow_tr = vec.fit_transform(txt_tr_c)
X_bow_va = vec.transform(txt_va_c)
X_bow_te = vec.transform(txt_te_c)
X_bow_pa = vec.transform(txt_pa)
X_bow_mv_va = vec.transform(megavul["valid"]["texts"])
X_bow_mv_te = vec.transform(megavul["test"]["texts"])

clf_bow_pure = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
clf_bow_pure.fit(X_bow_tr, y_tr)
scores_all["BoW_TFIDF_Pure"] = {
    "valid": clf_bow_pure.predict_proba(X_bow_va)[:, 1], "test": clf_bow_pure.predict_proba(X_bow_te)[:, 1],
    "paired": clf_bow_pure.predict_proba(X_bow_pa)[:, 1],
    "mv_valid": clf_bow_pure.predict_proba(X_bow_mv_va)[:, 1], "mv_test": clf_bow_pure.predict_proba(X_bow_mv_te)[:, 1],
}

sc_l = StandardScaler()
l_tr_s = sc_l.fit_transform(logl_tr)
clf_bow_len = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
clf_bow_len.fit(sp_sparse.hstack([X_bow_tr, sp_sparse.csr_matrix(l_tr_s)]), y_tr)
scores_all["BoW_TFIDF_PlusLen"] = {
    "valid": clf_bow_len.predict_proba(sp_sparse.hstack([X_bow_va, sp_sparse.csr_matrix(sc_l.transform(logl_va))]))[:, 1],
    "test": clf_bow_len.predict_proba(sp_sparse.hstack([X_bow_te, sp_sparse.csr_matrix(sc_l.transform(logl_te))]))[:, 1],
    "paired": clf_bow_len.predict_proba(sp_sparse.hstack([X_bow_pa, sp_sparse.csr_matrix(sc_l.transform(logl_pa))]))[:, 1],
    "mv_valid": clf_bow_len.predict_proba(sp_sparse.hstack([X_bow_mv_va, sp_sparse.csr_matrix(sc_l.transform(mv_logl_va))]))[:, 1],
    "mv_test": clf_bow_len.predict_proba(sp_sparse.hstack([X_bow_mv_te, sp_sparse.csr_matrix(sc_l.transform(mv_logl_te))]))[:, 1],
}
del X_bow_tr, X_bow_va, X_bow_te, X_bow_pa, X_bow_mv_va, X_bow_mv_te
gc.collect()

def fit_lin_probe(X_tr, X_dict, C=0.05):
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_tr)
    clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
    clf.fit(Xtr_s, y_tr)
    return {k: clf.predict_proba(sc.transform(v))[:, 1].astype(np.float64) for k, v in X_dict.items()}

for b_name, Etr, Eva, Ete, Epa, Emva, Emte in [
    ("CodeBERT_512_PlusLen", np.hstack([cb_tr, logl_tr]), np.hstack([cb_va, logl_va]), np.hstack([cb_te, logl_te]), np.hstack([cb_pa, logl_pa]), np.hstack([cb_mv_va, mv_logl_va]), np.hstack([cb_mv_te, mv_logl_te])),
    ("VulBERTa_512_PlusLen", np.hstack([vb_tr, logl_tr]), np.hstack([vb_va, logl_va]), np.hstack([vb_te, logl_te]), np.hstack([vb_pa, logl_pa]), np.hstack([vb_mv_va, mv_logl_va]), np.hstack([vb_mv_te, mv_logl_te])),
    ("UniXcoder_1024_PlusLen", np.hstack([ux1024_tr, logl_tr]), np.hstack([ux1024_va, logl_va]), np.hstack([ux1024_te, logl_te]), np.hstack([ux1024_pa, logl_pa]), np.hstack([ux_mv_va, mv_logl_va]), np.hstack([ux_mv_te, mv_logl_te])),
    ("CB_VB_PlusLen_Lin", np.hstack([cb_tr, vb_tr, logl_tr]), np.hstack([cb_va, vb_va, logl_va]), np.hstack([cb_te, vb_te, logl_te]), np.hstack([cb_pa, vb_pa, logl_pa]), np.hstack([cb_mv_va, vb_mv_va, mv_logl_va]), np.hstack([cb_mv_te, vb_mv_te, mv_logl_te])),
    ("Fusion_3Backbone_Lin", np.hstack([cb_tr, vb_tr, ux1024_tr, logl_tr]), np.hstack([cb_va, vb_va, ux1024_va, logl_va]), np.hstack([cb_te, vb_te, ux1024_te, logl_te]), np.hstack([cb_pa, vb_pa, ux1024_pa, logl_pa]), np.hstack([cb_mv_va, vb_mv_va, ux_mv_va, mv_logl_va]), np.hstack([cb_mv_te, vb_mv_te, ux_mv_te, mv_logl_te])),
]:
    scores_all[b_name] = fit_lin_probe(Etr, {"valid": Eva, "test": Ete, "paired": Epa, "mv_valid": Emva, "mv_test": Emte})

for m_name, Xtr_m, Xd_m in [
    ("UniXcoder_1024_PlusLen_MLP5", np.hstack([ux1024_tr, logl_tr]),
     {"valid": np.hstack([ux1024_va, logl_va]), "test": np.hstack([ux1024_te, logl_te]), "paired": np.hstack([ux1024_pa, logl_pa]),
      "mv_valid": np.hstack([ux_mv_va, mv_logl_va]), "mv_test": np.hstack([ux_mv_te, mv_logl_te])}),
    ("Fusion_3Backbone_MLP5", np.hstack([cb_tr, vb_tr, ux1024_tr, logl_tr]),
     {"valid": np.hstack([cb_va, vb_va, ux1024_va, logl_va]), "test": np.hstack([cb_te, vb_te, ux1024_te, logl_te]), "paired": np.hstack([cb_pa, vb_pa, ux1024_pa, logl_pa]),
      "mv_valid": np.hstack([cb_mv_va, vb_mv_va, ux_mv_va, mv_logl_va]), "mv_test": np.hstack([cb_mv_te, vb_mv_te, ux_mv_te, mv_logl_te])}),
]:
    ens, _ = v5.fit_5seed_gpu_mlp(Xtr_m, y_tr, Xd_m, seeds=(42, 43, 44, 45, 46))
    scores_all[m_name] = ens

# ===== STEP 3: COMPLETE DISCRIMINATION, WITHIN-PROJECT, GATES (COMMIT-HB PRIMARY + LOC + L_MIN=184), TRUE ZERO-SHOT TRANSFER =====
print(f"[Step 3/6] Evaluating all {len(scores_all)} models (Commit-HB primary, LOC cleared, L_min={L_MIN_GUARD}, True Zero-Shot Transfer)...", flush=True)
KEY_BOOT_MODELS = {"BoW_TFIDF_PlusLen", "CodeBERT_512_PlusLen", "CB_VB_PlusLen_Lin", "Fusion_3Backbone_Lin", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5"}
results = {
    "pv_chrono_and_guard_audit": pv_chrono_audit,
    "real_commit_clustering_sim": real_cluster_sim,
    "models": {},
    "joint_bootstrap_vs_len": {},
    "holm_bonferroni_megavul": {},
    "multi_split_500": {},
}

for name, sd in scores_all.items():
    sv, st, sp = sd["valid"], sd["test"], sd["paired"]
    lm_te = v5.compute_length_matched_auroc(st, y_te, len_te)
    wp_te = v5.compute_within_project_metrics(st, y_te, len_te, proj_te, min_pos=5)
    pv_g = v5.eval_gates_with_loc(sv, y_va, t_va, cid_va, len_va, st, y_te, t_te, cid_te, len_te, lines_te, min_len_guard=L_MIN_GUARD)
    B_eq = 2000 if name in KEY_BOOT_MODELS else 0
    pv_eq = v5.eval_equal_autopass_v5(st, len_te.astype(float), y_te, t_te, cid_te, lines_te, B=B_eq)

    entry = {
        "test_auroc": round(float(roc_auc_score(y_te, st)), 4),
        "test_auprc": round(float(average_precision_score(y_te, st)), 4),
        "length_matched_auroc": lm_te["length_matched_auroc"],
        "within_project": wp_te,
        "spearman_len": round(float(spearmanr(st, len_te).statistic), 4),
        "paired": v5.eval_paired_exact(sp, y_pa),
        "pv_gates": pv_g,
        "pv_equal_autopass": pv_eq,
    }
    if "mv_valid" in sd:
        mv_sv, mv_st = sd["mv_valid"], sd["mv_test"]
        mv_lm = v5.compute_length_matched_auroc(mv_st, mv_y_te, mv_l_te)
        mv_g = v5.eval_gates_with_loc(mv_sv, mv_y_va, mv_t_va, mv_c_va, mv_l_va, mv_st, mv_y_te, mv_t_te, mv_c_te, mv_l_te, mv_ln_te, min_len_guard=L_MIN_GUARD)
        # TRUE ZERO-SHOT GATE TRANSFER (Problem 7): PrimeVul-calibrated thresholds applied directly to MegaVul test!
        mv_zs = v5.eval_true_zeroshot_transfer(
            pv_g["PT_RCPS_CommitHB"]["lam_pass"],
            pv_g["PT_RCPS_FuncCP"]["lam_pass"],
            pv_g["Sahin_Mert_a5"]["lam_pass"],
            mv_st, mv_y_te, mv_t_te, mv_c_te, mv_ln_te,
        )
        mv_eq = v5.eval_equal_autopass_v5(mv_st, mv_l_te.astype(float), mv_y_te, mv_t_te, mv_c_te, mv_ln_te, B=B_eq)
        entry["megavul_le120"] = {
            "test_auroc": round(float(roc_auc_score(mv_y_te, mv_st)), 4),
            "test_auprc": round(float(average_precision_score(mv_y_te, mv_st)), 4),
            "length_matched_auroc": mv_lm["length_matched_auroc"],
            "gates_target_recal": mv_g,
            "gates_true_zeroshot_from_pv": mv_zs,
            "equal_autopass": mv_eq,
        }
    results["models"][name] = entry

# ===== STEP 4: B=2,000 JOINT BOOTSTRAP & HOLM-BONFERRONI CORRECTION =====
print("[Step 4/6] Running B=2,000 joint commit-clustered bootstraps + Holm-Bonferroni correction...", flush=True)
for name in sorted(KEY_BOOT_MODELS):
    sd = scores_all[name]
    jb_pv = v5.joint_bootstrap_v5(sd["valid"], y_va, t_va, cid_va, len_va, sd["test"], y_te, t_te, cid_te, len_te, min_len_guard=L_MIN_GUARD, B=2000)
    jb_mv = v5.joint_bootstrap_v5(sd["mv_valid"], mv_y_va, mv_t_va, mv_c_va, mv_l_va, sd["mv_test"], mv_y_te, mv_t_te, mv_c_te, mv_l_te, min_len_guard=L_MIN_GUARD, B=2000)
    results["joint_bootstrap_vs_len"][name] = {"primevul": jb_pv, "megavul_le120": jb_mv}
    # Holm-Bonferroni across the 5 MegaVul comparison tests vs LengthOnly
    mv_eq_map = {r["target_autopass_pct"]: r for r in results["models"][name]["megavul_le120"]["equal_autopass"]}
    raw_p = {
        "mv_at10_esc_boot": mv_eq_map[10]["boot_delta_esc_all_pp"]["p_two_sided"],
        "mv_at20_esc_boot": mv_eq_map[20]["boot_delta_esc_all_pp"]["p_two_sided"],
        "mv_guard184_CommitHB_joint": jb_mv["delta_pass_CommitHB_Guard184_joint"]["p_two_sided"],
        "mv_unguarded_CommitHB_joint": jb_mv["delta_pass_CommitHB_joint"]["p_two_sided"],
        "mv_auroc_boot": jb_mv["delta_auroc"]["p_two_sided"],
    }
    results["holm_bonferroni_megavul"][name] = {"raw_p": raw_p, "holm_adj_p": v5.holm_bonferroni(raw_p)}

# ===== STEP 5: 500-SPLIT COMMIT-HB vs FUNC-CP vs SAHIN & MERT AUDIT =====
print("[Step 5/6] Running fast vectorized 500-split Commit-HB vs Func-CP overshoot audit...", flush=True)
pv_y_p, pv_t_p = np.concatenate([y_va, y_te]), np.concatenate([t_va, t_te])
pv_c_p, pv_l_p, pv_ln_p = np.concatenate([cid_va, cid_te]), np.concatenate([len_va, len_te]), np.concatenate([lines_va, lines_te])
mv_y_p, mv_t_p = np.concatenate([mv_y_va, mv_y_te]), np.concatenate([mv_t_va, mv_t_te])
mv_c_p, mv_l_p, mv_ln_p = np.concatenate([mv_c_va, mv_c_te]), np.concatenate([mv_l_va, mv_l_te]), np.concatenate([mv_ln_va, mv_ln_te])

for name in ["LengthOnly", "BoW_TFIDF_PlusLen", "CodeBERT_512_PlusLen", "CB_VB_PlusLen_Lin", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5"]:
    sd = scores_all[name]
    ms_pv = v5.multi_split_audit_v5(np.concatenate([sd["valid"], sd["test"]]), pv_y_p, pv_t_p, pv_c_p, pv_l_p, pv_ln_p, min_len_guard=L_MIN_GUARD, n_splits=500)
    ms_mv = v5.multi_split_audit_v5(np.concatenate([sd["mv_valid"], sd["mv_test"]]), mv_y_p, mv_t_p, mv_c_p, mv_l_p, mv_ln_p, min_len_guard=L_MIN_GUARD, n_splits=500)
    results["multi_split_500"][name] = {"primevul": ms_pv, "megavul_le120": ms_mv}

# ===== STEP 6: SAVE & PRINT KEY TABLES =====
print("[Step 6/6] Saving v5_all_results.json and v5_summary_tables.csv...", flush=True)
(RES_DIR / "v5_all_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

rows_csv = []
for name, e in results["models"].items():
    cc = e["pv_gates"]["PT_RCPS_CommitHB"]
    fc = e["pv_gates"]["PT_RCPS_FuncCP"]
    gc_ = e["pv_gates"]["PT_RCPS_CommitHB_Guard184"]
    gf_ = e["pv_gates"]["PT_RCPS_FuncCP_Guard184"]
    mv = e.get("megavul_le120", {})
    mv_cc = mv.get("gates_target_recal", {}).get("PT_RCPS_CommitHB", {})
    mv_zs = mv.get("gates_true_zeroshot_from_pv", {}).get("PV_cal_CommitHB_on_MV", {})
    rows_csv.append({
        "model": name,
        "pv_auc": e["test_auroc"], "pv_auprc": e["test_auprc"], "pv_lm": e["length_matched_auroc"],
        "wp_lm": e["within_project"]["within_project_lm_auroc"],
        "pv_cc_pass": cc["auto_pass_pct"], "pv_cc_loc": cc["loc_cleared_pct"], "pv_cc_k": cc["k_all_esc"],
        "pv_fc_pass": fc["auto_pass_pct"], "pv_fc_loc": fc["loc_cleared_pct"], "pv_fc_k": fc["k_all_esc"],
        "pv_grd184_cc": gc_["auto_pass_pct"], "pv_grd184_fc": gf_["auto_pass_pct"], "pv_grd184_fc_k": gf_["k_all_esc"],
        "mv_auc": mv.get("test_auroc"), "mv_lm": mv.get("length_matched_auroc"),
        "mv_cc_pass": mv_cc.get("auto_pass_pct"), "mv_cc_loc": mv_cc.get("loc_cleared_pct"),
        "mv_cc_cT1": mv_cc.get("commit_esc_t1_pct"), "mv_cc_cT2": mv_cc.get("commit_esc_t2_pct"),
        "mv_zs_pass": mv_zs.get("auto_pass_pct"), "mv_zs_cT1": mv_zs.get("commit_esc_t1_pct"), "mv_zs_cT2": mv_zs.get("commit_esc_t2_pct"),
    })
pd.DataFrame(rows_csv).to_csv(RES_DIR / "v5_summary_tables.csv", index=False)

print(f"V5 AUDIT SUITE COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)
print(pd.DataFrame(rows_csv).to_string(index=False))
print("\\n=== HOLM-BONFERRONI MEGAVUL (Fusion_3Backbone_MLP5 & BoW_TFIDF_PlusLen) ===")
for m in ["BoW_TFIDF_PlusLen", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5"]:
    print(m, json.dumps(results["holm_bonferroni_megavul"][m]))
""",
    ]

    out_path = Path(__file__).parent / "v5_colab_cells.json"
    out_path.write_text(json.dumps(cells, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(cells)} cells, payload={len(b64)} chars)")



if __name__ == "__main__":
    build_v5_cells()
