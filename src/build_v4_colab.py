"""Build the self-contained 4-cell Colab L4 GPU notebook for the v4 final revision suite (~25 min)."""
from __future__ import annotations

import base64
import gzip
import json
import shutil
from pathlib import Path


def build_v4_cells() -> None:
    src_bytes = (Path(__file__).parent / "v4_final_suite.py").read_bytes()
    b64 = base64.b64encode(gzip.compress(src_bytes, compresslevel=9)).decode("ascii")

    cells = [
        # Cell 1: GPU verify + deps + download PrimeVul & ORIGINAL Icyrockton/MegaVul (megavul.json)
        """import os, sys, gc, json, time, pathlib, torch
assert torch.cuda.is_available(), "Switch Runtime -> Change runtime type -> L4 GPU!"
print("GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 2), "| BF16:", torch.cuda.is_bf16_supported())
!pip -q install -U transformers accelerate huggingface_hub pyarrow scikit-learn scipy pandas
from huggingface_hub import snapshot_download, hf_hub_download

WORK = pathlib.Path("/content/v4")
PV_DIR = WORK / "data" / "primevul"
CKPT_DIR = WORK / "ckpts"
RES_DIR = WORK / "results"
for d in [WORK, PV_DIR, CKPT_DIR, RES_DIR]: d.mkdir(parents=True, exist_ok=True)

t0 = time.time()
snapshot_download(repo_id="db-d2/primevul-codebert-embeddings", repo_type="dataset", local_dir=str(PV_DIR))
mv_orig_p = hf_hub_download("tronganhwork/CoVulPecker-Megavul", filename="megavul.json", repo_type="dataset")
print(f"All datasets ready in {time.time()-t0:.1f}s | Original megavul.json:", mv_orig_p, "size GB:", round(pathlib.Path(mv_orig_p).stat().st_size/1e9, 2))""",

        # Cell 2: Unpack v4_final_suite.py + Clean PrimeVul + Audit & Symmetrically Line-Bound Original MegaVul (<= 120 lines)
        f"""import base64, gzip, sys, json, pathlib, gc
import numpy as np, pandas as pd

PAYLOAD = "{b64}"
(pathlib.Path("/content/v4/v4_final_suite.py")).write_bytes(gzip.decompress(base64.b64decode(PAYLOAD)))
if "/content/v4" not in sys.path: sys.path.insert(0, "/content/v4")
import v4_final_suite as v4

# 1. Load PrimeVul raw + 27-commit hygiene filter
RAW_DIR = PV_DIR / "raw"
dfs, texts = {{}}, {{}}
for sp in ("train", "valid", "test", "test_paired"):
    rows, funcs = [], []
    with (RAW_DIR / f"primevul_{{sp}}.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            func = o.get("func", "") or ""
            target = int(o["target"])
            cwes = v4.parse_cwes(o.get("cwe", []))
            m = v4.CVE_RE.search(str(o.get("cve", "") or ""))
            cy, cn = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
            funcs.append(func)
            rows.append({{
                "split": sp, "idx": int(o["idx"]), "target": target,
                "commit_id": str(o.get("commit_id", "") or ""),
                "tier": v4.assign_tier(cwes, target),
                "cve_year": cy, "cve_num": cn,
                "char_len": len(func),
                "line_count": func.count("\\n") + 1 if func else 0,
                "ws_tokens": len(func.split()),
                "code_tokens": len(v4.TOKEN_RE.findall(func)),
                "code_hash": v4.norm_code_hash(func),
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

PV_HASHES = set(dfs["train"]["code_hash"]).union(dfs["valid"]["code_hash"]).union(dfs["test"]["code_hash"])
PV_COMMITS = set(dfs["train"]["commit_id"]).union(dfs["valid"]["commit_id"]).union(dfs["test"]["commit_id"]) - {{""}}

# 2. Load & audit ORIGINAL Icyrockton/MegaVul (megavul.json) — NO third-party CSV!
print("Loading original megavul.json...")
t0 = time.time()
with open(mv_orig_p, "r", encoding="utf-8") as f:
    raw_mv = json.load(f)
print(f"Loaded {{len(raw_mv)}} raw MegaVul entries in {{time.time()-t0:.1f}}s")

CPP_EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")
MAX_LINES_OFFICIAL_NONVUL = 120  # Matches Icyrockton/MegaVul LargeNonVulFunctionFilter.Non_Vul_Function_Line_Threshold

raw_ben_lines, raw_vul_lines, raw_ben_chars, raw_vul_chars = [], [], [], []
dedup_all_txts, dedup_all_y, dedup_all_tier, dedup_all_len, dedup_all_lines, dedup_all_cid = [], [], [], [], [], []
n_non_cpp, n_empty, n_dup_pv, n_dup_self = 0, 0, 0, 0
seen_mv_hashes = set()

for idx_i, item in enumerate(raw_mv):
    fp = str(item.get("file_path", "") or "").lower()
    if not fp.endswith(CPP_EXTS):
        n_non_cpp += 1
        continue
    is_vul = int(bool(item.get("is_vul", False)))
    code = (item.get("func_before") or "") if is_vul == 1 else (item.get("func") or "")
    if not code.strip():
        n_empty += 1
        continue
    n_lines = code.count("\\n") + 1
    n_chars = len(code)
    if is_vul == 1:
        raw_vul_lines.append(n_lines)
        raw_vul_chars.append(n_chars)
    else:
        raw_ben_lines.append(n_lines)
        raw_ben_chars.append(n_chars)

    ch = v4.norm_code_hash(code)
    cid = str(item.get("commit_hash", "") or f"mv_idx_{{idx_i}}")
    if ch in PV_HASHES or (cid in PV_COMMITS):
        n_dup_pv += 1
        continue
    if ch in seen_mv_hashes:
        n_dup_self += 1
        continue
    seen_mv_hashes.add(ch)

    dedup_all_txts.append(code)
    dedup_all_y.append(is_vul)
    dedup_all_tier.append(v4.assign_tier(v4.parse_cwes(item.get("cwe_ids", [])), is_vul))
    dedup_all_len.append(n_chars)
    dedup_all_lines.append(n_lines)
    dedup_all_cid.append(cid)

del raw_mv
gc.collect()

rbl, rvl = np.asarray(raw_ben_lines), np.asarray(raw_vul_lines)
rbc, rvc = np.asarray(raw_ben_chars), np.asarray(raw_vul_chars)
mv_orig_audit = {{
    "raw_cpp_benign_n": int(len(rbl)),
    "raw_cpp_vuln_n": int(len(rvl)),
    "raw_benign_max_lines": int(rbl.max()),
    "raw_benign_p99_lines": int(np.percentile(rbl, 99)),
    "raw_benign_gt120_lines": int((rbl > 120).sum()),
    "raw_benign_max_chars": int(rbc.max()),
    "raw_benign_gt6894_chars": int((rbc > 6894).sum()),
    "raw_vuln_max_lines": int(rvl.max()),
    "raw_vuln_p99_lines": int(np.percentile(rvl, 99)),
    "raw_vuln_gt120_lines": int((rvl > 120).sum()),
    "raw_vuln_max_chars": int(rvc.max()),
    "dropped_non_cpp": n_non_cpp,
    "dropped_empty": n_empty,
    "dropped_dup_vs_primevul": n_dup_pv,
    "dropped_dup_within_megavul": n_dup_self,
}}

# Apply symmetric <= 120 line bound (matching MegaVul's official LargeNonVulFunctionFilter)
all_lines_arr = np.asarray(dedup_all_lines, dtype=np.int32)
all_y_arr = np.asarray(dedup_all_y, dtype=np.int32)
sym_mask = all_lines_arr <= MAX_LINES_OFFICIAL_NONVUL
mv_orig_audit["dedup_gt120_benign_dropped"] = int(((~sym_mask) & (all_y_arr == 0)).sum())
mv_orig_audit["dedup_gt120_vuln_dropped"] = int(((~sym_mask) & (all_y_arr == 1)).sum())

# Deterministic commit-grouped 50/50 valid/test split of ALL deduplicated symmetrically line-bounded MegaVul-C++
sym_idx = np.where(sym_mask)[0]
sym_cids = [dedup_all_cid[i] for i in sym_idx]
uniq_cids = sorted(set(sym_cids))
rng_mv = np.random.RandomState(2026)
perm_c = rng_mv.permutation(len(uniq_cids))
half_c = len(uniq_cids) // 2
va_cset = set(uniq_cids[i] for i in perm_c[:half_c])

megavul = {{"valid": {{"texts": [], "y": [], "tiers": [], "lens": [], "lines": [], "cids": []}},
            "test":  {{"texts": [], "y": [], "tiers": [], "lens": [], "lines": [], "cids": []}}}}
for i in sym_idx:
    sp = "valid" if dedup_all_cid[i] in va_cset else "test"
    megavul[sp]["texts"].append(dedup_all_txts[i])
    megavul[sp]["y"].append(dedup_all_y[i])
    megavul[sp]["tiers"].append(dedup_all_tier[i])
    megavul[sp]["lens"].append(dedup_all_len[i])
    megavul[sp]["lines"].append(dedup_all_lines[i])
    megavul[sp]["cids"].append(dedup_all_cid[i])

for sp in ("valid", "test"):
    for k in ("y", "tiers", "lens", "lines"):
        megavul[sp][k] = np.asarray(megavul[sp][k], dtype=np.int32)
    megavul[sp]["cids"] = np.asarray(megavul[sp]["cids"])
    mv_orig_audit[f"{{sp}}_le120"] = {{
        "n_rows": int(len(megavul[sp]["y"])),
        "n_vuln": int(megavul[sp]["y"].sum()),
        "n_t1": int((megavul[sp]["tiers"] == 1).sum()),
        "n_t2": int((megavul[sp]["tiers"] == 2).sum()),
        "n_commits": int(len(set(megavul[sp]["cids"]))),
        "n_benign_commits": int(len(set(megavul[sp]["cids"][megavul[sp]["y"] == 0]))),
        "max_benign_chars": int(megavul[sp]["lens"][megavul[sp]["y"] == 0].max()),
        "max_vuln_chars": int(megavul[sp]["lens"][megavul[sp]["y"] == 1].max()),
    }}

# Also compute raw unfiltered LengthOnly artifact audit on ALL deduplicated MegaVul (without <= 120 filter)
raw_all_cids = np.asarray(dedup_all_cid)
raw_va_m = np.array([c in va_cset for c in dedup_all_cid])
raw_te_m = ~raw_va_m
raw_len_arr = np.asarray(dedup_all_len, dtype=np.float64)
raw_tier_arr = np.asarray(dedup_all_tier, dtype=np.int32)
raw_blk_audit = v4.calibrate_block_commit_clustered(raw_len_arr[raw_va_m], all_y_arr[raw_va_m], raw_all_cids[raw_va_m])
lam_raw_b = raw_blk_audit["lam_block_commit"]
mv_orig_audit["unfiltered_length_ltt_commit_certified"] = raw_blk_audit["ltt_certified_commit"]
mv_orig_audit["unfiltered_length_ltt_func_certified"] = raw_blk_audit["ltt_certified_func"]
if np.isfinite(lam_raw_b):
    bm_raw = raw_len_arr[raw_te_m] >= lam_raw_b
    mv_orig_audit["unfiltered_length_test_block_prec_pct"] = round(100.0 * float((bm_raw & (all_y_arr[raw_te_m] == 1)).sum()) / max(1, int(bm_raw.sum())), 2)
    mv_orig_audit["unfiltered_length_test_block_n"] = int(bm_raw.sum())

print("PrimeVul clean:", len(df_tr_c), len(df_va_c), len(df_te_c), "| leaked commits:", len(leaked))
print("ORIGINAL MegaVul (megavul.json) Audit:", json.dumps(mv_orig_audit, indent=2))""",

        # Cell 3: Fast L4 Extraction — UniXcoder (512 & 1024) on PrimeVul + CodeBERT/VulBERTa/UniXcoder-1024 on ALL original MegaVul (<= 120 lines)
        """t0 = time.time()
print("[1/4] Extracting UniXcoder-base (L=512 & L=1024) on PrimeVul...")
ux_pv_paths = v4.extract_encoder_embeddings("microsoft/unixcoder-base", texts, [512, 1024], CKPT_DIR, "pv_unixcoder", max_tokens_per_batch=28672)

mv_texts = {"valid": megavul["valid"]["texts"], "test": megavul["test"]["texts"]}
print(f"[2/4] Extracting CodeBERT-base (L=512) on original MegaVul <=120 lines (valid={len(mv_texts['valid'])}, test={len(mv_texts['test'])})...")
cb_mv_paths = v4.extract_encoder_embeddings("microsoft/codebert-base", mv_texts, [512], CKPT_DIR, "mv_orig_codebert", max_tokens_per_batch=32768)

print("[3/4] Extracting VulBERTa-mlm (L=512) on original MegaVul <=120 lines...")
vb_mv_paths = v4.extract_encoder_embeddings("claudios/VulBERTa-mlm", mv_texts, [512], CKPT_DIR, "mv_orig_vulberta", max_tokens_per_batch=32768)

print("[4/4] Extracting UniXcoder-base (L=1024) on original MegaVul <=120 lines...")
ux_mv_paths = v4.extract_encoder_embeddings("microsoft/unixcoder-base", mv_texts, [1024], CKPT_DIR, "mv_orig_unixcoder", max_tokens_per_batch=28672)
print(f"ALL GPU EMBEDDING EXTRACTIONS COMPLETE in {(time.time()-t0)/60:.1f} min!")""",

        # Cell 4: Complete v4 Evaluation Suite
        """t0 = time.time()
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr

# Load all embeddings (PrimeVul clean + paired + Original MegaVul <= 120 lines)
cb_tr = np.load(PV_DIR / "train.npz")["embeddings"][m_tr]
cb_va = np.load(PV_DIR / "valid.npz")["embeddings"][m_va]
cb_te = np.load(PV_DIR / "test.npz")["embeddings"][m_te]
cb_pa = np.load(PV_DIR / "test_paired.npz")["embeddings"]

vb_tr = np.load(PV_DIR / "vulberta_train.npz")["embeddings"][m_tr]
vb_va = np.load(PV_DIR / "vulberta_valid.npz")["embeddings"][m_va]
vb_te = np.load(PV_DIR / "vulberta_test.npz")["embeddings"][m_te]
vb_pa = np.load(PV_DIR / "vulberta_test_paired.npz")["embeddings"]

ux512_tr = np.load(ux_pv_paths[512]["train"])["cls"][m_tr]
ux512_va = np.load(ux_pv_paths[512]["valid"])["cls"][m_va]
ux512_te = np.load(ux_pv_paths[512]["test"])["cls"][m_te]
ux512_pa = np.load(ux_pv_paths[512]["test_paired"])["cls"]

ux1024_tr = np.load(ux_pv_paths[1024]["train"])["cls"][m_tr]
ux1024_va = np.load(ux_pv_paths[1024]["valid"])["cls"][m_va]
ux1024_te = np.load(ux_pv_paths[1024]["test"])["cls"][m_te]
ux1024_pa = np.load(ux_pv_paths[1024]["test_paired"])["cls"]

cb_mv_va = np.load(cb_mv_paths[512]["valid"])["cls"]
cb_mv_te = np.load(cb_mv_paths[512]["test"])["cls"]
vb_mv_va = np.load(vb_mv_paths[512]["valid"])["cls"]
vb_mv_te = np.load(vb_mv_paths[512]["test"])["cls"]
ux_mv_va = np.load(ux_mv_paths[1024]["valid"])["cls"]
ux_mv_te = np.load(ux_mv_paths[1024]["test"])["cls"]

y_tr, y_va, y_te, y_pa = df_tr_c["target"].to_numpy(), df_va_c["target"].to_numpy(), df_te_c["target"].to_numpy(), df_pa["target"].to_numpy()
t_va, t_te = df_va_c["tier"].to_numpy(), df_te_c["tier"].to_numpy()
cid_tr = df_tr_c["commit_id"].to_numpy()
cid_va, cid_te = df_va_c["commit_id"].to_numpy(), df_te_c["commit_id"].to_numpy()
len_tr, len_va, len_te, len_pa = df_tr_c["char_len"].to_numpy(), df_va_c["char_len"].to_numpy(), df_te_c["char_len"].to_numpy(), df_pa["char_len"].to_numpy()

logl_tr = np.log1p(len_tr).reshape(-1, 1)
logl_va = np.log1p(len_va).reshape(-1, 1)
logl_te = np.log1p(len_te).reshape(-1, 1)
logl_pa = np.log1p(len_pa).reshape(-1, 1)

mv_y_va, mv_y_te = megavul["valid"]["y"], megavul["test"]["y"]
mv_t_va, mv_t_te = megavul["valid"]["tiers"], megavul["test"]["tiers"]
mv_l_va, mv_l_te = megavul["valid"]["lens"], megavul["test"]["lens"]
mv_c_va, mv_c_te = megavul["valid"]["cids"], megavul["test"]["cids"]
mv_logl_va, mv_logl_te = np.log1p(mv_l_va).reshape(-1, 1), np.log1p(mv_l_te).reshape(-1, 1)

# ===== ITEM 5 FIX: STRICT TRAIN-ONLY MODEL SELECTION (85/15 commit-grouped split inside train!) =====
print("[Step A] Strict TRAIN-only model selection (commit-grouped 85/15 split inside train, ZERO valid/test use)...")
tr_cids_filled = np.array([c if c else f"tr_row_{i}" for i, c in enumerate(cid_tr)])
uniq_tr_c = sorted(set(tr_cids_filled))
rng_sel = np.random.RandomState(777)
perm_tr = rng_sel.permutation(len(uniq_tr_c))
sel_cset = set(uniq_tr_c[i] for i in perm_tr[:int(0.15 * len(uniq_tr_c))])
m_tr_sel = np.array([c in sel_cset for c in tr_cids_filled])
m_tr_fit = ~m_tr_sel
print(f"  train_fit={int(m_tr_fit.sum())} (vuln={int(y_tr[m_tr_fit].sum())}) | train_sel={int(m_tr_sel.sum())} (vuln={int(y_tr[m_tr_sel].sum())})")

def fit_lin_sel(Xtr_all):
    sc = StandardScaler()
    X1 = sc.fit_transform(Xtr_all[m_tr_fit])
    X2 = sc.transform(Xtr_all[m_tr_sel])
    clf = LogisticRegression(C=0.05, max_iter=500, solver="lbfgs")
    clf.fit(X1, y_tr[m_tr_fit])
    return clf.predict_proba(X2)[:, 1]

sel_candidates = {
    "LengthOnly": len_tr[m_tr_sel].astype(float),
    "CodeBERT_512_PlusLen": fit_lin_sel(np.hstack([cb_tr, logl_tr])),
    "VulBERTa_512_PlusLen": fit_lin_sel(np.hstack([vb_tr, logl_tr])),
    "UniXcoder_512_PlusLen": fit_lin_sel(np.hstack([ux512_tr, logl_tr])),
    "UniXcoder_1024_PlusLen": fit_lin_sel(np.hstack([ux1024_tr, logl_tr])),
    "CB_VB_PlusLen_Lin": fit_lin_sel(np.hstack([cb_tr, vb_tr, logl_tr])),
    "Fusion_3Backbone_Lin": fit_lin_sel(np.hstack([cb_tr, vb_tr, ux1024_tr, logl_tr])),
}
ux_mlp_sel, _ = v4.fit_5seed_gpu_mlp(
    np.hstack([ux1024_tr, logl_tr])[m_tr_fit], y_tr[m_tr_fit],
    {"sel": np.hstack([ux1024_tr, logl_tr])[m_tr_sel]}, seeds=(42, 43, 44, 45, 46)
)
sel_candidates["UniXcoder_1024_PlusLen_MLP5"] = ux_mlp_sel["sel"]

fus_mlp_sel, _ = v4.fit_5seed_gpu_mlp(
    np.hstack([cb_tr, vb_tr, ux1024_tr, logl_tr])[m_tr_fit], y_tr[m_tr_fit],
    {"sel": np.hstack([cb_tr, vb_tr, ux1024_tr, logl_tr])[m_tr_sel]}, seeds=(42, 43, 44, 45, 46)
)
sel_candidates["Fusion_3Backbone_MLP5"] = fus_mlp_sel["sel"]

train_sel_ranking = []
for name, sc_sel in sel_candidates.items():
    auc_s = round(float(roc_auc_score(y_tr[m_tr_sel], sc_sel)), 4)
    lm_s = v4.compute_length_matched_auroc(sc_sel, y_tr[m_tr_sel], len_tr[m_tr_sel], tol_frac=0.05)["length_matched_auroc"]
    train_sel_ranking.append({"model": name, "train_sel_auroc": auc_s, "train_sel_lm_auroc": lm_s})
train_sel_ranking.sort(key=lambda d: (d["train_sel_lm_auroc"], d["train_sel_auroc"]), reverse=True)
headline_selected_on_train = train_sel_ranking[0]["model"]
print("STRICT TRAIN-ONLY SELECTION RANKING:", json.dumps(train_sel_ranking[:6], indent=2))

# ===== FIT FINAL MODELS ON FULL CLEAN PRIMEVUL TRAIN (100% independent of valid & test!) =====
def poly_design(char_lens):
    l = np.log1p(char_lens.astype(np.float64))
    return np.column_stack([np.ones_like(l), l, l**2, l**3])

def residualize_fit_transform(E_tr, l_tr, E_dict, l_dict):
    Z_tr = poly_design(l_tr)
    B, *_ = np.linalg.lstsq(Z_tr, E_tr, rcond=None)
    out = {"train": (E_tr - Z_tr @ B).astype(np.float32)}
    for k, E in E_dict.items():
        out[k] = (E - poly_design(l_dict[k]) @ B).astype(np.float32)
    return out

def fit_lin_probe(X_tr, X_dict, C=0.05):
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_tr)
    clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
    clf.fit(Xtr_s, y_tr)
    return {k: clf.predict_proba(sc.transform(v))[:, 1].astype(np.float64) for k, v in X_dict.items()}

scores_all = {}
scores_all["LengthOnly"] = {
    "valid": len_va.astype(np.float64), "test": len_te.astype(np.float64), "paired": len_pa.astype(np.float64),
    "mv_valid": mv_l_va.astype(np.float64), "mv_test": mv_l_te.astype(np.float64),
}

rich_cols = ["char_len", "line_count", "ws_tokens", "code_tokens"]
X_rich_tr = np.log1p(df_tr_c[rich_cols].to_numpy(dtype=np.float64))
scores_all["LengthRich"] = fit_lin_probe(X_rich_tr, {
    "valid": np.log1p(df_va_c[rich_cols].to_numpy(dtype=np.float64)),
    "test": np.log1p(df_te_c[rich_cols].to_numpy(dtype=np.float64)),
    "paired": np.log1p(df_pa[rich_cols].to_numpy(dtype=np.float64)),
}, C=1.0)

def add_backbone_probes(name, E_tr, E_va, E_te, E_pa, E_mv_va=None, E_mv_te=None):
    d_pure = {"valid": E_va, "test": E_te, "paired": E_pa}
    d_len = {"valid": np.hstack([E_va, logl_va]), "test": np.hstack([E_te, logl_te]), "paired": np.hstack([E_pa, logl_pa])}
    l_map = {"valid": len_va, "test": len_te, "paired": len_pa}
    if E_mv_va is not None:
        d_pure["mv_valid"] = E_mv_va; d_pure["mv_test"] = E_mv_te
        d_len["mv_valid"] = np.hstack([E_mv_va, mv_logl_va]); d_len["mv_test"] = np.hstack([E_mv_te, mv_logl_te])
        l_map["mv_valid"] = mv_l_va; l_map["mv_test"] = mv_l_te
    scores_all[f"{name}_Pure"] = fit_lin_probe(E_tr, d_pure)
    scores_all[f"{name}_PlusLen"] = fit_lin_probe(np.hstack([E_tr, logl_tr]), d_len)
    res_e = residualize_fit_transform(E_tr, len_tr, d_pure, l_map)
    scores_all[f"{name}_Residualized"] = fit_lin_probe(res_e["train"], {k: res_e[k] for k in d_pure})

print("[Step B] Fitting linear probes on full Clean PrimeVul train...")
add_backbone_probes("CodeBERT_512", cb_tr, cb_va, cb_te, cb_pa, cb_mv_va, cb_mv_te)
add_backbone_probes("VulBERTa_512", vb_tr, vb_va, vb_te, vb_pa, vb_mv_va, vb_mv_te)
add_backbone_probes("UniXcoder_512", ux512_tr, ux512_va, ux512_te, ux512_pa)
add_backbone_probes("UniXcoder_1024", ux1024_tr, ux1024_va, ux1024_te, ux1024_pa, ux_mv_va, ux_mv_te)

scores_all["CB_VB_PlusLen_Lin"] = fit_lin_probe(
    np.hstack([cb_tr, vb_tr, logl_tr]),
    {"valid": np.hstack([cb_va, vb_va, logl_va]), "test": np.hstack([cb_te, vb_te, logl_te]),
     "paired": np.hstack([cb_pa, vb_pa, logl_pa]),
     "mv_valid": np.hstack([cb_mv_va, vb_mv_va, mv_logl_va]), "mv_test": np.hstack([cb_mv_te, vb_mv_te, mv_logl_te])}
)
scores_all["Fusion_3Backbone_Lin"] = fit_lin_probe(
    np.hstack([cb_tr, vb_tr, ux1024_tr, logl_tr]),
    {"valid": np.hstack([cb_va, vb_va, ux1024_va, logl_va]), "test": np.hstack([cb_te, vb_te, ux1024_te, logl_te]),
     "paired": np.hstack([cb_pa, vb_pa, ux1024_pa, logl_pa]),
     "mv_valid": np.hstack([cb_mv_va, vb_mv_va, ux_mv_va, mv_logl_va]), "mv_test": np.hstack([cb_mv_te, vb_mv_te, ux_mv_te, mv_logl_te])}
)

print("[Step C] Fitting 5-seed regularized GPU MLP ensembles on full Clean PrimeVul train...")
mlp_5seed_stability = {}
for m_name, Xtr_m, Xd_m in [
    ("UniXcoder_1024_PlusLen_MLP5", np.hstack([ux1024_tr, logl_tr]),
     {"valid": np.hstack([ux1024_va, logl_va]), "test": np.hstack([ux1024_te, logl_te]), "paired": np.hstack([ux1024_pa, logl_pa]),
      "mv_valid": np.hstack([ux_mv_va, mv_logl_va]), "mv_test": np.hstack([ux_mv_te, mv_logl_te])}),
    ("Fusion_3Backbone_MLP5", np.hstack([cb_tr, vb_tr, ux1024_tr, logl_tr]),
     {"valid": np.hstack([cb_va, vb_va, ux1024_va, logl_va]), "test": np.hstack([cb_te, vb_te, ux1024_te, logl_te]), "paired": np.hstack([cb_pa, vb_pa, ux1024_pa, logl_pa]),
      "mv_valid": np.hstack([cb_mv_va, vb_mv_va, ux_mv_va, mv_logl_va]), "mv_test": np.hstack([cb_mv_te, vb_mv_te, ux_mv_te, mv_logl_te])}),
]:
    ens, per_seed = v4.fit_5seed_gpu_mlp(Xtr_m, y_tr, Xd_m, seeds=(42, 43, 44, 45, 46))
    scores_all[m_name] = ens
    pv_aucs = [float(roc_auc_score(y_te, p)) for p in per_seed["test"]]
    pv_lms = [v4.compute_length_matched_auroc(p, y_te, len_te)["length_matched_auroc"] for p in per_seed["test"]]
    mv_aucs = [float(roc_auc_score(mv_y_te, p)) for p in per_seed["mv_test"]]
    mv_lms = [v4.compute_length_matched_auroc(p, mv_y_te, mv_l_te)["length_matched_auroc"] for p in per_seed["mv_test"]]
    mlp_5seed_stability[m_name] = {
        "pv_auroc": [round(float(np.mean(pv_aucs)), 4), round(float(np.std(pv_aucs, ddof=1)), 4)],
        "pv_len_matched_auroc": [round(float(np.mean(pv_lms)), 4), round(float(np.std(pv_lms, ddof=1)), 4)],
        "mv_auroc": [round(float(np.mean(mv_aucs)), 4), round(float(np.std(mv_aucs, ddof=1)), 4)],
        "mv_len_matched_auroc": [round(float(np.mean(mv_lms)), 4), round(float(np.std(mv_lms, ddof=1)), 4)],
    }

# ===== STEP D: COMPLETE EVALUATION =====
print("[Step D] Running complete evaluation (recalibrated guard, McNemar + commit bootstrap CIs, 500-split sensitivity, Track 2)...")
KEY_PARETO_MODELS = {"CodeBERT_512_PlusLen", "CB_VB_PlusLen_Lin", "Fusion_3Backbone_Lin", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5"}
results = {
    "megavul_original_audit": mv_orig_audit,
    "train_only_model_selection": train_sel_ranking,
    "headline_model_selected_on_train": headline_selected_on_train,
    "clustered_fpr_monte_carlo_sim": v4.simulate_clustered_fpr_failure(n_commits=614, m_per_commit=34, p=0.005, rho=0.05, delta=0.0125, n_trials=500),
    "mlp_5seed_stability": mlp_5seed_stability,
    "models": {},
    "joint_bootstrap_vs_len": {},
    "multi_split_500": {},
    "track2_chronological": {},
}

for name, sd in scores_all.items():
    sv, st, sp = sd["valid"], sd["test"], sd["paired"]
    lm_va = v4.compute_length_matched_auroc(sv, y_va, len_va)
    lm_te = v4.compute_length_matched_auroc(st, y_te, len_te)
    pv_gates = v4.eval_single_split_complete(sv, y_va, t_va, cid_va, len_va, st, y_te, t_te, cid_te, len_te)
    B_eq = 2000 if name in KEY_PARETO_MODELS else 0
    pv_eq = v4.eval_equal_autopass_with_ci(st, len_te.astype(float), y_te, t_te, cid_te, B=B_eq) if name != "LengthOnly" else v4.eval_equal_autopass_with_ci(st, len_te.astype(float), y_te, t_te, cid_te, B=0)
    entry = {
        "valid_auroc": round(float(roc_auc_score(y_va, sv)), 4),
        "valid_len_matched_auroc": lm_va["length_matched_auroc"],
        "test_auroc": round(float(roc_auc_score(y_te, st)), 4),
        "test_auprc": round(float(average_precision_score(y_te, st)), 4),
        "within_quintile_auroc": lm_te["within_quintile_auroc"],
        "length_matched_auroc": lm_te["length_matched_auroc"],
        "spearman_len": round(float(spearmanr(st, len_te).statistic), 4),
        "paired": v4.eval_paired_exact(sp, y_pa),
        "pv_gates": pv_gates,
        "pv_equal_autopass": pv_eq,
    }
    if "mv_valid" in sd:
        mv_sv, mv_st = sd["mv_valid"], sd["mv_test"]
        mv_lm = v4.compute_length_matched_auroc(mv_st, mv_y_te, mv_l_te)
        mv_gates = v4.eval_single_split_complete(mv_sv, mv_y_va, mv_t_va, mv_c_va, mv_l_va, mv_st, mv_y_te, mv_t_te, mv_c_te, mv_l_te)
        mv_eq = v4.eval_equal_autopass_with_ci(mv_st, mv_l_te.astype(float), mv_y_te, mv_t_te, mv_c_te, B=B_eq)
        entry["megavul_le120"] = {
            "test_auroc": round(float(roc_auc_score(mv_y_te, mv_st)), 4),
            "test_auprc": round(float(average_precision_score(mv_y_te, mv_st)), 4),
            "within_quintile_auroc": mv_lm["within_quintile_auroc"],
            "length_matched_auroc": mv_lm["length_matched_auroc"],
            "gates": mv_gates,
            "equal_autopass": mv_eq,
        }
    results["models"][name] = entry

# Joint calibration+test commit bootstrap (B=1,000) on PrimeVul & Original MegaVul <= 120 lines
BOOT_MODELS = ["CodeBERT_512_PlusLen", "UniXcoder_1024_PlusLen", "CB_VB_PlusLen_Lin", "Fusion_3Backbone_Lin", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5"]
for name in BOOT_MODELS:
    sd = scores_all[name]
    jb_pv = v4.joint_cal_test_commit_bootstrap(sd["valid"], y_va, t_va, cid_va, len_va, sd["test"], y_te, t_te, cid_te, len_te, B=1000)
    jb_mv = v4.joint_cal_test_commit_bootstrap(sd["mv_valid"], mv_y_va, mv_t_va, mv_c_va, mv_l_va, sd["mv_test"], mv_y_te, mv_t_te, mv_c_te, mv_l_te, B=1000)
    results["joint_bootstrap_vs_len"][name] = {"primevul": jb_pv, "megavul_le120": jb_mv}

# 500-split sensitivity & overshoot study
pv_y_pool = np.concatenate([y_va, y_te])
pv_t_pool = np.concatenate([t_va, t_te])
pv_c_pool = np.concatenate([cid_va, cid_te])
pv_l_pool = np.concatenate([len_va, len_te])

mv_y_pool = np.concatenate([mv_y_va, mv_y_te])
mv_t_pool = np.concatenate([mv_t_va, mv_t_te])
mv_c_pool = np.concatenate([mv_c_va, mv_c_te])
mv_l_pool = np.concatenate([mv_l_va, mv_l_te])

MULTI_MODELS = ["LengthOnly", "CodeBERT_512_PlusLen", "VulBERTa_512_PlusLen", "UniXcoder_1024_PlusLen", "CB_VB_PlusLen_Lin", "Fusion_3Backbone_Lin", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5"]
for name in MULTI_MODELS:
    sd = scores_all[name]
    ms_pv = v4.multi_split_sensitivity_study(np.concatenate([sd["valid"], sd["test"]]), pv_y_pool, pv_t_pool, pv_c_pool, pv_l_pool, n_splits=500)
    ms_mv = v4.multi_split_sensitivity_study(np.concatenate([sd["mv_valid"], sd["mv_test"]]), mv_y_pool, mv_t_pool, mv_c_pool, mv_l_pool, n_splits=500)
    results["multi_split_500"][name] = {"primevul": ms_pv, "megavul_le120": ms_mv}

# Track 2 chronological 10-block expanding-window (fixed scorer trained once on Clean PrimeVul train)
df_pool_t2 = pd.concat([df_va_c.assign(_pidx=np.arange(len(df_va_c))), df_te_c.assign(_pidx=len(df_va_c) + np.arange(len(df_te_c)))], ignore_index=True)
dated_mask = (df_pool_t2["cve_year"] > 0).to_numpy()
df_t2 = df_pool_t2[dated_mask].sort_values(["cve_year", "cve_num", "idx"]).reset_index(drop=True)
t2_pidx = df_t2["_pidx"].to_numpy()
t2_y, t2_t = df_t2["target"].to_numpy(), df_t2["tier"].to_numpy()
blocks = np.array_split(np.arange(len(df_t2)), 11)
for name in MULTI_MODELS:
    s_pool = np.concatenate([scores_all[name]["valid"], scores_all[name]["test"]])[t2_pidx]
    b_pt_ap, b_pt_t1, b_pt_t2, b_sm_t1, b_sm_t2 = [], [], [], [], []
    for bi in range(1, 11):
        cal_i = np.concatenate(blocks[:bi])
        te_i = blocks[bi]
        l1, _, _ = v4.calibrate_rcps_pass_func(s_pool[cal_i][t2_t[cal_i] == 1], 0.05, 0.0125)
        l2, _, _ = v4.calibrate_rcps_pass_func(s_pool[cal_i][t2_t[cal_i] == 2], 0.05, 0.0125)
        lsm, _, _ = v4.calibrate_rcps_pass_func(s_pool[cal_i][t2_y[cal_i] == 1], 0.05, 0.05, conformal_exp=True)
        st_b, yt_b, tt_b = s_pool[te_i], t2_y[te_i], t2_t[te_i]
        pm_pt, pm_sm = (st_b <= min(l1, l2)), (st_b <= lsm)
        b_pt_ap.append(100.0 * float(pm_pt.mean()))
        b_pt_t1.append(100.0 * float((pm_pt & (tt_b == 1)).sum()) / max(1, int((tt_b == 1).sum())))
        b_pt_t2.append(100.0 * float((pm_pt & (tt_b == 2)).sum()) / max(1, int((tt_b == 2).sum())))
        b_sm_t1.append(100.0 * float((pm_sm & (tt_b == 1)).sum()) / max(1, int((tt_b == 1).sum())))
        b_sm_t2.append(100.0 * float((pm_sm & (tt_b == 2)).sum()) / max(1, int((tt_b == 2).sum())))
    results["track2_chronological"][name] = {
        "mean_pt_autopass_pct": round(float(np.mean(b_pt_ap)), 2),
        "mean_pt_esc_t1_pct": round(float(np.mean(b_pt_t1)), 2),
        "mean_pt_esc_t2_pct": round(float(np.mean(b_pt_t2)), 2),
        "mean_sm_esc_t1_pct": round(float(np.mean(b_sm_t1)), 2),
        "mean_sm_esc_t2_pct": round(float(np.mean(b_sm_t2)), 2),
        "blocks_pt_t1_gt_5pct": int(sum(x > 5.0 for x in b_pt_t1)),
        "blocks_sm_t1_gt_5pct": int(sum(x > 5.0 for x in b_sm_t1)),
    }

(RES_DIR / "v4_all_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

# Compact CSV summary
rows_csv = []
for name, e in results["models"].items():
    pt5 = e["pv_gates"]["PT_RCPS_a5"]
    grd = e["pv_gates"]["PT_RCPS_MinLenGuard_Recal"]
    mv = e.get("megavul_le120", {})
    mv_pt = mv.get("gates", {}).get("PT_RCPS_a5", {})
    rows_csv.append({
        "model": name,
        "val_auc": e["valid_auroc"], "val_lm": e["valid_len_matched_auroc"],
        "te_auc": e["test_auroc"], "te_auprc": e["test_auprc"],
        "te_wq": e["within_quintile_auroc"], "te_lm": e["length_matched_auroc"],
        "rho": e["spearman_len"],
        "pair_win": e["paired"]["paired_win_pct"], "pair_p": e["paired"]["p_two_sided_vs_50pct"],
        "pt5_pass": pt5["auto_pass_pct"], "pt5_eAll": pt5["esc_all_pct"], "pt5_eT1": pt5["esc_t1_pct"],
        "pt5_eT2": pt5["esc_t2_pct"], "pt5_q1": pt5["q1_esc_pct"],
        "recal_grd_pass": grd["auto_pass_pct"], "recal_grd_eAll": grd["esc_all_pct"], "recal_grd_q1": grd["q1_esc_pct"],
        "mv_auc": mv.get("test_auroc"), "mv_lm": mv.get("length_matched_auroc"),
        "mv_pt5_pass": mv_pt.get("auto_pass_pct"), "mv_pt5_eT1": mv_pt.get("esc_t1_pct"),
    })
pd.DataFrame(rows_csv).to_csv(RES_DIR / "v4_summary_tables.csv", index=False)

print(f"V4 SUITE COMPLETE in {(time.time()-t0)/60:.1f} min!")
print("Headline selected strictly on TRAIN_SEL:", headline_selected_on_train)
print(pd.DataFrame(rows_csv).to_string(index=False))

# Print headline equal-auto-pass @10% & @20% with McNemar & Bootstrap CIs
print("\\n=== HEADLINE EQUAL-AUTO-PASS (ORIGINAL MEGAVUL <= 120 LINES) ===")
for mname in ["CodeBERT_512_PlusLen", "CB_VB_PlusLen_Lin", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5"]:
    for r in results["models"][mname]["megavul_le120"]["equal_autopass"]:
        if r["target_autopass_pct"] in (10, 20, 30):
            print(mname, f"@{r['target_autopass_pct']}%:", f"model={r['k_all_model']}/{r['n_all']} ({r['esc_all_pct']}%) vs len={r['k_all_len']}/{r['n_all']} ({r['esc_all_len_pct']}%) | McNemar p={r['mcnemar_all_p']} | Boot dEscAll={r.get('boot_delta_esc_all_pp')}")

print("\\n=== RECALIBRATED MIN-LENGTH GUARD (L_min=183) ON PRIMEVUL ===")
for mname in ["LengthOnly", "LengthRich", "CodeBERT_512_PlusLen", "VulBERTa_512_PlusLen", "CB_VB_PlusLen_Lin", "Fusion_3Backbone_Lin", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5"]:
    g = results["models"][mname]["pv_gates"]["PT_RCPS_MinLenGuard_Recal"]
    print(f"  {mname:28s}: recal_pass={g['auto_pass_pct']:5.2f}% | eAll={g['esc_all_pct']:.2f}% | eT1={g['esc_t1_pct']:.2f}% | eT2={g['esc_t2_pct']:.2f}% | q1={g['q1_esc_pct']:.2f}%")

# Emit compact gzip+b64 of v4_all_results.json in 25k-char chunks for clean retrieval
raw_json_b = (RES_DIR / "v4_all_results.json").read_bytes()
gz_b64 = base64.b64encode(gzip.compress(raw_json_b, compresslevel=9)).decode("ascii")
print(f"\\n=== V4_JSON_GZ_B64_START len={len(gz_b64)} ===")
for i in range(0, len(gz_b64), 4000):
    print(gz_b64[i:i+4000])
print("=== V4_JSON_GZ_B64_END ===")
""",
    ]

    out_path = Path(__file__).parent / "v4_colab_cells.json"
    out_path.write_text(json.dumps(cells, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(cells)} cells, payload={len(b64)} chars)")



if __name__ == "__main__":
    build_v4_cells()
