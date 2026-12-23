"""Which tokenizer produced the printed MegaVul numbers? python src/diagnose_mv_tokenizer.py {clang,plain,codebert}
clang and plain are VulBERTa with and without its Clang pre-tokenizer."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/pydeps")]
import joblib, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast
from embed import IDS

mode = sys.argv[1]
d = pd.read_parquet(ROOT / "data/cache/mv_test.parquet", columns=["y", "chars", "func"])
d = pd.concat([d[d.y == 1], d[d.y == 0].sample(15000, random_state=0)]).sort_values("chars")
cb = mode == "codebert"
p = IDS["codebert" if cb else "vulberta"]
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True) if mode != "plain" else \
    PreTrainedTokenizerFast(tokenizer_file=p + "/tokenizer.json", pad_token="<pad>")
m = AutoModel.from_pretrained(p, dtype=torch.bfloat16).cuda().eval()
t, out, i, txt = time.time(), [], 0, d.func.tolist()
with torch.inference_mode():
    while i < len(txt):
        n = max(8, min(128, 24576 // min(512, len(txt[min(i + 64, len(txt) - 1)]) // 3 + 24)))
        e = tok(txt[i:i + n], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        out.append(m(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).last_hidden_state[:, 0].float().cpu().numpy()); i += n
X = np.hstack([np.vstack(out), np.log1p(d.chars.to_numpy()).reshape(-1, 1)])
k = joblib.load(ROOT / "data/models" / ("CodeBERT_512_PlusLen.joblib" if cb else "VulBERTa_512_PlusLen.joblib"))
s = k["clf"].predict_proba(k["scaler"].transform(X))[:, 1]
y, rng = d.y.to_numpy(), np.random.default_rng(0)
b = [roc_auc_score(y[j], s[j]) for j in (rng.integers(0, len(y), len(y)) for _ in range(200))]
r = dict(tokenizer=mode, n=len(d), seconds=round(time.time() - t), auroc=float(roc_auc_score(y, s)), se=float(np.std(b)),
         printed_auroc=0.7144 if cb else 0.6522, length_only_auroc=float(roc_auc_score(y, d.chars)))
(ROOT / f"results/mv_tokenizer_{mode}.json").write_text(json.dumps(r, indent=2)); print(r)
