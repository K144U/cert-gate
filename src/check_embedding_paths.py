"""Fix 4, step 1. Embed about 200 functions found in both corpora through the MegaVul path and compare them with PrimeVul's.

CodeBERT and VulBERTa: compared with the stored third-party PrimeVul files. UniXcoder: PrimeVul path of this project.
Writes results/embedding_path_check.json.
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_CACHE"] = str(ROOT / "tools/hf_cache")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/pydeps")]
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast
import fit_scorers as F
from embed import IDS

sh = pd.read_parquet(ROOT / "data/cache/mv_shared_with_pv.parquet")
te = pd.read_parquet(ROOT / "data/cache/pv_test.parquet", columns=["code_hash", "func", "chars"]).reset_index(names="pos")
j = te.merge(sh, on="code_hash", suffixes=("_pv", "_mv")).drop_duplicates("code_hash")
same = j[j.func_pv == j.func_mv]
s = same.sample(200, random_state=0)
print(f"in both corpora (PrimeVul test): {len(j)}, byte-identical: {len(same)}, sampled 200, median chars {s.chars.median():.0f}")


def run(enc, txt, max_len, dtype, bs, pad, plain=False):
    tok = PreTrainedTokenizerFast(tokenizer_file=IDS[enc] + "/tokenizer.json", pad_token="<pad>") if plain else \
        AutoTokenizer.from_pretrained(IDS[enc], trust_remote_code=True)
    m = AutoModel.from_pretrained(IDS[enc], torch_dtype=dtype, trust_remote_code=True).cuda().eval()
    out, ids = [], None
    with torch.inference_mode():
        for i in range(0, len(txt), bs):
            e = tok(txt[i:i + bs], padding=pad, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
            ids = e["input_ids"][0, :12].tolist() if ids is None else ids
            out.append(m(**e).last_hidden_state[:, 0].float().cpu().numpy())
    print(enc, type(tok).__name__, "first ids", ids, tok.convert_ids_to_tokens(ids))
    del m; torch.cuda.empty_cache()
    return np.vstack(out)


def cmp(a, b):
    c = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    r = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return dict(cosine_min=float(c.min()), cosine_median=float(np.median(c)), rel_diff_median=float(np.median(r)), rel_diff_max=float(r.max()))


res, bf = {}, torch.bfloat16
for enc in ("codebert", "vulberta"):
    ref = F.emb(enc, "test")[s.pos.to_numpy()]
    res[enc + "_megavul_path_vs_stored_primevul"] = cmp(run(enc, s.func_mv.tolist(), 512, bf, 32, True), ref)
    res[enc + "_fp32_fixed_padding_vs_stored_primevul"] = cmp(run(enc, s.func_mv.tolist(), 512, torch.float32, 8, "max_length"), ref)
res["vulberta_without_clang_vs_stored_primevul"] = cmp(run("vulberta", s.func_mv.tolist(), 512, bf, 32, True, plain=True), ref)
srt = s.sort_values("chars")
a = run("unixcoder", s.func_mv.tolist(), 1024, bf, 16, True)
b = pd.DataFrame(run("unixcoder", srt.func_pv.tolist(), 1024, bf, 8, True), index=srt.index).loc[s.index].to_numpy()
res["unixcoder_megavul_path_vs_primevul_path"] = cmp(a, b)
res["unixcoder_bf16_vs_fp32"] = cmp(a, run("unixcoder", s.func_mv.tolist(), 1024, torch.float32, 8, True))
(ROOT / "results/embedding_path_check.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
