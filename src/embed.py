"""Frozen-encoder CLS embeddings, same settings as cell 3 of build_v5_colab.py, saved in resumable 20,000-row parts.

python src/embed.py {pv,mv} {unixcoder,codebert,vulberta} MAX_LEN
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "tools/hf_cache"))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import v5_audit_suite as v5

from huggingface_hub import snapshot_download
# pinned copies; set CERTGATE_DOWNLOAD=1 the first time to fetch microsoft/unixcoder-base, microsoft/codebert-base and claudios/VulBERTa-mlm
IDS = {k: snapshot_download(m, revision=r, cache_dir=str(ROOT / "tools/hf_cache"), local_files_only=not os.environ.get("CERTGATE_DOWNLOAD")) for k, m, r in (
    ("unixcoder", "microsoft/unixcoder-base", "5604afdc964f6c53782a6813140ade5216b99006"),
    ("codebert", "microsoft/codebert-base", "3b0952feddeffad0063f274080e3c23d75e7eb39"),
    ("vulberta", "claudios/VulBERTa-mlm", "6a401a6148e1ee4b80d3ae45598326e6aeaebee2"))}
PART = 20000


def main(corpus, enc, max_len):
    out = ROOT / "data/embeddings"
    parts, sizes = {}, {}
    for sp in (("train", "valid", "test", "test_paired") if corpus == "pv" else ("valid", "test")):
        if (out / f"{corpus}_{enc}_L{max_len}_{sp}.npy").exists():
            continue
        t = pd.read_parquet(ROOT / f"data/cache/{corpus}_{sp}.parquet", columns=["func"]).func.tolist()
        sizes[sp] = range(0, len(t), PART)
        parts.update({f"{sp}_part{i // PART:03d}": t[i:i + PART] for i in sizes[sp]})
    if not parts:
        return
    # The stored PrimeVul VulBERTa embeddings were made without its Clang pre-tokenizer, so MegaVul must be too
    # (results/embedding_path_check.json).
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=IDS[enc] + "/tokenizer.json", pad_token="<pad>") if enc == "vulberta" else None
    p = v5.extract_encoder_fast(IDS[enc], parts, max_len, out, f"{corpus}_{enc}", max_tokens_per_batch=24576, tok=tok)
    for sp, r in sizes.items():
        np.save(out / f"{corpus}_{enc}_L{max_len}_{sp}.npy", np.vstack([np.load(p[f"{sp}_part{i // PART:03d}"]) for i in r]))
        print("joined", sp, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
