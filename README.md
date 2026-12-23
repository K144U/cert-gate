# CERT-Gate

Code and result files for the paper "Auditing Risk-Controlled Vulnerability Triage: Commit Clustering, Pipeline Artifacts and Strong Simple Baselines Under CERT-Gate" by Sankalp Pathak.

CERT-Gate takes any fixed risk score for C/C++ functions and sets two cutoffs on held-out commits: one to pass low-risk functions and one to block high-risk functions. Everything in between goes to a person. The error bounds count commits, not single functions. The paper uses the gate to audit PrimeVul v0.1 and the April 2024 release of MegaVul.

## What is here

| Path | Content |
|---|---|
| `src/v5_audit_suite.py` | The gate: bounds, cutoffs and evaluation |
| `src/prep_data.py`, `src/hygiene_counts.py` | Clean splits and the counts in the data table |
| `src/embed.py`, `src/fit_scorers.py` | Frozen embeddings and scorers |
| `src/run_v6.py` | All experiments, one section and one scorer at a time |
| `src/make_paper_assets.py`, `src/generate_paper_figures.py` | Every number, table and figure in the paper |
| `src/sqj_data.py`, `src/make_sqj_figures.py` | Extra measurements and the 15 figures of the journal version |
| `src/check_sqj.py`, `src/flatten_sqj.py`, `src/build_sqj.sh`, `src/latex_sqj.sh` | Claim checks and build of the journal version (these need the paper source, which is not stored here) |
| `src/check_paper.py`, `src/compare_gate_fix.py`, `src/check_embedding_paths.py` | Checks |
| `src/run_unixcoder.sh`, `src/residual_pairs.py` | The UniXcoder and 3-backbone models, and the test with the length trend removed |
| `src/build_v4_colab.py`, `src/build_v5_colab.py`, `src/v4_final_suite.py` | The earlier run (Colab), kept as a record |
| `results/v6/` | Results behind the paper |
| `results/v4_*`, `results/v5_*` | Results of the earlier run |

## Data

Nothing from the datasets is stored here. Download:

- PrimeVul v0.1 with CodeBERT and VulBERTa embeddings: Hugging Face dataset `db-d2/primevul-codebert-embeddings`, into `data/primevul/`
- MegaVul, April 2024 release: `megavul.json` from the Hugging Face mirror `tronganhwork/CoVulPecker-Megavul`, into `data/megavul/`. The dataset is by Ni et al. (MSR 2024).

## Running it

Python 3.12. A GPU is needed only for `embed.py`.

```
pip install -r requirements.txt
mkdir -p data/cache data/embeddings data/scores data/models results/v6
python src/prep_data.py primevul
python src/prep_data.py megavul
python src/hygiene_counts.py

# embeddings for MegaVul; CERTGATE_DOWNLOAD=1 fetches the pinned encoders the first time
CERTGATE_DOWNLOAD=1 python src/embed.py mv codebert 512
python src/embed.py mv vulberta 512
# UniXcoder, both datasets
python src/embed.py pv unixcoder 1024
python src/embed.py mv unixcoder 1024
bash src/run_unixcoder.sh

# one scorer
python src/fit_scorers.py fit CodeBERT_512_PlusLen
python src/fit_scorers.py score_mv CodeBERT_512_PlusLen
python src/run_v6.py model CodeBERT_512_PlusLen
python src/run_v6.py splits mv:CodeBERT_512_PlusLen

# tables, figures and checks from the result files (needs data/cache)
python src/generate_paper_figures.py
python src/make_sqj_figures.py
python src/check_paper.py
```

`run_v6.py` sections: `train_scores`, `model`, `sim`, `boot`, `splits`, `bowdiff`, `within`, `track2`, `block`, `shift`. `boot`, `splits` and `bowdiff` take `pv:NAME` or `mv:NAME`.

## Known limits

- All scorers in `results/v6/` use the corrected gate. The files `results/v5_*` and `results/v4_*` do not: that run placed the limit of the commit-level bound slightly too low.
- The earlier run also encoded MegaVul for VulBERTa with a different tokenizer than PrimeVul. Its MegaVul results for VulBERTa and for the models that contain it are wrong and are not used in the paper. They remain in `results/v5_all_results.json` as a record.
- Two of the checks in `check_paper.py` fail. They compare refitted models with values printed in an earlier draft. The scores of that draft were not saved, so the refits differ slightly.

## License

MIT, see `LICENSE`. It covers the code and result files here. PrimeVul, MegaVul and the encoder models have their own licenses.
