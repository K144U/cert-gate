#!/bin/bash
# Fit, score and test the four models that use UniXcoder, as soon as their embeddings exist. Run: bash src/run_unixcoder.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONIOENCODING=utf-8
U=UniXcoder_1024_PlusLen; FL=Fusion_3Backbone_Lin; UM=UniXcoder_1024_PlusLen_MLP5; FM=Fusion_3Backbone_MLP5; E=data/embeddings
until [ -s $E/pv_unixcoder_L1024_test_paired.npy ]; do sleep 10; done; sleep 5
for n in $U $FL; do OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 python src/fit_scorers.py fit $n || exit 1; done
# sections that need PrimeVul only
for n in $U $FL; do echo train_scores $n; echo sim $n; echo within $n; echo track2 $n; echo splits pv:$n; echo bowdiff pv:$n; echo boot pv:$n; done | OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 xargs -P 3 -L 1 python src/run_v6.py || exit 1
until [ -s $E/mv_unixcoder_L1024_test.npy ]; do sleep 10; done; sleep 20
for n in $UM $FM; do python src/fit_scorers.py fit $n || exit 1; done
for n in $U $FL $UM $FM; do python src/fit_scorers.py score_mv $n || exit 1; done
for n in $UM $FM; do python src/run_v6.py train_scores $n || exit 1; done
{ for n in $UM $FM; do echo sim $n; echo within $n; echo track2 $n; echo splits pv:$n; echo bowdiff pv:$n; echo boot pv:$n; done
  for n in $U $FL $UM $FM; do echo model $n; echo block $n; echo shift $n; echo splits mv:$n; echo bowdiff mv:$n; echo boot mv:$n; done; } | OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 xargs -P 3 -L 1 python src/run_v6.py || exit 1
echo ALL_DONE
