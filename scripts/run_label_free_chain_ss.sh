#!/bin/bash
# Whole training chain with MODEL-PREDICTED outlines (no human outlines beyond the ~100 used to train the segmentation network).
# Steps: tracker -> heads -> refined training fields -> wedge features -> circuits -> reference windows -> validation windows -> scoring.
cd "$(dirname "$0")/.."
mkdir -p logs/label_free_ss
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TPN_PRED_MASKS=data/cache/pred_masks_seg_ss_r2 TPN_SUFFIX=_ss TPN_TRACKER=trk7_ss TPN_HEADS=lna_shared_cavity_ss
run() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*" >&2; sleep 180; done; return 1; }
L=logs/label_free_ss
run .venv/bin/python scripts/train_tracker.py configs/trk7_ss.yaml > $L/tracker.log 2>&1 || exit 1
for s in 0 1 2; do run .venv/bin/python scripts/train_local_adult.py shared cavity $s 3000 > $L/heads_s$s.log 2>&1 || exit 1; done
run .venv/bin/python -m scripts.cache_fields trk7_ss echonet TRAIN 2500 adult_train_ss 0 2500 > $L/fields_train.log 2>&1 || exit 1
run .venv/bin/python -m scripts.make_wedge_feats TRAIN 2500 > $L/wedge_feats.log 2>&1 || exit 1
run .venv/bin/python -m scripts.train_circuits_all > $L/circuits.log 2>&1 || exit 1
run .venv/bin/python -m scripts.multibeat_auto TRAIN 2500 refss_a 0 10 250 seg_ss_r2 > $L/ref_a.log 2>&1 &
run .venv/bin/python -m scripts.multibeat_auto TRAIN 2500 refss_b 5 10 250 seg_ss_r2 > $L/ref_b.log 2>&1 &
wait
.venv/bin/python - <<'PY'
import numpy as np
a=np.load('data/cache/multibeat_refss_a.npz'); b=np.load('data/cache/multibeat_refss_b.npz')
np.savez('data/cache/multibeat_refss.npz', brk=np.concatenate([a['brk'],b['brk']]), feats=np.concatenate([a['feats'],b['feats']]), cavr=np.concatenate([a['cavr'],b['cavr']])); print('reference windows', len(a['brk'])+len(b['brk']))
PY
run .venv/bin/python -m scripts.multibeat_auto VAL 1300 lfss_dev 0 2 2000 seg_ss_r2 > $L/val_dev.log 2>&1 &
run .venv/bin/python -m scripts.multibeat_auto VAL 1300 lfss_check 1 2 2000 seg_ss_r2 > $L/val_check.log 2>&1 &
wait
TPN_CIRC=circ_adultW_all_shared_ss TPN_REF=multibeat_refss .venv/bin/python -m scripts.multibeat_eval reports/improve/labelfree_ss lfss > $L/eval.log 2>&1
echo "label-free chain finished $(date)" > $L/DONE
