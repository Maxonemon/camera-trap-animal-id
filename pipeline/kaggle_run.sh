#!/bin/bash
# Runs the whole 4-stage pipeline in one Kaggle "Save Version" (T4 x2, internet on, ~8-9 h).
# Expects: cwd = capstone folder (code.py, data/subset.csv, data/SnapshotSerengeti_v2_1_images.csv), env SN_MODEL set.
# Outputs: /kaggle/working/pipeline/{stage1,stage2,stage3,stage1_allframes} (kept in the version's Output tab).
# Usage: bash pipeline/kaggle_run.sh            (quick check first, then the full run)
#        bash pipeline/kaggle_run.sh quick      (quick check only)
OUT=/kaggle/working/pipeline
SCR=/kaggle/temp/scratch
P="python pipeline"
mkdir -p $OUT
stamp() { echo "=== $(date -u '+%H:%M:%S') $*"; }

# ---------- quick check (~15 min): every stage on a few photos; stop if anything breaks ----------
set -e
stamp quick stage1
$P/stage1_megadetector_crops.py --quick --out $OUT/stage1 --scratch $SCR
stamp quick stage2
$P/stage2_split_balance.py --stage1 $OUT/stage1_quick
stamp quick stage3
$P/stage3_train_classifier.py --quick --stage1 $OUT/stage1_quick --out $OUT/stage3 --local /kaggle/temp/crops_quick --workers 2
stamp quick allframes
$P/stage1_megadetector_crops.py --quick --frames all --frames_only_other --splits val,test \
    --split_csv $OUT/stage2_quick/split_photos.csv --out $OUT/stage1 --scratch $SCR
stamp quick stage4
$P/stage4_inference.py eval --run $OUT/stage3/convnext_t_quick --frames $OUT/stage1_quick_allframes \
    --local /kaggle/temp/crops_frames_quick --workers 2
set +e
[ "$1" == "quick" ] && exit 0

# ---------- Stage 1 full: train split on GPU 0, val+test on GPU 1 at the same time ----------
stamp stage1 full
CUDA_VISIBLE_DEVICES=0 $P/stage1_megadetector_crops.py --splits train --out $OUT/stage1 --scratch $SCR --threads 16 > $OUT/s1_train.out 2>&1 &
A=$!
CUDA_VISIBLE_DEVICES=1 $P/stage1_megadetector_crops.py --splits val,test --out $OUT/stage1 --scratch $SCR --threads 16 > $OUT/s1_valtest.out 2>&1 &
B=$!
wait $A; wait $B
tail -n 3 $OUT/s1_train.out; tail -n 3 $OUT/s1_valtest.out
# all chunks are done now: this pass only merges them into one photos_md.csv / cropped_metadata.csv
$P/stage1_megadetector_crops.py --out $OUT/stage1 --scratch $SCR
stamp stage2
$P/stage2_split_balance.py --stage1 $OUT/stage1

# ---------- Stage 3 on GPU 0 while the other photos of each val/test event go through MegaDetector on GPU 1 ----------
stamp stage3 + allframes
CUDA_VISIBLE_DEVICES=1 $P/stage1_megadetector_crops.py --frames all --frames_only_other --splits val,test \
    --split_csv $OUT/stage2/split_photos.csv --out $OUT/stage1 --scratch $SCR --threads 8 > $OUT/s1_allframes.out 2>&1 &
C=$!
CUDA_VISIBLE_DEVICES=0 $P/stage3_train_classifier.py --stage1 $OUT/stage1 --out $OUT/stage3 --run convnext_t \
    --epochs 25 --local /kaggle/temp/crops --workers 3
wait $C
tail -n 3 $OUT/s1_allframes.out

# ---------- Stage 4: sequence voting ----------
stamp stage4
$P/stage4_inference.py eval --run $OUT/stage3/convnext_t --frames $OUT/stage1_allframes --local /kaggle/temp/crops_frames --tta
stamp done
