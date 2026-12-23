#!/bin/bash
# Finishes a kaggle_run.sh run that stopped in Stage 1 (Version 6: 16 train chunks left after a truncated photo).
# Needs the earlier version's output attached as notebook input (it holds pipeline/stage1/chunks and
# pipeline/stage1_allframes/chunks). Same cwd / SN_MODEL as kaggle_run.sh.
# Usage: bash pipeline/kaggle_resume.sh [epochs]      (default 20)
OUT=/kaggle/working/pipeline
SCR=/kaggle/temp/scratch
P="python pipeline"
EPOCHS=${1:-20}
stamp() { echo "=== $(date -u '+%H:%M:%S') $*"; }

CH=$(find /kaggle/input /kaggle/usr/lib -maxdepth 7 -type d -path '*pipeline/stage1/chunks' 2>/dev/null | head -1)
[ -z "$CH" ] && { echo "earlier output not found under /kaggle/input or /kaggle/usr/lib"; exit 1; }
SRC=$(dirname $(dirname "$CH"))
stamp copy earlier chunks from $SRC
mkdir -p $OUT/stage1 $OUT/stage1_allframes/chunks
cp -r $SRC/stage1/chunks $OUT/stage1/
# all-frames: keep only test chunks (test cameras never change); val chunks belong to the old Stage 2 split
cp $SRC/stage1_allframes/chunks/test_* $OUT/stage1_allframes/chunks/ 2>/dev/null
echo "stage1 chunks done: $(ls $OUT/stage1/chunks/*.done | wc -l) | allframes test chunks done: $(ls $OUT/stage1_allframes/chunks/*.done 2>/dev/null | wc -l)"

stamp stage1 remaining train chunks on 2 GPUs
CUDA_VISIBLE_DEVICES=0 $P/stage1_megadetector_crops.py --splits train --shard 0/2 --out $OUT/stage1 --scratch $SCR --threads 16 > $OUT/s1_a.out 2>&1 &
A=$!
CUDA_VISIBLE_DEVICES=1 $P/stage1_megadetector_crops.py --splits train --shard 1/2 --out $OUT/stage1 --scratch $SCR --threads 16 > $OUT/s1_b.out 2>&1 &
B=$!
wait $A; wait $B
tail -n 4 $OUT/s1_a.out; tail -n 4 $OUT/s1_b.out
set -e
$P/stage1_megadetector_crops.py --out $OUT/stage1 --scratch $SCR        # merge all chunks
stamp stage2
$P/stage2_split_balance.py --stage1 $OUT/stage1
set +e

stamp stage3 + allframes
CUDA_VISIBLE_DEVICES=1 $P/stage1_megadetector_crops.py --frames all --frames_only_other --splits val,test \
    --split_csv $OUT/stage2/split_photos.csv --out $OUT/stage1 --scratch $SCR --threads 8 > $OUT/s1_allframes.out 2>&1 &
C=$!
CUDA_VISIBLE_DEVICES=0 $P/stage3_train_classifier.py --stage1 $OUT/stage1 --out $OUT/stage3 --run convnext_t \
    --epochs $EPOCHS --local /kaggle/temp/crops --workers 3
wait $C
tail -n 25 $OUT/s1_allframes.out

stamp stage4
$P/stage4_inference.py eval --run $OUT/stage3/convnext_t --frames $OUT/stage1_allframes --local /kaggle/temp/crops_frames --tta
stamp done
