#!/bin/bash
# Stage 5 on Kaggle: mix the finished crop pipeline with the finished full-frame ConvNeXt-T. Inference only (~30-40 min T4).
# Inputs to attach: the notebook whose Output holds pipeline/stage3/convnext_t + pipeline/stage1_allframes
# (fork-of-notebook0852af9561) and notebook6c3383ba8d (exp3 Output with ConvNeXt_T_full_ema.pt).
OUT=/kaggle/working/pipeline
stamp() { echo "=== $(date -u '+%H:%M:%S') $*"; }
ROOTS="/kaggle/input /kaggle/usr/lib"
BEST=$(find $ROOTS -maxdepth 9 -type f -path '*pipeline/stage3/convnext_t/best.pt' 2>/dev/null | head -1)
FR=$(find $ROOTS -maxdepth 8 -type d -path '*pipeline/stage1_allframes' 2>/dev/null | head -1)
CK=$(find $ROOTS -maxdepth 9 -type f -iname '*convnext*full*ema.pt' 2>/dev/null | head -1)
echo "run: $BEST | frames: $FR | full-frame weights: $CK"
[ -z "$BEST" ] || [ -z "$FR" ] || [ -z "$CK" ] && { echo "missing input"; find $ROOTS -maxdepth 5 | head -50; exit 1; }
mkdir -p $OUT && cp -r $(dirname $BEST) $OUT/convnext_t
stamp stage5
python pipeline/stage5_ensemble.py --run $OUT/convnext_t --frames $FR --full_ckpt $CK --local /kaggle/temp/crops_frames
stamp done
