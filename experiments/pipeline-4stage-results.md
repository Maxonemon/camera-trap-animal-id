# 4-stage pipeline results (Kaggle, 22 Dec 2026)

Run: Kaggle notebook "fork-of-notebook0852af9561", scriptVersionId 386209710 (GPU T4 x2), reusing Stage 1 chunks
from notebook0852af9561 V6. Outputs in that version's Output tab (pipeline/stage3/convnext_t, stage4_results.json).

Setup: MegaDetector v5a crops (256 px, 15% pad), 46 official test cameras untouched, other 179 cameras regrouped
80/20 (train 142 cams / val 37 cams), ConvNeXt-T in22k at 256 px, 20 epochs (best epoch 15), sqrt-balanced sampler,
Mixup/CutMix, EMA. 51,426 train crops. Test = 15,058 events, same as all earlier experiments.

| Method (TEST, photo/event macro-F1)          | macro-F1 | acc    |
|----------------------------------------------|----------|--------|
| Stage 3: crops, middle photo only            | 0.895    | 0.899  |
| Stage 4: sequence vote, mean                 | 0.910    | 0.915  |
| Stage 4: sequence vote, confidence-weighted  | **0.910**| 0.915  |
| ref: ConvNeXt-T full frame (exp3)            | 0.911    |        |
| ref: ConvNeXt-T full frame + flip TTA        | 0.916    |        |
| ref: exp2 C2 (MD + 0.7 crop / 0.3 full)      | 0.905    |        |

Sequence voting gain vs middle only: +0.015 (camera bootstrap 95% CI +0.010 .. +0.019). Val: 0.914 -> 0.927.
Per-class TEST F1 (Stage 3): buffalo .91, elephant .94, empty .85, Grant's .84, Thomson's .87, giraffe .95,
hartebeest .95, impala .79, warthog .90, wildebeest .91, zebra .93.
MegaDetector alone (middle photos, conf 0.2): animals found 0.960, empty kept empty 0.930. 78 human boxes in 72 photos.

Takeaway: the full 4-stage pipeline ties the best single model (0.910 vs 0.911) but does not beat it. Gazelles improved
(F1 .84/.87). Impala and empty are the weak classes. Next likely gain: average the crop+sequence probabilities with the
full-frame ConvNeXt (exp2 showed +0.03 from mixing crop and full-frame models).

First attempt (V6) crashed in Stage 1 on a truncated LILA photo; fixed with LOAD_TRUNCATED_IMAGES + skip.

## Stage 5: mix with full-frame ConvNeXt-T (22 Dec 2026, Kaggle notebook0852af9561 V7, scriptVersionId 386291512)

No training: `p = w * p_pipeline_seq + (1 - w) * p_fullframe_TTA`, per event. The weight w was picked on clean val events only
(official val cameras that neither model trained on: 1,107 events, 4 cameras), so test stays untouched.

Clean-val macro-F1 by w: 0.0 0.870, 0.3 0.909, 0.5 0.930, **0.6 0.933**, 0.7 0.931, 1.0 0.913.

| TEST (15,058 events, 46 cameras) | macro-F1 | accuracy | gain vs full frame (camera bootstrap 95% CI) |
|---|---|---|---|
| Crop pipeline + sequence voting | 0.910 | 0.915 | -0.027 .. +0.018 |
| Full-frame ConvNeXt-T + flip TTA | 0.915 | 0.917 | – |
| **Mix, w = 0.5** | **0.931** | **0.934** | **+0.004 .. +0.032** |
| Mix, w = 0.6 (picked on val) | 0.931 | 0.934 | +0.003 .. +0.032 |

Per-class test F1 of the mix: buffalo .95, elephant .96, empty .89, Grant's .87, Thomson's .91, giraffe .97, hartebeest .96,
impala .85, warthog .95, wildebeest .94, zebra .97.

Takeaways: the two models make different mistakes, so averaging them gives the best score so far (+0.016 over the best single
model, CI clear of zero). Still short of 0.95. Weakest: impala .85 (the full frame model is better there, .88), Grant's .87, empty .89.
Caveat: the weight was tuned on only 4 clean cameras, but w from 0.5 to 0.7 all score within 0.003 on val and test, so the choice barely matters.
Outputs: ensemble_results.json, ensemble_test.csv in the V7 Output (pipeline/convnext_t/).
