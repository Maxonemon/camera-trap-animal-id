# Experiment 1: input resolution, framing and multi-frame (ResNet-50)

Script: `capstone/experiments/exp_input.py` (run from the capstone folder and re-uses its Trainer, split and scores).
Status (21 Dec 2026): all runs done, one seed each. A and B on a Colab T4, then B again plus TTA, D and C on Kaggle (T4, version 1 of
kaggle.com/code/maguettesall/notebook6c3383ba8d; its Output tab holds results/, models/ and the ConvNeXt/EffNetV2 runs in exp3/).
B on Kaggle reproduced the Colab number (0.875), so the two platforms can be compared.

## Results (test set = 46 cameras never seen, 15,058 events)

| Run | Test macro-F1 | vs A | Accuracy | Animals found | Day acc | Night acc | Work saved at 96.6% |
|---|---|---|---|---|---|---|---|
| Report M2 (Nov) | 0.780 | -0.002 | 0.778 | 0.915 | 0.784 | 0.747 | 55.2% |
| A: 224 center crop, re-run | 0.782 | 0 | 0.785 | 0.923 | 0.795 | 0.740 | 54.6% |
| B: full frame 234x341 | 0.875 | +0.092 | 0.880 | 0.975 | 0.883 | 0.866 | 74.1% |
| B again (Kaggle) | 0.875 | +0.092 | 0.880 | 0.977 | | 0.870 | 72.3% |
| TTA: B + average all photos of the event at test | 0.889 | +0.107 | 0.893 | 0.980 | | 0.879 | 76.6% |
| D: B framing, all photos in training + average | 0.893 | +0.111 | 0.898 | 0.973 | | **0.892** | 79.4% |
| C: full frame 448x653 | **0.898** | **+0.116** | **0.904** | **0.985** | | 0.879 | **80.4%** |

"vs A" uses A = 0.782. Day accuracy was not printed for the Kaggle runs. Validation macro-F1: B 0.857 (Kaggle),
D 0.861, C 0.893 (early stop after epoch 7). C costs about 1,000 s per epoch vs 290 s for B and D on a Kaggle T4.
For comparison, the stronger recipe in Experiment 3 (same full frame 234x341) reached ConvNeXt-T 0.911 and EffNetV2-S 0.908.

Recall per class, A -> B: buffalo .781->.792, elephant .806->.929, empty .849->.932, Grant's .718->.821,
Thomson's .735->.743, giraffe .778->.941, hartebeest .836->.923, impala .634->.843, warthog .780->.895,
wildebeest .784->.881, zebra .814->.934. Validation macro-F1: A 0.764, B 0.868 (best at epoch 4).

Reading: the center crop was throwing away about 1/3 of each photo's width, and animals at the sides
(or half out of frame) were lost. Big animals (giraffe, elephant) and impala gain most. Thomson's vs
Grant's gazelle and buffalo barely move: those need more detail, not more field of view (C may help).
The gain is about 6x larger than typical seed noise; a second seed would make it airtight.
Cost: training epoch 330 s vs 210 s; ONNX/dashboard must switch to 234x341 input without crop.

## What is compared (only the input changes; same events, split, seed, lr 1e-4, max 8 epochs, early stop)

| Exp | Input | Why | Test macro-F1 | vs A | Night acc | Work saved |
|---|---|---|---|---|---|---|
| report M2 | 224 center crop (report) | baseline | 0.780 | | 0.747 | 55.2% |
| A | 224 center crop, re-run | fair control (same script, same run) | 0.782 | 0 | 0.740 | 54.6% |
| B | full frame 234x341 | center crop throws away ~1/3 of the width; "half out of frame" errors | 0.875 | +0.092 | 0.866 | 74.1% |
| C | full frame 448x653 (photos re-downloaded at 512) | "small / far away" errors | 0.898 | +0.116 | 0.879 | 80.4% |
| TTA | model B, average all photos of the event at test | free: no new training | 0.889 | +0.107 | 0.879 | 76.6% |
| D | train on all photos (1 random photo per event per epoch) + average at test | more views of each animal | 0.893 | +0.111 | 0.892 | 79.4% |

Data facts checked: 59,999 events have 160,301 photos (83% have 3 photos, 16% only 1), so
multi-frame can only help ~84% of events. Test has 40,004 photos for 15,064 events.

## Reading of the full table
- Full frame (B) is by far the biggest single step: +0.09. Everything after adds 0.01 to 0.02 each.
- Averaging the event's photos (TTA) gives +0.014 for free, with no new training. Training on all photos (D) adds only +0.004 more, but D has the best night accuracy (0.892).
- 448 px (C) is the best of the four (+0.023 over B) but costs about 3.5x the training time and 4x the image pixels. It most likely helps the small or far animals.
- C and TTA were not combined; C + averaging all photos would likely land around 0.91. A stronger backbone (ConvNeXt-T, 0.911 at 234x341) gives a similar gain at a much lower cost than going to 448 px.
- These are single seeds: gaps under ~0.015 (TTA vs D vs C) are not proven.

## Assumptions
- "448 px" = full frame with short side 448 (448x653), not a 448 square crop. The 256 px photos on disk
  are too small, so C re-downloads the 60k photos at short side 512 (banner cut scales to 44 px).
- D keeps the epoch the same length (one random photo per event each epoch) instead of 3x the photos
  per epoch, so it costs the same GPU time as A. Validation for early stopping uses the middle photo.
- B/C eval uses the whole frame resized, no crop; train uses RandomResizedCrop at the same aspect ratio.
- C uses batch 32 (448x653 at 64 per batch likely does not fit a T4's 16 GB).
- Differences under ~0.015 macro-F1 are probably seed noise (one run each). If two are close, re-run with another seed.

## How to run (Colab T4, resume-safe: re-run the same line after a disconnect)
    python code.py                     # only if data/ and the 60k photos are not there yet
    python experiments/exp_input.py --exp A        # ~30 min
    python experiments/exp_input.py --exp B        # ~35 min
    python experiments/exp_input.py --exp TTA      # ~25 min download + 5 min
    python experiments/exp_input.py --exp D        # ~1.5-2 h download + ~35 min
    python experiments/exp_input.py --exp C        # ~1.5-2 h download + ~1.5 h training
    python experiments/exp_input.py --exp table    # comparison table
Time estimates are guesses from the report's ~4 min/epoch for M2 on a T4. Total about 6-8 h, best split over sessions.
