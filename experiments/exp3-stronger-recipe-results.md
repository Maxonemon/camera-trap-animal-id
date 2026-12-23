# Experiment 3: stronger backbones + modern recipe (results, 20 Dec 2026)

Script: `experiments/exp3_stronger_recipe.py --full-frame` (full 234 x 341 photo, same 59,973 photos and camera split as code.py).
Recipe: 1 epoch warmup + cosine lr, label smoothing 0.1, RandomResizedCrop 0.35-1 + TrivialAugment + random erasing,
weight decay 0.05, drop path, EMA weights, 18 epochs, best epoch picked on validation. One seed per model.
Hardware: ResNet-50 on Colab T4, ConvNeXt-T and EfficientNetV2-S on Kaggle T4 (background run).

## Test set (15,058 photos from 46 cameras never seen in training)

| Model | Test macro-F1 | + flip TTA | Accuracy | Night macro-F1 | Gain vs B (95% camera bootstrap) |
|---|---|---|---|---|---|
| Capstone M2 ResNet-50, 224 crop (report) | 0.780 | - | 0.778 | - | - |
| B: ResNet-50, full frame, old recipe (input experiment) | 0.875 | - | 0.880 | - | baseline |
| ResNet-50, full frame, new recipe | 0.897 | 0.903 | 0.903 | 0.876 | +0.023 (+0.016 to +0.037) |
| **ConvNeXt-Tiny, full frame, new recipe** | **0.911** | **0.916** | 0.914 | 0.896 | **+0.036 (+0.031 to +0.048)** |
| EfficientNetV2-S, full frame, new recipe | 0.908 | 0.911 | 0.911 | 0.893 | +0.033 (+0.027 to +0.042) |

Reading: the recipe alone adds about +0.02 on ResNet-50. The newer backbone adds about +0.01 more.
ConvNeXt-T and EfficientNetV2-S are within noise of each other (one seed each). ConvNeXt-T is the best.

## Gazelles, buffalo, night

| Model | Thomson's -> Grant's | Grant's -> Thomson's | buffalo -> wildebeest | Thomson's recall | Grant's recall | impala recall |
|---|---|---|---|---|---|---|
| ResNet-50 new recipe | 6.8% | 6.5% | 6.3% | .881 | .835 | .745 |
| ConvNeXt-T | 7.0% | 6.4% | 5.0% | .887 | .832 | .870 |
| EfficientNetV2-S | 7.5% | 6.3% | - | .889 | .836 | .853 |

- The gazelle confusion does NOT improve with a bigger backbone (about 7% both ways). It needs more detail: higher resolution (input experiment C) or detector crops (experiment 2).
- Night gap shrinks: ConvNeXt night macro-F1 0.896 vs day 0.910 (capstone: night acc 0.747 vs day 0.784).
- Impala gains the most from ConvNeXt (.745 -> .870).

## Caveats
- One seed per model. Differences under about 0.01 are not reliable (see bootstrap ranges).
- Learning rates were not tuned (2e-4 ConvNeXt, 3e-4 ResNet-50 / EfficientNetV2).
- Flip TTA numbers are an extra; the main comparison uses no TTA.

## Next
- Combine: ConvNeXt-T + new recipe + frame averaging (B + frame averaging gave 0.889 vs 0.875).
- Try ConvNeXt-T at higher resolution for the gazelles.
- Export ConvNeXt-T to ONNX for the dashboard (check CPU speed vs ResNet-50).
