# Handoff: everything done in this project

**English** · [Français](HANDOFF.fr.md) · [Back to the README](README.md)

Last update: 23 December 2026. This page is for anyone who takes over the project, or wants to know how each number was made.

## Where things stand

- The best result is a test macro-F1 of **0.931** (accuracy 0.934), from the average of two ConvNeXt-Tiny models. The class project had 0.780.
- The tool for rangers works: a folder of photos goes in, a table comes out. It was tested on 396 real photos. It uses the crop model only (0.910), not the average.
- The dashboard still uses the class-project model (0.780).
- Nothing has been tested on photos from Niokolo-Koba yet.

## The data

| | |
|---|---|
| Source | Snapshot Serengeti v2.1, LILA BC, 11 seasons, 225 cameras |
| Selection | 59,999 events: about 5,000 for each of the 10 most common animals, 10,000 empty. 59,973 photos downloaded, 26 failed |
| Classes | buffalo, elephant, empty, Grant's gazelle, Thomson's gazelle, giraffe, hartebeest, impala, warthog, wildebeest, zebra |
| Test set | 15,058 events from 46 cameras (the official LILA "val" cameras). Never used for training or for choosing settings |
| Train and validation | The other 179 cameras |

An event is one trigger of the camera, with 1 to 3 photos. The first experiments use its middle photo.

Problems found and fixed:

- **Two spellings** of the same animal in the labels. All names are now lower case.
- **Night photos.** Detecting night from the colours failed (2.8% found). The time in the labels gives the real share, 17.8%.
- **The banner.** Each photo has a strip with the camera brand and date, so a model could learn the camera instead of the animal. The strip is cut or blacked out.
- **Broken photos.** One cut-short file stopped a 6-hour run. Broken files are now read as far as possible, or skipped.

## What was tried, in order

| # | Change | Test macro-F1 | Code |
|---|---|---|---|
| 1 | Small CNN from zero | 0.482 | `code.py` |
| 2 | ResNet-50, 224 px centre crop | 0.780 | `code.py` |
| 3 | Vision Transformer (ViT-B/16) | 0.771 | `code.py` |
| 4 | ResNet-50, whole photo at 234 x 341 | 0.875 | `experiments/exp_input.py` |
| 5 | Same, averaging the photos of an event at test time | 0.889 | `experiments/exp_input.py` |
| 6 | Same, trained on all photos of each event | 0.893 | `experiments/exp_input.py` |
| 7 | ResNet-50, whole photo at 448 x 653 (3.5 times slower to train) | 0.898 | `experiments/exp_input.py` |
| 8 | ResNet-50 with a stronger training recipe | 0.897 | `experiments/exp3_stronger_recipe.py` |
| 9 | EfficientNetV2-S, same recipe | 0.908 | `experiments/exp3_stronger_recipe.py` |
| 10 | ConvNeXt-Tiny, same recipe (0.915 with mirrored photos) | 0.911 | `experiments/exp3_stronger_recipe.py` |
| 11 | MegaDetector crops + ResNet-50 mixed with the whole photo | 0.905 | `experiments/exp2_two_stage.py` |
| 12 | SpeciesNet from Google, no training, limited to our 10 animals | 0.876 | `experiments/exp2_two_stage.py` |
| 13 | MegaDetector crops + ConvNeXt-Tiny, one photo | 0.895 | `pipeline/` stages 1 to 3 |
| 14 | Same, with voting across the event | 0.910 | `pipeline/` stage 4 |
| 15 | **60% of row 14 + 40% of row 10** | **0.931** | `pipeline/` stage 5 |

SpeciesNet has probably seen Serengeti photos in its own training, so its score may be too high. The same doubt applies to MegaDetector, to a lesser degree.

The stronger recipe is: warm-up then cosine learning rate, label smoothing 0.1, TrivialAugment, random erasing, and averaged (EMA) weights.

## Why these choices

- **Macro-F1 as the main score.** Each species counts the same, so a model cannot look good on common animals only.
- **Cameras split between training and test.** A park will install new cameras, so the test must use cameras the model never saw.
- **60/40 weight.** It was chosen on 1,107 validation events from 4 cameras that neither model trained on. Any weight from 50% to 70% scores within 0.003.
- **Person threshold at 0.2.** For a park, missing a person is worse than a false alarm.

## The final model, class by class

| Class | F1 | Class | F1 |
|---|---|---|---|
| Giraffe | 0.97 | Warthog | 0.95 |
| Zebra | 0.97 | Wildebeest | 0.94 |
| Elephant | 0.96 | Thomson's gazelle | 0.91 |
| Hartebeest | 0.96 | Empty | 0.89 |
| Buffalo | 0.95 | Grant's gazelle | 0.87 |
| | | Impala | 0.85 |

## The memory-card tool

```bash
pip install -r pipeline/requirements.txt
python pipeline/stage4_inference.py folder --input /path/to/card --output results.csv --run /path/to/stage3/convnext_t
```

It writes one table per photo and one per event: person, animal, vehicle or empty, the species, the confidence, and a "needs review" flag. Photos less than 30 seconds apart in the same folder count as one event. After the MegaDetector weights are on the computer, it needs no internet.

Results on 396 photos: right species for 84 of 90 animal events, 1 animal missed, 52 of 63 empty events recognised, 120 photos to skip. `pipeline/ranger_test.py` repeats this test.

People could not be tested on Serengeti photos, because LILA removed them for privacy. On another LILA dataset with one consenting person, the tool found all 30 bursts with that person and raised no false alarm on 50 others.

## Where the trained models are

| Model | Place |
|---|---|
| Class-project ResNet-50 | `dashboard/model.onnx`, in this repository |
| ConvNeXt-Tiny on crops (`best.pt`, 111 MB) | Private Kaggle notebook `fork-of-notebook0852af9561`, output `pipeline/stage3/convnext_t` |
| ConvNeXt-Tiny on whole photos | Private Kaggle notebook `notebook6c3383ba8d`, output `exp3` |

The Kaggle notebooks belong to Maguette. Copy the two ConvNeXt files to a safe place: without them, the training must be done again (about 15 hours of GPU for the full pipeline).

## Known problems

1. **Unknown animals get a wrong name.** The model must choose among 10 species. Of 7 events with another animal, only 1 was flagged for review.
2. **The two gazelles** are confused about 7% of the time, with every whole-photo model tried.
3. **One training run per model.** Differences under about 0.015 are not proven.
4. **The ranger tool uses one model.** Adding the whole-photo model should help, but this was not tested on the memory cards.

## What to do next

1. Get labelled photos from Niokolo-Koba and retrain the species model. Six of the ten species here do not live in that park.
2. Until then, trust only the "animal, person or empty" answer there.
3. Add an "unknown animal" answer, so that new species go to a human.
4. Put the new model in the dashboard.
5. Try separate mixing weights for each class. The whole-photo model alone is better on impala (0.88 against 0.85).
