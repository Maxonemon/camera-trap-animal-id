# Two-stage pipeline: MegaDetector crops against full photos

`experiments/exp2_two_stage.py` (next to the other experiments) and uses the same 59,999 photos and the same camera split
(train 40,153 / val 4,782 / test 15,064). Test cameras are never seen in training.

## Full result (21 Dec, Kaggle T4, whole test set: 15,058 photos from 46 unseen cameras)

Full-photo model here is EXP_B (ResNet-50, full frame 234x341, 0.875), not the old M2 (0.780).
MegaDetector threshold and crop weight were picked on val, then used once on test. One seed, no confidence interval yet.

| Method | Test macro-F1 | vs 0.780 | vs 0.875 (EXP_B) | Accuracy | Animals found | Empty kept empty | Night acc |
|---|---|---|---|---|---|---|---|
| A full photo (EXP_B) | 0.875 | +0.095 | 0 | 0.880 | 0.977 | 0.896 | 0.870 |
| B MD empty + crop ResNet-50 (MD 0.25) | 0.869 | +0.089 | -0.006 | 0.874 | 0.943 | 0.946 | 0.841 |
| C1 MD empty + full-photo animal (MD 0.15) | 0.867 | +0.087 | -0.008 | 0.873 | 0.970 | 0.929 | 0.861 |
| **C2 MD empty + 0.7 crop / 0.3 full (MD 0.15)** | **0.905** | **+0.125** | **+0.030** | 0.908 | 0.970 | 0.929 | 0.886 |
| D1 SpeciesNet as it is | 0.870 | +0.090 | -0.005 | 0.825 | 0.968 | 0.961 | 0.784 |
| D2 SpeciesNet, only our 10 animals | 0.876 | +0.096 | +0.001 | 0.881 | 0.968 | 0.961 | 0.859 |

For reference, ConvNeXt-T full frame alone (exp3) is 0.911.

What it means:
- Crops alone or MegaDetector alone do not beat the full-frame model. The gain comes from mixing crop and full-photo scores (C2, +0.030 over the same full-frame model). The two models make different mistakes.
- C2 helps the hard pairs: Thomson's recall 0.793 -> 0.872, buffalo 0.802 -> 0.909, wildebeest 0.909 -> 0.942. Impala goes down (0.860 -> 0.800).
- MegaDetector keeps more empties as empty (0.929 vs 0.896) but misses a few more animals (0.970 vs 0.977).
- SpeciesNet with no training is as good as our full-frame ResNet-50 once limited to our 10 animals (0.876), even though it probably saw Serengeti in training. 12.2% of its raw answers are vague ("bovidae family", "mammal"). It is weak on Grant's gazelle (0.651) and at night.
- Guess (not tested): C2 with the ConvNeXt-T full-photo model instead of EXP_B could pass 0.911.

Cost: MegaDetector on full-size originals ~0.4 s/photo on the T4 (0.5 s with the SpeciesNet classifier), ~7 h for 60k photos. Crop model 7 epochs x 284 s, early stop (best val 0.882 at epoch 4). 57,530 training crops.
Run: kaggle.com/code/maguettesall/notebook0852af9561 Version 4. Only the log was kept: the predictions and crop model were written to /kaggle/temp and are gone (next run should use --work /kaggle/working/...).


## Pilot result (19 Dec, CPU, no training, real photos)
550 test photos (50 per class, seed 42) + 220 val photos (20 per class). The same photos for every method.
Script and raw output are in `exp2_pilot/`. B and C2 need the GPU run, because the crop model must be trained.

| Method | Test macro-F1 [95% CI] | vs A | Animals found | Empty recall | Night acc |
|---|---|---|---|---|---|
| A full photo (old M2) | 0.767 [0.731-0.799] | - | 0.912 | 0.90 | 0.763 |
| C1 MegaDetector empty + M2 animal | 0.777 [0.738-0.811] | +0.009 [-0.008, +0.023] | **0.996** | 0.82 | 0.754 |
| D1 SpeciesNet as it is | 0.854 [0.828-0.879] | +0.089 [+0.050, +0.122] | 0.970 | 0.96 | 0.746 |
| D2 SpeciesNet, our 10 animals | **0.872** [0.847-0.901] | **+0.105** [+0.064, +0.150] | 0.970 | 0.96 | **0.851** |

What it means:
- **MegaDetector for empty vs animal**: almost no animal is lost any more (animals found 0.912 -> 0.996).
  But macro-F1 barely moves, because the species mistakes stay. The val set has only 20 empties, so the
  threshold (0.05) is noisy. With 0.2 on test it keeps 92% of empties and finds 96.6% of animals.
- **SpeciesNet** is clearly better than our M2 with no training, mostly on night photos, Thomson's gazelle,
  buffalo and hartebeest. It is weaker on Grant's gazelle and impala. Caveat G5 (it probably saw Serengeti
  photos in training) applies.
- The sample is balanced (50 per class), but the real test set is not, so its macro-F1 differs a little
  (A gives 0.767 here, 0.780 on the full test).
- D1 answers outside our 11: "bovidae family" 30, "mammal" 18, "no cv result" 17, "animal" 11 (out of 550).
- CPU speed of SpeciesNet: about 2.7 s per photo with the classifier and 1.8 s per photo with the detector only (4 cores).

## What it does
1. **Detection.** It downloads each FULL-SIZE photo (2048 x 1536, not the 341 x 256 copy) in chunks of 1,000.
   It runs MegaDetector v5a through the `speciesnet` package, saves up to 3 square crops per photo
   (box + 15 %, banner blacked out, 256 x 256) into one zip per chunk, then deletes the big originals.
   On test chunks it also runs the full SpeciesNet ensemble.
2. **MegaDetector alone, empty vs animal**, at thresholds 0.05 to 0.5 on val and test.
3. **Crop classifier.** A ResNet-50 trained on crops with the same recipe as M2 (ImageNet V2 weights,
   AdamW lr 1e-4, weighted CE, up to 8 epochs, early stop on **photo-level** val macro-F1).
4. **Full-photo model scores** from the old M2 (`outputs/models/M2_resnet50.pt`, or `dashboard/model.onnx`).
5. **Comparison on test.** Thresholds and the mixing weight are chosen on val, then used once on test.

| Key | Method |
|---|---|
| A | Full photo, the old M2 ResNet-50 (report 0.780) |
| B | Crop only: MegaDetector decides empty, the crop model decides the animal |
| C1 | MegaDetector decides empty, the old full-photo model decides the animal |
| C2 | MegaDetector decides empty, the animal comes from a weighted mix of crop and full-photo scores |
| D1 | SpeciesNet as it is, no training (answers outside our 11 count as wrong) |
| D2 | SpeciesNet limited to our 10 animals (its top-5 per box) |

Outputs (in `outputs/two_stage/`): `results_two_stage.csv`, `test_predictions.csv`, `md_empty_vs_animal.csv`,
`compare_methods.png`, `confusion_<best>.png`, `log.txt`.

## How to run (Colab, T4 GPU)
```
# the capstone folder (code.py, data/subset.csv, data/photos/, outputs/models/M2_resnet50.pt) must be there
pip install speciesnet onnxruntime
python experiments/exp2_two_stage.py --quick          # ~10 min, checks every step
python experiments/exp2_two_stage.py --work /content/drive/MyDrive/dl-capstone/two_stage
```
If Colab disconnects, run the same command again. Finished chunks and epochs are kept in `--work`.
Estimated time on a T4: download ~1.5-2 h, detection ~1-1.5 h, SpeciesNet classifier on test ~0.5 h,
crop training ~0.5-1 h. Plan for about 4-5 h. These are guesses; the first chunks print their real time.

## Assumptions
- **G1 Detector.** I used MDv5a, the one inside SpeciesNet, so one run gives both the boxes and SpeciesNet.
  The newer MegaDetector (v1000) could find a few more animals.
- **G2 Crops.** Up to 3 boxes per photo, conf >= 0.1 saved, >= 0.2 used for training, 15 % padding, square.
  Each crop takes the photo's label. This is safe because every photo has only one species.
- **G3 Empty rule.** A photo is empty if no box is >= t, with t picked on val (0.05 to 0.6) for best macro-F1.
- **G4 Fair baseline.** A is recomputed with the same model on the same photos, so A and the others
  are compared on exactly the same test photos.
- **G5 SpeciesNet leak (important).** Google says SpeciesNet was trained on 65M images, including
  "publicly available repositories". That very likely includes Snapshot Serengeti from LILA, maybe even
  our test photos, so D1/D2 are probably too optimistic. MegaDetector v5 likely saw Serengeti boxes too.
  Say this in the report.
- **G6 Herds.** For a photo with several crops, the crop scores are averaged, weighted by box confidence.

## Tested
`--quick` ran end to end on CPU (66 photos): detection, crops, crop training, full-photo ONNX scores,
SpeciesNet D1/D2, CSVs and charts. Quick-run numbers mean nothing.
