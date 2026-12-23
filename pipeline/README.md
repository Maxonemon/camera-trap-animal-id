# Camera-trap pipeline: MegaDetector crops → camera split → ConvNeXt classifier → sequence voting / offline tool

The scripts expect `code.py` and `data/subset.csv` in the parent folder. On Colab, copy the repository to Google Drive.
Install: `pip install -r pipeline/requirements.txt`. For a plain overview, see the [main README](../README.md).

| File | Stage | Status |
|---|---|---|
| `stage1_megadetector_crops.py` | 1. MegaDetector v5a crops (animal + human), `cropped_metadata.csv`, `empty_frames.csv` | ready, tested on 66 real photos |
| `stage2_split_balance.py` | 2. camera-grouped 80/20 train/val (test cameras kept apart), class counts, leakage check | ready, tested on the full 59,999-photo list |
| `balance.py` | 2. `make_weighted_sampler()` and `ClassBalancedFocalLoss` (label smoothing 0.1, works with Mixup/CutMix) | ready |
| `ctcommon.py` | shared: 11 classes, crop cutter, MegaDetector call, macro-F1 | ready |
| `stage3_train_classifier.py` | 3. ConvNeXt-T (timm, in22k) on crops, 256 px, AMP, AdamW, warmup + cosine, RandAugment, Mixup/CutMix, EMA, per-class F1 every epoch, best.pt, confusion matrix, resumable | ready, smoke-tested on CPU (incl. resume) |
| `stage4_inference.py` | 4. `eval`: middle photo vs whole-sequence voting with camera-bootstrap CI; `folder`: `process_camera_trap_folder()` → ranger CSV (Human / Animal / Empty, species, sequence vote, needs_review) | ran on the full test set (Kaggle) |
| `stage5_ensemble.py` | 5. average the crop pipeline with the full-frame ConvNeXt-T (exp3); mixing weight picked on clean val cameras only | ran on Kaggle: test 0.931 |
| `ranger_test.py` + `ranger_test_manifest.csv` | test of the ranger tool on 396 real full-size photos (3 memory cards, 2 unseen cameras) | see below |
| `kaggle_run.sh`, `kaggle_resume.sh`, `kaggle_ensemble.sh`, `kaggle_ranger.sh` | one Kaggle "Save Version" each | used for the runs below |

## Results (Kaggle T4, 22 Dec 2026, same 46 test cameras as the report)

| Test, about 15,000 events | macro-F1 | accuracy |
|---|---|---|
| Submitted report (ResNet-50, 224 px centre crop) | 0.780 | – |
| ConvNeXt-T whole photo + flip average (exp3) | 0.915 | 0.917 |
| Stage 3: ConvNeXt-T on MegaDetector crops, middle photo | 0.895 | – |
| Stage 4: + vote across the burst | 0.910 | 0.915 |
| **Stage 5: 60% Stage 4 + 40% whole photo** | **0.931** | **0.934** |

Stage 5 vs the whole-photo model: +0.016, camera bootstrap 95% CI +0.003 to +0.032. Weakest classes: impala 0.85, Grant's gazelle 0.87, empty 0.89.
Details: `../experiments/pipeline-4stage-results.md`.

Ranger tool test (`ranger_test.py`, Kaggle notebook0852af9561 version 8): 396 real full-size photos from 3 memory cards of 2 test cameras.
Right species for 84 of 90 animal triggers, 1 animal missed, 52 of 63 empty triggers called empty, 120 of 396 photos skippable, 0.46 s/photo on a T4.
Weak point: animals outside the 10 classes (baboon, hyena) come out as warthog with high confidence; only 1 of 7 was sent for review.
Humans (`kaggle_ranger.sh people`, version 9): LILA removed every Serengeti photo with people, so the person flag was tested on 258 photos from LILA's Seattle(ish) Camera Traps (consumer cameras, one consenting person). All 30 bursts with the person were flagged, 0 of 50 bursts without one were flagged, and 23 of 25 empty bursts were called empty.

The 11 classes: buffalo, elephant, empty, gazellegrants, gazellethomsons, giraffe, hartebeest, impala, warthog, wildebeest, zebra.
Input CSV: `data/subset.csv` from code.py. Its columns are capture_id (= sequence_id), season, site (= camera_id), split, label, path, url, file.

## Colab cells (T4 GPU)

```python
# 1. Drive + packages
from google.colab import drive; drive.mount('/content/drive')
!pip install -q speciesnet timm
%cd /content/drive/MyDrive/dl-capstone/capstone        # the folder with code.py and data/subset.csv
```

```python
# 2. Stage 1 check: 66 photos, about 5 minutes. Look at the summary at the end.
!python pipeline/stage1_megadetector_crops.py --quick
```

```python
# 3. Stage 1 full: 59,999 photos, about 7 h on a T4. Saved chunk by chunk on Drive.
#    If Colab disconnects, run this cell again: it skips finished chunks.
!python pipeline/stage1_megadetector_crops.py
```

```python
# 4. Stage 2: a few seconds, no GPU. Makes the new camera-grouped 80/20 train/val split.
!python pipeline/stage2_split_balance.py --stage1 /content/drive/MyDrive/dl-capstone/pipeline/stage1
```

```python
# 5. Stage 3 check (~3 min), then the real run. ~25 epochs; if Colab drops, run the same cell again: it resumes from last.pt.
!python pipeline/stage3_train_classifier.py --quick
!python pipeline/stage3_train_classifier.py --run convnext_t --epochs 25
# optional second backbone: --run effnetv2_s --model tf_efficientnetv2_s.in21k_ft_in1k
```

```python
# 6. (for Stage 4 sequence voting) the other 1-2 photos of every val/test event, ~27,000 photos, ~3 h.
#    Run AFTER Stage 2, so "val" means the new val cameras.
!python pipeline/stage1_megadetector_crops.py --frames all --frames_only_other --splits val,test \
        --split_csv /content/drive/MyDrive/dl-capstone/pipeline/stage2/split_photos.csv
```

```python
# 7. Stage 4a: how much does sequence voting add? (~10 min)
!python pipeline/stage4_inference.py eval --run /content/drive/MyDrive/dl-capstone/pipeline/stage3/convnext_t \
        --frames /content/drive/MyDrive/dl-capstone/pipeline/stage1_allframes
```

```python
# 8. Stage 4b: ranger tool on any folder of raw photos (sub-folders = cameras)
!python pipeline/stage4_inference.py folder --input /content/sdcard --output /content/sdcard_results.csv \
        --run /content/drive/MyDrive/dl-capstone/pipeline/stage3/convnext_t
# or in Python:
# import sys; sys.path.insert(0, 'pipeline'); from stage4_inference import process_camera_trap_folder
# photos, sequences = process_camera_trap_folder('/content/sdcard', '/content/sdcard_results.csv', '/content/drive/MyDrive/dl-capstone/pipeline/stage3/convnext_t')
```

Results go to `/content/drive/MyDrive/dl-capstone/pipeline/stage1`, `.../stage2`, `.../stage3/<run>` (Stage 4 eval writes into the Stage 3 run folder).

Time on a free T4 (estimates): Stage 1 ~7 h, Stage 3 ~6-8 min per epoch at 256 px (~3 h for 25 epochs), Stage 1 all-frames ~3 h. Free Colab drops after a few hours, so every stage resumes.

## Choices made

1. **Detector.** MegaDetector v5a runs through Google's `speciesnet` package, not PytorchWildlife. This exact call already ran on all 59,973 photos in exp2. PytorchWildlife / MDv6 is untested here.
2. **Test cameras stay separate.** Stage 2 does the 80/20 camera-grouped train/val split on the non-test cameras only. The 46 official test cameras stay as an untouched test set, so new numbers compare 1:1 with 0.780 / 0.875 / 0.905 / 0.911. `--mode keep` keeps the old 10% val split.
3. **Labels are per event.** Every crop of a photo gets the photo's label. Crops from "empty" photos (MegaDetector false alarms) are kept with label `empty`, so Stage 3 can learn to reject them.
4. **Humans.** The subset has no human label. Human boxes are saved and logged. For Niokolo-Koba, MegaDetector's own human class does the flagging in Stage 4.
5. **Imbalance is small here.** The subset is nearly balanced by design (5,000 per animal, 10,000 empty). Class-balanced weights come out between 0.9 and 1.1, so focal loss / sampler will change little on Serengeti. They will matter for Niokolo-Koba, where some species are rare.
6. **Stage 3 learning rate 2e-4 is a guess** (batch 64, AdamW). If val F1 is unstable in the first epochs, try 1e-4.
7. **The empty decision.** A photo is empty when no animal box is above a threshold t, chosen on val and used once on test. The classifier's own `empty` class also catches false-alarm boxes.
8. **Ranger CSV.** Sequences = same camera folder and less than 30 s apart (guess, `--gap`). A person in any photo flags the whole sequence for review. Species with confidence below 0.5 are flagged too. The model only knows the 10 Serengeti species, so at Niokolo-Koba treat its species names as "animal present" until it is retrained on Niokolo labels.
9. **Offline.** Copy the Stage 3 run folder (best.pt holds all weights) and a SpeciesNet model folder that already contains the MegaDetector weights (`--sn_model`). No internet needed after that.
10. **0.95+ is a target, not a promise.** Best measured test macro-F1 is 0.931 (Stage 5). The crop model alone (0.895) and with voting (0.910) did not beat the full-frame ConvNeXt-T (0.915); the gain comes from averaging the two.
11. **The ranger tool uses the crop pipeline only** (Stage 4, 0.910 level), not the Stage 5 average: it needs one model, not two. Adding the full-frame model to it is a small change if the extra 0.02 is worth a second model on the laptop.
