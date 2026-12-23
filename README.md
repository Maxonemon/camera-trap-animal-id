# Who is in the photo? Animal identification for African camera traps

**English** · [Français](README.fr.md)

Park cameras take millions of photos, and in the Serengeti about 3 in 4 are empty. This project finds the photos with an animal and names it: 10 species, or "empty". On 46 cameras the models never saw, the score (macro-F1) went from **0.780** in my class project to **0.931**.

[![Demo: the pipeline finds, crops and names animals in real camera-trap photos](docs/media/demo-en.gif)](docs/media/demo-en.gif)

The 76-second demo plays above, with real photos and real model answers. Sharper video file: [English](https://github.com/Maxonemon/camera-trap-animal-id/raw/main/docs/media/demo-en.mp4) · [French](https://github.com/Maxonemon/camera-trap-animal-id/raw/main/docs/media/demo-fr.mp4)

## How it works

1. **Find the animal.** MegaDetector, an open model trained on camera-trap photos, draws a box around each animal, person or vehicle.
2. **Name it.** A ConvNeXt-Tiny model that I trained looks at each cut-out animal and gives a species.
3. **Vote.** A camera takes up to 3 photos in a row. The photos vote together, so one blurry photo matters less.
4. **Combine.** A second ConvNeXt-Tiny looks at the whole photo. Averaging both (60% / 40%) gives the best score, because they make different mistakes.

![A distant wildebeest: the class-project model said hartebeest, the new pipeline says wildebeest](docs/media/example-en.jpg)

## Results

Every row uses the same test set: about 15,000 events from 46 cameras kept out of training. Macro-F1 is the average score over the 11 classes, so each species counts the same. 1.0 is perfect.

| Step | Test macro-F1 |
|---|---|
| Small CNN trained from zero | 0.482 |
| ResNet-50, photo cropped to a square (class project) | 0.780 |
| ResNet-50, **whole photo** | 0.875 |
| ResNet-50, whole photo, stronger training recipe | 0.897 |
| **ConvNeXt-Tiny**, whole photo | 0.911 |
| ConvNeXt-Tiny on animal crops, with voting | 0.910 |
| **Average of the last two** | **0.931** |

The final average also mirrors each photo for the whole-photo model, which alone scores 0.915. Its gain over that model is +0.016 (95% interval: +0.003 to +0.032, resampling cameras).

What I learned:

- **The biggest gain was not a bigger model.** The square crop was cutting off about a third of each photo, and some animals with it. Using the whole photo gave +0.09.
- **The detector alone did not win.** Crops with voting only tie with the whole-photo model. The gain comes from combining them.
- **Split by camera, not by photo.** Photos from one camera share a background, so a random split can give a score that is too good.

### Test on memory cards

I also ran the tool for rangers on 396 full-size photos from 3 memory cards, as a park would. It uses steps 1 to 3.

| | Result |
|---|---|
| Animal events with the right species | 84 of 90 |
| Animal events missed | 1 of 90 |
| Empty events called empty | 52 of 63 |
| Photos a ranger can skip | 120 of 396 |
| Speed on one T4 GPU | 0.46 s per photo |

## Try it

The dashboard runs on a normal laptop, with no GPU. It uses the class-project model (0.780), which is included here.

```bash
git clone https://github.com/Maxonemon/camera-trap-animal-id.git
cd camera-trap-animal-id/dashboard
pip install streamlit onnxruntime pillow numpy pandas
streamlit run app.py
```

Upload camera-trap photos. When the model is not sure, it sends the photo to a human.

To retrain the class-project models, run `pip install -r requirements.txt`, then `python code.py --quick` for a short check or `python code.py` for the full run (3 to 5 hours with a GPU). It downloads the data itself. For the final pipeline, follow [pipeline/README.md](pipeline/README.md). Its trained weights are not in this repository, so the memory-card tool needs a training run first.

## Limits

- **It knows only 10 Serengeti species.** An unknown animal gets a wrong name: baboons and hyenas came out as warthog or buffalo, and only 1 of 7 such events was flagged for review.
- **Impala (0.85), Grant's gazelle (0.87) and empty photos (0.89)** are the weakest classes.
- **Each model was trained once**, so small differences between rows may be luck.
- **Detecting people** was tested on only one person, in another dataset (30 of 30 bursts found).

Next goal: a pilot for Niokolo-Koba National Park in Senegal. The detector and the tool can be reused, but the species model must be retrained on photos from the park.

## What is in the repository

| Path | Content |
|---|---|
| [`HANDOFF.md`](HANDOFF.md) | The full story: every step, decision, result and open problem |
| [`pipeline/`](pipeline/) | Final pipeline and the memory-card tool |
| [`experiments/`](experiments/) | Each comparison, with code and results |
| [`code.py`](code.py) | The class project in one file |
| [`dashboard/`](dashboard/) | Streamlit app and its model |
| [`results/`](results/) | Charts from the class project |
| [`docs/class-report.pdf`](docs/class-report.pdf) | Class report (December 2026, before the improvements) |

## Credits

Made by [Maguette Sall](https://github.com/Maxonemon), computer science student at DAUST, Senegal, starting from the Deep Learning course (CS-4212). I used Claude (Anthropic) to write most of the code and run the experiments; the class report has the full disclosure.

Photos and labels: [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) (Swanson et al., 2015), from LILA BC, licence CDLA-Permissive 1.0. Detector: [MegaDetector](https://github.com/agentmorris/MegaDetector) v5a, run with Google's [SpeciesNet](https://github.com/google/cameratrapai) package. My code is under the [MIT licence](LICENSE).
