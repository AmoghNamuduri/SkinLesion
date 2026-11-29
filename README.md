# SkinGAN: Classifier-Guided Synthetic Images for Skin Lesion Classification

DS 340W project by Amogh Namuduri and Luke Bislig (Penn State).

We did this in two parts:

1. **Reproduction.** We rebuilt [Shetty et al. (2022)](https://doi.org/10.1038/s41598-022-22644-9), which classifies HAM10000 skin lesion images into 7 classes with classic ML models and a small CNN.
2. **SkinGAN.** HAM10000 is very imbalanced (dermatofibroma has 115 images, nevi have 6,705), so we generate extra images for the rare classes with a conditional StyleGAN2-ADA. Following [SpineGAN](https://github.com/Ethan-schonfeld/SpineGAN), a frozen DenseNet-121 classifier gives the generator feedback during training, so its images actually look like the class they're supposed to be. SpineGAN did this with 2 classes; we do 7.

## Setup

Python 3.10–3.12.

```bash
git clone https://github.com/AmoghNamuduri/SkinLesion.git
cd SkinLesion
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt      # Mac/Linux: .venv/bin/python
```

The commands below use `python` to keep them short. On Windows, run them as `.venv\Scripts\python`; on Mac/Linux, as `.venv/bin/python`.

## Part 1: Reproducing the paper (CPU)

```bash
python scripts/download_data.py    # HAM10000 from Harvard Dataverse (~2.7 GB, no login)
python scripts/run_all.py          # ML models + CNN + report, ~35 min on a laptop
```

This writes `outputs/report.md`, which puts our numbers next to the paper's, and `outputs/report-original.md`, which has just the paper's numbers.

| | Paper | Ours |
|---|---|---|
| Random Forest (10-fold accuracy, with flips) | 87.3% | 86.7% |
| CNN train accuracy | 95.18% | 92.32% |
| CNN test accuracy | 86.43% | 80.71% |

Two things we found along the way:
- The paper's headline **95.18% is a training accuracy**. Its test accuracy is 86.43%.
- The paper flips images *before* splitting them into train and test, so mirrored copies of test images end up in training. To compare against a run without this, use `python scripts/run_all.py --config configs/variations/no_leakage.yaml`.

## Part 2: SkinGAN (GPU, Google Colab)

GAN training needs a GPU, so we ran it on Colab. Everything is in [`skinGan/`](skinGan/README.md):

1. Open `skinGan/SkinGAN_Colab.ipynb` in Colab: **File → Open notebook → GitHub** → `AmoghNamuduri/SkinLesion`.
2. **Runtime → Change runtime type → T4 GPU** (or better).
3. Run cells 0–5, then steps A–F in order:
   - **A:** train the DenseNet classifier
   - **B:** train the standard GAN
   - **C:** train SkinGAN
   - **D:** generate synthetic images
   - **E:** run the classification experiment
   - **F:** build the report and pictures

Each step skips itself if it's already done, and picks up where it left off if Colab disconnects.

Training both GANs takes about 17–19 hours on a T4. Our trained models and outputs are in this Google Drive folder: **https://drive.google.com/drive/u/5/folders/1aYnnw4SW3cdjMneXNPU96bGcZ5hjOUV7**. Add a shortcut named `SkinGAN` to your own My Drive, and steps A–C skip straight to the results.

Results end up in `MyDrive/SkinGAN/skingan_outputs/`. The main ones are `report-skingan.md`, and `figures/real_vs_gan_vs_skingan.png` for real vs. standard GAN vs. SkinGAN images side by side.

Want a quicker look first? [`gan_test/`](gan_test/README.md) is a short ~100 kimg test run.

## What's where

```
configs/          all settings (paper.yaml for the reproduction, skingan/ for SkinGAN)
src/skinlesion/   the code: data, features, models, training, evaluation, gan
scripts/          one script per step
skinGan/          the SkinGAN Colab notebook + its configs
gan_test/         short GAN test run
third_party/      downloads NVIDIA's StyleGAN2-ADA and patches it for current PyTorch
tests/            pytest suite (runs on fake data, no download needed)
mindmap/          open mindmap/index.html for an interactive map of the code
```

## Tests

```bash
python -m pytest -q
```

Takes about a minute and doesn't need the dataset.
