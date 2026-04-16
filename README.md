# napari_pipeline

The pipeline uses napari for the viewer. It does FRET force calculation, projects z-stacks to 2D, classifies pixels as ECM/cell/adhesion using a random-forest model, segments cells and adhesions, and then runs batch analysis comparing as many genotype groups as you have.

## Install

You need Miniconda (or Anaconda). If you don't have it:
- Mac: https://docs.conda.io/en/latest/miniconda.html — download the `.pkg` installer
- Windows: same page, download the `.exe` installer — use **Anaconda Prompt** for everything below

Then in a terminal (Terminal on Mac, Anaconda Prompt on Windows):

git clone https://github.com/travistune3/napari_pipeline.git
cd napari_pipeline
conda env create -f environment.yml
conda activate napari_pipeline
pip install -e .


## Setting up your project folder

The repo includes a `project_folder/` as a starting template. Copy it, rename the genotype subfolders, and put your .tif files in them:

```
my_experiment/
    images/
        WT/
            img001.tif
            img002.tif
        I61Q/
            img003.tif
    output/          ← created automatically
    params.json      ← save your params after first time
    classifier.pkl   ← saved the classifier you train
```

TIF files should be z-stacks shaped (Z, channel, Height, Width). Channel order: Clover (donor), FRET, mRuby2 (acceptor), Collagen, Actinin. You can have any number of genotype subfolders.

---

## Running

conda activate napari_pipeline
cd /path/to/my_experiment
napari-pipeline


Click **Browse** in the UI top right to point it at your experiment folder.

---

## First time through

1. **FRET tab** — set your bleedthrough/G-factor values and click **Save Parameters**
2. **Segmentation tab** — click **Start Review Session**, paint a few dozen example pixels per class on a handful of images, then click **Train Now**
3. Check the prediction overlays; add more annotations and retrain if anything looks wrong, then click **Save Model**
4. **Batch tab** — confirm the file list looks right, click **Run Batch**
5. **Review tab** — scroll through the segmented outputs to sanity-check
6. **Analysis tab** — click **Load & Compute Batch**, then explore metrics and plots

---
