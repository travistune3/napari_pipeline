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

The repo includes a `project_folder/` as a starting template. You can copy it, rename the genotype subfolders, and put your .tif files in them:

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

TIF files should be z-stacks shaped (Z, channel, Height, Width). You can have any number of genotype subfolders.

---

## Channel layout

The pipeline needs to know which channel index corresponds to each role. This is set in the **Channel Configuration** section of the FRET tab and saved to `params.json`.

### What the channels are

The FRET biosensor uses two fluorescent proteins (Clover and mRuby2) linked by a molecular spring inside the cell. Force stretches the spring, reducing energy transfer between them.

| Channel | Role |
|---------|----- |
| Clover  | donor — directly excited |
| FRET 	  | sensitized emission — energy transferred to Ruby |
| Ruby    | acceptor — direct excitation, used as reference |
| ECM     | collagen/ECM structural channel |
| Actinin | cell body marker |
| Nuclei  | nuclear stain (optional) |

If you don't have a dedicated ECM channel you can mark the ECM channel as being the Clover channel. 

### Dataset 1 

```
Channel 0: Clover
Channel 1: FRET
Channel 2: mRuby2
Channel 3: Collagen (ECM)
Channel 4: Actinin
```

ECM is real collagen → leave "ECM is real collagen" checked.

### Dataset 2 

```
Channel 0: Clover
Channel 1: FRET
Channel 2: mRuby2
Channel 3: Nuclei
Channel 4: Actinin
```

No dedicated ECM channel — set ECM channel to 0 (Clover as proxy) and **uncheck** "ECM is real collagen". Set Nuclei channel to 3. The pipeline will use nuclei for cell segmentation and disable collagen-guided suppression.

### FRET tab fields

- **abt** — acceptor bleedthrough: how much Ruby signal leaks into the FRET detector under green excitation
- **dbt** — donor bleedthrough: how much Clover signal leaks into the FRET detector
- **G** — G factor: instrument calibration constant relating corrected FRET to donor intensity
- **Venus threshold** — minimum Ruby intensity; pixels below this are excluded (no reliable FRET)
- **Leave negative** — if checked, negative efficiency values are kept rather than clipped to 0
- **Background subtract** — subtract the mode intensity from each channel before FRET correction
- **ECM is real collagen** — uncheck when the ECM channel is a proxy (disables collagen-guided suppression)
- **Z sharpness trim** — drop blurry leading/trailing Z slices before projection (useful for thick fibroblast stacks)

---

## Running

conda activate napari_pipeline
cd /path/to/my_experiment
napari-pipeline


Click **Browse** in the UI top right to point it at your experiment folder.

---

## First time through

1. **FRET tab** — set your bleedthrough/G-factor values and channel layout, then click **Save Parameters**
2. **Segmentation tab** — click **Start Review Session**, paint a few dozen example pixels per class on a handful of images, then click **Train Now**
3. Check the prediction overlays; add more annotations and retrain if anything looks wrong, then click **Save Model**
4. **Batch tab** — confirm the file list looks right, click **Run Batch**
5. **Review tab** — scroll through the segmented outputs to sanity-check
6. **Analysis tab** — click **Load & Compute Batch**, then explore metrics and plots

---
