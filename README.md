# napari_pipeline

A napari application for FRET tension-sensor microscopy: it computes FRET
efficiency and force from z-stacks, classifies pixels as ECM / cell / adhesion
with a random-forest model, and compares per-mouse metrics across groups.

**Work in progress:** the measurements are not validated. Check segmentation by
eye in the Review tab before using any number.

## Install

Needs [Miniconda](https://docs.conda.io/en/latest/miniconda.html). On GitHub,
**Code → Download ZIP** and unzip it, then in a terminal (Anaconda Prompt on
Windows):

```bash
cd napari_pipeline-main
conda env create -f environment.yml
conda activate napari_pipeline
pip install -e .
```

## Getting started

Copy `project_template/` somewhere outside the repo, put your TIF z-stacks in
`images/<group>/`, then run the app from inside that folder:

```bash
conda activate napari_pipeline
cd /path/to/my_experiment
napari-pipeline
```

[`project_template/PROJECT_GUIDE.md`](project_template/PROJECT_GUIDE.md)
documents every file in a project folder: `params.json`, `metadata.csv` and
the batch outputs.

## First time through

1. **FRET tab**: set bleed-through / G factor and the channel layout, then **Save Parameters**.
2. **Segmentation tab**: **Start Review Session**, paint example pixels per class on a few images (for ECM include faint signal under cells — see the guide's caveats), **Train Now**.
3. Check the prediction overlays, annotate and retrain until they look right, then **Save Model**.
4. **Batch tab**: confirm the file list, **Run Batch**.
5. **Review tab**: scroll through the segmented outputs to sanity-check them.
6. **Analysis tab**: **Load & Compute Batch**, then explore metrics and plots.
