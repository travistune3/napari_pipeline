# napari_pipeline

The pipeline uses napari for the viewer. It does FRET force calculation, projects z-stacks to 2D, classifies pixels as ECM/cell/adhesion using a random-forest model, segments cells and adhesions, and then runs batch analysis comparing as many genotype groups as you have.

> ## ⚠ Work in progress — do not treat the output as final
>
> This pipeline is under active development and **its measurements are not
> necessarily correct.** An audit in 2026 found that reported adhesion forces
> had been inflated roughly 7× and that group statistics were pseudoreplicated
> by ~700×; both are fixed, but that history is the reason for the warning.
> Some quantities are still known to be unreliable — see
> [Interpreting the results](#interpreting-the-results) below, which you should
> read **before** using any number from this pipeline in a figure or a
> conclusion.
>
> Sanity-check segmentation by eye in the Review tab, and treat anything
> surprising as a pipeline bug until you have ruled one out.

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

Copy `project_template/` and rename the genotype subfolders, then put your .tif
files in them. **Keep your copy outside the repo, or name it
`project_folder_<something>` — those are gitignored.** Image data must never be
committed: one stack is 300–900 MB, well over GitHub's 100 MB file limit.

```
my_experiment/
    images/
        WT/
            img001.tif
            img002.tif
        I61Q/
            img003.tif
    output/          ← created automatically by Run Batch
    params.json      ← save your params after first time
    metadata.csv     ← optional: per-mouse grouping factors
    classifier.pkl   ← saved the classifier you train
```

TIF files should be z-stacks shaped (Z, channel, Height, Width). You can have any number of genotype subfolders. All images within one genotype folder must share the same height and width.

`project_template/README.md` documents every file above — each `params.json` key, the optional `metadata.csv`, and what the batch writes into `output/`.

Run the pipeline **from inside your project folder** — the working directory is the project:

```bash
conda activate napari_pipeline
cd /path/to/my_experiment
napari-pipeline                      # or: python /path/to/repo/pipeline.py
```

## Repo layout

```
pipeline.py              launcher — `python pipeline.py` from a project folder
napari_pipeline/         the package
    fret.py              FRET correction, efficiency, LUT inversion
    projection.py        z-stack → 2-D projection
    segmentation.py      masks, instance labels, 7-channel assembly
    pixel_classifier.py  random-forest ECM/cell/adhesion classifier
    analysis.py          per-cell/adhesion/image metrics + metric registry
    batch.py             batch processing, file scanning, manifests
    sarcomere.py         EXPLORATORY z-line detection + myofibril tracing
    myofibril.py         EXPLORATORY iterative myofibril tracer (stage 2)
    ui/                  the napari application, one module per tab
    Fret_LUT/            FRET force lookup table
project_template/        the project-folder layout, with no image data
```

---

## Interpreting the results

Read this before using any number from this pipeline. These are the points
that are easy to get backwards, and getting them backwards silently produces a
plausible-looking wrong answer rather than an error.

### Force is only meaningful in a band, and "unmeasurable" is not zero

Force comes from FRET efficiency through a lookup table for the
Clover–mRuby2 (GGSGGS)₇ vinculin sensor (LaCroix et al., *eLife* 2018).
Published vinculin loads for it are **1–6 pN**.

The LUT is near-vertical at low efficiency — E=0.05 → 12.9 pN, E=0 → **64 pN** —
so a pixel with almost no sensor signal reads as an enormous force. There is a
**force ceiling** (`force_ceiling_pn`, default **7.0 pN**) for this reason:
pixels whose efficiency falls below the corresponding floor are reported as
**not measurable**, not capped and not zero. If you raise or disable the
ceiling you will start reading the LUT's asymptote as data.

Channel 5 of the output therefore has three states. They are unambiguous
because the LUT bottoms out at 0.0986 pN, so a real force is never exactly 0:

| value | meaning |
|---|---|
| `0.0` | not inside an adhesion |
| `NaN` | inside an adhesion, force **not measurable** |
| finite | measured force in pN |

Every force metric is computed over the measurable pixels only, and is itself
`NaN` when under half an adhesion was measurable. **Check the
`Adhesion Force Coverage` metric**: a low value means that image was
under-exposed and its force numbers should not be trusted. Anything consuming
channel 5 directly must be NaN-aware — `regionprops(...).intensity_mean`
returns NaN if any single pixel is NaN.

### The statistical unit is the mouse (or whatever you randomised)

Images are repeated measures within an animal, and adhesions are repeated
measures within an image. Testing on pooled adhesions treats thousands of
correlated observations as independent samples and will report a tiny p-value
for a difference that does not exist between animals. On the dataset this was
developed against, one contrast gave:

| unit | n | p |
|---|---|---|
| adhesion | 6432 vs 5497 | 2 × 10⁻⁵ |
| image | 18 vs 22 | 0.90 |
| mouse | 3 vs 4 | 1.00 |

The Analysis tab's **Analysis level** therefore defaults to **Mouse**. Leave it
there for anything you intend to report; the Cell and Adhesion levels are for
inspecting within-image structure, not for hypothesis tests.

With a handful of animals per group the achievable p-value is bounded: at
n = 3 vs 4 the smallest possible two-sided Mann-Whitney p is **0.057**, and at
3 vs 3 it is **0.100**. The ranking table states this limit in its footer. A
table of non-significant results at that n means **underpowered**, not "no
difference". Metrics are ranked by effect size rather than p, because ranking
by p just ranks by sample size.

### Folder names are not necessarily the biology

The grouping factor is the `images/` subfolder name by default, which encodes
whatever the person who sorted the files meant by it. For tet-OFF (tTA)
systems in particular, **doxycycline suppresses the transgene**, so a folder
named `..._dox` is the *control* and `..._nodox` is the expressing arm — the
opposite of the natural reading.

Use `metadata.csv` to state the real factor rather than relying on folder
names: one row per mouse, `mouse_id` plus any factor columns, and they appear
in the **Group by** menu. A blank cell excludes that mouse from that grouping,
so animals that a factor does not apply to drop out instead of forming a
spurious third arm.

### Known-unreliable measurements

- **Everything ECM-derived**, when the ECM channel is a proxy rather than a
  real matrix stain. If `ecm_is_real` is unchecked, the "matrix" mask is
  largely whatever that channel actually contains. On the fibroblast dataset
  the median ECM fraction is **0.64** of the whole field, against **0.29** on
  the cardiomyocyte dataset where the ECM channel is genuine collagen — so the
  proxy channel is over-calling. (It is *not* established that the mask is
  simply sensor bleed-through: extracellular material fluorescing in that band
  would look the same, and three spatial tests favour real structure. See
  AUDIT O1.) A genuine matrix stain is the only real fix.
- **ECM under cells is under-detected, and AUDIT §22 says why.** The ECM class
  is an RF on collagen features alone. Above ~0.3 normalised collagen it fires
  identically inside and outside cells; the entire deficit is in the faint
  band, where **9.6M of 11.3M in-cell pixels sit** — and the training set is
  bright collagen against near-empty background, with 0.1–0.3 essentially
  unlabelled. Median per-cell `ecm_coverage` is **0.025** as a result. Any
  adhesion–ECM number inherits this; read §22 first.
- **15 metrics were deleted on 2026-08-27** because measurement showed they
  cannot support a conclusion — five were degenerate on this data, ten were
  invalid instruments (skeleton-based fibre widths reported ~7 µm for fibrils
  that are 0.1–1 µm). They were retired-but-still-computed for a while, which
  only meant the CSVs carried numbers nobody should read; the code, the columns
  and the whole `skan` dependency are now **gone**, and
  `tests/test_metrics.py::test_deleted_metrics_are_not_computed` keeps them
  gone. Deleting them changed no live number — all 30 survivors are
  bit-identical on both datasets before and after. **AUDIT §12 is the only
  remaining record of why**, so read it before reintroducing a branch count, a
  fibre width or Sholl analysis. The registry holds **30 live metrics**, 7 of
  them `ecm_mask`-gated.
- **Metrics are reported in µm, µm² and pN**; every pixel-valued column also
  keeps a raw-pixel twin so old outputs stay readable. Pixel size is read from
  the TIFF metadata, with `params.json` as an explicit override that warns on
  disagreement, and `output/batch_params.json` records what each run used.
- **Retrain when the acquisition changes.** Classifier features are computed
  from the projected images. The projection is a *mean* over Z, so the
  classifier is no longer sensitive to stack depth the way it was under the
  old sum projection — but a change in exposure, channel layout, or cell type
  still warrants retraining or at least checking predictions by eye.
- **Retrain whenever the projection changes.** The classifier's features are
  computed from the projected images, so a change to projection, background
  subtraction, or bleed-through correction invalidates a trained model.
  `PixelClassifier._VERSION` enforces this: a stale model is rejected with a
  "please retrain" message rather than silently predicting on shifted features.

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

**Channel order is per-acquisition — confirm it against your own microscope
notes rather than assuming one of the layouts below.** Getting it wrong does
not raise an error; it silently produces meaningless force values.

### Dataset 1 — cardiomyocyte (0.18 µm/px)

```
Channel 0: Clover        (donor)
Channel 1: FRET          (sensitized emission)
Channel 2: mRuby2        (acceptor)
Channel 3: Collagen      (ECM)
Channel 4: Actinin
```

ECM is real collagen → leave "ECM is real collagen" checked. No nuclei channel
(set it to -1). This is the layout in `project_template/params.json`.

### Dataset 2 — cardiac fibroblast (0.2167 µm/px)

```
Channel 0: Clover        (donor)
Channel 1: DAPI          (nuclei)
Channel 2: Actin
Channel 3: mRuby2        (acceptor)
Channel 4: Sensitized emission  (FRET)
```

Note this is **not** the same order as Dataset 1 — FRET is channel 4, not 1.

No dedicated matrix stain. The acquisition notes suggest the sensitized-emission
channel for segmenting ECM, so ECM is set to 4 and **"ECM is real collagen" is
unchecked**, which disables the collagen bleed-through corrections — you cannot
correct collagen bleed-through using a channel that is not collagen. Nuclei is
channel 1, so the pipeline uses nuclear-seeded watershed for cell instances.

Be aware that this makes the ECM channel a copy of the FRET channel, so the
resulting "matrix" mask is largely sensor signal rather than matrix — see
[Known-unreliable measurements](#known-unreliable-measurements).

### FRET tab fields

- **abt** — acceptor bleedthrough: how much Ruby signal leaks into the FRET detector under green excitation
- **dbt** — donor bleedthrough: how much Clover signal leaks into the FRET detector
- **G** — G factor: instrument calibration constant relating corrected FRET to donor intensity
- **Venus threshold** — minimum Ruby intensity; pixels below this are excluded (no reliable FRET)
- **Leave negative** — if checked, negative efficiency values are kept rather than clipped to 0
- **Background subtract** — subtract the mode intensity from each channel before FRET correction
- **ECM is real collagen** — uncheck when the ECM channel is a proxy (disables collagen-guided suppression)
- **Z sharpness trim** — drop blurry leading/trailing Z slices before projection (useful for thick fibroblast stacks)
- **Pixel size (um/px)** — isotropic pixel size for this dataset. Not auto-detected — read it off your TIFF/ND2 metadata (ImageJ-saved TIFFs carry it in the `XResolution`/`YResolution` tags as pixels-per-micron when `unit=micron`; ND2s carry it natively in their calibration metadata, e.g. via the `nd2` python package) and enter it here once per project. Everything scale-dependent is pegged to this value: the classifier's physical feature scales (0.3–10 um Gaussian/LoG/structure-tensor bank) are computed from it directly, and changing it live-rescales the Min cell area / Min adhesion area / Cell closing radius defaults below so the same real-world size is used regardless of camera/magnification. It's saved with the trained model, so predictions always use the pixel size the model was actually trained at.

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

## The two exploratory tabs

The **Sarcomere** and **Myofibrils** tabs are not part of the measured
pipeline. They read a `*_segmented.tiff` and write nothing; nothing they
compute is in `METRIC_REGISTRY` or in any CSV, and `batch.py` never calls
either module. They exist so that the method in `docs/AUDIT.md` §18–§21 can be
seen on real data rather than only read about.

**Sarcomere** detects z-lines on the cardiomyocyte actinin channel and traces
myofibrils by Cao et al. (2023). Two results from §19–§20 govern any use of
it:

* the sarcomere length to quote is the **spectral** one (1.84 µm on this
  dataset), which has no tuning parameter. The chain-derived length follows
  the midpoint of the distance gate it was given, so it is close to circular;
* the detection threshold must be **absolute, not a percentile**. A percentile
  passes a fixed fraction of pixels whatever the input, which made collagen
  produce as many "z-lines" as actinin.

**Myofibrils** runs the iterative tracer in `myofibril.py`: seed few and
confident, then let each chain's own axis and own spacing set the window it
searches, with a backtrack for contention and a chain-level score for
filtering. Every parameter is a labelled slider, every intermediate is a
layer, and **every search window is drawn where the tracer looked, in the
colour of the reason it gave up** — which is what answers "why did this chain
stop here".

Read **§21 before believing a longer chain is a better one.** Measured against
the negative controls, growth driven by a chain's own geometry is a modest
real gain, and **local re-detection inside the predicted window is not**: it
lengthens the clover control exactly as much as it lengthens actinin, and it
makes the links measurably worse against an independently measured fibril
direction (32.3° → 36.1°). Its switch defaults to off and should stay there.

Two defaults differ from the Sarcomere tab, both measured in §21.10/§21.12:
the stage-1 filter is the **hybrid**, which cuts chains running *across* a
bundle of parallel myofibrils from 28.2% to 19.2% at the same object yield;
and a seed chain may **not** overrule the spectral direction map
(`dir_yields=False`), which takes that figure to **4.9%** while the correct
chains rise 84 → 97. The Sarcomere tab keeps the annulus and the paper's
default, because §19–§20 are measured on them.

**Caveat on "negative control".** Clover is the VinTS donor, i.e. **vinculin**,
and costameres are vinculin bands in register with the Z-discs (Samarel 2005).
So clover may be a partial *true positive* for sarcomere-band structure rather
than a clean negative, and the actinin:clover ratio used throughout §19.9–§21
is not a clean specificity measure. **Collagen** — 0.0% of patches above the
periodicity null, 0 links in every §21 table — is the clean negative.

---
