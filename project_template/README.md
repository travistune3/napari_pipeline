# Project folder template

Copy this whole folder to start a new experiment, rename the genotype
subfolders, and drop your `.tif` stacks into them. **Keep your copy outside
this repository, or name it `project_folder_<something>` — those are
gitignored.** Image data must never be committed; a single stack is 300–900 MB.

```
my_experiment/
    images/
        <genotype>/            one subfolder per group; the folder name is
            img001.tif         the default grouping factor
            img002.tif
        <genotype>/
    params.json                FRET calibration + channel map + pixel size
    metadata.csv               optional: per-mouse grouping factors
    classifier.pkl             written when you save a trained classifier
    output/                    written by Run Batch
```

Run the pipeline **from inside your copy** — the working directory is the
project:

```bash
conda activate napari_pipeline
cd /path/to/my_experiment
napari-pipeline            # or: python /path/to/repo/pipeline.py
```

## Input images

`.tif` z-stacks shaped **(Z, channel, height, width)**. Every image inside one
genotype folder must have the same height and width, since they are stacked
into a single output file per genotype — the batch will stop and name the
offending files otherwise.

## `params.json`

The copy here is a working example (fibroblast dataset). Edit it in the FRET
tab and press **Save Parameters** rather than by hand.

| key | meaning |
|---|---|
| `abt`, `dbt`, `G` | acceptor/donor bleed-through and G factor, from your calibration |
| `venus_thres` | minimum acceptor intensity; below it a pixel is not measurable |
| `leave_neg` | keep negative efficiencies instead of clipping to 0 |
| `background_subtract` | mode-based subtraction on the three FRET channels only. Turn **off** for data already offset-corrected |
| `force_ceiling_pn` | max reportable force (default 7.0). Above it the LUT is read on its near-vertical bottom where noise becomes tens of pN, so those pixels report NaN. `0` disables |
| `channels` | which stack index is which channel (see below) |
| `pixel_size_um` | isotropic µm/px — **read it off your acquisition metadata, it is not auto-detected**. Every physical feature scale and size threshold is pegged to it |
| `mouse_id_regex` | optional; a regex (or list) whose first group is the mouse ID, if your filenames match neither built-in pattern |
| `min_cell_area`, `min_adhesion_area`, `cell_closing_radius` | post-processing sizes in px; defaults are rescaled from `pixel_size_um` |

`channels` maps roles to stack indices. `ecm_is_real` says whether the ECM
channel is genuine collagen — set it to `false` when you are using a proxy
channel, which disables the collagen bleed-through corrections that would
otherwise "correct" using a channel that is not collagen. `nuclei: null`
means no nuclear channel, which falls back to non-nuclear cell splitting.

## `metadata.csv` (optional)

One row per mouse: `mouse_id` plus any factor columns you want to group by.
They appear in the Analysis tab's **Group by** menu alongside the folder name.

```csv
mouse_id,line,dox,expression,sex
2422,I61Q-TTA,no,ON,M
2417,I61Q-TTA,yes,OFF,F
3387,TTA,yes,,F
```

A **blank cell excludes that mouse from that grouping** — above, the TTA mouse
simply drops out of an `expression` comparison instead of forming a third arm.
Mouse IDs are parsed from filenames; if any come out as `unknown` the batch
warns, and mouse-level statistics will not work until you fix
`mouse_id_regex`.

## `output/`

Written by **Run Batch**; safe to delete and regenerate.

| file | contents |
|---|---|
| `<genotype>_segmented.tiff` | `(n_images, H, W, 7)` results — see the channel table below |
| `<genotype>_segmented.manifest.csv` | which raw file, mouse, and field each slice came from |
| `<genotype>_segmented.filenames.txt` | legacy sidecar, kept for older outputs |
| `batch_params.json` | the parameters, pixel size, LUT, and timestamp that produced these outputs |
| `cells.csv`, `adhesions.csv`, `ecm.csv` | tidy per-object tables with identity columns, written when you load a batch in the Analysis tab |

The 7 channels are: `0` collagen/ECM intensity, `1` ECM mask, `2` ECM skeleton
(weighted by fibre width), `3` actinin, `4` cell instance labels, `5` force,
`6` adhesion instance labels.

**Channel 5 uses three states**, which are unambiguous because the force LUT
bottoms out at 0.0986 pN so a real force is never exactly zero:

| value | meaning |
|---|---|
| `0.0` | not inside an adhesion |
| `NaN` | inside an adhesion, force not measurable |
| finite | measured force in pN |

## Before you trust the numbers

This pipeline is a work in progress and its measurements are not necessarily
correct. Read **Interpreting the results** in the [main README](../README.md)
first: what the force ceiling and the channel-5 `NaN` state mean, why the
statistical unit defaults to the mouse rather than the adhesion, why folder
names can invert the biology, and which metrics are known to be unreliable.
