# Pipeline audit — findings, fixes, and open work

## 1. What was audited

| | |
|---|---|
| **Audited at commit** | `725dd06` "changed adhesion segmetnation to work on clover channel" (2026-05-07) |
| **Fixes landed at** | `6d89849` "fixed fret calculation, statistics, reorganized the pipeline" (2026-08-09) |
| **Doc last verified** | 2026-08-27 — §14–§17 measured fresh (CM re-run, adhesion splitting, the NaN decomposition behind O5/O6). §10 (P2/v15) and §11 (CM regression) date from 2026-08-10; §3.6(b) from 2026-08-09 |
| **Code state** | P2, P3, P6, P15, P16, P23 and `tests/` were committed as `e47a108`, the §12 retirement and the 7 new metrics as `2363031`, both on 2026-08-10. On **2026-08-27** the 15 retired metrics were **deleted** (`540d701`), batch outputs gained provenance (`a139d06`), and this file entered version control (`6857527`) |
| **This file is now tracked** | Fixed 2026-08-27 (`6857527`): `docs/AUDIT.md` and `docs/snippets/*.py` are in the repository; the mouse table and acquisition notes stay ignored. This mattered because §12's reasoning is now the *only* record of fifteen deleted metrics. **`.claude/CLAUDE.md` is still gitignored** (`/.claude`) and still exists only on this machine |
| **Primary dataset** | `project_folder_bella_summer_2026` — cTnC-I61Q decellularized cardiac fibroblast matrix, VinTS Clover–mRuby2 vinculin tension sensor |
| **Dataset size** | 78 images, 13 mice (6 images each), 4 genotype folders, 1022×1022 px, **36–97 Z slices** |
| **Secondary dataset** | `project_folder_fall_2025` — cardiomyocyte CDM, 41 images, 4 mice, 10–30 Z slices. Re-run under v15 on 2026-08-10; see §11 |
| **Supporting records** | `docs/dECM mice_all.xlsx` (mouse table — covers all 13 CF mice and **none** of the 4 CM mice), `docs/READ ME for folder 251014.docx` (acquisition notes). Both gitignored |
| **Scope** | FRET math, projection, segmentation, per-object metrics, batch I/O, and the statistical treatment in the Analysis tab |

**Reading the file references.** The fixes were applied together with a
reorganization: the 2,900-line `pipeline.py` monolith became the
`napari_pipeline/` package, with the GUI split into `napari_pipeline/ui/*.py`
and `pipeline.py` reduced to a launcher. `classical_segmentation.py` and
`seed_labels.py` were deleted. Locations in §2 are therefore **where the bug
was, in the pre-reorganization tree**; a `pipeline.py:1959` reference means the
monolith. Locations in §4 (open work) are current-tree and are kept current.

The audit found that reported adhesion forces were inflated ~7× by two
compounding defects, that group statistics were pseudoreplicated by ~700×, and
that the folder naming inverts the actual disease contrast. Roughly 24 further
defects were found alongside these.

**Headline conclusion:** before these fixes, the pipeline's force numbers and
its p-values were both artifacts. Neither the magnitudes (median 3.04 pN, 8% of
adhesion pixels above 40 pN, against a sensor calibrated for 1–6 pN) nor the
significance (p = 2×10⁻⁹ for a contrast that is p = 0.86 between mice) survived
contact with the data.

---

## 2. Findings

Severity: **S1** = wrong numbers reported as results; **S2** = wrong numbers in
a derived metric; **S3** = correctness/robustness defect with no effect on the
main result; **S4** = documentation or packaging.

### 2.1 Core findings — fixed

#### F1 — Projection weights ignore the FRET exclusion mask  · S1 · `projection.py:315`

The Z-projection weights each slice by acceptor brightness, but computed that
weight from the raw acceptor image *before* the `venus_thres` exclusion was
applied. Voxels that `fret_correct` had already declared unmeasurable — their
efficiency forced to 0 — still voted in the weighted mean.

Evidence: 93% of voxels in this dataset are sub-threshold, and a median **91%**
of each pixel's total projection weight came from excluded voxels. Those voxels
carry efficiency 0, so they drag the projected efficiency toward zero — which
the LUT reads as enormous force.

```python
weight_vol[z] = np.clip(iaa, 0, None)                    # before
weight_vol[z] = np.clip(iaa, 0, None) * result['valid']  # after
```

#### F2 — No force ceiling; the LUT asymptote was read as data  · S1 · `fret.py:158-162`

The FRET–force LUT is near-vertical below E≈0.1: E=0.05 → 12.9 pN, E=0.01 →
37.9 pN, E=0 → **64.1 pN**. Nothing capped the lookup, so a pixel with almost
no sensor signal reported tens of pN.

Evidence: **47%** of `i61q_dox` adhesion pixels reported >10 pN and **8%**
>40 pN, pinned at the E=0 table entry — against a sensor whose published
vinculin loads are 1–6 pN.

#### F3 — Discontinuity at zero  · S1 · `fret.py:154-162`

Negatives were clipped to 0, then the force lookup skipped exact zeros
(`force[eff > 0]`). So E=0.000000 → 0 pN while E=0.000001 → 64 pN: the two
physically identical pixels landed at opposite ends of the scale.

#### F4 — `mean_force` averaged structural zeros  · S2 · `analysis.py:229-232`

`mean_force` was taken over every pixel in the adhesion including zeros, while
`median_force` excluded them — two columns computed over different populations
and presented side by side.

#### F5 — Pseudoreplicated statistics; no identity in the frames  · S1 · `pipeline.py:1959-1969` (now `ui/analysis_tab.py`), `batch.py:349-361`

`run_batch` grouped only by genotype folder and returned bare arrays. Per-image
DataFrames were concatenated with **no image or mouse column**, and `cell_id`
restarted at 1 in every image, so cells from different images collided. The
design is 13 mice × 6 images, but every test ran on ~10⁵ pooled adhesions.

Same data, same metric, primary contrast:

| unit | n | medians | p |
|---|---|---|---|
| adhesion (as shipped) | 9166 vs 8668 | 4.19 vs 3.91 pN | 2.2 × 10⁻⁹ |
| image | 18 vs 24 | 4.19 vs 4.03 pN | 0.99 |
| mouse | 3 vs 4 | 4.02 vs 3.95 pN | 0.86 |

Group explains ~2% of the variance in per-image median force; mouse and field
explain the rest.

#### F6 — Metric ranking sorted by p, which sorts by n  · S2 · `pipeline.py:2134-2138` (now `ui/analysis_tab.py:850-854`)

Ranking metrics by p-value ranks them by sample size. Per-adhesion metrics
(n ≈ 10⁴) therefore always outranked per-image ones (n ≈ 20), regardless of
effect size.

#### F7 — Mouse-ID regex matched no filename  · S1 · `batch.py:163`

The single pattern `_(\d{4})_\d{4}_` matches the CM layout
(`20240403_1819_1819_2_CM_CS1.tif`) but not the CF layout
(`251014_CF_decm_3387_018.tif`), so `mouse_id` was `'unknown'` for the entire
project — silently, with no warning.

#### F8 — No provenance  · S3 · `batch.py:357-368`

Outputs carried no record of the parameters that produced them: no pixel size,
no FRET coefficients, no LUT, no classifier, no timestamp.

**Extended 2026-08-27 (`a139d06`) — parameters were not enough.** The original
fix recorded what the run was *configured* with but not what code ran, and that
gap bit: the CM stacks in `output/` were current while the CSVs beside them were
eight metric columns behind, because they had been measured before `2363031`
added the metrics. Nothing in the pipeline could say so. `batch_params.json` now
also records `git_sha`, `git_dirty`, `classifier_version`, and a **sha256 of the
model file** — a content hash rather than a path, because `classifier.pkl` is
overwritten in place by a retrain, so the path is not an identity.
`ui.stats.provenance_notes()` reads it back and is called by both the Analysis
tab and `measure_batch.py`. Outputs written before this date carry no `git_sha`
and say so on load.

#### F9 — The grouping axis hides the disease contrast  · S1 · folder layout

Dox suppresses I61Q (tTA is tet-OFF), so `i61q_nodox` is the *expressing* arm
and `i61q_dox` is its within-line control — the inverse of what the folder
names suggest. Confirmed against `docs/dECM mice_all.xlsx`. Grouping by folder
name alone offers no way to express the real factor.

### 2.2 Sweep — fixed, no effect on correct-path numbers (7A)

| id | finding | location | sev |
|---|---|---|---|
| A1 | `predict()` wrote to `_feat_cache` without appending to `_feat_cache_order`, so those entries were never eligible for eviction — ~493 MB leaked per reviewed image | `pixel_classifier.py:593` | S3 |
| A2 | `np.stack` on mixed image sizes raised an opaque error naming no file | `batch.py:361` | S3 |
| A3 | `run_batch`'s return value (including its per-file error list) was discarded by the `thread_worker` generator, so a run where most files failed still reported "Batch processing complete" | `pipeline.py:1489-1508` (now `ui/batch_tab.py`) | S3 |
| A4 | `seaborn` imported but declared nowhere; `skan`/`astropy` are base requirements of the Analysis tab but sat in an optional extra while the README instructs a plain `pip install -e .` | `pyproject.toml`, `environment.yml` | S4 |
| A5 | `seed_labels` docstring stated the force direction backwards ("tiny FRET efficiency maps to ~0.1 pN" — it maps to ~64 pN) | `seed_labels.py:11-13` (module since deleted) | S4 |
| A6 | `add_annotations`/`get_annotations` docstrings said `(H, W, 4)`; the array is `(H, W, 3)` | `pixel_classifier.py:357,370` | S4 |
| A7 | Every batch worker retained the classifier's embedded training volumes and annotations | `batch.py:67-80` | S3 |
| A8 | `_pegged_area_params` returned a **float** closing radius, and `disk(4.15)` yields a 10×10 footprint with no centre pixel, shifting the closed cell mask by half a pixel | `batch.py:41`, `segmentation.py:369` | S3 |
| A9 | `METRIC_META` described the Sholl radii as a fixed "10–130 px" although they are rescaled by pixel size | `analysis.py:881` | S4 |

### 2.3 Sweep — fixed, changes output numbers (7B)

| id | finding | location | sev |
|---|---|---|---|
| B1 | Saturation guard tested `>= 65535` **after** background subtraction, so it could never fire when the camera offset is non-zero (CF ≈ 500). Collagen/actinin saturation was never checked at all — CM actinin hits 65535 in up to 0.77% of pixels | `fret.py:133`, `projection.py:302-311` | S2 |
| B2 | The `background_subtract` checkbox was saved and gathered but **never read** — it did nothing | `pipeline.py:206-208,1445` (now `ui/fret_tab.py`), `projection.py:303-307` | S2 |
| B3 | `project_actinin` subtracted α×ECM unconditionally, and the 2-D post-correction repeated it, even when `ecm_is_real=False` — "correcting collagen bleed-through" using a channel the user has declared not to be collagen | `projection.py:108-110,324-331` | S2 |
| B4 | `peak_local_max` defaults to `exclude_border=True`, so nuclei within `min_distance` of the frame edge produced no watershed seed and their cells merged into a neighbour or vanished | `segmentation.py:210-212` | S2 |
| B5 | Watershed fragments below `min_cell_area` were **zeroed**, punching holes in otherwise-valid cells | `segmentation.py:178-180,224-226` | S2 |
| B6 | Sholl analysis sampled `junction_coords[:5]` — the first five in raster order, i.e. the top-left corner of every image | `analysis.py:599` | S2 |
| B7 | `fiber_width` took the nearest skeleton pixel with no distance gate, so an adhesion far from any matrix still reported a fibre width | `analysis.py:275-281` | S2 |
| B8 | `local_ecm_curvature` broke on the *first* branch within tolerance in dict order rather than the nearest | `analysis.py:296-301` | S2 |
| B9 | `ecm_alignment_cosine` was computed even when the cell centroid is inside ECM, where the direction to the "nearest ECM pixel" is pure noise | `analysis.py:452-464` | S2 |
| B10 | Ripley's K was given `area=cell_area` but a window defined by the adhesion-centroid bounding box, so λ = n/area was inconsistent with the window; `mode='none'` applied no edge correction | `analysis.py:492-499` | S2 |
| B11 | `dead_end_ratio` counted only skan branch-type 1, contradicting its own docstring by ignoring type 0, which has *two* free ends | `analysis.py:588` | S2 |
| B12 | `branch_density = n/total_length` is the exact reciprocal of `mean_branch_length = total_length/n` — two registry entries carrying one piece of information, inflating the BH multiple-testing count | `analysis.py:584-586` | S2 |
| B13 | No version gate on the projection change, so a classifier trained on the pre-B2/B3 projections would silently predict on shifted features | `pixel_classifier.py:247,639-643` | S1 |

---

## 3. Fixes applied

### 3.1 Force: ceiling and NaN semantics

Two helpers in `fret.py` make LUT inversion happen in exactly one place:

- `eff_floor_from_force_ceiling(force_ceiling_pn, lut_eff, lut_force)` — inverts
  a maximum reportable force into the efficiency floor below which the LUT is
  not trusted. Default ceiling **7.0 pN** → floor **0.1507**. `0` disables.
- `eff_to_force(eff, lut_eff, lut_force, eff_floor=0.0)` — returns `np.nan`
  where efficiency is non-finite or at/below the floor.

Returning NaN rather than 0 below the floor removes the F3 discontinuity for
free: clipped-to-zero pixels are `<= floor` and become NaN, so there is no
longer a cliff between E=0 and E=1e-6.

`fret_correct` gained `eff_floor`, routes its lookup through `eff_to_force`, and
returns a **`'valid'`** key — the boolean complement of its exclusion mask — so
callers stop re-deriving it.

### 3.2 Projection

- The one-line F1 fix: `weight_vol[z] = np.clip(iaa, 0, None) * result['valid']`.
- `_fret_weighted_mean` returns **NaN** where total weight is zero, so "no valid
  slice anywhere" flows into the NaN path instead of reading as E=0.
- Both projection paths go through `eff_to_force`; the `'max'` path is a guarded
  `np.nanmax` over `np.where(valid, eff_vol, np.nan)`.
- `project_channels` gained `force_ceiling_pn=7.0` and
  `background_subtract_fret=True` (B2), and honours `ecm_is_real` in both alpha
  correction sites (B3). Saturation is computed from the raw stack before
  subtraction, and collagen/actinin saturation is now warned about (B1).

**The resulting channel-5 convention.** The LUT minimum is 0.0986 pN, so a real
force can never be exactly 0 and three states are distinguishable without a new
channel:

| value | meaning |
|---|---|
| `0.0` | not inside an adhesion |
| `NaN` | inside an adhesion, not measurable |
| finite | inside an adhesion, measured |

The 7-channel output format is unchanged.

### 3.3 NaN-aware metrics

`regionprops(..., intensity_image=force_int).intensity_mean` returns NaN if any
pixel is NaN, which would poison every force metric. Both measure functions now
share `analysis._adhesion_force_stats`, which computes mean/max/median over the
**finite** pixels and returns `valid_frac`; force statistics are NaN when under
half the adhesion was measurable.

- `measure_adhesions` gained a **`force_valid_frac`** column;
  `total_force = mean_force × n_valid_px` (mean × *measured* area).
- `measure_cells`: every consumer of per-adhesion mean force
  (`mean_force_on_ecm`/`off_ecm`, `force_polarization`, `orientation_coherence`,
  `force_per_cell_area`) drops NaN adhesions from its aggregation rather than
  counting them as zero force.
- New QC metric **`Adhesion Force Coverage`** in the registry.

### 3.4 Identity and provenance

- `scan_raw_data` tries a **list** of mouse-ID patterns
  (`DEFAULT_MOUSE_ID_PATTERNS`), overridable per project via `mouse_id_regex` in
  `params.json`, and warns when any file yields `'unknown'`.
- `run_batch` writes `<genotype>_segmented.manifest.csv`
  (`slice_index, filename, mouse_id, genotype, field_type, field_num`) alongside
  the existing `.filenames.txt`, which stays for compatibility.
- `run_batch` writes `output/batch_params.json` — full params, pixel size, LUT
  path, timestamp.

### 3.5 Grouping and mouse-level statistics

- **FRET tab**: `Max reportable force (pN)` spinbox, default 7.0, saved to
  `params.json` and plumbed through to `project_channels`.
- **Optional `<project>/metadata.csv`**: `mouse_id` plus arbitrary factor
  columns. A **blank cell excludes that mouse from that grouping**, so TTA/NTG
  mice drop out of an `expression` comparison rather than forming a spurious
  third arm. Missing file falls back to folder-name grouping.
- **Analysis tab**: every per-image DataFrame is tagged with
  `source_file, mouse_id, image_index, group` + metadata columns before
  concatenation. New **`Group by:`** and **`Analysis level:`** combos;
  `_series_at_level(metric, level, group_by)` replaces `_get_batch_series`:
  - adhesion / cell — raw rows
  - image — median within `source_file`
  - mouse — median of per-image medians (weights images equally)
- Ranking sorts by **|effect size|** (rank-biserial for 2 groups, ε² for >2),
  not by p, and reports per-group n *at the selected level*, raw p and BH p.
  A footer states the minimum achievable two-sided Mann-Whitney p at the current
  n (0.100 for 3v3, 0.057 for 3v4) so a non-significant table reads as
  underpowered rather than negative.
- `cells.csv`, `adhesions.csv`, `ecm.csv` are written to the output folder on
  every successful batch load, carrying all identity and metadata columns, for
  mixed-model fitting outside the GUI.
- **Review tab**: prefers `*.manifest.csv`, shows the mouse ID, and sets
  explicit `contrast_limits` on the Force layer (napari's auto-range breaks on
  NaN). Same for the live Force layer in the Segmentation tab.

### 3.6 Measured effect

#### (a) The force fix in isolation

One image per mouse (13 images), reusing the **existing** segmentation so only
the force computation differs. Reproduce with `docs/snippets/check_force.py`
(§5.1).

| | before | + mask weights (F1) | + 7 pN ceiling (F2) |
|---|---|---|---|
| median per-mouse force | 3.04 pN | 1.88 pN | **1.51 pN** |
| SD across 13 mice | 2.08 | 1.59 | **0.71** |
| range across mice | 1.66–9.19 pN | 0.94–6.53 pN | **0.92–3.56 pN** |
| adhesion px >10 pN | 1.4–41.9% | 0.8–29.0% | **0%** |

Force coverage (`force_valid_frac`) is lowest for exactly the mice that were
producing the fake 5–9 pN readings — 3386 (0.53), 3368 (0.59), 2417 (0.63) —
and 0.79–0.98 for the other ten. Those three are the under-exposed
acquisitions; the old pipeline turned their missing signal into large forces.

#### (b) The full re-run

Classifier retrained on the corrected projections (§5.3), then all 78 images
re-processed. Segmentation therefore differs too, so these numbers are not
directly comparable with (a) — they are the state of the pipeline as it now
stands.

| | before | after |
|---|---|---|
| adhesion px above the ceiling | 47% of `i61q_dox` >10 pN | **0 of 2,566,126** (max exactly 7.000 pN) |
| per-mouse median force | 3.04 pN (SD 2.08, range 1.66–9.19) | **2.26 pN (SD 0.54, range 1.37–3.13)** |
| force coverage per mouse | — | 1.00 for 10 of 13 mice; lowest 2417 = 0.37 |
| cell masks with interior holes | 28/78 images, 9,119 px | **1/78 images, 44 px** |
| total cells | 383 | 421 |
| ECM mask fraction (median) | 1.000 | 0.763 |
| images >99% ECM | 46/78 | 6/78 |

Notes on the two rows that moved in the "wrong" direction:

- **Cell count rose by 38.** This is B4 working: restoring `exclude_border=False`
  gives edge nuclei a watershed seed, so cells that previously merged into a
  neighbour or vanished are now labelled. 243 of the 421 cells touch the frame
  border. B5 alone cannot create labels — it only merges or deletes.
- **Per-mouse median force is 2.26 pN, not the 1.51 pN of table (a).** The
  segmentation changed: the retrained classifier places adhesions on genuine
  sensor signal, which is why 10 of 13 mice now have *complete* force coverage
  rather than 53–98%. 2.26 pN sits inside the published 1–6 pN VinTS band, and
  the spread across mice is tighter than either column of (a).

**The statistical claim, end to end.** `i61q_nodox` vs `i61q_dox` on Adhesion
Mean Force, same data, through the real Analysis-tab code path:

| unit | n | medians | p |
|---|---|---|---|
| adhesion | 6432 vs 5497 | 2.02 vs 1.86 pN | 1.9 × 10⁻⁵ |
| image | 18 vs 22 | 2.16 vs 2.26 pN | 0.90 |
| mouse | 3 vs 4 | 1.78 vs 2.29 pN | 1.00 |

The `p ≈ 10⁻⁵` is entirely an artifact of counting adhesions as independent
samples. The tab now defaults to the mouse row.

*The image row is 22, not 24, because two `i61q_dox` images drop out:
`..._2929_036.tif` yields no adhesions at all, and `..._2929_035.tif` yields
adhesions whose force is entirely unmeasurable (median force NaN). Both belong
to mouse 2929 — the mouse with the shallowest stacks (median 44.5 Z). Every
number in this section was re-derived from `output/{adhesions,cells,ecm}.csv`
on 2026-08-09 and matches.*

**ECM segmentation improved but is not fixed.** Median ECM fraction fell from
1.000 to 0.763 and the number of images that are >99% ECM fell from 46 to 6,
because the classifier was retrained on projections that no longer double-count
excluded voxels or apply a bogus alpha correction. The root cause in O1 — the
ECM class is trained on the sensitized-emission channel, which is largely the
sensor — is unchanged, so ECM-derived metrics remain untrustworthy.

---

## 4. Forward work

Ordered by how much it would change a published conclusion.
**P3 is done (§7); the recommended next action is O6** — G moves the force
headline by 3.2×, which is larger than every software fix in this document
combined, and it is not fixable in software.

*Reinforced 2026-08-27.* O5's pixel decomposition found CF's acceptor running
**12× dimmer than its donor**, which is very likely the same fact as the
anomalous G = 0.19 rather than a second oddity, and which predicts the large
censored fraction at the force ceiling. O6 is now supported by direct
measurement, not only by the G sweep. The software queue below (P25–P33) is
real but none of it moves a number the way O6 does — the exception is that
**O8 has been demoted, not promoted**: the external check it proposes is the
best available answer to O6, and the data for it is not on this machine.

### O1 — ECM segmentation is unreliable  (part software, part experiment)

Before the fixes: median ECM fraction 1.000, **46 of 78 images >99% ECM**,
skeleton length 3 px versus ~25,000 px depending on image. Successive fixes
improved it — v13 (corrected projections) 0.763 with 6/78 images >99%, v14
(mean projection, §7) 0.704 with 0/78, v15 (background subtraction, §10)
**0.638** with a maximum of 0.851. But a median of nearly two-thirds of the
field being "matrix" is still not a credible segmentation, against **0.291** on
the CM dataset where the ECM channel is real collagen (§11).

**This contaminated 20 of the then-38 registry metrics**, not the 12 originally
stated here. Recounted against `analysis.METRIC_REGISTRY` at the time:

| table | n | metrics that depend on the ECM mask |
|---|---|---|
| `ecm` | 8/8 | all of them |
| `cells` | 6/15 | `ecm_coverage`, `adhesions_on_ecm_frac`, `mean_force_on_ecm`, `mean_force_off_ecm`, `ecm_alignment_cosine`, `mean_adhesion_ecm_gap` |
| `adhesions` | 6/15 | `dist_to_ecm`, `dist_to_skeleton`, `ecm_overlap_frac`, `fiber_width`, `branch_overlap_count`, `local_ecm_curvature` |

Only the 18 remaining metrics — cell shape, adhesion shape, and the force
columns — are safe to interpret for this dataset today.

**Root cause #1, revised 2026-08-09 — the original claim does not survive
testing.** This section previously asserted that the sensitized-emission channel
correlates r = 0.81–0.93 with the donor and therefore "the matrix mask is
largely the sensor." The correlation is real and in fact stronger than recorded
(**r = 0.915–0.965** with clover, 0.80–0.82 with ruby, and only 0.06–0.24 with
actin), but **the inference from it is invalid**: broadband autofluorescence
from extracellular material appears in the donor band *and* the sensitized band
and would produce exactly this correlation. A high r cannot distinguish "this
channel is sensor bleed-through" from "both channels see the same
autofluorescent structure."

Three spatial tests argue against the sensor interpretation:

| test | result | reading |
|---|---|---|
| Is the mask following signal at all? | median signal 1.40× higher inside the mask than outside; outside sits at the ~500-count camera offset | real segmentation, not noise |
| Is the mask just the cells? | only **18.5%** of the ECM mask lies inside a cell body; signal in the ECM-outside-cells region (640–889) matches signal in ECM-inside-cells (630–1004) | 81% of the mask is genuinely extracellular, at full intensity |
| Is it out-of-focus glow from the cells? | signal vs distance from nearest cell is **flat** — e.g. 926 at 0–10 px, 1012 at 25–50 px, 842 at 100–200 px | not bleed from the sensor; the structure exists independently of the cells |

So there **is** real extracellular material fluorescing in this band, and the
mask is plausibly picking up real matrix. Whether that material is specifically
matrix — as opposed to debris, retained protein, or something else extracellular
— is exactly the question the data cannot answer, and needs a specific stain
(O1's remedy is unchanged). What has changed is that "the mask is just the
sensor" should not be repeated as established; it was an over-reading of a
correlation.

**A median coverage of 0.70 may not even be wrong.** A cell-derived matrix is a
confluent deposited layer, so genuinely covering most of the field is
biologically plausible. That reframes the problem: the issue is not necessarily
a bad mask, it is that **skeletonisation is the wrong tool for a near-confluent
mask**. Medial-axis topology only measures architecture when the structure is
thin relative to the gaps between its parts. For matrix that covers 70% of the
frame, intensity-based texture or anisotropy measures would be the appropriate
instrument, not branch counts.

**High coverage corrupts skeletonization — measured, not inferred.** Taking the
sparsest real ECM mask (39.5% coverage) and dilating it, so the underlying
structure is *identical* and only coverage changes:

| dilation | ECM frac | skeleton length | branches | branch density | fibre width |
|---|---|---|---|---|---|
| 0 | 0.395 | 15,760 | 1,217 | 2.95e-3 | 18.6 px |
| 2 | 0.417 | 8,435 | 287 | 6.59e-4 | 30.1 px |
| 5 | 0.447 | 6,454 | 105 | 2.25e-4 | 39.2 px |
| 12 | 0.509 | 5,538 | **51** | 9.59e-5 | 48.2 px |

An 11-point coverage change destroys **96% of branches** and inflates fibre
width 2.6×, with no change in the underlying structure. Real coverage in this
dataset spans 0.395–0.958.

The mechanism: skeletonization returns the medial axis. For a thin network that
is the fibre centrelines; as neighbouring fibres merge into blobs their two
centrelines become one, junctions vanish, and the distance transform at the
skeleton — which is what `fiber_width` reports — measures blob half-width. That
is why the real data shows `fiber_width` at a median 39 px (≈17 µm across, when
collagen fibrils are 0.1–1 µm) and `local_ecm_curvature` at a median of exactly
0.000.

**This is a false-positive generator.** ECM coverage differs between groups
(Kruskal-Wallis **p = 0.015**; con_nodox median 0.817 vs i61q_nodox 0.643), and
the skeleton metrics track coverage almost deterministically:

| metric | Spearman ρ vs coverage | p |
|---|---|---|
| `mean_fiber_width` | **+0.876** | 9e-26 |
| `branch_density` | **−0.844** | 3e-22 |
| `mean_branch_length` | +0.820 | 5e-20 |
| `dead_end_ratio` | −0.578 | 3e-08 |
| `skeleton_length` | −0.335 | 0.003 |

So a significant group difference in fibre width or branch density is fully
predicted by the coverage difference, with no matrix biology required. Treat any
such result as provisional until the coverage confound is controlled.

**Superseded 2026-08-10, and deleted 2026-08-27 — 10 of these metrics are gone.** The
coverage coupling below was re-measured on v15 and is undiminished
(`branch_density` −0.871, `mean_branch_length` +0.866, `mean_fiber_width`
+0.792), so flagging them was not enough. See §12. What *has* improved is that
coverage no longer differs significantly between groups (Kruskal-Wallis
p = 0.015 → **0.113** at image level, 0.387 at mouse level), so the
false-positive generator described below has largely defused itself — while the
instrument remained wrong, which is why retirement — and then deletion — rather
than a warning was the right response. The paragraph below records the earlier,
weaker remedy.

**What was done about it (not gating).** An earlier proposal to suppress these
metrics when `ecm_is_real=False` was wrong: that flag is about whether the
channel is a genuine collagen stain — it governs the alpha bleed-through
correction — and mask quality is a measurable per-image quantity, not a
project-level boolean. Instead the 20 affected metrics carry
`depends_on: 'ecm_mask'` in `METRIC_META`; the Analysis tab appends a warning to
their description, and an **Include ECM-mask-derived metrics** checkbox (default
**on**) controls whether they enter the ranking and the BH family. Unchecking
dropped the family from 38 to 18, which materially relaxed the correction for
the metrics that do not depend on the mask. At the time nothing was removed from
the CSVs; 14 of the 20 have since been deleted outright (§12).

*Current state after §12's deletion (2026-08-27):* the registry holds **30**
live metrics, of which **7** are `ecm_mask`-gated, 4 read the ECM channel
without the mask, and 19 are ECM-independent. Unchecking the box now takes the
BH family from 30 to 23. Ten of the original 20 contaminated metrics were
deleted rather than flagged, and the 21-metric `depends_on: 'ecm_mask'` count
that this paragraph's checkbox once gated is now 7 — pinned by
`tests/test_metrics.py::ECM_DEPENDENT_COUNT`.

> **Root cause #2 (software, new — measured 2026-08-09): the ECM mask is a
> function of stack depth.** Across the 78 CF images, ECM area fraction tracks
> the number of Z slices at Spearman **ρ = +0.797, p = 3 × 10⁻¹⁸**:
>
> | Z quartile | median ECM fraction | median skeleton length |
> |---|---|---|
> | 36–50 | 0.63 | 17,676 px |
> | 50–56 | 0.74 | 18,036 px |
> | 57–62 | 0.78 | 16,574 px |
> | 63–97 | **0.96** | 14,243 px |
>
> Deeper stacks are called almost entirely matrix and their skeletons collapse.
> This is **P3** — the projection is a *sum* over Z and the RF features are
> absolute intensities, so a 2.7× swing in slice count (36 to 97, not the
> 37–62 previously recorded here) rescales every feature for identical biology.
> The same dependence shows up more weakly in the other masks: median cell area
> ρ = +0.34 (p = 0.002), adhesion count ρ = +0.27 (p = 0.016).
>
> Z depth is not randomised: per-mouse median Z ranges 44.5 (2929) to 68.5
> (2422, 3386), and slice count differs across the four groups at the image
> level (Kruskal-Wallis p = 0.017). At the mouse level the primary contrast is
> balanced (p = 0.72 at n = 3 v 4, which is underpowered either way), so this is
> not yet a demonstrated confound of the headline comparison — but it is an
> uncontrolled, group-correlated nuisance variable in every mask-derived metric,
> and unlike root cause #1 it is fixable in software.

**Cross-dataset evidence for root cause #1 (new, 2026-08-10).** The CM dataset
is the control this argument never had: it carries a *genuine* collagen channel
(`ecm_is_real=True`, so the alpha bleed-through correction actually runs), where
CF uses the sensitized-emission proxy. Same code, same v15 classifier
architecture, both re-run on 2026-08-10:

| dataset | ECM channel | median ECM fraction | max |
|---|---|---|---|
| CF (`bella_summer_2026`) | 4, sensitized emission (proxy) | **0.638** | 0.851 |
| CM (`fall_2025`) | 3, collagen (real) | **0.291** | 0.701 |

A real matrix stain yields a credible 29% of the field; the proxy channel yields
64% of it. The two datasets differ in cell type, classifier and annotator, so
this is not proof — but it is the first evidence that separates "the mask
over-calls" from "this channel over-calls," and it points at the channel.

*What root cause #1 would take:* a genuine matrix stain (fibronectin/collagen
IF) on a subset of the **CF** data, or accepting that ECM-derived metrics do not
exist for that dataset and removing them from the registry for CF projects. Not
fixable in software. *Root cause #2 (P3) is done* — see §7 — so the residual
0.638 on CF is now the sensor-channel problem with the arithmetic removed.
**But P3's fix did not fully transfer to CM: ECM fraction there still tracks Z
at ρ = +0.365 (p = 0.019).** See §11.

### O2 — The control arm is two different lines  (design)

`con_dox` = TTA, `con_nodox` = NTG. The dox axis is confounded with
TTA-vs-NTG. TTA no-dox mice (2414, 2420, 2439) exist in the mouse table but are
unused. *What it would take:* image the existing TTA no-dox mice, or restrict
analysis to the within-line `i61q_nodox` vs `i61q_dox` contrast — which is what
the `metadata.csv` `expression` factor now expresses.

### O3 — CDM prep-date confound  (design)

Both I61Q arms contain ~Aug/Nov 2024 harvests; both control arms are all
~Feb 2025 (DOB + 7 months, from the mouse table). Batch and genotype are
partially aliased. *What it would take:* a prep-date factor in the model, which
`metadata.csv` can now carry (`dob` is recorded), plus enough mice per date to
separate them — currently there are not.

### O4 — Sex imbalance  (design)

`con_nodox` is all female. Recorded in `metadata.csv` as a `sex` factor so it
can at least be checked.

### O5 — Acceptor SNR is marginal  (experiment)

16–93 counts over a ~497 offset; p99 240–536; 89% of voxels sub-threshold in
some stacks. This is a floor on everything downstream, and it is why
`force_valid_frac` is 0.53 for the worst mouse. *What it would take:* longer
acceptor exposure at acquisition. Nothing in software recovers absent photons —
the fixes here make the absence visible instead of converting it into force.

**CM is worse than CF on this axis** (measured 2026-08-10). Under v15, CF reaches
full force coverage for 11 of 13 mice, but CM's median `force_valid_frac` is
**0.642** (5th percentile 0.394) and **16.2% of its 4,523 adhesions (731) report
no force**. Censoring is from the high-force end — low efficiency
maps above the ceiling and becomes NaN — so CM's reported 3.79 pN is a median
over the measurable subset and is biased low against whatever those pixels
would have read. The censoring is doing its job; the acquisition is the limit.

**Where the unmeasurable pixels actually come from — measured 2026-08-27.** The
sentence above said "no measurable force at all", which was too strong, and the
attribution to acceptor SNR was an assumption rather than a measurement. Six
images per dataset were re-projected and every adhesion pixel classified by
*why* it has no force. `docs/snippets/` has no runner for this yet; the working
script is reproduced in §16.

| adhesion pixels | CM | CF |
|---|---|---|
| measurable | 73.2% | 85.2% |
| **no sensor signal anywhere in Z** (acceptor sub-threshold or saturated in every slice) | **0.6%** | **0.0%** |
| **censored: efficiency ≤ 0.1507, i.e. force above the 7 pN ceiling** | **26.2%** | **14.7%** |

**Almost none of it is missing signal.** The unmeasurable pixels are ones where
the sensor is present and reports an efficiency below the floor. The donor is
*equally bright or brighter* there — CM clover 2257 in unmeasurable pixels
against 2074 in measurable ones — so the classifier is finding real vinculin,
not hallucinating adhesions in empty regions. What differs is the acceptor:
3227 → 2594 on CM.

Two consequences.

1. **`force_valid_frac == 0` does not mean "no signal".** It means no pixel of
   that adhesion landed inside the calibrated band. CF's 1,913 such adhesions
   are, on the sampled images, entirely *censored* rather than dark.
2. **This does not contradict the 89%-of-voxels figure above.** The acceptor
   threshold is applied per Z-slice and the projection weights by validity
   across Z, so a pixel survives if any slice was valid. The threshold thins the
   sample rather than killing pixels — which is why it almost never shows up as
   a dead pixel after projection.

**A quarter of CM's adhesion area is reading above the sensor's calibrated
range.** That is not a tail. Either the force distribution genuinely extends
past 7 pN and the reported medians are right-censored (this section's reading),
or low efficiency is not reporting force at all — see O6, which this measurement
strengthens considerably.

### O6 — abt / dbt / G derivation is unknown  (experiment) — **now the dominant uncertainty**

G = 0.19 is unusual (the CM dataset uses 1.725). Measured 2026-08-09 on one
image (`251014_CF_decm_3377_006`), varying only G and holding everything else
fixed:

| G | reported force (pN) |
|---|---|
| **0.19** (current) | **2.00** |
| 0.50 | 4.15 |
| 1.00 | 5.69 |
| 1.725 (the CM value) | 6.49 |

**G moves the headline force by 3.2×, across nearly the whole published 1–6 pN
VinTS band.** Every other fix in this audit — the projection mask, the ceiling,
the NaN semantics, the mean projection — is smaller than the uncertainty sitting
in this one unverified constant. The pipeline's central number, "per-mouse
median 2.27 pN, comfortably inside the published band", is a statement about
G = 0.19 as much as about the data.

**New evidence, 2026-08-27 — the donor/acceptor imbalance.** O5's pixel
decomposition measured mean background-subtracted intensities inside adhesions,
and the two datasets sit in completely different regimes:

| | donor (clover) | acceptor (ruby) | ratio |
|---|---|---|---|
| CM | 2074 | 3227 | **0.64** |
| CF | 1506 | **125** | **12.0** |

**CF's acceptor is twelve times dimmer than its donor; CM's is brighter than
its donor.** A G of 0.19 is what it takes to reconcile a 12× imbalance into
plausible efficiencies, so the anomalous G and the dim acceptor are very
likely the same fact seen twice rather than two independent oddities. That
matters because the alternatives are not distinguishable from the data as it
stands: a genuinely dim acceptor, acceptor photobleaching, and **immature or
non-fluorescent mRuby2 leaving donor-only sensor species** all depress
efficiency the same way, and only the last is a systematic bias that a G fit
would absorb and hide. It also predicts a large censored fraction at the
ceiling, which is exactly what O5 measures (14.7% of CF adhesion pixels,
26.2% of CM's).

*What would settle it:* an acceptor-photobleaching FRET measurement, or a
donor-only and acceptor-only control, either of which gives G and the
bleed-through coefficients directly instead of by fit. Until then the force
*scale* is provisional on both datasets, and the censored fraction cannot be
read as "forces above 7 pN".

**The CM dataset is a partial sanity check (2026-08-10).** CM runs the same
sensor through the same code at G = 1.725 and lands at a per-mouse median
**3.79 pN** (range 3.62–3.97, SD 0.15) — inside the published 1–6 pN band, as CF
is at 2.27 pN with G = 0.19. So the pipeline produces plausible forces at a
conventional G, which is worth knowing; it does **not** validate G = 0.19,
because the two are different experiments and either G could be wrong while
still yielding an in-band number. What it does sharpen is the question: G is a
property of the sensor and filter set, and the same VinTS construct is being
read at values 9× apart across the two datasets. At least one of them is wrong,
or the two acquisitions differ in a way nobody has written down.

This is no longer a minor open item. It should be resolved before any force
value is published. *What it would take:* the calibration images and
single-label controls used to derive abt / dbt / G — donor-only and
acceptor-only samples imaged under the same settings.

### O7 — n = 3–4 caps the achievable p  (design)

Minimum two-sided Mann-Whitney p is 0.057 (3v4) or 0.100 (3v3). No amount of
imaging more fields changes this — only more mice do. The ranking table now
states this limit in its footer.

### O8 — Existing processed data never cross-checked  (verification)

The acquisition folder ships `analysis/raw_force` and `analysis/seg_force_stacks`
produced by an earlier pipeline. These have never been compared against this
one. *What it would take:* an afternoon; it would be the strongest available
external check on the force numbers — and given O6, an external check on the
force scale is now the single most valuable thing available.

**Blocked, 2026-08-27: that data is not on this machine.** Searched for
`raw_force`, `seg_force_stacks` and `fixed_stacks` under the repository and the
Documents tree; nothing. The `bella_cf_decm_251014/` folder named in
`.gitignore` does not exist locally either. So this is not "an afternoon" until
someone copies the acquisition folder over — it should not sit in the plan as
cheap work when the prerequisite is missing.

### Pipeline items needing a design decision

Locations are current-tree (`6d89849`).

| # | item | location |
|---|---|---|
| ~~P3~~ | **Sum → mean projection: DONE and verified.** ECM-vs-Z fell from ρ = +0.797 (p = 3e-18) to **ρ = +0.152 (p = 0.18)** across all 78 images, and images >99% ECM from 6 to **0**. Per-image normalisation is not needed | `projection.py:147,411,455,459` |
| ~~P15~~ | **DONE.** `alignment_angle` is NaN below `aspect_ratio` 1.5 (`DEFAULT_MIN_ASPECT_FOR_ALIGNMENT`, overridable per call) | `analysis.py:65,344-350` |
| ~~P16~~ | **DONE.** Every pixel-valued column now has a physical twin (`area_um2`, `dist_to_ecm_um`, `branch_density_per_um2`, ...) and `METRIC_REGISTRY` exposes the twin, so plots, rankings and axis labels are in µm. Pixel columns are retained so nothing silently changes meaning. Pixel size is read from the **TIFF metadata** (`read_pixel_size_um`), with `params.json` as an explicit override that warns on >1% disagreement | `analysis.py:83-99`, `batch.py:160-234`, `ui/analysis_tab.py:55-75` |
| ~~P2~~ | **DONE (v15) and verified — see §10.** Collagen, actinin and nuclei are background-subtracted before projection, via a single `background_subtract` flag that now covers every channel (the FRET-only `background_subtract_fret` is gone). **The caution recorded here did not materialise:** it predicted the `min_col_signal=50` gate would "bite for the first time" on CM once the offset was removed, but CM's per-channel mode is **0** — the camera offset is already corrected there, so the subtraction is a near-no-op for `estimate_alphas` and the gate was always live. The ~497-count offset is a CF property, and CF skips alpha estimation entirely (`ecm_is_real=False`) | `projection.py:405-411`; gate at `projection.py:51` |
| ~~P24~~ | **CLOSED — no longer has a job.** `z_sharpness_trim` was proposed as the mitigation for depth dilution. P3 left CF at ρ = +0.074, and §13 showed CM's residual ρ is specimen thickness rather than a depth artifact, with truncation to a third of the slices moving median ECM fraction by 0.008. There is nothing left for it to mitigate on either dataset. The flag stays wired and defaults to False; revisit only if a future dataset shows a genuine depth artifact | `projection.py:226,345`, `batch.py:119,279`, `ui/fret_tab.py:126` |
| ~~P6~~ | **DONE.** `fret.warn_channel_collisions`, called from `channel_map_from_params`, warns when `ecm` or `actinin` shares a channel with `clover`. `ecm == fret` is *not* warned about — that is the deliberate CF proxy setup (O1) | `fret.py:34-70` |
| ~~P14~~ | **DONE — deleted, not wired in.** The `min_cell_area=500` default scaled to 345 px while segmentation had already dropped everything under 3451 px, so it could never fire. Wiring it in would have been worse: a second threshold at measurement time can only remove cells that are present in the segmented stack but absent from `cells.csv`, making the two disagree silently. Segmentation owns the threshold | `analysis.py:453,466-473` |
| P22 | **Measured; blocked on O6, do not switch yet.** See §9 — the two projection methods differ by a median 12% (up to 26%) at the current G = 0.19, but agree to ~3% at G = 1.0. The disagreement is a symptom of the anomalous G, not an independent defect. The 1:1 stoichiometry half of this item is **closed**: VinTS is a single-chain Clover–linker–mRuby2, so donor and acceptor are 1:1 by construction | `projection.py:254-268` |
| ~~P23~~ | **DONE — closed by removal, not by wiring.** `fret_projection` is gone and weighted mean is the only FRET projection. Max takes the single brightest slice per pixel, so it reports the extreme of a noisy per-slice efficiency rather than an estimate of it; keeping an unreachable second code path was worse than deleting it | `projection.py` |
| P25 | **Report `n` in the ranking table.** The table shows a metric identically whether it rests on 483 cells or 133 (§16). Cheapest fix for the largest share of that section — a column, not a module | `ui/analysis_tab.py:188-191` |
| P26 | **A `checks.py` degradation-notes module**, on the sibling 3D pipeline's `saved_check.py` doctrine: pure functions, `list[str]` out, called by both the Analysis tab and `measure_batch.py` so a warning is one string rather than two that drift. Content is already measured in §16. Lower priority than P25 after the mouse-level check showed no mouse is ever lost | new module |
| P27 | **Unify the pixel-size source between GUI and headless** — see §17. Route `ui/segment_tab.py` through `resolve_pixel_size_um` as `batch.py` does | `batch.py:151`, `ui/segment_tab.py:902` |
| P28 | **Record the channel plane-order signature** in `batch_params.json` and warn when a run's signature differs from the one the classifier was trained under. Catches a wholesale channel mis-map, which `warn_channel_collisions` cannot (§17) | `batch.py:408`, `fret.py:34-70` |
| P29 | **Put `n_z` and `depth_um` in the manifest** so the depth covariate of §13 is reachable without re-reading raw TIFs, and so the CM/CF depth difference is visible in the data (§17) | `batch.py:437-460` |
| P30 | **Scale `min_arm_skel` by `pixel_size_um`.** Real, but §15 bounds its effect at 1–5% of adhesions — bundle it with the next re-run rather than doing it alone, since adopting it invalidates existing outputs | `segmentation.py:342` |
| P31 | **Make `ui/stats.py` importable without Qt** by deferring `from .app import main` inside a wrapper (§17) | `ui/__init__.py:10` |
| P32 | **`--steps` for partial re-runs**, as `batch.py --steps` does in the sibling 3D pipeline: re-measuring should not require re-predicting. Restructuring of `run_batch`, not an afternoon | `batch.py:462` |
| P33 | **Reliability as a first-class column.** The between-mouse variance share was computed for §12's retirement but never surfaced; it is what separates "large effect" from "large effect that is entirely within-mouse" | `ui/analysis_tab.py` |

---

## 5. Reproduction

The two scripts used to measure the claims above are in `docs/snippets/`. Both
run standalone against a project folder.

### 5.1 Force fix, against the existing segmentation

`docs/snippets/check_force.py` — for one image per mouse, re-projects the raw
stack with the new code and compares against the force map already stored in
`output/*_segmented.tiff`, over the *same* adhesion masks. Produces the table in
§3.6. Runs in a few minutes; needs no classifier.

### 5.2 Ceiling arithmetic

```python
from napari_pipeline.fret import load_force_lut, eff_floor_from_force_ceiling, eff_to_force
lut_eff, lut_force = load_force_lut(LUT_PATH)
eff_floor_from_force_ceiling(7.0, lut_eff, lut_force)          # 0.1507
eff_to_force(np.array([0.0, 0.14, 0.15, 0.30, 0.55]), lut_eff, lut_force, 0.1507)
# array([nan, nan, nan, 3.309, 0.943])
eff_to_force(np.array([0.0, 1e-6, 0.05]), lut_eff, lut_force, 0.0)
# array([nan, 64.086, 12.885])   <- the asymptote the ceiling exists to exclude
```

### 5.3 Retraining after a projection change

`docs/snippets/retrain_from_annotations.py` — the painted annotations are labels
on *pixels*, so they survive a projection change; only the feature inputs need
recomputing. This re-projects each annotated image with the current code, refits
all three RFs from the stored annotations, and saves a model at the current
`_VERSION`. Use it whenever `_VERSION` is bumped for a projection change rather
than re-painting by hand.

**The annotations live inside the `.pkl`.** Every saved model carries an
`annotations` dict (and the `volumes` it was fitted on), keyed by the absolute
path of the machine that painted them; the script matches on *filename* so the
paths going stale does not matter. Current inventory:

| model | version | annotated images | state |
|---|---|---|---|
| `project_folder_bella_summer_2026/classifier.pkl` | **15** (current) | 3 | retrained 2026-08-09 |
| `project_folder_fall_2025/classifier.pkl` | **15** (current) | 8 | retrained 2026-08-09; v9 kept as `classifier_v9_backup.pkl` |
| `project_folder_fall_2025/classifier2.pkl` | 10 | 1 | stale, unused |

Both project models are current, and **the CM retrain lost nothing**: the v9
backup carries 8 annotations, not the 9 recorded in the earlier version of this
table, and all 8 are present in v15 with matching filenames. The "9" was a
documentation error, not a dropped image.

*Read the version from the file, not from this table.* `joblib.load(path)['version']`
takes a second and this table has been stale twice.

### 5.3b Re-running a whole project headlessly

`docs/snippets/rerun_batch.py` — reads `output/batch_params.json` from the
previous run and reuses those parameters exactly, so the only difference between
old and new outputs is the code. Takes an optional second argument for a
separate output directory, which is how to keep the previous run for comparison
instead of overwriting it.

### 5.4 Statistical unit

```python
# with cells.csv / adhesions.csv written by the Analysis tab
import pandas as pd
from scipy import stats
adh = pd.read_csv('output/adhesions.csv')
adh = adh[adh['group'].isin(['i61q_nodox', 'i61q_dox'])]

per_image = adh.groupby(['group', 'mouse_id', 'source_file'])['mean_force'].median().reset_index()
per_mouse = per_image.groupby(['group', 'mouse_id'])['mean_force'].median().reset_index()

for name, df, col in [('adhesion', adh, 'mean_force'),
                      ('image', per_image, 'mean_force'),
                      ('mouse', per_mouse, 'mean_force')]:
    a = df[df['group'] == 'i61q_nodox'][col].dropna()
    b = df[df['group'] == 'i61q_dox'][col].dropna()
    print(name, len(a), len(b), stats.mannwhitneyu(a, b, alternative='two-sided').pvalue)
```

### 5.5 Diagnostics used to size F1 and O1

```python
# F1 — what fraction of each pixel's projection weight came from excluded voxels
excluded_weight = (weight_raw * ~valid_vol).sum(axis=0)
total_weight    = weight_raw.sum(axis=0)
np.median(excluded_weight[total_weight > 0] / total_weight[total_weight > 0])   # 0.91

# O1 — ECM mask coverage per image
for img in tifffile.imread(seg_path):
    print((img[:, :, 1] > 0).mean(), (img[:, :, 2] > 0).sum())   # fraction, skeleton px
```

### 5.6 P3 — mask area versus stack depth

Needs only the TIFF headers and the CSVs the Analysis tab already writes, so it
re-runs in seconds and is the check to repeat after the P3 fix. It should come
back with no correlation.

```python
import glob, os, tifffile, pandas as pd
from scipy import stats

z = {}
for f in glob.glob('images/*/*.tif'):
    with tifffile.TiffFile(f) as t:
        z[os.path.basename(f)] = t.series[0].shape[0]

ecm = pd.read_csv('output/ecm.csv')
ecm['z'] = ecm['source_file'].map(z)
print(stats.spearmanr(ecm['z'], ecm['ecm_area']))     # rho=+0.797  p=2.8e-18 (before P3)
```

---

## 6. Regression tests

`tests/` — **97 tests**, ~4 seconds, no image data, no classifier, no Qt. Run
with `pytest`. Everything is built from synthetic arrays in-process, so the
suite outlives any particular dataset. All 97 pass as of 2026-08-27.

| file | guards |
|---|---|
| `test_fret.py` | F2, F3, P6 — LUT monotonicity, the 0.0986 pN floor, the 7 pN ceiling, NaN below the efficiency floor, and that E=0 / E=1e-6 agree. One test deliberately asserts the *unguarded* path still reads ~64 pN, so the ceiling cannot be deleted and called a cleanup |
| `test_channel5.py` | F4 and §3.3 — the three-state contract, and that force statistics average measured pixels only. Includes a test asserting `regionprops(...).intensity_mean` **does** return NaN, documenting why the helper exists |
| `test_projection.py` | F1, P3 — duplicating every slice must not change the projection. This is the permanent guard on the depth artifact |
| `test_identity.py` | F5, F7, P16 — both filename layouts parse, the patterns do not cross-match, `'unknown'` stays visible, and pixel size is read from image metadata |
| `test_metrics.py` | P14, P15, P16, §12 — unit conversions, every registry entry resolving to a real column, the aspect-ratio gate (ported from `alignment_angle` to `ecm_angle_deviation` when the former was deleted), the 7-channel order, and the §12 **deletion contract**: the fifteen metrics stay gone, no registry entry points at a deleted column, and `skan` does not come back. The dilation experiment that condemned the skeleton metrics lives here too — it computes the skeleton locally, so it survived the deletion and is the executable form of §12's argument |
| `test_provenance.py` | F8 — the recorded identity round-trips, the model fingerprint tracks content rather than path, and each staleness case (older commit, stale classifier version, retrained model, missing `batch_params.json`) produces a note. Also asserts a *fresh* output produces no WARN: a warning that fires always stops being read |

**It found a bug on the first run.** `read_pixel_size_um` accepted any
"plausible micron-scale" value when no unit was recorded — but `tifffile`
writes `XResolution=(1,1)` for files with no resolution set, so that heuristic
returned **1.0 µm/px** for any such file, silently inflating every area by
~21×. Replaced with an explicit unit table plus the TIFF `ResolutionUnit` tag,
and `None` when neither gives a unit. Guessing a unit is never correct.

---

## 6b. §3.6(b) re-verified against v14

The numbers in §3.6(b) were produced by v13. Re-measured from `output_v14/`.
**Historical — v15 is current; see §10, where the force headline is unchanged
at 2.274 pN.**

| | v13 (as published in §3.6(b)) | v14 |
|---|---|---|
| per-mouse median force | 2.26 pN (SD 0.54, range 1.37–3.13) | **2.27 pN (SD 0.49, range 1.47–3.20)** |
| adhesions above the 7 pN ceiling | 0 | 0 |
| mice at full force coverage | 10 / 13 | **11 / 13** |
| worst mouse's force coverage | 0.37 | **0.77** |
| total cells | 421 | 460 |
| total adhesions | 33,111 | 27,953 |
| `i61q_dox` images yielding force | 22 / 24 | **24 / 24** |

**The force headline is unchanged** — 2.26 → 2.27 pN, still inside the published
1–6 pN VinTS band, spread slightly tighter. That is the expected result: the
FRET path was verified bit-identical, so only which pixels are adhesions moved.

Two things improved beyond expectation. Force coverage for the worst mouse
(2417) went 0.37 → 0.77, and the two `i61q_dox` images that previously produced
no measurable force now do — so no image drops out of the design any more.

**The pseudoreplicated p-value collapsed:**

| unit | v13 | v14 |
|---|---|---|
| adhesion | 2.02 vs 1.86 pN, **p = 1.9 × 10⁻⁵** | 2.17 vs 2.11 pN, **p = 0.46** |
| image | 2.16 vs 2.26 pN, p = 0.90 | 2.72 vs 2.24 pN, p = 0.49 |
| mouse | 1.78 vs 2.29 pN, p = 1.00 | 2.27 vs 2.29 pN, p = 1.00 |

§3.6(b) attributed the `p ≈ 10⁻⁵` entirely to pseudoreplication. That was
incomplete: it was *also* an artifact of the depth-driven segmentation. With P3
fixed, all three levels agree there is no detectable effect (0.46 / 0.49 / 1.00)
rather than disagreeing by five orders of magnitude. Levels agreeing is what a
trustworthy pipeline looks like; it does not make the result significant, and O7
still caps the achievable p at 0.057.

---

## 7. P3 — done and verified *on CF*

Sum → mean projection for collagen, actinin, clover and nuclei, classifier
bumped to v14 and retrained from the stored annotations, all 78 images
re-processed into `output_v14/`.

| | v13 (sum) | v14 (mean) |
|---|---|---|
| ECM fraction vs Z, Spearman ρ | **+0.797** (p = 3 × 10⁻¹⁸) | **+0.152** (p = 0.18) |
| median ECM fraction | 0.763 | 0.704 |
| images >99% ECM | 6 / 78 | **0 / 78** |
| highest ECM fraction | 1.000 | 0.958 |

The depth artifact is gone. What remains is O1's real root cause: a median
0.70 of the field called matrix, from a channel that is largely the sensor.
That is acquisition, not software.

The force path was verified unchanged — same image, same adhesion mask, max
absolute difference **0.0** against the v13 output, identical NaN pattern.
Only the classifier's input channels moved, which is the intended scope.

*An 8-image spot check taken before the full run suggested ρ ≈ 0.75 and looked
like a failure. It was noise: n = 8 cannot resolve ρ, and a sub-analysis
dropping one point made it worse. The full-set number is the one to quote.*

**Verified on CF only — CM still shows the dependence.** Re-running the same
check on the 41 CM images under v15 gives ρ = **+0.365, p = 0.019** (down from
+0.437 under the April stacks, but not flat). Whatever is left there is not the
mechanism P3 removed: CM stacks are 10–30 slices against CF's 36–97, so the
1/n_slices rescaling P3 eliminated was never large on CM. See §11 for the two
readings this leaves open. **`test_projection.py` does not catch this** — its
slice-duplication guard proves the projection is invariant to *duplicated*
slices, which a mean satisfies by construction; it says nothing about stacks
that are deep because they contain more distinct material.

---

## 8. Superseded plan — P3 (+P2), one retrain cycle

The evidence in O1 promotes P3 from "design decision" to the highest-value
remaining software fix: it is the only open item that demonstrably moves a
number, it is cheap, and it must be settled before O1's experimental root cause
can even be sized.

1. **Change the projection to a mean over Z** at the four sum sites
   (`projection.py:132, 396, 440, 444`). The FRET path is already a weighted
   *mean* and is unaffected; this only touches the channels that feed the RF.
   Depth-invariance is the point — a mean makes a 40-slice and a 90-slice
   acquisition of the same field produce the same feature values.
2. **Fold P2 into the same change**: background-subtract collagen, actinin and
   nuclei as well, so `estimate_alphas` sees offset-free inputs. Both changes
   invalidate the classifier, so pay the retrain once.
3. **Bump `PixelClassifier._VERSION` to 14.** Existing v13 models must be
   rejected, not silently reused on rescaled features.
4. **Retrain with `docs/snippets/retrain_from_annotations.py`** (§5.3) — the
   painted annotations are labels on pixels and survive a projection change.
5. **Re-run the 78 images and re-check §5.6.** Success is ρ ≈ 0 for ECM area
   versus Z, and a fall in median ECM fraction from 0.763. Also re-check the
   §3.6(b) force table: per-mouse median force should stay near 2.26 pN, since
   the FRET path itself does not change — a large move there means something
   other than P3 moved.
6. **Then re-assess O1.** Whatever ECM over-calling survives a depth-invariant
   projection is the real sensor-channel problem, and the decision about
   dropping the 20 contaminated metrics can be made on evidence.

Consider per-image normalisation (e.g. percentile scaling of each projected
channel) only if the mean projection alone does not flatten the dependence —
it is a second, independent change to the feature space and should not be
bundled into the same retrain.

---

## 9. P22 measured — and what it revealed about G

`docs/snippets/compare_p22.py`, one image per mouse, compared inside the same
adhesion masks so only the projection math differs.

**A** (current) — mean of per-slice efficiencies weighted by background-subtracted
acceptor intensity. **B** — ratio of totals: `E = (ΣFc/G) / (ΣIdd + ΣFc/G)`.

B is algebraically *also* a weighted mean of the per-slice efficiencies, with
weight `Idd_z + Fc_z/G` (total sensor emission) instead of `Iaa_z` (direct
acceptor excitation). So P22 is not "ratios vs sums" — it is a choice between
two weightings.

| mouse | A (pN) | B (pN) | diff |
|---|---|---|---|
| 3387 | 1.066 | 1.040 | −2.5% |
| 3388 | 1.075 | 1.027 | −4.4% |
| 2422 | 1.133 | 1.078 | −4.9% |
| 3389 | 1.056 | 0.980 | −7.2% |
| 3390 | 1.283 | 1.180 | −8.0% |
| 3386 | 4.845 | 4.264 | −12.0% |
| 3374 | 1.294 | 1.133 | −12.4% |
| 3376 | 1.752 | 1.447 | −17.5% |
| 3368 | 2.620 | 2.102 | −19.8% |
| 3367 | 1.959 | 1.564 | −20.1% |
| 2929 | 1.959 | 1.534 | −21.7% |
| 2417 | 1.758 | 1.336 | −24.0% |
| 3377 | 1.995 | 1.472 | −26.2% |

Median −12.4%, every mouse in the same direction, and the gap grows with force.
B also measures slightly *more* adhesion pixels (344,257 vs 339,876), so it is
not trading coverage for the difference.

**The cause is G, not the projection.** Holding everything else fixed and
varying only G on one image:

| G | A (pN) | B (pN) | A vs B |
|---|---|---|---|
| 0.19 (current) | 1.995 | 1.472 | **−26.2%** |
| 0.50 | 4.150 | 3.952 | −4.8% |
| 1.00 | 5.689 | 5.863 | +3.1% |
| 1.725 | 6.485 | 6.793 | +4.7% |

B's implicit weight contains `Fc/G`, so at G = 0.19 that term is multiplied by
5.26 and dominates the weighting; at G ≈ 1 the two weightings nearly coincide.
The methods agree wherever G is in a normal range and diverge only because this
dataset's G is anomalously small.

**Decision: do not switch.** Changing the projection would move the headline by
12% while the calibration constant underneath it is uncertain by 320% (O6).
Fixing the second-order term first would be false precision. Revisit once G is
verified — if G lands near 1, P22 is moot at ~3%.

The same table is the strongest available evidence for O6, and it is why O6 has
been promoted from a minor open item to the dominant uncertainty in the force
numbers.

---

## 10. P2 measured — v14 → v15 on CF

Background subtraction extended to collagen, actinin and nuclei, classifier
bumped to v15 and retrained, all 78 CF images re-processed into `output_v15/`.
Measured 2026-08-10 against the v14 run in `output/`.

| | v14 | v15 |
|---|---|---|
| median ECM fraction | 0.704 | **0.638** |
| highest ECM fraction | 0.958 | **0.851** |
| ECM fraction vs Z, Spearman ρ | +0.152 (p = 0.18) | **+0.074 (p = 0.52)** |
| images >99% ECM | 0 / 78 | 0 / 78 |
| per-mouse median force | 2.274 pN (SD 0.490) | **2.274 pN (SD 0.479)** |
| total cells | 460 | 483 |
| total adhesions | 27,953 | 27,856 |

**The same signature P3 had, and the correct one:** ECM moves, force does not.
The FRET path is untouched by P2 — it was already background-subtracting its own
three channels — so a stable 2.274 pN is the expected result and a move there
would have meant something unintended had changed. Removing a per-acquisition
constant that the RF was reading as signal tightened the ECM mask by a further
7 points of median coverage and flattened the residual depth dependence.

---

## 11. CM regression run — the independent dataset

`project_folder_fall_2025`, 41 images, 4 mice, 10–30 Z slices (median 13), run
end to end under v15 on 2026-08-10 into `output_v15/`. The April `output/`
stacks were produced by a **v9** model on sum projections with **no force
ceiling**; both directories were then measured with today's analysis code, so
only the stacks differ.

CM matters because it is the dataset CF cannot be: a real collagen channel
(`ecm_is_real=True`, so alpha correction actually runs), a conventional
G = 1.725, 0.18 µm/px, and no DAPI (`has_nuclei: False` — watershed runs without
nuclear seeds).

| | April (v9 stacks) | v15 |
|---|---|---|
| adhesions | 149 | **4,523** |
| cells | 234 | 222 |
| per-mouse median force | 10.34 pN (9.68–10.86) | **3.79 pN (3.62–3.97)** |
| SD across 4 mice | 0.489 | **0.150** |
| adhesions >7 pN | 148 / 149 (**99.3%**) | 0 |
| force percentiles (50 / 95 / 99) | 10.4 / 14.5 / 17.3 pN | 3.81 / 4.72 / 5.04 pN |
| median ECM fraction | 0.312 | 0.291 |
| ECM fraction vs Z | ρ = +0.437 (p = 0.004) | ρ = **+0.365** (p = 0.019) |

**F2 reproduces on an independent dataset.** April's CM output is the force
artifact in its purest form — 99.3% of adhesions above 7 pN, median 10.4 pN,
against a sensor published at 1–6 pN. v15 puts every one of them inside the
band. This is the cleanest available demonstration that the ceiling and the
mask-weighted projection fix a real defect rather than merely rescaling one.

**April found 3.6 adhesions per image; v15 finds 110.** The v9 model was
effectively failing at adhesion detection on this data. Cell count is
approximately unchanged (234 → 222), so this is specific to the adhesion class.

**ECM: the cross-dataset comparison O1 wanted** — 0.291 on a real collagen
channel versus 0.638 on CF's sensitized-emission proxy. Folded into O1 above.

**Two things this run leaves open.**

1. **P3 did not fully transfer** (ρ = +0.365, p = 0.019) — **resolved
   2026-08-10, see §13. It is biology, not an artifact.**
2. **Force coverage is poor** — median `force_valid_frac` 0.642, and 16.2% of
   adhesions (731 / 4523) reporting no force. Folded into O5 above.
   *Corrected 2026-08-27:* "no measurable force **at all**" was too strong.
   **Zero** adhesions have `force_valid_frac == 0`; all 731 sit below the 0.5
   reporting gate in `_adhesion_force_stats`, which suppresses the mean rather
   than finding nothing to average. The 16.2% is right; the description of it
   was not.

**Saturation — B1's figure confirmed.** Measured across all 41 raw CM stacks
(`>= 65535`, before any subtraction, which is where B1 moved the check):

| channel | max | median | images with any |
|---|---|---|---|
| clover | 0.0000% | 0.0000% | 1 / 41 |
| fret | 0.0001% | 0.0000% | 4 / 41 |
| ruby | 0.0053% | 0.0000% | 31 / 41 |
| collagen | 0.2000% | 0.0090% | **41 / 41** |
| actinin | **0.7715%** | 0.0083% | **41 / 41** |

B1's "CM actinin hits 65535 in up to 0.77% of pixels" is exact. The shape of it
matters: the three FRET channels are effectively clean (worst case 0.005% of
ruby voxels), so **the force path is not affected by saturation** — but collagen
and actinin clip in *every single image*, and those are precisely the two
channels whose absolute intensities feed the random forest. The clipping is
sparse (median <0.01%) so it is not a headline risk, but it is a systematic
one-sided bias in the brightest matrix and actinin structures, and it argues for
reduced exposure on those two channels at acquisition rather than any software
change.

*Reproduce:* the CM `output/` predates F8 and has no `batch_params.json`, so
`rerun_batch.py` cannot read parameters from it. Build them from the project's
`params.json` plus `seg_model_path` and `force_ceiling_pn=7.0`; the channel map
falls through to `default_channel_map()`, which is correct for CM. Then
`measure_batch.py <proj> <out>` for the CSVs.

---

## 12. Metric retirement, then deletion — 15 removed, 7 added

Measured on `output_v15` (78 CF images, 13 mice) on 2026-08-10. Two quantities
decide it. **Coverage coupling** is Spearman ρ against ECM area fraction — a
metric that tracks coverage is reporting the O1 over-call rather than the
biology. **Reliability** is the between-mouse share of image-level variance: at
n = 3 vs 4, a metric whose variance is almost all *within* mouse cannot resolve
a group difference no matter how many fields are imaged.

> ### ⚠ Read this before reintroducing any metric named below
>
> **These fifteen metrics were deleted on 2026-08-27 (`540d701`).** The code,
> the CSV columns and the whole `skan` dependency are gone — 473 lines out of
> `analysis.py`. **This section is the only surviving record of why**, which is
> why the file was put under version control the same day.
>
> They were retired-but-still-computed between 2026-08-10 and 2026-08-27:
> unlinked from the ranking and the BH family, yet still measured and still
> written to every CSV, on the reasoning that old outputs should stay readable.
> In practice that only meant the CSVs carried numbers nobody should read. For
> exploratory work a column that cannot support a conclusion is not worth
> carrying; the *finding* is worth carrying, and that is this table.
>
> The deletion changed **no live number**: all 30 registry metrics are
> bit-identical across both datasets before and after, exact equality with NaN
> patterns included, row counts unchanged (CM 222/4523/41, CF 483/27856/78).
> That is expected — no live metric read any of this machinery — but it was
> measured rather than assumed.
>
> `tests/test_metrics.py::test_deleted_metrics_are_not_computed` keeps them
> gone, `test_no_registry_entry_points_at_a_deleted_column` catches a stale
> registry entry, and `test_skan_is_no_longer_imported` catches the dependency
> coming back. The dilation experiment that condemned the skeleton metrics is
> preserved as a runnable test — it computes the skeleton locally, so it
> survived the deletion and is now the executable form of the argument below.
>
> **What was kept.** Channel 2 (`ecm_skeleton`) is still written to the
> 7-channel output: it is drawn as a napari overlay for visual QC, and
> narrowing the array would invalidate every `*_segmented.tiff` on disk.
> `DEFAULT_MIN_ASPECT_FOR_ALIGNMENT` was kept too — the aspect-ratio gate
> outlived `alignment_angle` and now guards `ecm_angle_deviation`.

### Degenerate — the value barely varies, so it carries no information

| metric | evidence |
|---|---|
| `Adhesion ECM Overlap Fraction` | **86.5%** of adhesions report exactly 1.0; between-mouse CV **0.000** |
| `Branch Overlap Count` | 75.4% report exactly 0; p95 = 1 |
| `Local ECM Curvature` | median exactly 0; 48% NaN |
| `Adhesions on ECM (fraction)` | median 0.93, a third of cells pinned at exactly 1.0 |
| `Mean Force Off ECM` | **88% NaN** — only 12% of cells have any adhesion off ECM |

All five are downstream of O1: when the mask calls 64% of the field matrix,
"is this adhesion on matrix" has one answer, and the off-ECM comparison group
that `Mean Force Off ECM` exists to provide barely exists.

### Instrument invalid — the measurement is wrong whatever the number

| metric | ρ vs coverage | evidence |
|---|---|---|
| `Mean Fiber Width` | +0.792 | median **7.0 µm** for collagen fibrils that are 0.1–1 µm — physically impossible, produced consistently |
| `Local Fiber Width` | +0.433 | per-adhesion version, median 7.8 µm, 47% NaN |
| `Branch Density` | −0.871 | dilation destroys 96% of branches with structure unchanged |
| `Mean Branch Length` | +0.866 | same dilation result |
| `Skeleton Length` | −0.372 | dilation cut it 15,760 → 5,538 px for identical structure |
| `Dead-End Branch Ratio` | −0.338 | skeleton-derived; also the least reliable ECM metric (0.178) |
| `ECM Network Complexity` | −0.463 | Sholl measures an arbor radiating from a soma; a confluent matrix has none |
| `Peak Network Crossings` | −0.322 | same |
| `Adhesion Alignment Angle` | — | reference direction comes from the skeleton; 75% NaN, reliability **0.028**, the lowest measured |
| `Adhesion Dist to Skeleton` | +0.245 | distance to a structure that moves with coverage; reliability 0.120 |

*A correction to an earlier reading:* `alignment_angle` was described in
conversation as an absolute angle in image coordinates. It is not — it is
already measured against the local ECM skeleton direction. The defect is
narrower: the reference direction is taken from the collapsed skeleton. That is
why the replacement keeps the idea and changes only where the reference comes
from.

### Kept despite low reliability

`Cell Area` (0.126), `Within-Cell Force Heterogeneity` (0.142), `Cell Force
Polarization` (0.174), `Ripley's L` (0.180), `Adhesion Orientation Agreement`
(0.111) are all underpowered **on this dataset at this n**, but they are valid
measurements of real quantities. Low reliability is a property of the
dataset, not of the instrument, and more mice would fix it — so they stay
linked rather than being retired — and, later, they are the reason the deletion
was safe to make. The distinction is deliberate: only `'degenerate'` and
`'instrument'` kinds were removed, both being defects that no amount of extra
data would repair. **Nothing merely underpowered was deleted**; had any of the
fifteen been in this category, more mice would have rescued it and deleting it
would have thrown away signal.

### Added — 7 coverage-robust metrics

Four in §10's screen (`ECM Coherence`, `ECM Orientation Dispersion`,
`ECM Texture Contrast`, `ECM Gap Density`), plus three built on the same
structure-tensor machinery:

| metric | what it is | why |
|---|---|---|
| `Adhesion–Matrix Angle Deviation` | angle between an adhesion's major axis and the local matrix orientation from the structure tensor, 0–90° | The direct replacement for `Adhesion Alignment Angle`: same question, reference taken from the intensity field instead of the skeleton. Relative, so acquisition rotation cancels |
| `Adhesion Force–Size Slope` | per-cell slope of adhesion mean force on adhesion area | FA force scales with area; the *slope* is a normalised mechanical readout, insensitive to adhesion count and cell spreading, which vary between fields for non-matrix reasons |
| `Adhesion Size (area-weighted)` | Σa²/Σa per cell | Adhesion maturation is a shift in the size distribution's *tail*, which a median discards. Area-weighting tracks the tail without an arbitrary "large adhesion" cutoff |

### Measured on the real data (78 CF images, 2026-08-10)

| new metric | ρ vs coverage | reliability | NaN | replaces (reliability) |
|---|---|---|---|---|
| `Adhesion–Matrix Angle Deviation` | +0.187 (p = 0.10) | **0.242** | 18% | `Adhesion Alignment Angle` (**0.028**, 75% NaN) |
| `Adhesion Size (area-weighted)` | +0.229 (p = 0.043) | **0.326** | 15% | complements `Adhesion Area` (0.193) |
| `Adhesion Force–Size Slope` | +0.180 (p = 0.12) | 0.145 | 34% | new |

The angle metric is a **9× reliability improvement** over the one it replaces,
with NaN down from 75% to 18%, and it reports something real: median deviation
**20.5°** (IQR 8.2–42.7) where 45° would mean no preference. Adhesions
preferentially lie *along* the matrix. That is a sanity check the retired
version could not have provided.

`Adhesion Force–Size Slope` is the weak one: reliability 0.145, 34% NaN, and a
median of 0.074 pN/µm² with an IQR of −0.004 to 0.136 that straddles zero. Read
literally, per-sensor tension is roughly independent of adhesion size in this
data. It is kept as valid-but-underpowered, not as a result.

> **A correction to how this metric was first justified.** It was written up as
> the classical "focal adhesion force scales with area" relation. That was
> wrong: `mean_force` is *intensive* — mean tension per sensor molecule — while
> the classical result concerns total load. Regressing `total_force` on area
> would have been near-tautological, since `total_force` is defined as
> `mean_force × measured area`. The metric as built asks a different and
> non-trivial question — are individual vinculin molecules loaded more heavily
> in larger adhesions — and the docstring and description now say so.

**None of these depend on G**, so they are buildable and interpretable before
O6 is resolved. G rescales absolute force; it does not affect the geometric and
architectural metrics at all, and for the force–size slope it changes the units
of the slope but not the direction of a between-group difference — with the
caveat that the 7 pN ceiling censors nonlinearly, so a *large* change in G
could alter which adhesions are measurable.

**The family shrank from 42 to 30.** That is the point: at n = 3 vs 4 with BH
across the family, every added metric costs power, so the correct move was net
removal. The honest structure from here is one pre-specified primary endpoint
with the rest reported as effect sizes — the ranking table is a hypothesis
generator, not a confirmatory test.

---

## 13. CM's ECM-vs-Z correlation is biology, not a residual artifact

§11 left this open: CF fell to ρ = +0.074 after P3, but CM stayed at
ρ = **+0.365** (p = 0.019), and the two readings — residual depth artifact
versus genuine specimen thickness — were not separable from the observational
data. This is the distinguishing experiment.

**Design.** Truncate all 41 CM stacks to the same **10 centre slices** (the
dataset minimum; the range is 10–30), re-project, re-predict with the same v15
classifier, re-measure ECM area fraction, and correlate against each image's
*original* slice count. Depth is then constant by construction, so:

- ρ **collapses** → the effect was driven by how many slices were acquired, i.e.
  a depth artifact P3 did not remove.
- ρ **survives** → deeper stacks are of genuinely thicker or denser matrix. The
  operator acquired more slices because there was more to image, and any
  equal-depth sub-volume still shows more matrix.

**Result — ρ survives, and slightly strengthens.**

| | ρ vs original Z | p |
|---|---|---|
| full stacks (10–30 slices) | +0.365 | 0.019 |
| **all truncated to 10 slices** | **+0.402** | **0.0091** |

| | full | truncated |
|---|---|---|
| median ECM fraction | 0.291 | 0.299 |
| median per-image \|full − trunc\| | — | **0.0083** |
| 95th percentile of that difference | — | 0.0260 |
| full-vs-truncated rank agreement | — | ρ = **0.995** |

**Two conclusions, and the second is the useful one.**

**(a) The mean projection is depth-invariant on CM as well.** Discarding up to
two-thirds of every stack moved the median ECM fraction by 0.008 and left the
image ranking essentially identical (ρ = 0.995). That is a direct, per-image
demonstration of what P3 was supposed to buy, on the dataset where it had not
been verified. There is no residual depth artifact to chase, and **P24
(`z_sharpness_trim`) has no job here** — it was proposed as the mitigation for
exactly this, and there is nothing left to mitigate.

**(b) Stack depth is a proxy for how much matrix is there.** Holding depth
constant, images that *had been* deep still show more matrix — shallow-stack
median 0.266 versus deep-stack median 0.319 on identical 10-slice volumes. The
most economical reading is that the operator acquired more slices where there
was more material to cover, making slice count an incidental record of specimen
thickness. Caveat: slice count is an operator decision and could also reflect
session time, focus drift, or habit, so this is the likeliest explanation rather
than a demonstrated one — but the arithmetic explanation is now excluded.

**What follows for the analysis.** Z depth should *not* be regressed out of the
CM ECM metrics as a nuisance variable. Doing so would remove real signal, since
on this evidence depth partly *is* the signal. It remains true that depth was
not randomised and differs across groups at the image level (§11), so it stays
worth reporting — but as a covariate that carries information, not as
contamination.

*Reproduce:* `docs/snippets/depth_invariance_test.py <project> [<n_workers>]`.
It reuses `batch._worker_init`'s pool and reports per-file progress; 41 images
(82 predict cycles) in ~12 min on 16 workers, against 31 min single-process.
Run independently twice on 2026-08-10 — single-process and pooled — and the two
agree to every digit reported above, which is also the check that the pooled
rewrite is faithful.

---

## 14. CM re-run reproduced end to end — 2026-08-27

The CM project was retrained and re-processed from scratch on 2026-08-27, to
check whether "the CM data has not been reanalysed in a long time" hid a real
drift. It did not, and the reason is worth recording because the question keeps
coming back in a misleading form.

**Method.** `retrain_from_annotations.py` on the 8 stored annotated images, then
a full 41-image batch on 30 workers, then `measure_batch.py` — ~10 minutes end
to end. The old directories were kept as `output_STALE_v9_april2026/` and
`output_STALE_v15_20260810/`.

| | April (v9) | Aug 10 (v15) | Aug 27 (v15) |
|---|---|---|---|
| adhesions | 149 | 4523 | **4523** |
| cells | 234 | 222 | **222** |
| median force | 10.36 pN | 3.81 pN | **3.81 pN** |
| adhesions > 7 pN | **99.3%** | 0.0% | **0.0%** |
| p99 force | 17.34 pN | 5.04 pN | **5.04 pN** |
| columns, cells/adh/ecm | 21/24/15 | 26/31/20 | 28/32/25 |

**Every shared column is bit-identical between Aug 10 and Aug 27** — 26 cells,
31 adhesions, 20 ecm, retired columns included, not merely the registry
metrics. The RF is seeded (`random_state=42`) and no commit after `6d89849`
touched projection, FRET, segmentation or the classifier, so this is the
expected result; it had simply never been demonstrated.

**Why the metric work of August moved nothing.** This is the part that misleads.
The three kinds of change made then have very different footprints, and only one
touches a number:

1. **Retirement changed nothing by design** — retired columns were still
   computed and still written. Column counts only ever went *up*: ecm 15 → 20 →
   25.
2. **The µm conversion was a registry re-pointing**, `('cells','area')` →
   `('cells','area_um2')`, with the pixel column surviving alongside. What the
   ranking table *displays* changed units; what was measured did not.
3. **Seven metrics were genuinely added** — and those, exactly, are the eight
   columns the Aug 10 CSVs were missing. That part *was* stale, and the
   re-measure fixed it.

The one true deletion, `measure_cells(min_cell_area=500)`, was a no-op:
`extract_masks` already enforces 5000 px² and the smallest labelled cell in the
data is 5149 px². So almost all of the August metric work was about *deciding
which numbers to trust*, not recomputing them — which is why the re-run was
cheap to verify and why "we changed a lot of metrics" does not imply "the
numbers changed".

---

## 15. Adhesion splitting is not load-bearing — measured 2026-08-27

`segmentation._split_adhesion_branches` splits merged adhesions at skeleton
branch points: skeletonize the blob, delete pixels with ≥3 skeleton neighbours,
label the surviving arms, hand every blob pixel to its nearest real arm. Three
live registry metrics depend on the outcome — `Cell Adhesion Count`,
`Adhesion Density`, `Adhesion Area` — and nothing in `tests/` covered it.

This was worth checking twice over, because the splitter rests on exactly the
assumption §12 condemned everywhere else: medial-axis topology, at a much
smaller scale where boundary roughness matters more.

*Reproduce:* `docs/snippets/measure_adhesion_split.py <project> <output_dir>`.
It needs no prediction pass — splitting only relabels pixels, so connected
components of channel 6's binary union reconstruct the pre-split state — and it
verifies that reconstruction against the shipped label count before reporting
(41/41 and 78/78 images reproduced).

| | CM | CF |
|---|---|---|
| components before split | 5433 | 37856 |
| adhesions after | 5477 (**+0.8%**) | 39593 (**+4.6%**) |
| components actually split | 41 (0.8%) | 1214 (3.2%) |
| arms per component | 1→5392, 2→38, 3→3 | 1→36642, 2→880, 3→217, … 9→1 |
| Adhesion Area, median px² | 39.0 → 39.0 | 33.0 → 35.0 |
| Adhesion Area, p95 px² | 120 → 116 | 173 → 154 |
| aspect ratio, median | 2.40 → 2.40 | 2.15 → 2.18 |

**The concern was overstated.** Splitting touches under 1% of CM components and
3.2% of CF's, and moves the dependent metrics by fractions of a percent at the
median. It does what it is meant to — the p95 area falls (173 → 154 on CF), i.e.
it trims the merged tail without disturbing the bulk. Replacing it with an
EDT-watershed splitter would be effort spent on a 1–5% correction, and would
carry real risk: `peak_local_max` takes every local maximum of the distance
ridge, and the ridge of an *elongated* object wobbles, so a single long adhesion
beads into several. Adhesions here are elongated (median aspect ratio 2.34 on
CM). If it is ever revisited, h-maxima (dynamics-based) markers are the right
tool — `h` asks "is there a neck?" where `min_distance` asks "are these peaks
far apart?", and only the first question is the right one for a long object.

**Two defects found and left in, deliberately.**

- `min_arm_skel = 10` is raw pixels and is **not** scaled by `pixel_size_um`,
  unlike every other size constant in `segmentation.py` — 1.8 µm on CM against
  2.2 µm on CF. Genuine, but its entire blast radius is the 1–5% above, so it is
  not worth a re-run of its own. Fix it opportunistically when something else
  forces one.
- `min_adhesion_area` is applied **before** the split and not re-applied after,
  so in principle a split can emit sub-threshold arms. The 3D sibling pipeline
  re-applies its size filter after watershed splitting for exactly this reason.
  Measured here: **zero** such fragments on either dataset. Voronoi assignment
  hands every blob pixel to an arm, so arms cannot be slivers — the 3D case
  needs the re-filter because watershed genuinely can carve small pieces.

---

## 16. Where the NaNs are, and why — 2026-08-27

Twelve of the thirty live registry metrics carry more than 5% NaN on both
datasets, and nothing in the pipeline reports it. The NaNs are almost all
*correct* — the pipeline declining to report a number it cannot support, which
is the same discipline as the force ceiling — but they are invisible, and they
come from three unrelated causes that had been getting lumped together.

| metric | CM NaN | CF NaN | cause |
|---|---|---|---|
| `Mean Force On ECM` | **51.8%** | 20.7% | position gate |
| `Force Direction vs ECM` | 17.6% | **72.5%** | position gate |
| `Adhesion Force–Size Slope` | 33.3% | 34.2% | needs ≥5 measurable adhesions |
| `Adhesion–Matrix Angle Deviation` | 29.1% | 18.4% | aspect + gradient-energy gate |
| `Adhesion Orientation Agreement` | 21.6% | 28.4% | needs ≥3 measurable adhesions |
| `Ripley's L` | 18.0% | 20.9% | needs ≥3 adhesions |
| mean / max / median / total force | 16.2% | 20.4% | force ceiling — see O5 |
| `Adhesion ECM Embedding`, `Adhesion Size (area-weighted)` | 9.9% | 14.7% | needs ≥1 adhesion |

### Cause 1 — the force ceiling

Covered in O5. Not missing signal: 0.0–0.6% of adhesion pixels are dark, while
14.7–26.2% are censored above 7 pN.

### Cause 2 — too few adhesions, and the cells are fragments

The count gates are unremarkable in themselves, but the cells that trip them are
not random. Cells with **zero** adhesions sit hard against the segmentation size
floor:

| | zero-adhesion cells | cells with adhesions | floor |
|---|---|---|---|
| CM | median 8,291 px² (min 5,368) | 43,564 px² | 5,000 |
| CF | median 13,628 px² (min 3,569) | 36,604 px² | 3,451 |

Five times smaller than a real cell, at the threshold, with much lower ECM
coverage (CM 0.003 vs 0.026). These are edge-cropped cells, debris that passed
the filter, or over-segmentation slivers — 22/222 on CM, 71/483 on CF, spread
across 16/41 and 34/78 images rather than concentrated in a few bad fields.
**This is a cell-segmentation observation, not an adhesion one**, and it is the
first thing to look at if `Cell Area` or `Adhesion Density` ever behaves oddly.

### Cause 3 — two position gates that pull in opposite directions

This one is worth understanding because it looks like a bug and is not.

- `Mean Force On ECM` needs ≥1 measurable adhesion whose centroid **is on** ECM.
- `Force Direction vs ECM` needs the cell centroid to be **off** ECM — if the
  cell centre is already inside the mask, "direction to the nearest ECM pixel"
  is a sub-pixel artifact of the distance transform, not a direction.

They are near mirror images, and both are driven by ECM coverage:

| | ECM coverage | Mean Force On ECM | Force Direction vs ECM |
|---|---|---|---|
| CM | 0.291 | **51.8% NaN** | 17.6% NaN |
| CF | 0.638 | 20.7% NaN | **72.5% NaN** |

The anti-correlation is O1 propagating into the metric table. It also means
**the CM and CF versions of these two metrics are not computed over comparable
populations**, which matters for any cross-dataset statement.

### How much does this actually distort the result? Less than it looks

Checked across all 30 metrics on both datasets at the mouse level, which is what
the Analysis tab reports: **no mouse is ever reduced to zero contributing rows.**
The single worst case is `Force Direction vs ECM` on CF, where one mouse of
thirteen drops to **2 cells**. Aggregation is per mouse and each mouse carries
many cells, so a 72.5% cell-level loss does not translate into a comparable loss
of statistical footing.

So this is a **reporting** defect, not a correctness one. What remains wrong:
the ranking table shows a metric identically whether it rests on 483 cells or
133; the mouse resting on 2 cells is invisible; and nothing warns that the two
position-gated metrics measure different populations on the two datasets.

*Reproduce:* the decomposition script is not yet in `docs/snippets/`. It
re-projects six images per dataset with `project_channels`, then for adhesion
pixels classifies `eff` as non-finite (no valid voxel in Z) versus finite but
≤ `eff_floor_from_force_ceiling(7.0, ...)` = 0.1507, and compares mean
background-subtracted donor and acceptor intensity between the two groups.

---

## 17. Smaller findings from the 2026-08-27 session

**The CF channel plane order is not 1–5.** Read from the ImageJ `Labels` tag,
the stored planes are the original ND2 channels `c:2, 6, 5, 4, 1` — six acquired,
five kept, reordered. CM is a plain `c:1, 2, 3, 4, 5`. **Both are invariant
across every file** (41/41 and 78/78), so nothing is currently wrong, but the
CF index→identity mapping is arbitrary and is carried entirely by five integers
in `params.json`, verifiable only against the acquisition README.
`fret.warn_channel_collisions` cannot catch a wholesale mis-map; recording the
plane-order signature in `batch_params.json` would.

**Z spacing is in the file metadata and is unused.** CM 0.29679 µm/slice, CF
0.3 µm — uniform within each dataset. So physical stack depth is **CM 3.0–8.9 µm
(10–30 slices)** against **CF 10.8–29.1 µm (36–97 slices)**: CF volumes are
3–4× physically deeper, which no code or document currently records. Note this
does *not* change §13 — within a dataset the spacing is constant, so µm depth is
a monotonic rescale of slice count and the Spearman correlation is identical
(ρ = +0.365 either way on CM). The value is cross-dataset comparison only.

**GUI and headless disagree about pixel size.** `batch.py` takes
`params['pixel_size_um']`; `ui/segment_tab.py` takes `classifier.pixel_size_um`.
They agree today because both projects set the key and both models were trained
at it, but they diverge the moment a classifier trained at one size is loaded
into a project configured at another — and the divergence lands on
`min_cell_area` and `cell_closing_radius`, silently changing cell instance
segmentation between what was tuned in the GUI and what the batch produced.
`resolve_pixel_size_um` already encodes the project's doctrine; both paths
should route through it.

**`ui/stats.py` is Qt-free but importing it is not.** `ui/__init__.py` does
`from .app import main`, and `app.py` imports napari and qtpy at module scope,
so `from napari_pipeline.ui.stats import ...` pulls in Qt regardless. The
headless scripts still work; the module docstring's promise is not delivered.
Deferring that import inside a `main()` wrapper fixes it.

**`min_arm_skel = 10` is unscaled.** Inside
`segmentation._split_adhesion_branches`, in raw pixels — 1.8 µm on CM against
2.2 µm on CF — while every other size constant in that file goes through
`scale_px_area` / `scale_px_linear`, including the nuclear-watershed seed
distance twenty lines above it. Real, but §15 measured its blast radius at 1–5%
of adhesions, so it is not worth a re-run of its own.

**`project_folder_fall_2025/images/` has two empty genotype folders**
(`genotype_1`, `genotype_2`), scanned on every run.

**`misc/` is empty.** The supporting records are in `docs/`. Several references
to `misc/dECM mice_all.xlsx` were stale and are corrected. The mouse table
covers all 13 CF mice and **none** of the 4 CM mice (1819, 1820, 1914, 1915),
so `project_folder_fall_2025` cannot be given a `metadata.csv` from it.

**`.claude/CLAUDE.md` is still gitignored** (`/.claude`), so the project
instructions — which document the dox inversion and the statistical unit — exist
only on this machine. `docs/` was fixed on 2026-08-27; this was not, because the
same directory holds `settings.local.json`, which should stay out. A scoped
negation would work.
