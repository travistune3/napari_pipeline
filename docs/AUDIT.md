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
| **Forward-looking sections** | **§18 is a plan, not a record.** Everything else in this file reports something measured; §18 proposes a capability that does not exist and states what would have to be measured first |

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
| P34 | **Sarcomere / myofibril analysis for CM — new capability, not a fix.** Goal and method in **§18**; the nine diagnostics were run and are in **§19**. D1–D3 pass, so it is reachable: sarcomere length is **1.84 µm**, depth-invariant, actinin-specific. Blocked on D6 (needs human annotation) and on D9's clover specificity; the chain must be rescoped, since chain-derived length is circular (D5) | new module `sarcomere.py` |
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

`tests/` — **107 tests**, ~4 seconds, no image data, no classifier, no Qt. Run
with `pytest`. Everything is built from synthetic arrays in-process, so the
suite outlives any particular dataset. All 97 pass as of 2026-08-27.

| file | guards |
|---|---|
| `test_fret.py` | F2, F3, P6 — LUT monotonicity, the 0.0986 pN floor, the 7 pN ceiling, NaN below the efficiency floor, and that E=0 / E=1e-6 agree. One test deliberately asserts the *unguarded* path still reads ~64 pN, so the ceiling cannot be deleted and called a cleanup |
| `test_channel5.py` | F4 and §3.3 — the three-state contract, and that force statistics average measured pixels only. Includes a test asserting `regionprops(...).intensity_mean` **does** return NaN, documenting why the helper exists |
| `test_projection.py` | F1, P3 — duplicating every slice must not change the projection. This is the permanent guard on the depth artifact |
| `test_identity.py` | F5, F7, P16 — both filename layouts parse, the patterns do not cross-match, `'unknown'` stays visible, and pixel size is read from image metadata |
| `test_metrics.py` | P14, P15, P16, §12 — unit conversions, every registry entry resolving to a real column, the aspect-ratio gate (ported from `alignment_angle` to `ecm_angle_deviation` when the former was deleted), the 7-channel order, and the §12 **deletion contract**: the fifteen metrics stay gone, no registry entry points at a deleted column, and `skan` does not come back. The dilation experiment that condemned the skeleton metrics lives here too — it computes the skeleton locally, so it survived the deletion and is the executable form of §12's argument |
| `test_annotation_shapes.py` | §18b — the 1022/1024 annotation-shape crash: `expected_shape` refuses a mis-sized stored array without deleting it, and `_collect_annotations_2d` skips a stale layer instead of raising |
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

---

## 18. Desired capability — sarcomere and myofibril analysis on the CM dataset

**Sources.** The three PDFs live outside the repository, in
`D:\OneDrive - UW\Davis Lab\papers\` (`ozac016.pdf`,
`ajpcell.00032.2012.pdf`, `samarel-2005-...pdf`). They are not tracked here —
`docs/` carries the reasoning, not the literature.

**Status: not built. The diagnostics below were run on 2026-08-27 — see §19,
which corrects two of this section's predictions.**

**Original status note:** This section is a goal, a proposed method, and the
diagnostics that decide whether the method is applicable to this data.** Nothing
here has been measured yet; every number below is either read out of a paper or
derived arithmetically from `params.json` and the TIFF headers. Written
2026-08-27.

### 18.1 The goal

For `project_folder_fall_2025` (CM), from the α-actinin channel:

1. **Segment z-lines** — a binary mask of α-actinin-positive z-disks, separated
   from diffuse cytoplasmic and out-of-focus actinin signal.
2. **Chain them into individual myofibrils** — group z-lines into ordered
   sequences, each sequence being one myofibril, rather than reporting a bulk
   per-cell striation statistic.
3. **Report sarcomere length per link in the chain** — the spacing between
   consecutive z-lines within a myofibril, so the output is a distribution of
   individual sarcomere lengths with myofibril identity attached, plus
   per-myofibril length, straightness and sarcomere count.

The per-link chain is the point. A per-cell mean sarcomere length is a much
easier measurement and several tools already do it; what it cannot express is
sarcomere-length *heterogeneity along a single myofibril*, which is where a
contractile phenotype would show up.

**Why it belongs in this pipeline.** The CM dataset already carries a genuine
α-actinin channel (4) that is currently used only as a random-forest feature for
cell segmentation, and the pipeline already measures vinculin load in focal
adhesions on the same cells. Samarel's review (2005, `AJP Heart Circ Physiol`
**289**: H2291, "Costameres, focal adhesions, and cardiomyocyte
mechanotransduction") is the
argument for pairing the two: costameres couple the z-disk to the sarcolemma and
to the focal-adhesion machinery, so sarcomeric organisation and the FA tension
readout are two measurements of one mechanical system. That is the analysis this
capability makes possible; it is not itself a method reference and contributes
no algorithm.

### 18.2 Method — Cao et al. as the spine

Cao et al., *Microscopy and Microanalysis* **29**,
254 (2023), "Automated Sarcomere Structure Analysis for Studying Cardiotoxicity
in hPSC-Derived Cardiomyocytes". This does exactly the three steps above, and it
does them on hPSC-CMs, which the paper is explicit about being **immature and
poorly aligned compared with native CMs**. That is the same regime as this data
and is the main reason it is the spine rather than the alternative (§18.3).

**Stage 1 — z-line segmentation.**

| step | Cao's setting | at CM's 0.18 µm/px, 1024×1024 |
|---|---|---|
| background subtraction | ImageJ rolling ball, radius 50 | see §18.3 — replace or keep, decided by D1 |
| contrast enhancement | 0.3% saturated pixels | as published |
| 2D-FFT bandpass, annulus radius `N / (R · SL)` | `N`=2048, `R`=5.6 px/µm, SL 1.2–2.0 µm → radius **180–300** | `N`=**1024** (image is exactly 1024²), `R`=**5.556** px/µm, SL 1.6–2.2 µm → radius **84–115** |
| bandpass smoothing | 3× with a 3×3 percentile filter | as published |
| inverse FFT, then a **fixed** threshold | 21 on an 8-bit image, calibrated once over 100 varied images | must be re-calibrated — D6 |

Cao states plainly that adaptive thresholding is unreliable here because its
assumptions are not met across conditions, and that a hard threshold calibrated
once was more consistent. That is a defensible choice but it is a *tuning
constant that decides the answer*, so it needs the same treatment §12 gave the
skeleton metrics: measure how much the output moves across plausible values
before trusting any of it (D5).

**The band is the one parameter that must change.** Cao tuned 1.2–2.0 µm for
immature hPSC-CMs. Adult mouse CM is ~1.8–2.2 µm. Which of those regimes this
data is in is **not currently known** and is the first thing to establish (D2) —
everything downstream is conditional on it.

**Stage 2 — rule-based myofibril tracing.** Five assumptions: sarcomeres are
bounded by two z-lines; sarcomere length lies in a narrow band; the two z-lines
are parallel; myofibrils are relatively straight; z-lines are perpendicular to
the myofibril. Operationally:

| step | Cao | at 0.18 µm/px |
|---|---|---|
| break touching z-lines | opening, 3×3 cross | as published |
| per-object features | centroid (first moment) + skeleton orientation from a least-squares line | as published |
| "round" z-lines — orientation unusable | skeleton < 0.71 µm = 4 px | 3.9 px |
| max connections per z-line | 2 | 2 |
| centroid spacing gate | 1.25–2.32 µm = 7–13 px | 6.9–12.9 px |
| z-line orientation difference | ≤ 30° | as published |
| resulting fibril bend angle | > 135° (straightest wins among candidates) | as published |
| crowded-region detection | disk kernel radius 1.5·SL = 15.5 px, > 7 centroids, then dilate by the same disk | ~15.4 px at SL 1.85 µm |
| extra rule inside crowded regions | fibril direction 45–135° to z-line orientation | as published |
| endpoint joins | ≤ 2.5 µm = 14 px, both angles > 120°, sum < 360° | 13.9 px |

**Cao's pixel constants transfer almost 1:1** — their 5.6 px/µm against CM's
5.556 px/µm is a 0.8% difference. That is a coincidence of two microscopes, not
a property of the method: **scale every one of them by `pixel_size_um`
anyway**. `segmentation.py` already has `scale_px_linear` / `scale_px_area` and
§15/§17 record `min_arm_skel = 10` as the standing example of what an unscaled
constant costs. A new module should not repeat it.

Note the whole chain is built from **relative** geometry — orientation
*differences* between z-lines, *bend* angles between successive sarcomeres, and
an *isotropic* frequency annulus. Nothing in it references a global image
direction. That is what makes it survive misalignment, and it is the property
§18.3 turns on.

### 18.3 Peterson et al. — why it is demoted to a local cross-check

Peterson, Kalda & Vendelin,
*Am J Physiol Cell Physiol* (2012), "Real-time Determination of Sarcomere Length
of a Single Cardiomyocyte during Contraction". It returns **one mean sarcomere
length per ROI**, not a chain, so it cannot deliver the goal in §18.1 on its own.
Its real contribution is a sharper estimator: ACF- and FFT-peak-based period
estimates are systematically biased by the mismatch of signal at opposing ROI
boundaries — the estimate is modulated by up to ±2–2.5% and the bias produces
spurious plateaus in a time series — while their `F_E` least-squares
shifted-copy similarity measure is exact for a finite periodic signal. Two
components looked directly reusable:

- **The detrend preprocessor** — blur with a kernel of half-width ≈ SL/10, then
  extract the oscillatory part through local maxima, discarding the slowly
  varying background. Built to survive uneven illumination, nuclei, and carbon
  fibres in the ROI.
- **The orientation correction** — cutting a `P`-periodic lattice at angle α
  yields `P / cos(α − α₀)`, so a misaligned ROI **always overestimates**;
  sweeping α recovers both the true `P` and the lattice orientation α₀.

> #### ⚠ Both of these assume a single, globally aligned striation lattice, and this data does not have one
>
> Peterson's cardiomyocyte is an isolated adult rat myocyte held straight
> between two carbon fibres, imaged so that "the sarcomeres are aligned along
> the image lines", with the ROI deliberately placed where the striation pattern
> is uniform and away from the attachment points. Under those conditions they
> measure a **single** optimal orientation per image (α₀ = −4.72°, correction
> factor 0.997) and report the pattern as homogeneous across the whole cell.
>
> The CM cells here are cultured on a decellularized matrix, not stretched
> between fibres. Myofibrils run at many orientations within one cell, curve,
> and cross. Both components break on that, and they break in different ways:
>
> - **The detrend algorithm is line-oriented.** It decomposes each *image row*
>   into an oscillatory and a slowly varying part, which presumes a row is a
>   cut along the striation direction. A row crossing several myofibrils at
>   several angles carries a superposition of apparent periods — each one
>   stretched by its own `1/cos` factor — plus the gaps between them. What it
>   extracts there is not "the oscillatory part of one signal".
> - **The orientation correction has no unique answer.** Minimising the estimate
>   over α assumes one α₀ exists. With a mixture of orientations the minimum is
>   pulled toward whichever domain dominates the ROI, and because misalignment
>   only ever biases *upward*, every non-dominant domain contributes an
>   inflated period. The mixture therefore biases the mean sarcomere length
>   **high**, silently, with no diagnostic that the correction failed.
>
> This is not a criticism of the paper — it is a method for a preparation where
> alignment is guaranteed by the experiment. It is a statement that the
> preparation is different here, and that the two components cannot be lifted
> across as written.

**What survives, and how.** The estimator is still the better estimator; only
its *scope* has to shrink from the image to a patch. Restricted to a small ROI
that contains one coherent myofibril domain, Peterson's assumptions hold again.
So:

- Find local orientation and **coherence** with a structure tensor, not with an
  α-sweep. The repo already has this machinery — §12 added `ECM Coherence`,
  `ECM Orientation Dispersion` and `Adhesion–Matrix Angle Deviation` on exactly
  that basis, for exactly the reason that a relative, field-derived direction
  survives where a global one does not.
- Apply the periodicity estimator **only** where coherence exceeds a threshold
  and the patch is large enough to contain several sarcomeres, taking α₀ from
  the tensor rather than by sweeping.
- Use the result as an **independent second instrument** on per-cell median
  sarcomere length, never as the primary output. A chain-derived median and a
  patch-periodogram median that disagree is a real failure signal; §13 is the
  precedent for how much two instruments on one quantity are worth.

Their `F_E` measure is worth using over an FFT peak wherever the patch is small
— which it will be — since the boundary bias they document is largest exactly
when few periods fit in the ROI. And their observation that a typical sarcomere
is only 4–5 px at 0.411 µm/px is a reminder that CM's ~10.3 px per sarcomere at
0.18 µm/px is a comparatively comfortable regime.

### 18.4 Diagnostics — what to measure before building anything

Ordered so that the cheapest, most decisive tests come first. **D1–D3 are gates:
if any of them fails, the capability as specified is not reachable on this data
and the right response is to say so, not to tune.** Each states what a given
result means, in the idiom of §13 — the reading is fixed before the measurement.

#### D1 — Is the striation resolvable in the projection at all? *(gate)*

Radial power spectrum of the projected actinin channel, restricted to pixels
inside cell masks, against a fitted `1/f` background. Look for a peak in the
1.2–2.4 µm band. Repeat for four inputs: the current **mean-Z** projection, a
**max-Z** projection, the **single sharpest slice**, and a **sharpness-trimmed
sub-stack** (`z_sharpness_trim`, P24).

- Peak present and prominent in some variant → proceed with that variant.
- No peak in any variant → z-lines are not resolved; stop.

**This is the diagnostic most likely to force a change.** P3 made projection a
**mean** over Z, which is correct for the RF features and is why CM is
depth-invariant (§13) — but a myofibril is not planar across 10–30 slices
(3.0–8.9 µm physical depth, §17), and averaging across depth is precisely the
operation that attenuates a periodic pattern. Sarcomere detection probably needs
its own projection of the actinin channel.

> **Do not change the shared actinin projection to get it.** That invalidates
> the classifier — `PixelClassifier._VERSION` → 16, full retrain, re-run — for
> no benefit to any existing metric. A sarcomere-specific projection must be a
> separate code path reading the same raw stack. §7 and §10 are the record of
> what a projection change costs.

#### D2 — What is the sarcomere length, and whose actinin is it? *(gate)*

The band in §18.2 is assumed, not measured, and Cao's value and the adult-mouse
value differ by ~40%. Take the dominant period per high-coherence patch (D3) and
histogram it across images and mice.

- Unimodal peak in 1.6–2.2 µm → adult-CM regime, band as tabulated.
- Unimodal peak near 1.6–1.8 µm → immature regime, use Cao's band as published.
- No dominant period, or a mouse-dependent one → the band cannot be fixed a
  priori and the whole bandpass approach is on sand.

Settle alongside this **which cells carry the α-actinin signal** in the CM
project — the reporter line plated on the decellularized matrix, or the original
cardiomyocytes. `docs/READ ME for folder 251014.docx` describes the CF
acquisition; the CM equivalent is not in `docs/`. This is a question for the
acquisition record, not for the pixels.

#### D3 — How misaligned is this data, actually? *(gate, and it sizes §18.3)*

Per-cell structure-tensor coherence and orientation dispersion on the actinin
projection, plus the size distribution of connected high-coherence domains.
Report the fraction of cell area sitting in a coherent domain large enough to
hold ≥ 4 sarcomeres.

- Large coherent domains over most of the cell area → Peterson's estimator is
  usable patch-wise as §18.3 describes, and Cao's "crowded region" rules matter
  less.
- Small, fragmented domains → the patch cross-check is weak and the chain
  stands alone; weight D7 accordingly.
- No coherence anywhere → there is no myofibril to trace and the goal is not
  reachable on this data.

This is the measurement behind the alignment claim in §18.3, which is currently
an inference from the preparation rather than a number.

#### D4 — How much does actinin saturation intrude on the z-lines?

§11 measured actinin at 65535 in **41/41** CM images, up to 0.7715% of pixels.
Position of a z-line survives clipping; z-line *shape* does not, and Cao's
skeleton-orientation, ≤30° and >135° rules are all shape-derived. Measure the
saturated fraction **within detected z-line objects** rather than image-wide,
and check whether the "round" (orientation-unusable) fraction tracks it.

#### D5 — Does the answer depend on the tuning constants?

Sweep the bandpass bounds and the hard threshold across plausible ranges and
report how much the z-line count, median sarcomere length, and myofibril count
move. §12 is the standing lesson: a metric that tracks its own tuning parameter
is reporting the parameter. **Success is a plateau** — a region where the output
is insensitive — and the operating point should sit in the middle of it. No
plateau means no defensible setting.

#### D6 — Manual annotation and threshold calibration

Cao calibrated their threshold on 100 images and validated against two
independent annotators with an F-score, having found that annotators disagree
on z-line *extent* but agree on z-line *location*. There is no way around a
small version of this: crop N ROIs spanning the conditions, annotate, sweep the
threshold, report precision/recall/F. Without it there is no evidence the mask
is right, only that it looks right.

Match Cao's scoring convention — an ROI counts as a true positive if it is
partially annotated — and score **location, not extent**, for the reason they
give.

#### D7 — Do the two instruments agree?

Per cell, compare the chain-derived median sarcomere length (Cao) against the
patch-periodogram median (Peterson, restricted per §18.3). Report the
per-cell difference distribution and its correlation with coherence.

- Agreement, with the residual shrinking as coherence rises → both instruments
  are measuring the same thing and the disagreement is the mixture bias §18.3
  predicts.
- Systematic offset independent of coherence → at least one is wrong; the
  patch estimate biasing **high** is the predicted failure and points at
  orientation mixing.
- No relationship → neither is measuring sarcomere length.

#### D8 — Depth invariance

Repeat §13's experiment on this output: truncate all 41 CM stacks to the same 10
centre slices, re-project, re-detect, and compare sarcomere length against the
full-stack value.

The reading here is **stricter than it was for the ECM mask**. §13 concluded
that ECM fraction may legitimately track stack depth because depth is a proxy
for how much material is there. Sarcomere length has no such excuse: it is a
physical length and must be invariant to how many slices were acquired. A
sarcomere length that moves with truncation is an artifact, full stop.

#### D9 — Negative controls

Run the completed detector on inputs that contain no sarcomeres: the CM
**collagen** channel, and CF images (whose channel 4 is sensitized emission and
which have no actinin at all — `fret.warn_channel_collisions` and the CF channel
map both establish this).

A bandpass filter followed by a hard threshold will return *something* on any
textured input. If that something chains into plausible myofibrils, the
instrument is manufacturing structure — the same class of defect as the
skeleton metrics in §12, where medial-axis topology returned confident numbers
for a near-confluent mask. **This is the check that separates a detector from a
pattern-matcher, and it should be run before any biological interpretation.**

### 18.5 Shape of the implementation, when the diagnostics permit

- **New module `napari_pipeline/sarcomere.py`**, beside `analysis.py`, Qt-free,
  taking a projected actinin image plus a cell label image and returning
  per-sarcomere and per-myofibril frames. `ui/` may import it; it imports no
  `ui/`. *Built 2026-08-28, but **exploratory**: `batch.py` does not call it,
  `METRIC_REGISTRY` does not reference it, and it writes no CSV column. Its
  module docstring carries §19's three constraints — spectral length not chain
  length, absolute not percentile threshold, incomplete specificity — so they
  travel with the code rather than only with this file.*
- **Its own projection path** for the actinin channel (D1), reading the raw
  stack, leaving `project_channels` and the classifier untouched.
- **Outputs as new files** — `<genotype>_sarcomere.tiff`, `sarcomeres.csv`,
  `myofibrils.csv` — **not** new planes on the 7-channel array. §12 records that
  changing that array's width invalidates every `*_segmented.tiff` on disk, and
  channel 2 was kept for exactly that reason.
- **Registry entries gated by a new `depends_on: 'actinin'` key**, mirroring the
  existing `'ecm_mask'` / `'ecm_channel'` machinery in `METRIC_META`, so
  sarcomere metrics never appear for a CF project.
- **Regression tests before real data**: synthetic striation fields of known
  period, known orientation, and known orientation *mixtures* — the last being
  the direct executable form of §18.3's argument, in the way
  `test_metrics.py`'s dilation experiment is the executable form of §12's.

### 18.6 What this cannot deliver, and should say so up front

CM has **4 mice** (1819, 1820, 1914, 1915), two genotype folders (`I61Q`, `WT`),
41 images, and **no constructible `metadata.csv`** — `docs/dECM mice_all.xlsx`
covers none of these four (§17). At n = 2 v 2 the minimum achievable two-sided
Mann-Whitney p is 0.333; O7's ceiling on CF (0.057) is generous by comparison.

§12's whole argument was that the metric family should **shrink**, because under
BH across the family every added metric costs power. Sarcomere metrics on CM can
be honest descriptive and QC output, and they can support a within-cell
heterogeneity analysis where the unit is the myofibril rather than the mouse.
**They cannot support a powered genotype contrast on this dataset.** Stating
that before the work starts is cheaper than discovering it in the ranking table.

---

## 18b. Annotation-shape crash — found and fixed 2026-08-28

Reported from a live session:

```
ValueError: could not broadcast input array from shape (1022,1022)
            into shape (1024,1024)
  segment_tab.py:371 in _collect_annotations_2d
```

The two datasets are **1022×1022 (CF)** and **1024×1024 (CM)**, so any path that
lets one project's arrays reach the other's image ends here. Two defects made
that reachable, and a third turned it into a broadcast error rather than a
message about annotations.

| # | defect | location | fix |
|---|---|---|---|
| 0 | **The classifier followed the user across the project switch**, so the other project's model stayed loaded and would predict at the wrong pixel size on features it was never fitted to | `ui/segment_tab.py:235` | swaps to `<project>/classifier.pkl`, or resets to untrained; warns if unsaved annotations are discarded |
| 1 | **`set_project_dir` reset nothing.** Switching project via Browse left `_current_file_key`, the annotation layers and the prediction layers pointing at the outgoing project, so the previous dataset's layers were still in the viewer when an image of the other size was loaded | `ui/segment_tab.py:235` | saves the current annotations, then removes those layers and clears the key |
| 2 | **`get_annotations` returned a stored array with no shape check.** Annotations live inside the `.pkl` keyed by absolute path and travel with the model (§5.3), so a key can match a differently-sized image | `pixel_classifier.py` | takes an optional `expected_shape`; a mis-sized array is reported and treated as absent. **Non-destructive** — the array stays stored for the image it does belong to |
| 3 | **`_collect_annotations_2d` took its output shape from whichever layer came first** and assumed the other two matched. When one was stale, numpy raised from inside the loop | `ui/segment_tab.py:371` | builds at the shape the layers were created at (`_layer_shape`, recorded by `_create_all_layers`) and skips — with a message naming the layer and both shapes — any layer that disagrees |

`_create_all_layers` also validates `saved_ann` against `(H, W)` before using
it, and its docstring said `(H, W, 4)` for a `(H, W, 3)` array — the same
error A6 fixed elsewhere.

**Confirmed by the user, and it was worse than the crash.** The sequence was
*load an image, Browse to the other project, load another*. That makes defect 1
the route, and it exposed a second consequence the crash had been hiding:
**the classifier was carried across the switch untouched.** After Browse the
outgoing project's model was still in memory and would have predicted on the
new project's images — at the wrong pixel size, on features it was never fitted
to, silently. A crash is recoverable; that is not. `set_project_dir` now swaps
the model with the project: it loads `<project>/classifier.pkl` when present
(syncing the FRET tab's pixel size to it, as `_on_load_model` already did) and
otherwise resets to an untrained classifier, warning first if the outgoing
model held annotations that were never saved. A model belongs to a project; it
does not follow the user between them.

**Why the three layers ended up at different sizes.** `_create_all_layers` used
to reassign `.data` on the existing layers and update its two dicts one key at a
time. Reassigning across a shape change asks napari to rebuild the layer's
textures in place, and anything that raises part-way through leaves ECM at the
new shape and Cell at the old — exactly the state the reported `ValueError` was
collected from. Layers are now **rebuilt** rather than reshaped when the size
changes, and the dicts are published together at the end, so a partial failure
cannot produce a split state. The precise exception inside napari was not
captured, and is not needed: the split state is no longer reachable.

`tests/test_annotation_shapes.py` — 10 tests: the reported crash reproduced
against the real `_collect_annotations_2d` (asserting the stale channel is
skipped rather than merged), a mis-sized stored array refused without being
deleted, and the size change driven through the real `_create_all_layers` with
layer creation stubbed, asserting every layer moves together. The ones needing
Qt `importorskip` it, so the suite stays runnable without Qt (§6).

*Not verified here:* the GUI half could not be exercised end to end on this
machine — napari cannot build label textures without a GL context, so
`add_labels` fails under offscreen Qt. What was checked against the real
project folders is that the switch leaves no layers behind and loads the right
model (CF 0.2167 µm/px → CM 0.18). The layer rebuild is covered by the tests
above, with creation stubbed.

---

## 19. §18's diagnostics, run — 2026-08-27

All nine were run the day §18 was written. Scripts and result CSVs are in
`docs/snippets/sarcomere_diagnostics/`; `detector.py` there is a **prototype of
Cao's pipeline written for these diagnostics only**, not pipeline code.

**Look at it before reading the tables.** The main app has a **Sarcomere tab**
(`napari_pipeline/ui/sarcomere_tab.py`). It reads a `*_segmented.tiff` the way
the Review tab does — channel 3 is the actinin projection and channel 4 the cell
labels, so nothing is re-projected — and its controls are the parameters the
sweeps below moved:

| control | reproduces |
|---|---|
| **Channel** — actinin vs collagen | §19.9. On one image: 857 z-line objects covering 3.24% of cell area, against **7** and 0.09% for collagen |
| **Threshold** | §19.5 sweep A — the z-line count moves, the sarcomere length does not |
| **Chain gate** | §19.5 sweep C — measured live: gate midpoint 1.90 → chain SL 1.98 µm; midpoint 2.30 → chain SL **2.19 µm** |
| **Patch period maps** | §19.2 — the parameter-free spectral length, which returned **1.843 µm** on that image against the dataset's 1.84 |

The readout prints the gate midpoint directly beneath the chain sarcomere
length, because the relationship between those two numbers is the finding.
The tab is read-only: it writes no file and touches no pipeline state, and its
layers are removed when you leave it. It is also the tool for D6 — the one
diagnostic that cannot be run without a person looking.

**Verdict: the z-line half is viable and the sarcomere length is real; the
chain half, as specified in §18.2, is not.** Two of §18's own predictions were
wrong and are corrected below.

| | result | reading |
|---|---|---|
| **D1** projection | striation peak in **41/41** images; **mean-Z is the best input**, not the worst | pass, but the statistic is weaker than it looks — see below |
| **D2** sarcomere length | **1.84 µm** median (IQR 1.65–2.00), unimodal, 1.77–1.92 across all 4 mice | pass |
| **D3** alignment | coherence median **0.234**; **9.5%** of cell area above 0.5; orientation dispersion **0.65** | poorly aligned, as expected — but see the correction |
| **D4** saturation | **7×** enriched inside z-lines; median 0.6% of z-line px, worst image **64%** | usable, needs a per-image flag |
| **D5** tuning | SL stable over the threshold, **tracks the chaining gate midpoint almost 1:1** | **fail** for the chain |
| **D6** annotation | 10 crops prepared; scoring needs two humans | **not run** |
| **D7** two instruments | ρ = **+0.68** (p = 1e-11), chain biased **+0.147 µm** high | correlated, chain is the biased one |
| **D8** depth | median \|full − truncated\| = **0.018 µm**; ρ vs n_z = **−0.023** (p = 0.89) | pass, cleanly |
| **D9** negative controls | collagen rejected 898 → **6** objects; **clover not rejected** (554) | **fail on specificity** |

### 19.1 D1 — the striation is there, and the mean projection is the right input

41 images, five inputs each, radial power spectrum inside cell masks against a
power-law fit, peak sought in 1.2–2.4 µm.

| input | median prominence | images > 1.5× | median peak λ |
|---|---|---|---|
| **mean over Z** (what the pipeline does) | **2.19** | **41/41** | 1.76 µm |
| max over Z | 1.98 | 41/41 | 1.76 µm |
| single sharpest slice | 1.74 | 37/41 | 1.74 µm |
| sharpness-trimmed sub-stack | 2.19 | 41/41 | 1.76 µm |
| the shipped channel 3 | 2.19 | 41/41 | 1.76 µm |

> **§18.4 predicted the opposite and was wrong.** It reasoned that averaging
> over a 3.0–8.9 µm stack would attenuate a non-planar periodic pattern, and
> that sarcomere detection would need its own projection. It does not. **Mean-Z
> is the best of the four**, max is worse, and the single sharpest slice is
> worst — the mean is averaging *noise* down faster than it averages signal
> away, because CM stacks are shallow and the myofibrils are near-planar within
> them. `z_sharpness_trim` keeps nearly every slice here, so the trimmed variant
> is the mean. **P24 still has no job, and no new projection path is needed** —
> which removes the largest piece of work §18.5 anticipated.

**But the prominence is not by itself evidence of sarcomeres.** Run inside CF
cell masks at CF's own pixel size, channels that contain no sarcomere gives
**2.17** (actin) and **2.26** (clover) — as high as CM actinin's 2.32. Only the
*within-CM* ranking carries information: actinin **2.32** > clover 1.61 > ruby
1.23 > collagen 1.03. Read D1 as "a periodic component exists and it is
strongest in the actinin channel", not as a detection.

### 19.2 D2 — 1.84 µm, and it is actinin-specific within CM

7,384 64×64 px patches (11.5 µm, ~6 sarcomeres) covering ≥80% cell area, each
scored by the same power-law-excess statistic, calibrated against a 1/f null
(80 synthetic draws: prominence median 2.0, p95 3.5, max 4.2 → threshold 5.0).

**859 of 7,384 patches (11.6%)** clear the null, in 41/41 images, none at zero.

| | p5 | p25 | **median** | p75 | p95 |
|---|---|---|---|---|---|
| λ (µm) | 1.49 | 1.65 | **1.84** | 2.00 | 2.43 |

Per mouse: 1819 **1.77**, 1820 **1.84**, 1914 **1.77**, 1915 **1.92**. Per
genotype: I61Q 1.84, WT 1.77.

Same estimator on channels with no sarcomeres, same masks, same images:

| channel | patches above null |
|---|---|
| **CM actinin** | **13.3%** |
| CM clover | 0.6% |
| CM ruby | 0.2% |
| CM collagen | **0.0%** |

A 20–60× separation within the dataset. **This is the strongest positive result
of the nine** and it settles §18.4's D2 gate: the sarcomere length is
**1.84 µm**, between Cao's immature 1.6–1.8 and the adult-mouse 2.2. Neither
published band is right for this data; the bandpass should be built on 1.84.

*Not settled:* CF actin clears the same null in **62%** of patches at λ 1.73 µm.
Non-muscle stress fibres carry genuine α-actinin periodicity, so this is not a
clean negative — but it means the instrument measures **periodic fibrillar
structure**, not sarcomeres as such. That distinction has to be carried into any
biological claim.

### 19.3 D3 — the data is poorly aligned, and coherence is the wrong handle

| | median | IQR |
|---|---|---|
| structure-tensor coherence inside cells | **0.234** | 0.218–0.256 |
| fraction of cell area with coherence > 0.5 | **0.095** | 0.080–0.135 |
| coherent domains ≥ 40×40 px per image | **3** | 1–5 |
| their share of cell area | **0.030** | 0.016–0.059 |
| orientation dispersion, 0 = aligned, 1 = uniform | **0.65** | 0.53–0.74 |

This is §18.4's "small, fragmented domains" branch, and it confirms the premise
of §18.3 with numbers: **3% of cell area sits in a coherent domain large enough
to hold four sarcomeres**, and orientation is close to uniform. Peterson's
preparation this is not.

> **§18.3's proposed rescue does not work either, and that is the second
> correction.** It proposed gating the local estimator on structure-tensor
> coherence, taking α₀ from the tensor. But **coherence does not predict where a
> period is detectable**:
>
> | coherence bin | patches | above null |
> |---|---|---|
> | ≤ 0.15 | 220 | 5.0% |
> | 0.15–0.20 | 1,724 | 12.2% |
> | 0.20–0.25 | 2,177 | **14.1%** |
> | 0.25–0.30 | 1,487 | 11.6% |
> | > 0.30 | 1,776 | 8.8% |
>
> Detection *falls* in the most coherent patches. The tensor at this scale is
> following cell edges and bright blobs, not striation, so gating on it would
> discard good patches and keep bad ones. **The orientation-agnostic radial
> statistic used in D1/D2 is the one that works, and it needs no orientation
> estimate at all** — which is the cleanest possible answer to the §18.3
> problem: do not correct for orientation, do not measure it, collapse it.

### 19.4 D4 — saturation is concentrated exactly where it hurts

Saturation is **6.9× enriched** inside detected z-lines relative to the rest of
the cell (median), which is what one expects — z-lines are the brightest thing
in the channel — and it is why §11's image-wide 0.77% understates the risk.

| | median | max |
|---|---|---|
| saturated fraction, whole image | 0.0005 | 0.027 |
| saturated fraction, inside cells | 0.0017 | 0.112 |
| **saturated fraction, inside z-lines** | **0.0060** | **0.640** |
| z-line objects touching a saturated pixel | 0.050 | **0.950** |

Typical images are fine at 0.6%. **The worst image has 64% of its z-line pixels
saturated and 95% of its objects touching saturation** — its z-line *shapes*,
and therefore every orientation-based tracing rule, are not trustworthy. The
"round" (orientation-unusable) fraction is a stable 0.28 and does **not** rise
with saturation (r = −0.24), so clipping is not the main cause of unusable
orientations. This wants a per-image QC column, not a code change.

### 19.5 D5 — the threshold is safe; the chaining gate is not

12 images, three per mouse.

**Sweep A — threshold percentile (band 1.2–2.6, gate 1.2–2.6).** The z-line
count moves 4.8× and the sarcomere length does not:

| threshold %ile | 85 | 88 | 90 | 92 | 94 | 96 | 98 |
|---|---|---|---|---|---|---|---|
| z-line objects | 1441 | 1270 | 1111 | 940 | 748 | 554 | 300 |
| **median SL (µm)** | 1.978 | 1.963 | 1.946 | **1.960** | 1.983 | 1.970 | 2.004 |

That is the plateau §18.4 asked for — a 1.5% spread in SL across the whole
usable threshold range.

**Sweep C — the chaining distance gate (band and threshold fixed).** The z-line
objects are *identical* in every row; only the connection rule changes:

| gate (µm) | 1.25–2.32 | 1.60–2.20 | 1.40–2.40 | 1.20–2.60 | 1.00–3.00 | 0.90–3.50 |
|---|---|---|---|---|---|---|
| gate midpoint | 1.785 | 1.900 | 1.900 | 1.900 | 2.000 | 2.200 |
| **median SL (µm)** | **1.860** | 1.889 | 1.905 | 1.960 | **2.154** | **2.385** |

**The reported sarcomere length tracks the midpoint of the gate that was used
to find it.** Widening the gate from ±0.7 to ±1.3 µm about the same centre moves
SL by 0.07 µm; moving the centre by 0.4 µm moves SL by 0.53 µm. This is the
§12 failure mode exactly — a metric reporting its own tuning parameter — and it
means **a chain-derived sarcomere length is close to circular**: it can only
return what the gate was told to look for. The spectral estimate of §19.2 has no
such parameter and is the one to trust.

*Sweep B (the bandpass band) is intermediate:* SL 1.80–2.06 across five bands,
with the narrow 1.2–2.0 band pulling SL down to 1.80. Less severe than the gate,
worse than the threshold.

### 19.6 D6 — not run

The **Sarcomere tab** is the tool for this: load an image, toggle **Z-lines**
against **Source**, and judge. Ten 256×256 px crops spanning all four mice are written to
`docs/snippets/sarcomere_diagnostics/d6_crops/` with raw and auto-overlay PNGs
and an index (median 302 automatic ROIs per crop). Scoring needs two independent
human annotators and an F-score against their union, as Cao did; **no substitute
was invented for it.** Until this runs there is no evidence the z-line mask is
right, only that it is stable (D5) and channel-specific (D2, D9).

### 19.7 D7 — the instruments correlate, and the chain is the biased one

76 cells carried both instruments (≥5 chained sarcomeres and ≥3 patches above
the null), out of 211.

| | median |
|---|---|
| chain-derived SL | 1.953 µm |
| patch-spectral SL | 1.825 µm |
| difference (chain − patch) | **+0.147 µm** (IQR +0.072 … +0.227) |
| Spearman ρ | **+0.680** (p = 1.4 × 10⁻¹¹) |
| corr(\|difference\|, coherence) | −0.260 |

ρ = 0.68 across 76 cells is real agreement — the two instruments are measuring
the same quantity, which is the §18.4 "agreement" branch, and the disagreement
does shrink as coherence rises.

> **§18.3 predicted the patch estimator would bias *high* through orientation
> mixing. It biases low relative to the chain, and the chain is the one at
> fault.** The +0.147 µm offset is the D5 gate effect: the chain's gate is
> centred at 1.90 µm and the chain returns 1.95, while the parameter-free
> spectral estimate returns 1.83. The predicted failure mode was real in
> principle but is swamped by a larger one that §18 did not anticipate.

### 19.8 D8 — depth invariance, passed cleanly

All 41 stacks truncated to the same 10 centre slices (the dataset minimum),
re-projected, re-detected — §13's design applied to sarcomere length.

| | full stacks | truncated to 10 |
|---|---|---|
| median SL | 1.954 µm | **1.938 µm** |
| median per-image \|full − truncated\| | — | **0.0178 µm** (p95 0.064) |
| spectral peak λ | 1.755 µm | 1.772 µm |
| z-line objects | 935 | 932 |
| **SL vs original n_z** | **ρ = −0.023 (p = 0.89)** | ρ = −0.120 (p = 0.45) |
| full-vs-truncated rank agreement | — | ρ = **+0.856** |

Sarcomere length is independent of how many slices were acquired, at the 0.02 µm
level. §18.4 set the strict reading for this test — a physical length has no
excuse to track slice count — and it passes. It is also the second, independent
confirmation of §19.1: discarding up to two-thirds of every stack changes
nothing, so depth is not carrying the striation signal.

### 19.9 D9 — the threshold *type* is the whole ballgame, and specificity fails

Run first with the prototype's percentile threshold, then again with an
**absolute** threshold calibrated on CM actinin and applied unchanged to
channels that contain no sarcomeres — which is what Cao used, and why.

| channel | percentile thr: objects | **absolute thr: objects** | absolute: chains |
|---|---|---|---|
| **CM actinin** (positive) | 940 | **898** | 258 |
| CM collagen | 732 | **6** | 1 |
| CM clover | 988 | **554** | 125 |
| CM ruby | 940 | **100** | 20 |
| CF actin | 1682 | **122** | 26 |

**Two findings.**

1. **A percentile threshold destroys the method.** It passes a fixed *fraction*
   of pixels whatever the input, so collagen produced as many "z-lines" as
   actinin. Cao's fixed absolute threshold is not a convenience, it is
   load-bearing, and §18.2's note that it is "a tuning constant that decides the
   answer" had it backwards — the constant is fine (D5 sweep A), the *kind* of
   threshold is what decides.
2. **With the absolute threshold, collagen is cleanly rejected (898 → 6) and
   clover is not (554).** The donor channel is punctate at the right spatial
   scale and survives a bandpass built for z-lines. So the detector is not
   actinin-specific against every channel, only against the smooth ones.

**And at chain level, nothing discriminates at all.** Median "sarcomere length"
was 1.96–2.27 µm and mean chain length 2.0–2.5 z-lines for *every* channel
tested, sarcomeres or not — the D5 gate effect again, seen from the other side.
Chain statistics are manufactured by the rules, so **the negative controls are
passed or failed at the z-line stage, and the chain adds no evidence.**

### 19.10 What this changes about §18

**Keep:** the goal (§18.1); Cao's stage 1 with an absolute threshold; the
`sarcomere.py` / separate-outputs / registry-gate shape of §18.5; the §18.6
statement that CM cannot support a powered genotype contrast.

**Change:**

- **No new projection path.** D1/D8 kill the largest anticipated work item —
  the existing mean-Z projection is the best available input and P24 stays
  closed.
- **The band is 1.84 µm**, not Cao's 1.6 and not the adult 2.2. Both published
  bands are wrong for this data.
- **Drop orientation correction and coherence gating entirely** (§18.3). The
  radial statistic is orientation-agnostic and works; the tensor does not
  identify where sarcomeres are.
- **The threshold must be absolute**, calibrated once on actinin, and the
  calibration must be re-checked against the negative channels — that check is
  the deliverable, not the constant.
- **Report the spectral sarcomere length as primary.** It is parameter-free,
  depth-invariant, channel-specific and mouse-consistent. Chain-derived SL is
  circular and must not be reported as a measurement of length.

**Open before any of this becomes pipeline code:**

1. **D6.** Nothing here shows the z-line mask is *correct*.
2. **Clover specificity** (D9). Either a rule that separates z-lines from FA
   puncta, or an explicit statement that the mask is "periodic fibrillar
   structure in the actinin channel".
3. **What the chain is actually for.** If per-link sarcomere length is
   circular, the chain's remaining value is *topological* — how many sarcomeres
   in a row, how straight, how many myofibrils per cell — and those need their
   own D5-style sweep before they are trusted. §18.1's stated goal has to
   narrow accordingly: the chain is a myofibril *identifier*, not a length
   instrument.

---

## 20. The myofibril tracing, reworked against Cao's flowchart — 2026-08-28

§19 validated stage 1 (the z-line mask) and the spectral length. It did not
look hard at stage 2. Prompted by a report that "the segmentation is not
working well", Cao et al. Fig. 4g was read back against the implementation
line by line. **Four deviations from the paper, one of them a plain bug.**

The measured geometry the whole section rests on: on the CM dataset a z-disk is
**6–8 px along its length by ~3.5 px across, spaced ~10 px** (0.18 µm/px, so
1.1–1.4 µm × 0.6 µm, 1.8 µm apart). That last number is the §19.2 spectral
length, 1.84 µm, arrived at independently. Cao's pixel scale is 5.6 px/µm
against our 5.56, so their pixel constants transfer almost unchanged — which is
what makes the comparison worth making at all.

### 20.1 Orientation was measured off the wrong thing

Cao skeletonises each object, fits a least-squares line to the skeleton, and
labels the object **round** — no usable orientation — when the skeleton is
shorter than 0.71 µm (their 4 px, our 3.9). `zline_objects` was instead using
the ellipse major axis for both.

The two disagree, and the disagreement is not marginal:

| "round" by | fraction of objects |
|---|---|
| ellipse major axis < 3.9 px (what the code did) | 23–35% |
| **skeleton < 3.9 px (Cao's actual test)** | **85%** |

The bandpass annulus removes everything coarser than the sarcomere spacing, so
a 7 × 3.5 px z-disk comes out of it very nearly isotropic. Its ellipse
orientation is noise. Feeding that noise to rule 10 (orientations within 30°)
and rule 13 (link perpendicular to the z-line) rejected real connections and
accepted arbitrary ones. Cao's own test calls these objects what they are.

### 20.2 The perpendicularity rule was inverted — 90° of convention

`skimage.regionprops.orientation` is measured **from the row axis**: a bar
lying along x reads 90°. The connection angle was computed as
`degrees(atan2(dy, dx))`, measured **from the column axis**: a link running
along x reads 0°. The two were compared directly.

```
horizontal bar: regionprops orientation = 90.0 deg
horizontal link: atan2(dy, dx)          =  0.0 deg
```

So step 13 kept precisely the links it was meant to reject — those running
*along* a z-line rather than across it — and, worse, the same quantity was the
primary sort key for **every** candidate pair, crowded or not. Everything now
uses one convention, `atan2(dy, dx)` mod 180, and `zline_objects` produces its
angle from the skeleton fit in that convention rather than converting.

### 20.3 Two steps of the flowchart were missing

- **Selection (steps 14–19).** Cao iterates z-line by z-line and picks that
  z-line's best partner — straightest resulting fibril normally, most
  perpendicular in a crowded region. The code sorted every candidate pair once,
  globally, by (inverted) perpendicularity, and took them greedily. Now: sweep
  the objects largest-first, best partner per z-line, repeat until nothing more
  connects.
- **Endpoint connection (step 20 / their Fig. 4f).** Join chain endpoints
  within 2.5 µm when both resulting angles exceed 120° and sum to under 360°.
  Absent entirely. Note that at our defaults 2.5 µm is *inside* the 2.6 µm
  chain gate, so it recovers only links the rules dropped on degree or cycle
  grounds; for Cao it reached one pixel beyond their gate.

### 20.4 The paper's rules are not sufficient on this data

Fixing all of the above helps and does not fix it. Cao's rules 3, 5 and 13 all
need to know which way a z-line points, and after §20.1 we know that 85% of
ours do not point anywhere. What is left is distance plus straightness, and
inside a 6.7–14.4 px gate a dense field of round blobs offers candidates in
every direction.

The check: trace with no direction input at all, then compare each link to the
local spectral fibril direction on the patches where one clears the null
(§20.8). Cao's rules put their links at a **median 36.2° off it, 42% within
30°** — better than the 45° / 33% of a random baseline, but not much, and
nothing like the near-alignment a real myofibril trace should show. *(An
earlier version of this section said "chance, 41–42°"; that used the
mis-gated direction map of §20.8 as the reference and was too harsh. The
conclusion — that the rules alone are weak here — is unchanged.)*

So `trace` now takes an orientation constraint from a measurement this data
*does* support. `fibril_direction` is `dominant_period` with the argmax kept in
2-D rather than radially averaged: a striation's wave vector points along the
fibril, so the angle of the strongest in-band component is the direction a link
should take. Same patch grid, same 1/f-null prominence gate, no new parameter
beyond Cao's own 30° tolerance, and NaN where nothing is periodic — there the
paper's rules apply unchanged. **This is the one deliberate departure from the
paper and it is switchable (`use_direction=False`, and a checkbox in the tab).**

### 20.5 What it buys, measured — **corrected 2026-08-28**

> **The first version of this section overstated the result and is corrected
> here.** It reported the direction map cutting the gate-slope from 0.59 to
> 0.38. That was measured with `fibril_direction` gated at `PROM_MIN = 5.0`,
> the threshold calibrated for the *radial* statistic. §20.8 shows that
> statistic's own null sits at 11–24, so a gate of 5 passed 99.5% of patches —
> it gated nothing, and the "constraint" was mostly following noise. Re-run
> with the proper gate, the direction map covers 14% of in-cell patches and
> moves the slope from 0.59 to **0.51**. The 0.38 is real, but it belongs to
> the reciprocal test of §20.9, not to this.

The non-circular test is §19.5's sweep C: does the chain length still just
report the gate it was given? 8 CM images, identical z-line objects in every
row, only the gate changing.

| gate (µm) | midpoint | rules only | + direction | + reciprocal |
|---|---|---|---|---|
| 1.0–2.4 | 1.700 | 1.926 | 1.919 | 1.897 |
| 1.2–2.2 | 1.700 | 1.867 | 1.868 | 1.864 |
| 1.2–2.6 | 1.900 | 2.003 | 1.982 | 1.946 |
| 1.4–2.4 | 1.900 | 1.939 | 1.928 | 1.924 |
| 1.4–3.0 | 2.200 | 2.197 | 2.147 | 2.072 |
| 1.6–3.0 | 2.300 | 2.230 | 2.190 | 2.100 |
| **slope on the midpoint** | | **0.59** | **0.51** | **0.38** |

The spectral length on the same 8 images is **1.843 µm** and does not move at
all.

**None of this makes the chain a length instrument.** 0.38 is not 0. §19.5
stands unchanged: quote `patch_maps`, never the chain. What improved is the
chain's job — identifying myofibrils — and that is visible: on a striated field
the chains run across the striations in coherent near-parallel runs, where
before they scattered in every direction. Longest chain on the reference image
goes from 8 z-lines to 14, and the median from 2 to 4.

### 20.6 Smaller things

- `bandpass` zero-padded to the next power of two, putting a step edge at the
  image border whose broadband spectrum lands inside the annulus. Now mirrors.
  **A no-op on this data** — the CM stacks are 1024 × 1024, already a power of
  two — so no §19 number changes. It would have mattered on anything else.
- Raising the minimum object area toward the true z-disk size (18 px) was
  tried and is wrong: it only loses objects and links and pushes the chain
  length *away* from the spectral value. Left at 2 px.

### 20.8 The directional prominence needed its own null

`fibril_direction` keeps the argmax over the sarcomere band in 2-D instead of
averaging it radially. The maximum of a few hundred noisy ratios is much bigger
than their mean, so the statistic is on a completely different scale from
`dominant_period`'s — and it was first shipped gated at `PROM_MIN = 5.0`, which
was calibrated for the radial one.

300 synthetic draws at the background slope measured from real patches
(P ~ k^-2.6, from the fitted power law of 200 in-cell patches):

| statistic | median | p95 | p99 | max |
|---|---|---|---|---|
| radial (`dominant_period`) | 1.47 | 2.33 | 3.04 | 3.22 |
| **directional (`fibril_direction`)** | **11.24** | **18.60** | **20.52** | **23.96** |

*(The radial row is this null, not §19's — §19's 80-draw null gave 2.0 / 3.5 /
4.2 and its 5.0 threshold is conservative against either.)*

So `PROM_MIN` sat below the directional null's **median**. On real actinin it
passed **99.5%** of in-cell patches. `DIR_PROM_MIN = 26.0` sits above the null's
maximum and passes **14%**, which lines up with the 16% the radial estimator
passes on the same images. §20.5 is corrected accordingly.

The general lesson, and it is the §12 lesson again: a threshold belongs to a
statistic, not to a module. Reusing one across a changed estimator is how a
gate silently becomes a no-op.

### 20.9 Filtering — what discriminates a z-disk is context, not shape

Three candidates were measured on 8 CM images, against the collagen channel as
the negative control (§19.9's control, re-used).

**Separation.** Blobs holding more than one z-disk are split by watershed from
intensity peaks, the same shape as `segmentation._split_fused_cells`. The
surface has to be the **raw** channel: the bandpass annulus is band-limited to
the sarcomere spacing, so a bandpass blob has one peak by construction and
splitting on it is nearly a no-op (15 blobs split, against 27 on the raw). On
the raw actinin it splits 4–7% of blobs, worth **+10% objects and +10% links**,
with the collagen count unmoved. Cheap and free; on by default.

**Shape gates.** Area and length windows around the measured 6–8 × 3.5 px
z-disk. These do **not** work, for the same reason 85% of the objects are
round: the annulus makes everything the same size and shape, so a gate cuts
signal and noise alike.

| config | objects | links | median chain | collagen objects | collagen links |
|---|---|---|---|---|---|
| split only | 9003 | 3489 | 4 | 154 | 3 |
| + area ≥ 0.20 µm² | 7787 | 2827 | 4 | 128 | 3 |
| + area 0.20–1.6, len ≤ 2.0 µm | 7504 | 2473 | 4 | 125 | 3 |
| + area 0.30–1.6, len ≤ 2.0 µm | 6360 | 1940 | 4 | 95 | 0 |

13% of the objects and 19% of the links for no change in the negative control.
The gates are exposed as parameters on `zline_objects` and **default to off**;
they are there to be swept, not because a value is recommended.

**Reciprocal support — this is the filter that works.** Cao asks a one-sided
question, "does this z-line point at that one", and on a round object it cannot
be asked. Asked from both ends instead, and answered from the neighbourhood
when the object itself cannot: a link survives only if there is evidence of a
fibril axis through *each* end — the object's own orientation, the chain it is
already in, or another z-disk collinear on the far side within 30°.

| | objects | links | chains | median chain | in a chain of ≥3 |
|---|---|---|---|---|---|
| actinin, rules only | 8591 | 4713 | 2461 | 2 | 0.50 |
| **actinin, reciprocal** | 8591 | **3178** | **950** | **4** | 0.45 |
| collagen, rules only | 152 | 31 | 25 | 2 | 0.11 |
| **collagen, reciprocal** | 152 | **3** | **1** | 4 | **0.03** |

Collagen links fall 31 → 3 while actinin keeps two thirds of its links: the
collagen-to-actinin link ratio goes from 0.007 to **0.001**, a five-fold gain
in specificity that no shape gate produced. It also takes the gate-slope from
0.51 to 0.38 (§20.5), and it is what raises the median myofibril from 2 z-lines
to 4.

And on §20.4's own test — traced with **no** direction input, so the comparison
is not circular, then measured against the spectral fibril direction:

| | median angle off the fibril direction | within 30° |
|---|---|---|
| random baseline | 45.0° | 0.333 |
| Cao's rules alone | 36.2° | 0.421 |
| **+ reciprocal support** | **27.7°** | **0.538** |

That is the cleanest evidence here that the links are following real
myofibrils: the rule uses no orientation information from outside the object
set, and the links move most of the way from "barely better than chance"
towards the independently measured striation direction.

**The cost, stated plainly: the smallest myofibril it can seed is four
collinear z-disks** — both ends of a seed link need a disk beyond them. Three
sarcomeres, about 5.5 µm. A genuine run of three is discarded. That is the
price of not calling every pair of blobs a sarcomere apart a myofibril, and it
is `reciprocal=False` if the trade is ever wrong for a question.

`detect` now returns `traced`, marking which objects a myofibril claimed; the
Sarcomere tab colours the unclaimed ones red. On the reference image 53% are
claimed, and the residue sits where the actinin is visibly unstriated.

### 20.11 Why chains are short — measured, and what fixed it

"Median chain 4 z-lines" does not match what the images show: several fields
carry obvious long myofibrils. So the question was asked directly — for every
chain **end**, what is beyond it?

| what lies straight ahead of a chain end (within 35°) | share of 2142 ends |
|---|---|
| a z-disk **beyond the distance gate** (mostly 2.6–4.2 µm) | **0.36** |
| a z-disk inside the gate, but it already has two links | 0.28 |
| a z-disk inside the gate, free, but refused by a rule | 0.20 |
| nothing at all | 0.16 |

Of the refusals, 52% were the reciprocal test failing at the *far* end and 32%
were the direction map.

**What worked: gap bridging.** A single missed z-disk cuts a myofibril in two,
and Cao's endpoint pass cannot reach across it — at these defaults its 2.5 µm
is inside the 2.6 µm gate. A second pass spans up to `BRIDGE_K` local spacings,
but only where the gap is within 25% of a whole multiple of **the chain's own
median link length**, so it asserts "whole z-disks are missing here" rather
than "there is something nearby". Bridged links carry the chain's topology and
are excluded from the returned sarcomeres.

| | median | p90 | max | z-disks in chains ≥8 | gate-slope | link vs fibril dir | collagen links |
|---|---|---|---|---|---|---|---|
| no bridging | 4 | 7 | 23 | 0.19 | 0.43 | 26.8° / 0.542 | 3 |
| **+ bridging (k ≤ 3)** | 4 | **8** | 24 | **0.25** | **0.43** | **26.8° / 0.542** | **3** |

A free win: a quarter more of the traced z-disks land in chains of 8 or more,
and *every* quality measure is unchanged to three digits. 461 bridges over 8
images.

**What did not work, and is not in the code:**

- **Excusing the far end when the near end is chain-anchored.** The obvious fix
  for the 52%. It lengthened nothing (median 4, p90 7, max 22 vs 23) and made
  the links measurably worse: gate-slope 0.43 → **0.57**, link-vs-fibril
  agreement 26.8° → 28.6°. Rejected.
- **Mutual-best matching** for the 28% contention. Identical output.
- **Structure-tensor orientation from the raw image**, to give the round objects
  an orientation. At an object centroid it is at chance against the spectral
  fibril direction (median 44.6°, ideal 90°) — while the bandpass **skeleton**
  orientation, which the module already uses, sits at **77.2°, 80% beyond 60°**.
  So the skeleton orientation is good where it exists and the tensor is not a
  substitute. This is a second, object-level confirmation of §19.3.
- **An intensity-dip gate**: a link crossing sarcomeres should pass through the
  dark I-band, a link along a z-line should not. It separates in the right
  direction but far too weakly to gate on — dip 0.82 against 0.67, distributions
  heavily overlapped.

### 20.12 The real ceiling, and it is stage 1

The remaining limit is structural, and it is worth stating plainly because no
amount of tracer tuning will move it.

**The isotropic annulus imposes the sarcomere spacing in every direction,
including along a z-line.** A long z-line is chopped into blobs spaced ~1.84 µm
apart *along the band*, which is geometrically indistinguishable from a run of
z-disks spaced ~1.84 µm apart *across sarcomeres*. Distance and straightness
cannot tell them apart. Only orientation can — and after the annulus only
15–25% of objects have one (§20.1). This is why some chains visibly run along
the bright bands, and why the median chain length sits at 4 while a handful of
correct chains reach 20+.

The fix is a stage 1 that preserves elongation. A first measurement, on three
images: a Meijering ridge filter (σ = 1.0–2.0 px, matched to the 3.5 px z-disk
thickness) in place of the annulus drops the round fraction from 0.77–0.86 to
**0.61–0.73**. Real, but it is a different detector: it invalidates
`DEFAULT_THRESHOLD` and everything §19.9 calibrated, so it needs its own
threshold calibration and its own collagen/clover negative control before it
can replace anything. That is the next piece of work, not a tweak.

### 20.14 A crossing myofibril cut chains in two — fixed 2026-08-29

Reported from the Sarcomere tab: chains ending for no visible reason, with the
`direction` rule marking the break, and the break looking like it depended on
which chain got traced first.

It does, and the mechanism is that **`dir_map` is single-valued at 64-px patch
resolution**. Where two myofibrils cross, that patch's spectrum names whichever
one dominates. The other one's links then depart from it by more than `dir_tol`
and are refused as `'direction'` — so the subordinate myofibril simply ends at
the crossing, and which one is subordinate is a property of the spectrum, not
of the chain. The apparent order-dependence is that asymmetry.

Attributing every chain endpoint over 8 CM images to the rule that stopped it
(1202 ends):

| rule | ends | |
|---|---|---|
| `reciprocal` | 392 | 32.6% |
| `bend` | 357 | 29.7% |
| `degree` | 166 | 13.8% |
| **`direction`** | **149** | **12.4%** |
| no candidate at all | 93 | 7.7% |
| `orientation` | 45 | 3.7% |

Of those 149, **108 — 9.0% of all chain ends — were a link that continued its
chain straight** (bend > 135°) and was vetoed anyway. And in **59% of those the
chain's own axis already departed from that same `dir_map` value by more than
`dir_tol`**, 31% of them by more than 60°. The map was not describing the
fibril it was cutting.

**The fix** (`dir_yields`, default on): the direction map may veto a link at an
end only if it actually describes the chain at that end. If the existing arm at
either end departs from the same local fibril angle by more than `dir_tol`, the
map is following a different structure through that patch and is overruled.
Where it *does* describe the chain, a departing link is still refused — the
constraint is untouched wherever it means anything. This is the evidence
`support` already accepts (a chain continuing straight through an object),
given the same standing against the spectrum that it has against a round
object's missing orientation.

Note the scope this implies: `dir_yields` can only rescue a chain that already
exists, so a myofibril whose *seed* falls inside a dominated patch is still
lost. On real data that is the minority case — `dir_map` is finite at only ~19%
of link midpoints — which is why the measured gain is what it is.

Measured on the same 8 images, against the same tracer with `dir_yields=False`:

| | before | after |
|---|---|---|
| links | 2276 | **2382** |
| chains | 601 | **584** |
| median chain length | 4 | **5** |
| p90 chain length | 8 | 9 |
| z-disks in chains ≥ 8 | 0.123 | **0.155** |
| ends killed by `direction` on a straight continuation | 9.0% | **4.7%** |
| collagen control links (§20.9) | 2 | 2 |
| gate slope (§19.5) | 0.55 | 0.54 |

Chains go *down* while links go up: they merge rather than multiply, which is
the signature of joining broken pieces rather than of a loosened gate. The
negative control and the gate slope are unmoved, so nothing was bought with
specificity or with more circularity.
`tests/test_sarcomere_tracing.py::test_a_crossing_fibril_does_not_cut_a_chain_in_two`
pins it: six collinear z-disks whose second patch is dominated by a crossing
fibril trace as one chain of 6 with `dir_yields` and as 3 without.

This does **not** touch §20.12, which remains the ceiling.

### 20.15 Loosening `dir_tol` is the wrong lever — measured 2026-08-29

Follow-up to §20.14: z-disks still going unchained on the `direction` rule, with
the reasonable worry that simply widening `dir_tol` would let wrong links in.
Three hypotheses were tested and **two were refuted**, which is the useful part.

**Refuted 1 — "the vetoing patches are the unreliable ones."** For every
candidate pair whose midpoint has a finite `dir_map`, split by whether it was
refused as `direction`:

| | refused | accepted |
|---|---|---|
| directional prominence | med 34.9 (p25 30.5) | med 38.4 (p25 32.0) |
| 3×3 patch coherence | med **0.779** | med 0.551 |

The vetoing patches are *more* coherent and equally prominent. The map is not
noisy where it cuts — it is confidently describing a different real structure.
So a confidence-weighted tolerance would loosen the gate precisely where it is
most trustworthy. **Do not scale `dir_tol` by prominence or coherence.**

**Refuted 2 — "the crossing fibril is there as a second spectral mode."** Taking
the per-angle-bin excess over the 1/f fit instead of the argmax, and asking
whether a vetoed straight link matches any mode above `DIR_PROM_MIN`: 8.3% match
the dominant mode, **10.4% the second**, 79.2% **no mode at all**. Only 21% of
patches have ≥2 modes. A multi-modal direction map would address a fifth of the
cases at best. **Not worth the machinery.**

**Confirmed — the map is read at the wrong place.** `fibril_direction` strides by
half a patch, so a point lies inside up to four 64-px windows, but `local_dir`
consulted the single nearest patch *centre* — a median **12.8 px (2.31 µm)** from
the link, further than a whole sarcomere, and not necessarily a patch that
covers it at all. **16.1% of all `direction` rejections had a covering patch
that agreed within the existing `dir_tol`.** An angle measured over a window
describes that window; that was a sampling bug, not a tolerance that is too
tight.

`dir_cover` (default on) fixes it, and is deliberately **rescue-only**: where
the nearest centre is NaN the map still says nothing and Cao's rules apply
unchanged. Letting covering patches also *extend* the map into ground it had no
opinion about was tried and rejected — it cost 144 links and 52 chains for
nothing any control could see (2382 → 2238 links, chains 584 → 532, z-disks in
chains ≥8 0.155 → 0.143).

Rescue-only, on the 8 images, against §20.14's endpoint:

| | §20.14 | + `dir_cover` |
|---|---|---|
| links | 2382 | **2422** |
| chains | 584 | 587 |
| z-disks in chains ≥ 8 | 0.155 | **0.160** |
| collagen control links | 2 | 2 |
| gate slope | 0.54 | 0.54 |

**And on `dir_tol` itself.** The collagen control is pinned at 2 links and cannot
price a loosened gate, so this was run against **clover**, the control §19.9
says is *not* cleanly rejected and is therefore the sensitive one (6 images):

| | actinin links | clover links | ratio | z-disks in chains ≥8 |
|---|---|---|---|---|
| `dir_cover=False`, tol 30 | 1969 | 205 | 9.6 | 0.157 |
| `dir_cover=False`, tol 45 | 2014 | 206 | 9.8 | 0.164 |
| `dir_cover=False`, tol 60 | 2030 | 208 | 9.8 | 0.172 |
| `dir_cover=True`, tol 30 | 2005 | 205 | 9.8 | 0.163 |
| `dir_cover=True`, tol 45 | 2033 | 206 | 9.9 | 0.162 |
| `dir_cover=True`, tol 60 | 2047 | 208 | 9.8 | 0.168 |

So the worry is half right in an unexpected way: doubling `dir_tol` from 30° to
60° does **not** measurably let wrong links in — clover moves 205 → 208 and the
specificity ratio is flat — but it also buys almost nothing, **+3% links**. The
direction gate is not what discriminates here (the reciprocal test is, §20.9)
and it is not what is limiting chain length either. `DIR_TOL_DEG` stays at
Cao's 30°: there is no evidence for moving it in either direction, and leaving
it at the paper's value keeps one fewer free parameter.

**Where the chains actually end now**, after §20.14 and this (1174 endpoints):

| rule | ends | | vs §20.14 |
|---|---|---|---|
| `reciprocal` | 431 | 36.7% | ↑ |
| `bend` | 346 | 29.5% | — |
| `degree` | 183 | 15.6% | ↑ |
| no candidate in the gate | 97 | 8.3% | — |
| `direction` | **71** | **6.0%** | was 12.4% |
| `orientation` | 46 | 3.9% | — |

`direction` has gone from the fourth-largest cause to the fifth, and straight
continuations killed by it from 9.0% of all ends to **3.2%**. What remains is
`reciprocal` and `bend` — and §20.12, which is upstream of all of it.

### 20.13 Still open

D6 (§19.6) is untouched: none of this is evidence the z-line **mask** is
correct, only that the chains built on it are now built the way the paper says
and that they survive a negative control five times better. Clover specificity
(§19.9) is unchanged — collagen is rejected, the donor channel was never
re-tested against any of this. The chain's topological metrics — runs per cell,
chain length, straightness — still have no D5-style sweep and are still not in
`METRIC_REGISTRY`. The four-z-disk floor is a hard-edged definition that has
had no sensitivity analysis of its own, and neither has `dir_yields`' asymmetry
(§20.14): a myofibril seeded inside a patch another fibril dominates is still
lost, and nothing has measured how many those are. And §20.12 is the largest open item on
this method: until stage 1 preserves z-line elongation, a chain running along a
z-line and a chain crossing sarcomeres are the same object to this tracer.

---

## 21. An iterative tracer, and what the controls did to it — 2026-08-31

§20 rebuilt stage 2 against Cao's flowchart and left it working but capped:
median chain length 4, p90 8, and — §20.12 — no way to tell a chain running
*along* a z-line from one crossing sarcomeres. This section adds a second
tracer, `napari_pipeline/myofibril.py`, and a tab to drive it, and then runs
§19.9 / §20.9's instrument at it.

**The headline is a split result and the negative half is the more important
one.** Growth driven by a chain's own geometry is a modest real gain. The
lower detection threshold inside a predicted window — the mechanism the design
was actually built around — **lengthens the clover negative control exactly as
much as it lengthens actinin** and is off by default because of it.

### 21.1 What the new tracer does differently

Three properties of `sarcomere.trace` motivated it, each measured in §20:

1. **Its gates are flat across sweeps.** A twelve-disk dead-straight chain
   searches under the same isotropic `[1.2, 2.6] µm` annulus, the same
   `DIR_TOL_DEG` and the same `DEFAULT_THRESHOLD` as an isolated pair.
   Evidence a chain has earned buys it nothing.
2. **`deg[i] >= 2` is irreversible and the sweep is greedy largest-first.**
   §20.11 measured 28% of chain ends as `'contended'` — cleared every rule,
   lost to a better partner, no undo.
3. **Everything is a per-link binary.** No chain-level score exists, so a
   two-disk coincidence and a fifteen-disk myofibril are the same kind of
   object to the code.

`trace_iterative` answers them with four phases looped to a fixed point:
**seed** (`sarcomere.trace` unchanged, keeping chains of ≥ 4 that clear a
score), **grow** (predict `P_end + k · step · u` from the chain's own TLS axis
and own median spacing, search an anisotropic window), **contend** (a grower
beating the owner by a margin takes a disputed disk; the owner splits and its
fragments survive), **prune** (drop chains below a score; their disks return
free). A per-disk cap on how often a disk changes hands is what guarantees
termination, together with a repeated-state check that catches prune and seed
trading the same chain back and forth.

Seeding deliberately **reuses the audited reciprocal-support test** rather
than inventing a new rule: §20.9 measured it as the thing that discriminates
(collagen links 31 → 3 while actinin keeps two thirds), so its four-collinear-
disk floor is inherited on purpose.

The chain score is `Σ wᵢ·termᵢ / Σ wᵢ` over six terms — length, straightness,
spacing regularity, agreement with `dir_map`, stage-1 response, and
perpendicularity to `resp_ang`. A term whose input is missing drops out of
**both** sums rather than scoring zero: withholding an input must not condemn
a chain. Every term is a column in the GUI table, so the score is never a
single unexplained number.

### 21.2 One bug worth recording: a bridge is not an irregular spacing

Found by the synthetic crossing test before any real data was involved. A
`k > 1` growth link spans whole missing z-disks, and charging its full length
to the spacing statistic is wrong twice: it inflates the median step, which
aims the next prediction too far, and it inflates the CV, which is the score
term that then condemns the chain **for having successfully crossed a gap**.
Concretely, a three-disk fragment could take a disk back off a seven-disk
chain. `_Chain.steps` now divides a bridged link by its recovered span.

### 21.3 The controls — `docs/snippets/myofibril_iterative/run_controls.py`

Eight CM images, two per mouse, one absolute threshold (`DEFAULT_THRESHOLD`,
the value §19.9 calibrated on CM actinin) applied unchanged to all three
channels. Collagen is here for continuity with §20.9 but is pinned at zero
links either way and cannot price anything. **Clover is the control that can**
— §19.9 found it is *not* cleanly rejected.

**With local re-detection on (the design's own mechanism):**

| | actinin | clover | ratio |
|---|---|---|---|
| links, `trace` | 4331 | 1195 | 3.6 |
| links, `trace_iterative` | 9518 | 2741 | **3.5** |
| median chain length | 4.0 → **11.0** | 4.0 → **11.2** | |
| z-disks in chains ≥ 8 | 0.276 → **0.884** | 0.029 → **0.883** | |
| objects created by re-detection | 5332 (+63%) | 1627 (+34%) | |

The stated pass condition — chain length up, link ratio unmoved — **passes**,
and it is the wrong question. The ratio holds at 3.6 → 3.5 only because both
sides scale by the same factor, which is precisely what a ratio cannot see.
By every statistic that is not a ratio, **the negative control becomes
indistinguishable from the positive**: clover goes from 3% of its z-disks in
chains of 8+ to 88%, against actinin's 88%.

`fibril_agreement.py` says the same thing from a direction the tracing never
saw. Trace with `dir_map=None`, then measure the median angle between the
links made and the independently measured spectral fibril direction (§20.4's
non-circular test; chance is 45.0°, Cao's rules 36.2°, + reciprocal 27.7°):

| tracer | links scored | median angle |
|---|---|---|
| `trace` | 533 | **32.3°** |
| `trace_iterative`, re-detection **on** | 1072 | **36.1°** |
| `trace_iterative`, re-detection **off** | 507 | **32.0°** |

The links got **worse**, back towards the chance line, while there were twice
as many of them — and with re-detection off the number is held exactly
(32.3° → 32.0°). So the degradation is not a property of growth, contention or
the score. It belongs to that one mechanism, and only to it.

**With local re-detection off**, same eight images:

| | actinin | clover | ratio |
|---|---|---|---|
| links, `trace` | 4331 | 1195 | 3.6 |
| links, `trace_iterative` | 4022 | 1043 | **3.9** |
| chains | 1046 → 795 | 358 → 237 | |
| median chain length | 4.0 → **5.0** | 4.0 → 5.0 | |
| z-disks in chains ≥ 8 | 0.276 → **0.336** | 0.029 → **0.094** | |

This is an honest, modest gain. **Fewer** links and fewer chains for a longer
median: the growth and contention phases are consolidating fragments rather
than adding material, which is what §20.11's 28%-contended finding predicted
would be available. The specificity ratio improves slightly, 3.6 → 3.9.

It is not unambiguous. Clover's z-disks-in-chains-≥8 rises by a factor of 3.2
against actinin's 1.2, off a much smaller base. The absolute separation is
still wide (0.336 against 0.094) but the *relative* movement favours the
control, and that has not been explained.

**So `grow_redetect` defaults to `False`.** The capability is kept, and the
slider carries the numbers above, because the mechanism is worth being able to
see and the result is worth being able to reproduce. This is §19.9's finding
arriving from the other side: a threshold that adapts to its input passes
structure wherever there is any, and the window being small and conditioned on
evidence the chain had already earned **did not save it**.

### 21.4 §19.5's circularity is not improved

`gate_sweep.py`, five gates, four images, chain-derived sarcomere length
regressed on the midpoint of the distance gate:

| tracer | slope |
|---|---|
| `trace` | +0.450 |
| `trace_iterative`, re-detection **on** | +0.458 |
| `trace_iterative`, re-detection **off** (the default) | +0.440 |

The hypothesis was that predicting from a chain's own median spacing rather
than from the gate would loosen the dependence. It did not — 0.450 → 0.440 is
nothing. On reflection that is not surprising: the chain's own spacing is
*initialised* from a seed the gate produced, so growth inherits the gate's
midpoint rather than escaping it. Nothing short of seeding differently can
move this. **§19.5 stands unchanged — quote `patch_maps`, never a chain
length.**

### 21.5 `resp_ang` — still unmeasured, still weight zero

`sarcomere.stage1` has returned a per-pixel ridge orientation since §20.12 and
nothing has ever consumed it. It bears directly on §20.12's open problem:
`dir_map` is single-valued per 64-px patch and cannot separate a chain running
*along* a z-line from one crossing sarcomeres, while `resp_ang` is per-pixel
and measures the z-line's own long axis. It is **not** the structure tensor
§20.11 rejected at chance; it is a different estimator.

The `perp` score term is built on it and ships at **weight 0**. The first run
compared it against the annulus rows, which is confounded: `perp` needs a
per-pixel angle, the annulus has none, so raising the weight forces the hybrid
filter *and* a different threshold. Run at **matched stage 1** — hybrid,
re-detection off, eight images — so that the only difference is the weight:

| | actinin z-disks in chains ≥ 8 | clover | actinin:clover links |
|---|---|---|---|
| `perp` weight 0 | 0.271 → **0.353** | 0.051 → 0.120 | 3.6 → 3.7 |
| `perp` weight 1.0 | 0.271 → **0.336** | 0.051 → 0.120 | 3.6 → 3.7 |

**It does nothing.** The negative control is identical to three decimal places
and the specificity ratio does not move; the only effect is to cost the
positive channel a little (0.353 → 0.336). So the term is measured, and the
answer is that this estimator does not separate what §20.12 needs separated —
at least not as a chain-averaged score term, which may be the wrong way to ask
it. **The weight stays at zero**, and the tab's slider carries this result.

### 21.6 The tab

`napari_pipeline/ui/myofibril_tab.py`, registered as **Myofibrils**. Read-only
and exploratory, like the Sarcomere tab: it reads a `*_segmented.tiff` and
writes nothing.

The design brief was no black boxes, and the layout is what that means: every
parameter is a named slider with a caption saying what moving it costs; every
intermediate is a layer, `resp_ang` included; the chain table carries every
score term separately; and the iteration timeline scrubs the recorded history
and **recomputes nothing**, so what is on screen is what the tracer did rather
than a re-run that might land elsewhere.

The layer that earns its place is stage **S5**: **every** search window is
drawn as a rectangle oriented to the chain axis, at the size it was searched
over, coloured by the reason the tracer gave up there — `no_candidate`,
`across`, `along`, `bend`, `direction`, `claimed`, `contend_lost`. The
layer-list checkboxes are the filter. This is the first thing in the codebase
that answers "why did this chain stop *here*" for a specific chain end rather
than in aggregate.

The five napari layer helpers the two tabs share (`set_data`, `ensure_image`,
`ensure_points`, `ensure_paths`, `ensure_labels`, `ensure_vectors`,
`edge_colors`) moved out of `SarcomereTab` into `ui/layers.py` rather than
being copied; `tests/test_sarcomere_layers.py` passes unedited across the
move, which is what says the delegation is behaviour-identical. Widening a
bare RGBA tuple now happens for Points as well as Shapes — the real-napari
test in `tests/test_myofibril_layers.py` caught that on the first run, which
is the third time that particular napari behaviour has bitten.

### 21.6b The crash the second tab caused, and the one it hid

Reported immediately on using the Myofibrils tab and then switching to
Sarcomere to compare: the §20-era access violation, back.

```
OSError: exception: access violation reading 0x000000000000001C
  ... vispy/gloo/glir.py in GlirProgram.draw -> gl.glDrawArrays
```

**Cause: a loop that visited the arriving tab before the leaving one.** Both
tabs own about twenty overlay layers and both drop them on the way out, so
switching *between* them is a teardown and a build at the same moment — and
`_on_tab_changed` iterated `((sarc_idx, tab_sarc), (myo_idx, tab_myo))`, so
going Myofibrils → Sarcomere called `on_shown` first and `on_hidden` second.
Twenty layers built and twenty-five destroyed, in that order, inside one Qt
callback. This is the same failure `ui/layers.py`'s update-in-place helpers
exist to prevent, one level up: they stopped a *single* tab rebuilding its own
scenegraph on re-run, and nothing stopped *two* tabs rebuilding each other's
on a tab change.

The hand-off now lives in `ui/overlay_tabs.py` and enforces two rules, because
ordering alone is not sufficient — what crashes is a paint landing on visuals
freed earlier in the same callback:

1. the tab being left tears down **before** the arriving tab builds;
2. the two are each deferred to **a turn of their own**, so Qt paints a
   consistent scene between them.

A deferred build re-checks that its tab is still current, so flicking through
the tabs cannot leak layers into another tab's panel.
`tests/test_overlay_tabs.py` pins both rules without Qt, including the
invariant stated directly: no tab is ever shown and hidden in the same turn.

**And a second defect found while looking at it.** The "Released links" layer
was drawing `P[[o, o]]` — the disputed disk against itself — because `Step`
recorded only which disk changed hands, not which link was cut. A zero-length
path is degenerate geometry for a Shapes layer as well as showing nothing.
`released` now carries `(chain, obj, neighbour, to_chain)`, one entry per
**link broken** rather than per disk: an interior disk splits its chain and so
breaks two.

### 21.8 `fibril_direction` cannot tell a striation from a packing lattice

Reported from the GUI, with coordinates: on `20240403_1819_1819_2_CM_CS1`
around `[534 545]` three or four myofibrils run up-down, and the tracer draws
chains left-right across them. Chased at that spot rather than in aggregate.

The chain is real and `dir_map` **endorses** it:

```
n=10  centre=(534.5, 469.4)  axis= 26.6 left-right  dir_map= 16.7  |axis-dir|=  9.9
```

The map is not failing to veto the chain; it agrees with it to within 10°. Over
that whole region the map reads a median 22.6° — near-horizontal — while the
myofibrils there run up-down.

**Why.** Where several myofibrils run in parallel, their *lateral* spacing
also lands in the 1.4–2.4 µm band `fibril_direction` searches. The patch
spectrum then carries two peaks tens of degrees apart — the striation *along*
the fibrils and the packing *across* them — and the function takes a bare
argmax, returning whichever is larger with no indication the question was
close. The top peaks of three patches in that region:

| patch | argmax | strongest rival ≥45° away |
|---|---|---|
| (534,545) | 24.6 @ **85°**, λ 1.91 µm | 24.4 @ **17°**, λ 2.21 µm |
| (500,500) | 19.0 @ **27°**, λ 2.06 µm | 18.3 @ **85°**, λ 2.09 µm |
| (466,476) | 55.0 @ 23°, λ 1.77 µm | 8.8 @ 80°, λ 1.89 µm |

At (534,545) the spectrum is **right** — 85° is up-down, at the sarcomere
length — and loses to a horizontal rival by 1%. At (500,500) 4% of prominence
decides a 58° question. Over the image, of 115 in-cell patches carrying two
in-band peaks at least 45° apart, **18% had the two within 15% of each other.**

Worse at (534,545): the correct peak's prominence is 24.6, **below
`DIR_PROM_MIN` = 26.0**, so the map reports nothing and the tracer runs
unconstrained. The gate calibrated against a 1/f null in §20.8 is discarding
the right answer here.

**The fix, and it is not the obvious one.** The z-disks are elongated *across*
the fibril, so the fibril axis is the local ridge angle plus 90° — and a
Hessian eigenvector per pixel is an independent measurement from a patch
spectrum, so using one to choose between two peaks of the other is not
circular. On those 115 patches the ridge angle sits a median **14.6°** from
the argmax and **56.8°** from its rival: it corroborates the spectrum 77% of
the time and overrules it in the 23% where the spectrum was contested.

Note how much stronger this is than §21.5's use of the same signal. Scoring a
whole chain by `resp_ang` measured at AUC 0.669 and was rejected; *choosing
between two stated hypotheses 45° apart* is a far easier question, and the
same signal answers it cleanly. **A weak classifier can be a good
tie-breaker.**

`fibril_direction` gains `resp_ang` / `resp` parameters, defaulting to
``None``, so the audited path is **bit-identical** unless they are passed.

### 21.9 Noise at the ends, measured

The second half of the same report. Growth had no response floor at all, so a
chain could be extended onto anything the geometry allowed. Measured on CM
actinin, comparing the stage-1 response at a chain's end object with the
median over its interior: **23% of ends sit below 0.7× and 5% below 0.5×** —
identically for `trace` (0.226 / 0.044) and `trace_iterative` (0.231 / 0.054).

`grow_resp_frac` (default 0.5) is a **relative** floor on purpose: an absolute
one is the global threshold again, and a dim myofibril is still a myofibril,
while a chain end much weaker than the rest of itself is not.

### 21.10 Both symptoms are *seeded*, not grown — and what actually fixes them

The two fixes above were then measured at the chain level, and **neither moved
anything**:

| | perpendicular share | ends < 0.7× |
|---|---|---|
| baseline | 27.7% | 0.231 |
| + §21.8 tie-break | 28.2% | 0.233 |
| + §21.9 response floor | 28.2% | 0.228 |

The reason is the same for both, and it was in §21.3's data all along:
**growth accepts only 0.6% of the windows it opens** (51 accepted of 8120 on a
representative image), so the output is dominated by what `sarcomere.trace`
seeded. Seed chains are 31.6% perpendicular and final chains 28.9% — the
tracer inherits the problem and neither causes nor cures it. A growth-side
floor cannot reach a seed-side end, and a `dir_map` fix cannot reach the
**67% of chains for which `dir_map` has no opinion at all.**

So the fix is not in stage 2, exactly as §20.12 said: *"Tracer tuning will not
move it; a stage 1 that preserves elongation (a ridge filter rather than an
annulus) is the next real step."* Tested, 4 CM images, chains judged against
the same tie-broken direction map in every row:

| stage 1 | objects | round | **perpendicular share** | aligned chains |
|---|---|---|---|---|
| annulus | 4684 | 82.1% | **28.2%** | 84 |
| ridge | 3988 | 61.4% | 20.9% | 68 |
| **hybrid** | 4739 | 72.1% | **18.9%** | 86 |

**The hybrid cuts cross-fibril chains by a third at the same object yield and
the same number of aligned chains.** The ridge alone does nearly as well but
loses 15% of the objects and a fifth of the correct chains, because it has no
periodicity gate. §20.9's specificity is not paid for it either: the hybrid
run in §21.5's table gives an actinin:clover ratio of 3.6 → 3.7 against the
annulus's 3.6 → 3.9, and a *better* z-disks-in-chains-≥8 (0.353 against
0.336).

**The Myofibrils tab therefore defaults to the hybrid filter**, the one place
it departs from the Sarcomere tab — which keeps the annulus, because §19 and
§20 are measured on it and `DEFAULT_THRESHOLD` is the number §19.9 calibrated
for it.

Caveats, stated plainly. This is 4 images and one reported region; the effect
is large and was predicted in advance by §20.12, which is why it is acted on,
but it is not a calibration. `RIDGE_DEFAULT_THRESHOLD` remains "a declared
operating point, not an optimum" — it was chosen to pass the same fraction of
pixels the annulus passes, and nothing has optimised it. And 18.9% is not 0:
**roughly one chain in five that the spectrum can judge still runs across the
fibrils rather than along them**, and the two thirds it cannot judge are
unmeasured.

### 21.12 `dir_yields` disarms itself exactly where a chain is wrong

§21.10 concluded that the hybrid filter was the fix and recommended switching
to it. **The reporter was already using the hybrid filter.** So the
recommendation was moot, and the spot diagnosis in §21.8 — run on the annulus
— was not describing the configuration in use. Redone under the hybrid, a
second mechanism appears, and it is the larger one.

`sarcomere.trace`'s ``dir_yields`` (§20.14) lets the spectral direction map be
**overruled** at an end whose chain disagrees with it:

```python
def disowned(a, b, fibril):
    ax = arm_axis(a, b)
    return np.isfinite(ax) and _axis_diff(ax, fibril) > dir_tol
```

§20.14 introduced this for a good reason and measured its benefit: where two
myofibrils cross, the patch spectrum names whichever dominates and the other's
links are refused, so the chain ends at the crossing — 9% of all chain ends.

But the condition it overrules on is *"the chain disagrees with the map"*, and
that is also the signature of **a chain running the wrong way**. A chain
crossing a bundle of parallel myofibrils disagrees with the local direction by
~70° at every step, so at every step it disarms the one rule that would stop
it. **The more wrong a chain is, the more readily the map yields to it.**
§20.14 measured what `dir_yields` recovers; nothing measured what it lets in,
because there was no instrument for cross-fibril chains until §21.10 built one.

Four CM images, hybrid stage 1, chains judged against the tie-broken map:

| configuration | chains | aligned | perpendicular | cross-fibril share |
|---|---|---|---|---|
| as shipped | 443 | 84 | 20 | **19.2%** |
| + §21.8 tie-break | 442 | 86 | 20 | 18.9% |
| + `dir_yields=False` at seed | 444 | 92 | 7 | **7.1%** |
| **+ both** | 443 | **97** | 5 | **4.9%** |

Cross-fibril chains fall by a factor of four, and the **aligned chains rise,
84 → 97** — this is not merely deleting chains, it is freeing z-disks from
bogus ones so the right chains can claim them. The cost is 2.6% of the links
(2211 → 2154) and z-disks in chains ≥ 8 from 0.355 to 0.336.

Note that the tie-break, worth 0.3 points on its own, is worth 2.2 more once
`dir_yields` is off. That is the expected interaction: with the map able to
veto again, whether the map is *correct* starts to matter.

**And the negative control does not pay for it.** §19.9/§20.9's instrument,
8 images, hybrid stage 1, the configuration actually in use:

| | actinin links | clover links | ratio | actinin ≥8 | clover ≥8 |
|---|---|---|---|---|---|
| as shipped | 4053 | 1092 | **3.71** | 0.348 | 0.120 |
| tie-break + `dir_yields=False` | 3962 | 1070 | **3.70** | **0.360** | 0.125 |

Collagen is at 0 links either way. The specificity ratio is unmoved (3.71 →
3.70) and the positive channel's z-disks-in-chains-≥8 *improves* (0.348 →
0.360) despite 2% fewer links — the links it drops are worse than the ones it
keeps. Clover's own statistic rises proportionally with actinin's rather than
faster, which is the pattern §21.3 says to check for.

`myofibril.SEED_DIR_YIELDS` is therefore **False**, against
`sarcomere.trace`'s own default of True, which is **unchanged** — §20.14's
measurement stands for the tracer it was made on, and `seed_kw` overrides
either way.

This does not resolve §20.14's original problem: a real myofibril crossing a
patch another fibril dominates is again cut in two, which is what the 2.6% of
lost links are. Doing better needs a direction map that can hold two modes per
patch, which §20.11 costed and rejected — on a measurement made before there
was any way to see what the single-mode map was costing on the other side.

### 21.14 Masking order, and a falsified prediction about bleed-through

Two questions asked of the Myofibrils tab that it could not answer, because it
had no control for the second one at all — an omission against the Sarcomere
tab, now fixed.

**Masking before the filter — the stated reason is right, and here is the
size of it.** `zline_mask` filters the whole frame and ANDs the cell mask in
at *threshold* time. The reason given is that masking first puts a step edge
at the cell boundary, whose spectrum is broadband and lands inside the
annulus — the same argument that makes `bandpass` mirror-pad rather than
zero-pad. Never measured until now. The diagnostic is not the object count, it
is the distance from each object to the mask edge:

| filter | mask applied | objects | **within 5 px of the boundary** | chains |
|---|---|---|---|---|
| annulus | at threshold | 4684 | **3.1%** | 587 |
| annulus | before, mean fill | 4756 | 3.0% | 599 |
| annulus | before, zeroed | 4803 | **6.3%** | 615 |
| hybrid | at threshold | 4739 | **3.4%** | 610 |
| hybrid | before, mean fill | 4797 | 3.1% | 641 |
| hybrid | before, zeroed | 4870 | **6.6%** | 644 |

Zeroing before the filter **doubles the boundary population** on all three
filters — the edge-artifact signature exactly, and it is an artifact of the
analysis rather than a feature of the specimen. Filling with the in-cell mean
instead avoids it, because the step is then as small as it can be made without
inpainting; it still shifts the object count ~1.5%, via the contrast stretch
(see below). Scale, honestly: the total inflation is 2.5–3.1%, concentrated at
the rim. Real, in the predicted direction, and not a catastrophe.

**Collagen bleed-through — the prediction on record is wrong in both halves.**
`sarcomere_tab` carried this, untested, and it became load-bearing the moment
§21.10 made the hybrid the default:

> subtracting it changes the *annulus* result by essentially nothing, because
> the annulus discards everything coarser than 2.6 µm and bleed-through is a
> smooth low-frequency background. **It should matter for the ridge, which is
> not band-limited.**

At each method's own threshold:

| filter | suppression | links | vs none |
|---|---|---|---|
| annulus | 2-D alpha (α = 0.129) | 2595 | **+4.8%** |
| ridge | 2-D alpha | 2004 | **+5.3%** |
| hybrid | 2-D alpha | 2598 | +3.7% |
| annulus | collagen-guided | 2484 | +0.4% |
| ridge | collagen-guided | 1898 | −0.3% |
| hybrid | collagen-guided | 2534 | +1.1% |

The annulus is **not** immune — it moves as much as the ridge. And the split
is not between filters at all, it is between *methods*: the one that changes
the image histogram moves the result and the one that does not, does not.

Which is the tell. `_stretch` maps [p0.3, p99.7] → [0,1] **over the whole
frame**, so anything that shifts the histogram rescales what a fixed threshold
means. `clip(img − α·collagen, 0, None)` lowers p99.7 by 1.7–3.3%, dropping
the threshold from 3565 to 3446 raw counts on one image — and the object count
rose 2.9%, tracking it. `_collagen_guided_suppress` touches only high-collagen
/ low-actinin pixels, leaves p99.7 **identical**, and changes nothing.

Settled by the codebase's own idiom — *compare at matched output, never at
each method's own number*, the rule that set `RIDGE_DEFAULT_THRESHOLD`. Each
variant re-thresholded to pass the same 7.21% of in-cell pixels:

| filter | suppression | tuned thr | objects | links | vs none |
|---|---|---|---|---|---|
| annulus | none | 0.1278 | 4466 | 2290 | — |
| annulus | 2-D alpha | 0.1302 | 4473 | 2280 | **−0.4%** |
| annulus | collagen-guided | 0.1282 | 4475 | 2270 | **−0.9%** |
| hybrid | none | 0.1093 | 4101 | 2014 | — |
| hybrid | 2-D alpha | 0.1115 | 4097 | 2011 | **−0.1%** |
| hybrid | collagen-guided | 0.1095 | 4103 | 2013 | **−0.0%** |

**Collagen bleed-through does not affect z-line detection, by either filter.**
The whole apparent effect was the contrast stretch. Not because the annulus is
band-limited — that explanation is dead — but because neither filter keys on
what bleed-through contributes, and the stretch normalises away the amplitude
change it makes.

The suppression control is now on the Myofibrils tab as well, reusing
`projection`'s functions rather than a second implementation, and reporting
the fitted alpha. It is kept, at "None", because the bleed-through is real and
a reader will reasonably ask; the control is how they see for themselves.

**The general lesson, which has now cost three separate findings in §21:** a
threshold expressed in stretched units is only as stable as the histogram the
stretch is computed from. Any preprocessing that shifts the frame's
percentiles silently re-tunes every downstream gate. Compare at matched
output.

### 21.15 Still open

* **§20.12 is now partly addressed and still the ceiling.** §21.10 measured
  the hybrid filter at 18.9% cross-fibril chains against the annulus's 28.2%,
  which is the first thing to move that number — but one chain in five still
  runs the wrong way, and the two thirds of chains `dir_map` cannot judge are
  unmeasured. The hybrid's threshold has never been calibrated the way §19.9
  calibrated the annulus's, and doing that properly would mean re-running
  §19.9's negative controls against it.
* **A seed-side filter for cross-fibril chains.** §21.12 got the share to
  4.9% by letting the map veto again, but that only reaches the third of
  chains `dir_map` can judge. The other two thirds are unmeasured, and a
  signal that works where the map is silent is still missing — `resp_ang`
  alone is too weak for it (AUC 0.669, §21.5).
* **The contrast stretch is computed over the whole frame, not the mask.**
  §21.14 shows this is what made bleed-through suppression *look* like a 5%
  gain. Nothing has asked whether computing `_stretch` inside the cell mask
  would be better — it would make the threshold independent of how much
  background is in frame, which varies between images, but it would also
  invalidate `DEFAULT_THRESHOLD` and every §19.9 number.
* **A two-mode direction map.** §21.12's cost is §20.14's problem returning:
  a real myofibril crossing a dominated patch is cut in two again. §20.11
  costed a multi-modal map and rejected it, but that was measured before
  anything could see what the single-mode map was costing on the other side.
  Worth re-costing.
* **Why clover's chain-length statistics rise proportionally faster than
  actinin's**, even with re-detection off. The absolute separation is wide and
  the relative movement is not; nothing here explains that.
* **`perp` at matched stage 1** — §21.5. One run, not yet made the basis of
  the recommendation.
* **Chain merging.** Two chains growing into each other contend for a disk;
  they never merge. Whether that costs anything is unmeasured.
* **A myofibril whose *seed* falls in a patch another fibril dominates** is
  still lost (§20.14's open case), and seeding is unchanged here.
* None of this is in `batch.py` or `METRIC_REGISTRY`, and at 4 CM mice a
  genotype contrast is unpowered regardless.


---

## 22. O1 diagnosed — the ECM class is untrained in the faint band — 2026-08-31

Prompted by a question about correlating vinculin adhesions with the ECM.
`cells.csv` reports a median per-cell `ecm_coverage` of **0.025**, with a lower
quartile of 0.0007: half the cells register essentially no matrix beneath
them, in a CDM experiment where every cell was plated onto matrix.

**First, a false alarm, recorded because the mistake is easy to repeat.** That
0.025 was initially compared against a *pooled, area-weighted* ECM fraction
over in-cell pixels (0.13-0.22) and reported as a ~10x discrepancy. It is not:
recomputing `ecm_coverage` per cell instance from the shipped stacks
reproduces the CSV to four decimals (0.0251, IQR 0.0007-0.1272, n=222 both
ways). A median over 222 cell instances and an area-weighted fraction over
pixels are different statistics, and this distribution is severely skewed
(median 0.025, mean 0.116). **All 30 registry metrics are present in the
shipped CSVs**; what `batch_params.json` lacks is only the provenance stamp
(`git_sha`, `classifier_version`, `classifier_sha256`), because that run
predates §14. The CSVs are not stale in content.

**Second, the framing "the ECM mask fails under cells" was wrong**, and the
code says why: `ECM — collagen features (56)`. The ECM class is an independent
binary RF that sees **only the collagen channel** and has no knowledge of where
cells are. It cannot "fail under cells"; it can only respond to collagen
features.

So the question is whether less ECM is predicted under cells because the
collagen signal is weaker there, or because the classifier does not fire on
collagen it would recognise elsewhere. Conditioning on collagen intensity
separates them. Over all 41 CM images, per-image 1-99 percentile normalised:

* **the collagen signal is not weaker under cells** — median 0.029 inside
  against 0.023 outside, marginally *higher* inside;

| collagen bin | P(ECM) inside cells | P(ECM) outside |
|---|---|---|
| 0.0-0.1 | **0.018** | **0.069** |
| 0.1-0.2 | **0.350** | **0.688** |
| 0.2-0.3 | 0.821 | 0.905 |
| 0.3-0.4 | 0.963 | 0.979 |
| >= 0.4 | 0.99-1.00 | 1.00 |

**Above ~0.3 the two curves agree — there is no inside/outside bias where the
signal is unambiguous.** The entire gap sits in the faint band, and that is
where the area is: **9.6M of ~11.3M in-cell pixels fall in the bottom bin.**

**Third, the cause, from the annotations the model carries.** Collagen
intensity at the ECM *positive* examples, three annotated volumes:

| volume | p5 | median | p95 | positives in the faint band (<0.2) |
|---|---|---|---|---|
| 1 | 0.347 | 0.624 | 0.972 | **0.4%** |
| 2 | 0.186 | 0.457 | 1.000 | **6.0%** |
| 3 | 0.305 | 0.540 | 0.821 | **1.1%** |

ECM *negatives* sit at median collagen 0.008-0.017 — empty background. So the
training set is **bright collagen against near-zero background, with the faint
band 0.1-0.3 almost entirely unlabelled.** The classifier was never taught
what to do there; its behaviour in that regime is extrapolation from the
texture features, which have up to ~20 um of spatial support and therefore see
a genuinely different neighbourhood under a cell than in open matrix.

That is the whole effect. **O1 is not a mask that fails under cells; it is a
class that is untrained in the intensity band where most of the under-cell
area lives.** The annotator did paint some ECM under cells (5.2%, 11.5%, 6.9%
of ECM positives are also cell-positive), so the gap is in *intensity*
coverage, not in *location* coverage.

**The fix is a targeted annotation session, not a re-architecture.** Paint ECM
positives *and* negatives in the faint band, particularly under cells, and
retrain. It is falsifiable: after retraining, re-run the P(ECM | collagen)
table above and the inside/outside gap in the bottom two bins should close. If
it does not, the texture features genuinely cannot separate faint matrix from
faint background and the problem is a feature problem.

**Not** more dimensions. Every adhesion-ECM metric is a local co-localisation
on co-registered 2-D projections; a 3-D port would cost ~56 GB, a forced
retrain, 3-D annotation, and would make 7 of 30 metrics incomparable with this
entire audit, for no gain on this question. The CM stacks are also truncated
in z (8/8 checked do not return to baseline at either end, 24-54% of peak at
the bottom slice), so 3-D morphometry would be computed on clipped objects
with an image-dependent bias.


---

## 23. Adhesions against sarcomeres — reconnaissance, and a z-range limit — 2026-08-31

Asked whether individual vinculin adhesions can be correlated with sarcomeres
and myofibrils. Recorded here rather than in a snippet README because
`docs/snippets/*/` is untracked by design and this is the reasoning, not the
output. Scripts: `docs/snippets/adhesion_sarcomere/`.

### 23.1 The question is well-posed and the length scale already matches

Samarel, *Am J Physiol Heart Circ Physiol* **289**:H2291 (2005): a
**costamere** is a vinculin-containing rib-like band encircling the myocyte
perpendicular to its long axis, and costameres **flank the Z lines**. Danowski
et al. measured the substrate wrinkles they produce at **1.8-2.0 um apart,
coinciding with the alpha-actinin-containing Z discs** — against this
dataset's independently measured **1.84 um** (§19.2). Samarel's own caveat
matters too: in *cultured* myocytes adhesions first remodel into conventional
focal adhesions, and only cells that retain contractile activity reassemble
them "in register with overlying Z discs", so both populations coexist.

Everything needed is already co-registered in one file — actinin (3), cell
labels (4), force (5), adhesion labels (6) — so there is no cross-modality
registration step, normally the hard part.

### 23.2 The segmented adhesions are peripheral, and a naive null lies about it

The adhesion class is segmented from **clover alone** (`pixel_classifier`:
"Adhesion — clover/donor features (56) — clover is mandatory, no fallback"),
so "adhesions" and "the vinculin channel" are the same information.

Adhesions sit a median **~1 um** from the cell edge; detected z-lines sit
**5-12 um** inside. Against a *uniform* in-cell null that reads as adhesions
avoiding z-lines by 1.44x. Against an **edge-matched** null — each null point
drawn from in-cell pixels whose distance to the boundary matches that
adhesion's — the effect **disappears entirely, ratio 0.98**.

**The 1.44 was cell geometry and nothing else.** Any spatial test here needs an
edge-matched or rotation-preserving null; a uniform one will manufacture a
result on data that has no association at all.

### 23.3 At the channel level there IS an in-register signal — and it is not clean

Asked of the channel rather than the segmentation: bandpass both, correlate
patch by patch where actinin has real periodicity, null = the same actinin
patch against clover from elsewhere in the same image (n = 82 patches).

| channel vs actinin | in-register r | null r | frac r>0 |
|---|---|---|---|
| clover (VinTS donor) | **+0.263** | -0.006 | 0.988 |
| FRET | +0.304 | -0.012 | 0.988 |
| **ruby (VinTS acceptor)** | **+0.532** | -0.008 | **1.000** |
| collagen (unrelated stain) | +0.106 | -0.000 | 0.890 |

Mann-Whitney p = 4e-26 for clover. **But it is not yet costameres.** VinTS is
Clover-(GGSGGS)7-mRuby2, *one polypeptide*, so clover and ruby image the
identical vinculin distribution and any biological correlation with actinin
must be equal for both. Ruby is **twice** clover. That gap cannot be vinculin
— it is optical crosstalk, or regression dilution from the quenched donor's
worse SNR. Collagen correlating at +0.106 shows a baseline "everything
correlates inside a dense cell" floor on top of that.

**Consequence for the negative control.** §19.9, §20.9, §20.15 and all of §21
use **clover as the negative control** for sarcomere detection, and §19.9
records that it "is not cleanly rejected" as a specificity failure. If
vinculin is genuinely costameric, part of that is a **true positive**, and the
actinin:clover ratio is not a clean specificity measure. **Collagen** (0.0% of
patches above the periodicity null, 0 links in every §21 table) is the clean
negative. This does *not* overturn §21.3's "growth is eating noise", which
rests on `fibril_agreement.py` and involves clover nowhere.

### 23.4 The z-range is the limit, and it rules out more than this question

The test that separates costameres from crosstalk is **depth** — costameres
are at the cell-substrate interface, crosstalk is proportional at every slice.
z-step is **0.3 um**, so sampling is ample (1.67x anisotropy; 6.1 axial
samples per sarcomere; a 1 um ventral slab is ~3 slices).

**The stacks do not contain the cells.** Checking whether the actinin profile
returns to baseline at both ends:

| image | nz | depth | end/peak low | end/peak high |
|---|---|---|---|---|
| 1819_CS1 | 11 | 3.3 um | 0.40 | 0.77 |
| 1819_CS2 | 16 | 4.8 um | 0.54 | 0.65 |
| 1819_CS3 | 30 | 9.0 um | 0.14 | 0.74 |
| 1820_CS1 | 12 | 3.6 um | 0.34 | 0.66 |
| 1914_CS1 | 14 | 4.2 um | 0.27 | 0.56 |

**8 of 8 truncated** — 24-54% of peak at the bottom slice, 34-80% at the top.
The acquired range is a slab through the middle of the specimen, so the first
slice is not the cell bottom and "ventral" is an arbitrary plane. It also
defeats identifying the substrate from the collagen channel, which peaks
mid-stack for the same reason.

Three things follow. The costamere/crosstalk question **cannot be settled from
these stacks** — it needs acquisition that starts below cell contact (or TIRF,
whose ~100 nm evanescent field is the costamere plane). The per-slice
asymmetry observed (r = 0.218 vs 0.098 at matched actinin brightness) is
**confounded**, because the two ends are not comparable positions. And **3-D
morphometry is ruled out**: every volume and 3-D shape metric would be
computed on a clipped object, clipped by a different amount in each image
(0.14 to 0.54 at the bottom alone).

### 23.5 And the coverslip is the wrong interface anyway

The costamere framing targets the cell-**substrate** interface. The biology of
this experiment is the adhesion's interaction with the **ECM**, and the cells
sit on a cell-derived matrix — a 3-D fibrillar network, not a flat coating.

**That analysis already exists and is not exploratory.** Eight of the 30 live
metrics measure it per cell and per adhesion: `Adhesion Dist to ECM`,
`Adhesion ECM Embedding`, `Mean Force On ECM`, `Force Direction vs ECM`,
`Adhesion-Matrix Angle Deviation`, `Cell ECM Coverage`,
`Adhesion Orientation Agreement`, `adhesions_on_ecm_frac`. They are local
co-localisations on co-registered 2-D projections, so §23.4's truncation does
not bite them, and **a 3-D port would gain nothing on the question that
matters** while costing ~56 GB, a forced retrain, 3-D annotation, and the
comparability of 7 of the 30 metrics with this entire audit.

What limits them is the ECM mask — **§22**. Read it before using any
adhesion-ECM number.

---

## 24. Direction hints — a drawable fibril axis — 2026-09-02

**Status: built and unit-tested; the measurement that prices it has not been
run.** Nothing below is a result. §21.8–§21.12 are what motivated it and they
still stand as written.

### 24.1 Why it is a hint and not an algorithm

Both halves of the cross-fibril problem route through one array, `dir_map`:

* `fibril_direction` takes a bare **argmax** over the 1.4–2.4 µm band. Where
  several myofibrils run in parallel their *lateral packing* lands in that same
  band, so the patch can return the packing angle — and `trace`'s `direction`
  rule then does not merely fail to stop a chain laid across the bundle, it
  **endorses** it (`key = (2, -off)` is the best score available). 18% of
  contested patches had the two peaks within 15% of each other (§21.8).
* Where the map says nothing, nothing constrains. §21.10 measured **67% of
  chains** sitting where `dir_map` has no opinion at all, and growth accepts
  0.6% of the windows it opens, so a seed in a NaN patch is unconstrained.

`resp_ang` tie-breaking (§21.8) and `SEED_DIR_YIELDS = False` (§21.12) took
the cross-fibril rate 28.2% → 19.2% → 7.1%, but one chain in twenty still runs
the wrong way and the two thirds `dir_map` cannot judge remain unmeasured.

So the user draws ~4–8 strokes down the visible bundles and those strokes
overwrite `dir_map` in the band they cover. **No new algorithm is involved** —
`sarcomere.trace.dir_offset` and `myofibril._Ctx.dir_offset_at` already read
that array and already own the accept/reject rule. What a hint changes is only
*which cells of the map are authoritative*.

### 24.2 The three departures, and why each is deliberate

A painted patch has **absolute authority**, and that is three separate
departures from what §20.15 and §20.14 measured:

1. **Consulted first and alone.** If any patch centred on *or covering* the
   point is locked, only locked angles enter the `argmin` — the spectral
   angles of unlocked neighbours do not dilute a drawn stroke.
2. **The rescue-only contract is lifted for locked cells, and only for them.**
   `dir_offset` normally returns NaN when no patch is *centred* here, because
   an off-centre spectral estimate is weak evidence (§20.15). A hand-drawn
   axis is not weak evidence, and this is the half of the fix that reaches
   §21.10's 67%.
3. **`dir_yields` does not fire against a lock.** §21.12's finding is that the
   more wrong a chain is, the more readily the one rule that would stop it
   disarms itself. `sarcomere.trace`'s own default is **unchanged** — §20.14
   stands for the tracer it was measured on; the gate is now
   `dir_yields and not locked and (disowned(i, j, …) or disowned(j, i, …))`.

**`DIR_TOL_DEG` is not widened for hints.** §20.15 measured 30° → 60° at three
percent more links and no movement in the control.

### 24.3 What was built

* `napari_pipeline/dir_hints.py` — Qt-free, so a `docs/snippets/` script can
  replay a store without napari. `rasterize` paints polylines onto
  `fibril_direction`'s **exact** grid (`(H - patch)//stride + 1`, cell `(i,j)`
  centred at `i*stride + patch/2`), computed from the image shape so hints
  work with `use_direction` off and no map at all. One angle convention,
  `atan2(dy, dx)` mod 180. `merge` returns a **fresh** array. `load`/`save`
  keep `output/myofibril_hints.json`, keyed `'<basename>#<slice>'`, each
  stroke carrying its own width, and the store records the `px_um` it was
  drawn at — a stroke is drawn in pixels and its width stated in microns, so a
  mismatch is a warning and never a silent rescale.
* `sarcomere.trace(..., dir_lock=None)` and
  `myofibril.trace_iterative(..., dir_lock=None)`, the latter passing it into
  the seeding `trace` as well. **`dir_lock=None` changes not one link** — the
  same guarantee `record` and `history` carry, and
  `tests/test_dir_hints.py::test_dir_lock_none_changes_not_one_link` pins it.
  `REASONS` and `_OUTCOMES` are unchanged: a hint-driven refusal is still
  `'direction'`, and the visible hint layer is what says where it came from.
* A **Direction hints** group box in the Myofibril tab, between Stage 1 and
  Seed because that is where the data flows. One checkable `Draw hints`
  button (select the layer, set `add_path`), a width slider, an `Apply hints`
  checkbox — **off is the audited path, bit-identical** — `Clear this image` /
  `Copy from previous`, and a live count of how many patches the strokes
  actually lock. That count is not decoration: the map is sampled every 32 px
  and the default 4 µm band is 22 px wide, **so a narrow stroke can govern
  nothing at all** and the drawing on screen will not tell you.
* The layer is created on `on_shown`, before any run — it is an input, not a
  result — and `_drop_layers` serialises the strokes into the store before
  removing anything, or the user's work would die on a tab switch.

### 24.4 The measurement that has not been run

`docs/snippets/myofibril_iterative/perpendicular_chains.py --hints <json>`,
the §21.10/§21.12 instrument. The classification is scored against the
**spectral** map, never the hinted one — scoring a hinted run against its own
hints would be circular. Pass conditions, in order of authority:

* the **cross-fibril chain fraction** (28.2% → 19.2% → 7.1%) must fall further;
* the **aligned chain count must not fall** — §21.12 raised it 84 → 97, and a
  hint that buys alignment by destroying correct chains is not a fix;
* **not to be judged on link count or on a ratio.** §21.3 is the standing
  example: local re-detection held the actinin:clover ratio at 3.6 → 3.5 while
  both sides scaled together and the negative control became indistinguishable
  from the positive;
* **negative control: the same hints over `--channel collagen`** must still
  give ~0 links (0.0% of patches above the periodicity null, 0 links in every
  §21 table). Collagen, not clover — clover is the VinTS donor, i.e. vinculin
  (§23), so it is a sensitivity probe and not a clean negative. A hint that
  manufactures chains on collagen is a bug in the raster, not a discovery.

A hinted run is an input to a measurement, so it is **not comparable** with an
unhinted one; the tab's text summary and the script both say so on their face.

### 24.5 Deliberately out of scope

Forced seeds (§20.14's open case — a myofibril whose *seed* falls in a
dominated patch) and link cut/join. Both are easier now that the "user
overrides" plumbing exists, and holding them back is what lets the
cross-fibril number above attribute to one change.
