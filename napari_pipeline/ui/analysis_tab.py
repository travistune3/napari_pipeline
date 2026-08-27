# -*- coding: utf-8 -*-
"""Analysis tab: measure a batch, group it, and compare groups.

The statistical unit is selectable and defaults to the mouse — see
docs/AUDIT.md for why pooling adhesions is wrong here.
"""

import json
import traceback
from pathlib import Path

import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QGroupBox, QFormLayout,
)

from napari_pipeline.segmentation import REFERENCE_PIXEL_SIZE_UM

from .constants import DEFAULT_OUTPUT_DIR, PARAMS_PATH
from .stats import (
    _bh_correct, _clean_factor, _metric_xlabel, _read_manifest,
    _read_metadata_csv, provenance_notes,
)


class AnalysisTab(QWidget):
    """Batch analysis — group comparison."""

    # Statistical unit the metrics are aggregated to before testing.
    # Mouse first and default: the design randomises mice, not adhesions, so
    # testing on pooled adhesions pseudoreplicates by ~10^3.
    _LEVELS = ['Mouse', 'Image', 'Cell', 'Adhesion']
    _FOLDER_GROUP_LABEL = 'folder (genotype)'

    def __init__(self, viewer, state):
        super().__init__()
        self.viewer = viewer
        self.state = state
        self._groups = {}  # {name: {'cells': df, 'adhesions': df, 'ecm': df}}
        # Tidy frames across all genotypes, carrying identity columns
        # (source_file, mouse_id, image_index, group) + any metadata.csv
        # columns. self._groups is a view of these under the current Group by.
        self._all = {}
        self._group_order = []
        self._metadata_cols = []
        self._batch_output_dir = DEFAULT_OUTPUT_DIR
        # Pixel size the metric distance thresholds are pegged to. Read from
        # the project's params.json so batch metrics measure a fixed physical
        # scale regardless of the dataset's um/px.
        self._pixel_size_um = self._read_pixel_size(PARAMS_PATH)
        self._build_ui()

    @staticmethod
    def _read_pixel_size(params_path):
        """Pixel size for metrics computed off a batch output.

        ``output/batch_params.json`` records the size that actually produced
        those segmented stacks — including one read from the image metadata,
        which params.json may not mention at all — so it wins when present.
        params.json is the fallback, and the reference size the last resort.
        """
        params_path = Path(params_path)
        batch_params = params_path.parent / 'output' / 'batch_params.json'
        for candidate, key in ((batch_params, 'pixel_size_um'),
                               (params_path, 'pixel_size_um')):
            try:
                with open(candidate) as f:
                    value = json.load(f).get(key)
                if value is not None:
                    return float(value)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        return REFERENCE_PIXEL_SIZE_UM

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # -- Batch Comparison --
        batch_group = QGroupBox("Batch Comparison")
        batch_layout = QVBoxLayout(batch_group)

        dir_row = QHBoxLayout()
        self.batch_dir_label = QLabel(str(DEFAULT_OUTPUT_DIR))
        self.batch_dir_label.setWordWrap(True)
        dir_row.addWidget(self.batch_dir_label, 1)
        self.batch_dir_btn = QPushButton("Browse")
        self.batch_dir_btn.clicked.connect(self._on_browse_batch_dir)
        dir_row.addWidget(self.batch_dir_btn)
        batch_layout.addLayout(dir_row)

        self.load_batch_btn = QPushButton("Load & Compute Batch")
        self.load_batch_btn.clicked.connect(self._on_load_batch)
        batch_layout.addWidget(self.load_batch_btn)

        self.batch_status_label = QLabel("No batch loaded")
        self.batch_status_label.setWordWrap(True)
        batch_layout.addWidget(self.batch_status_label)

        design_form = QFormLayout()

        self.group_by_combo = QComboBox()
        self.group_by_combo.addItem(self._FOLDER_GROUP_LABEL)
        self.group_by_combo.setToolTip(
            "Which factor splits the data into arms. 'folder (genotype)' uses "
            "the images/ subfolder name. Any additional entries are columns "
            "of <project>/metadata.csv, joined on mouse_id — a blank cell "
            "there excludes that mouse from this comparison rather than "
            "putting it in a third arm.")
        self.group_by_combo.currentIndexChanged.connect(self._on_grouping_changed)
        design_form.addRow("Group by:", self.group_by_combo)

        self.level_combo = QComboBox()
        self.level_combo.addItems(self._LEVELS)
        self.level_combo.setToolTip(
            "Statistical unit. Mouse (default) takes the median of each "
            "image's median, weighting images equally; Image takes the median "
            "within each image. Cell and Adhesion test individual objects, "
            "which pseudoreplicates — thousands of adhesions from a handful "
            "of mice are not thousands of independent samples.")
        self.level_combo.currentIndexChanged.connect(self._on_grouping_changed)
        design_form.addRow("Analysis level:", self.level_combo)

        batch_layout.addLayout(design_form)

        batch_metric_form = QFormLayout()
        self.batch_metric_combo = QComboBox()
        from napari_pipeline.analysis import METRIC_REGISTRY
        self.batch_metric_combo.addItems(sorted(METRIC_REGISTRY.keys()))
        batch_sep_idx = self.batch_metric_combo.count()
        self.batch_metric_combo.addItem('─── Relational Plots ───')
        self.batch_metric_combo.model().item(batch_sep_idx).setEnabled(False)
        self.batch_metric_combo.addItems(['Force vs Distance', 'Force vs Adhesion Area'])
        batch_metric_form.addRow("Metric:", self.batch_metric_combo)

        batch_layout.addLayout(batch_metric_form)

        batch_btn_row = QHBoxLayout()
        self.plot_batch_btn = QPushButton("Plot Batch")
        self.plot_batch_btn.clicked.connect(self._on_plot_batch)
        self.plot_batch_btn.setEnabled(False)
        batch_btn_row.addWidget(self.plot_batch_btn)

        batch_layout.addLayout(batch_btn_row)

        self.metric_desc_label = QLabel("")
        self.metric_desc_label.setWordWrap(True)
        self.metric_desc_label.setStyleSheet("color: gray; font-style: italic;")
        batch_layout.addWidget(self.metric_desc_label)

        layout.addWidget(batch_group)

        # -- Metric Ranking --
        rank_group = QGroupBox("Metric Ranking")
        rank_layout = QVBoxLayout(rank_group)

        self.rank_btn = QPushButton("Rank All Metrics")
        self.rank_btn.clicked.connect(self._on_rank_metrics)
        self.rank_btn.setEnabled(False)
        self.rank_btn.setToolTip(
            "Compute Mann-Whitney U (or Kruskal-Wallis for >2 arms) for every "
            "metric at the selected analysis level, apply Benjamini-Hochberg "
            "FDR correction, and rank by effect size. Ranking by p-value "
            "instead would rank by n, floating per-adhesion metrics above "
            "per-image ones regardless of effect.")
        rank_layout.addWidget(self.rank_btn)

        from qtpy.QtWidgets import QCheckBox
        self.include_ecm_cb = QCheckBox("Include ECM-mask-derived metrics")
        self.include_ecm_cb.setChecked(True)
        self.include_ecm_cb.setToolTip(
            "20 of the 38 metrics are computed from the ECM mask. In this "
            "dataset that mask covers a median 70% of the field and its "
            "coverage differs between groups (Kruskal-Wallis p = 0.015), "
            "while the skeleton metrics track coverage at |rho| up to 0.88 — "
            "so a 'difference' in fibre width or branch density can be "
            "produced by coverage alone.\n\n"
            "Unchecking drops them from the ranking and from the "
            "Benjamini-Hochberg family, which also makes the correction less "
            "severe for the 18 metrics that do not depend on the mask. "
            "Nothing is removed from the exported CSVs either way.")
        self.include_ecm_cb.stateChanged.connect(
            lambda _: self._on_rank_metrics() if self.rank_btn.isEnabled() else None)
        rank_layout.addWidget(self.include_ecm_cb)

        from qtpy.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView
        self.rank_table = QTableWidget(0, 5)
        self.rank_table.setHorizontalHeaderLabels(
            ['Metric', 'Adj. p (BH)', 'r (effect)', 'WT median', 'I61Q median'])
        self.rank_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch)
        self.rank_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.rank_table.setAlternatingRowColors(False)
        self.rank_table.setStyleSheet(
            "QTableWidget { color: white; background-color: #1f1f1f; "
            "gridline-color: #3a3a3a; }"
            "QTableWidget::item:alternate { background-color: #2a2a2a; }"
            "QTableWidget::item:selected { background-color: #0078d4; color: white; }"
            "QHeaderView::section { background-color: #2d2d2d; color: white; "
            "border: 1px solid #3a3a3a; padding: 2px; }"
        )
        self.rank_table.setMinimumHeight(200)
        rank_layout.addWidget(self.rank_table)

        self.rank_footer_label = QLabel("")
        self.rank_footer_label.setWordWrap(True)
        self.rank_footer_label.setStyleSheet("color: gray; font-style: italic;")
        rank_layout.addWidget(self.rank_footer_label)

        layout.addWidget(rank_group)
        layout.addStretch()

    # ------------------------------------------------------------------
    # Embedded plot dock helpers
    # ------------------------------------------------------------------

    def _ensure_plot_dock(self, dock_name):
        """Lazily create a napari bottom dock with FigureCanvas + toolbar.

        Returns (Figure, FigureCanvas).  Subsequent calls return the same
        objects so callers can clear and redraw in place.  When the user
        closes the dock the destroyed signal clears the cache so the next
        call recreates it fresh.
        """
        key = '_plt_' + dock_name.replace(' ', '_')

        if not hasattr(self, key):
            from matplotlib.backends.backend_qtagg import (
                FigureCanvasQTAgg as FigureCanvas,
                NavigationToolbar2QT,
            )
            from matplotlib.figure import Figure

            container = QWidget()
            vbox = QVBoxLayout(container)
            vbox.setContentsMargins(0, 0, 0, 0)
            fig = Figure(figsize=(8, 4))
            canvas = FigureCanvas(fig)
            toolbar = NavigationToolbar2QT(canvas, container)
            vbox.addWidget(toolbar)
            vbox.addWidget(canvas)
            dock = self.viewer.window.add_dock_widget(
                container, name=dock_name, area='bottom')
            dock.destroyed.connect(lambda: self.__dict__.pop(key, None))
            setattr(self, key, (fig, canvas))
        return getattr(self, key)

    # ------------------------------------------------------------------
    # Single-image plotting
    # ------------------------------------------------------------------

    def _draw_hist_kde(self, ax, data_groups, labels, colors, stats_text):
        """Histogram + KDE overlay for one or more groups.

        Uses seaborn histplot with kde=True so histogram bars and the smooth
        KDE curve share the same density scale. Works for both single-image
        (one group) and batch comparison (two groups).
        """
        import seaborn as sns
        non_negative = all(
            len(d) > 0 and d.min() >= 0 for d in data_groups if len(d) > 0)
        for data, label, color in zip(data_groups, labels, colors):
            if len(data) < 2:
                continue
            sns.histplot(
                data=data, kde=True, stat='density',
                bins=30, color=color, label=label,
                alpha=0.35, edgecolor='none',
                line_kws={'linewidth': 1.5},
                ax=ax,
            )
        if non_negative:
            ax.set_xlim(left=0)
        ax.set_ylabel('Density', fontsize=8)
        if len(data_groups) > 1:
            ax.legend(fontsize=8)
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
                ha='right', va='top', fontsize=7,
                bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    def _draw_angle_hist(self, ax, data_groups, labels, colors, stats_text):
        """Polar rose diagram for alignment angles in degrees (range 0–90°).

        Each bar spans 10°.  For a uniform distribution the bar height would
        be 1/9 ≈ 0.111; deviation shows preference for aligned vs perpendicular.
        A dashed reference ring marks the uniform level.
        """
        n_bins = 9
        bin_edges = np.linspace(0, np.pi / 2, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bar_width = (np.pi / 2) / n_bins

        non_empty = [(d, l, c) for d, l, c in zip(data_groups, labels, colors)
                     if len(d) > 0]
        n_groups = len(non_empty)
        sub_width = bar_width * 0.88 / max(n_groups, 1)

        for i, (data, label, color) in enumerate(non_empty):
            angles_rad = np.radians(data)
            counts, _ = np.histogram(angles_rad, bins=bin_edges)
            total = counts.sum()
            freqs = counts / total if total > 0 else counts.astype(float)
            offset = (i - n_groups / 2 + 0.5) * sub_width
            ax.bar(bin_centers + offset, freqs, width=sub_width,
                   alpha=0.75, color=color, label=label,
                   edgecolor='white', linewidth=0.5)

        # Dashed ring at uniform reference level
        uniform_level = 1.0 / n_bins
        theta = np.linspace(0, np.pi / 2, 200)
        ax.plot(theta, np.full_like(theta, uniform_level),
                'k--', linewidth=0.8, alpha=0.6, label='uniform')

        ax.set_thetamin(0)
        ax.set_thetamax(90)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        tick_angles = np.array([0, np.pi / 6, np.pi / 3, np.pi / 2])
        ax.set_xticks(tick_angles)
        ax.set_xticklabels(['0°\naligned', '30°', '60°', '90°\nperp.'],
                           fontsize=6)
        if n_groups > 0:
            ax.legend(fontsize=6, loc='lower right',
                      bbox_to_anchor=(1.25, -0.05))

    def _draw_count_bar(self, ax, data_groups, labels, colors, stats_text):
        """Grouped bar chart of normalised frequency for discrete integer data."""
        non_empty = [(d, l, c) for d, l, c in zip(data_groups, labels, colors)
                     if len(d) > 0]
        if not non_empty:
            return
        all_vals = np.concatenate([d for d, *_ in non_empty])
        categories = np.arange(int(np.nanmin(all_vals)),
                               int(np.nanmax(all_vals)) + 1)
        n_groups = len(non_empty)
        width = 0.8 / n_groups

        for i, (data, label, color) in enumerate(non_empty):
            freqs = np.array([(data == cat).sum() / len(data)
                              for cat in categories])
            offset = (i - n_groups / 2 + 0.5) * width
            ax.bar(categories + offset, freqs, width=width * 0.92,
                   alpha=0.75, color=color, label=label,
                   edgecolor='white', linewidth=0.5)

        ax.set_xticks(categories)
        ax.set_ylabel('Fraction', fontsize=8)
        if n_groups > 1:
            ax.legend(fontsize=7)
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
                ha='right', va='top', fontsize=7,
                bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    def _draw_force_vs_distance(self, fig, adh_dfs, labels, colors,
                                bin_width=5, max_dist=200):
        """Three-panel scatter + binned mean±SEM: force vs ECM, skeleton, cell distance.

        ECM and cell distances are signed (negative = inside structure, 0 = boundary,
        positive = outside).  Skeleton distance is unsigned (0 on centerline).
        Bin range is derived from the data so negative values are shown automatically.
        Scatter uses downsampled points (≤3000 per group) with rasterization.
        """
        # The skeleton panel is labelled as retired rather than dropped: the
        # column is still computed, and seeing *why* it is untrustworthy next
        # to the two panels that are fine is more use than a silent gap.
        dist_cols   = ['dist_to_ecm_um', 'dist_to_skeleton_um', 'dist_to_cell_um']
        dist_labels = ['ECM boundary (µm)',
                       'ECM skeleton (µm) — ⛔ RETIRED, skeleton collapses at\n'
                       'high ECM coverage; see docs/AUDIT.md O1',
                       'Cell boundary (µm)']

        rng = np.random.default_rng(0)
        MAX_SCATTER = 3000

        for panel_idx, (dist_col, dist_label) in enumerate(
                zip(dist_cols, dist_labels)):
            ax = fig.add_subplot(1, 3, panel_idx + 1)

            # Collect all distance values to determine bin range for this panel.
            all_dists = np.concatenate([
                df[dist_col].dropna().values
                for df in adh_dfs if df is not None and len(df) > 0
                and dist_col in df.columns
            ]) if any(df is not None and len(df) > 0 for df in adh_dfs) else np.array([0.0])

            # Snap lower bound to bin_width; never go below actual data minimum.
            raw_min  = float(all_dists.min()) if len(all_dists) else 0.0
            min_dist = np.floor(raw_min / bin_width) * bin_width
            bins        = np.arange(min_dist, max_dist + bin_width, bin_width)
            bin_centers = bins[:-1] + bin_width / 2

            for df, label, color in zip(adh_dfs, labels, colors):
                if df is None or len(df) == 0:
                    continue
                valid = df[['mean_force', dist_col]].dropna()
                if len(valid) == 0:
                    continue
                dists  = valid[dist_col].values
                forces = valid['mean_force'].values

                # --- scatter: downsample for display, rasterize for speed ---
                n = len(dists)
                idx = (rng.choice(n, MAX_SCATTER, replace=False)
                       if n > MAX_SCATTER else np.arange(n))
                ax.scatter(dists[idx], forces[idx],
                           alpha=0.12, s=3, c=color,
                           edgecolors='none', rasterized=True, zorder=1)

                # --- binned mean ± SEM from full data ---
                means, sems, valid_bc = [], [], []
                for b0, b1, bc in zip(bins[:-1], bins[1:], bin_centers):
                    mask = (dists >= b0) & (dists < b1)
                    n_bin = mask.sum()
                    if n_bin >= 3:
                        f = forces[mask]
                        means.append(f.mean())
                        sems.append(f.std() / np.sqrt(n_bin))
                        valid_bc.append(bc)

                if valid_bc:
                    ax.errorbar(valid_bc, means, yerr=sems,
                                marker='o', markersize=4, capsize=3,
                                color=color, label=label,
                                linewidth=1.5, elinewidth=0.8, zorder=3)

            # Mark the structure boundary for signed-distance panels.
            if min_dist < 0:
                ax.axvline(0, color='gray', linewidth=0.8, linestyle='--',
                           zorder=2, label='boundary')

            ax.set_xlabel(f'Distance to {dist_label}', fontsize=8)
            if panel_idx == 0:
                ax.set_ylabel('Adhesion Mean Force (pN)', fontsize=8)
            ax.set_title(f'Force vs {dist_label.split(" ")[0]} distance',
                         fontsize=9)
            ax.set_xlim(left=min_dist, right=max_dist)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7)

    def _draw_boxplot(self, ax, data_groups, labels, colors, stats_text):
        nonempty = [(d, l, c) for d, l, c in zip(data_groups, labels, colors)
                    if len(d) > 0]
        positions = list(range(1, len(nonempty) + 1))
        bp = ax.boxplot(
            [d for d, *_ in nonempty],
            positions=positions, widths=0.5,
            patch_artist=True, showfliers=False,
            tick_labels=[l for _, l, _ in nonempty],
        )
        scatter_colors = ['steelblue', 'darkorange', 'seagreen']
        for i, (patch, (data, _, color)) in enumerate(zip(bp['boxes'], nonempty)):
            patch.set_facecolor(color)
            n_plot = min(len(data), 3000)
            d_plot = (data[np.random.choice(len(data), n_plot, replace=False)]
                      if len(data) > n_plot else data)
            x = np.random.normal(positions[i], 0.05, size=len(d_plot))
            ax.scatter(x, d_plot, alpha=0.3, s=4,
                       c=scatter_colors[i % len(scatter_colors)],
                       edgecolors='none', rasterized=True)
        ax.text(0.5, 0.97, stats_text, transform=ax.transAxes,
                ha='center', va='top', fontsize=7,
                bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    # ------------------------------------------------------------------
    # Batch comparison
    # ------------------------------------------------------------------

    def set_project_dir(self, path):
        self._batch_output_dir = path / 'output'
        self._pixel_size_um = self._read_pixel_size(path / 'params.json')
        self.batch_dir_label.setText(str(self._batch_output_dir))

    def _on_browse_batch_dir(self):
        from qtpy.QtWidgets import QFileDialog
        d = QFileDialog.getExistingDirectory(
            self, "Select batch output directory",
            str(self._batch_output_dir))
        if d:
            self._batch_output_dir = Path(d)
            # Batch output usually sits at <project>/output, so the sibling
            # params.json carries the pixel size the metrics should peg to.
            self._pixel_size_um = self._read_pixel_size(
                Path(d).parent / 'params.json')
            self.batch_dir_label.setText(str(self._batch_output_dir))

    def _on_load_batch(self):
        found = sorted(self._batch_output_dir.glob('*_segmented.tiff'))
        if not found:
            self.batch_status_label.setText(
                "No *_segmented.tiff files found in the output folder")
            return
        if len(found) < 2:
            self.batch_status_label.setText(
                f"Warning: only 1 file found ({found[0].name}). "
                "Load anyway for single-group inspection.")

        group_names = [p.name.replace('_segmented.tiff', '') for p in found]
        paths       = list(found)

        # Say so *before* the load, not after: the point of the warning is to
        # let someone stop and re-run rather than spend the load and then read
        # numbers they were going to distrust anyway.
        self._provenance_notes = provenance_notes(self._batch_output_dir)
        for note in self._provenance_notes:
            print(f"[BatchAnalysis] {note}")

        self.load_batch_btn.setEnabled(False)
        self.batch_status_label.setText(
            f"Loading {', '.join(group_names)}…")

        pixel_size_um = self._pixel_size_um
        output_dir = self._batch_output_dir
        metadata = _read_metadata_csv(output_dir.parent / 'metadata.csv')

        @thread_worker
        def _do():
            import tifffile
            import pandas as pd
            from napari_pipeline.analysis import (
                measure_cells, measure_adhesions, measure_ecm,
            )

            def _process_stack(path, group_name):
                """Measure one genotype stack, tagging every row with the
                image and mouse it came from so downstream tests can pick a
                statistical unit rather than pooling everything."""
                stack = tifffile.imread(str(path))   # (N, H, W, 7)
                records = _read_manifest(path, len(stack))
                cells_list, adh_list, ecm_rows = [], [], []
                for i, img in enumerate(stack):
                    rec = records[i]
                    ident = {
                        'source_file': rec['filename'],
                        'mouse_id':    rec['mouse_id'],
                        'image_index': i,
                        'genotype':    rec.get('genotype', group_name),
                        'group':       group_name,
                    }
                    cells = measure_cells(img, pixel_size_um=pixel_size_um)
                    adh   = measure_adhesions(img, pixel_size_um=pixel_size_um)
                    ecm   = measure_ecm(img, pixel_size_um=pixel_size_um)
                    for df in (cells, adh):
                        for k, v in ident.items():
                            df[k] = v
                    ecm_rows.append({**ecm, **ident})
                    cells_list.append(cells)
                    adh_list.append(adh)
                return (pd.concat(cells_list, ignore_index=True),
                        pd.concat(adh_list,   ignore_index=True),
                        pd.DataFrame(ecm_rows))

            cells_all, adh_all, ecm_all = [], [], []
            for name, path in zip(group_names, paths):
                c, a, e = _process_stack(path, name)
                cells_all.append(c)
                adh_all.append(a)
                ecm_all.append(e)

            out = {
                'cells':     pd.concat(cells_all, ignore_index=True),
                'adhesions': pd.concat(adh_all,   ignore_index=True),
                'ecm':       pd.concat(ecm_all,   ignore_index=True),
            }
            # Left-join the optional metadata factors on mouse_id. Missing
            # file (or missing mouse) leaves the columns absent/blank, which
            # excludes that mouse from those groupings only.
            meta_cols = []
            if metadata is not None and len(metadata) > 0:
                meta_cols = [c for c in metadata.columns if c != 'mouse_id']
                for key in out:
                    out[key] = out[key].merge(metadata, on='mouse_id', how='left')
            return out, meta_cols

        worker = _do()

        def _on_done(payload):
            self.load_batch_btn.setEnabled(True)
            self._all, self._metadata_cols = payload

            # Repopulate Group by with folder + every metadata factor found.
            self.group_by_combo.blockSignals(True)
            previous = self.group_by_combo.currentText()
            self.group_by_combo.clear()
            self.group_by_combo.addItem(self._FOLDER_GROUP_LABEL)
            self.group_by_combo.addItems(self._metadata_cols)
            idx = self.group_by_combo.findText(previous)
            self.group_by_combo.setCurrentIndex(max(0, idx))
            self.group_by_combo.blockSignals(False)

            self._rebuild_groups()
            self._export_tidy_csvs()
            self.plot_batch_btn.setEnabled(True)
            self.rank_btn.setEnabled(True)
            self._on_rank_metrics()

        def _on_error(exc):
            self.load_batch_btn.setEnabled(True)
            self.batch_status_label.setText(f"Error: {exc}")
            traceback.print_exc()
            print(f"[BatchAnalysis] {exc}")

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.start()

    # ------------------------------------------------------------------
    # Grouping / aggregation
    # ------------------------------------------------------------------

    def _current_group_col(self):
        """DataFrame column the Group by combo selects."""
        text = self.group_by_combo.currentText()
        return 'group' if text == self._FOLDER_GROUP_LABEL else text

    def _current_level(self):
        return self.level_combo.currentText().lower()

    def _on_grouping_changed(self, _idx=None):
        if not self._all:
            return
        self._rebuild_groups()
        self._on_rank_metrics()

    def _rebuild_groups(self):
        """Split the tidy frames into self._groups under the current factor.

        Rows whose factor value is blank are dropped, not lumped together —
        a mouse with no value for this factor is outside this comparison.
        """
        gcol = self._current_group_col()
        self._groups = {}
        self._group_order = []

        ecm = self._all.get('ecm')
        if ecm is None or gcol not in ecm.columns:
            self.batch_status_label.setText(
                f"No column '{gcol}' — check metadata.csv")
            return

        names = [g for g in _clean_factor(ecm[gcol]).dropna().unique()]
        names.sort()
        for name in names:
            self._groups[name] = {
                key: df[_clean_factor(df[gcol]) == name].reset_index(drop=True)
                for key, df in self._all.items()
            }
        self._group_order = names

        lines = [f"Group by: {self.group_by_combo.currentText()}  |  "
                 f"level: {self.level_combo.currentText()}"]
        for name in names:
            g = self._groups[name]
            n_mice = g['ecm']['mouse_id'].nunique()
            lines.append(
                f"{name}: {n_mice} mice, {len(g['ecm'])} images, "
                f"{len(g['cells'])} cells, {len(g['adhesions'])} adhesions")
        n_dropped = len(ecm) - sum(len(g['ecm']) for g in self._groups.values())
        if n_dropped:
            lines.append(f"({n_dropped} image(s) excluded: no "
                         f"'{gcol}' value)")
        # Staleness sits with the counts rather than in the console, because
        # the console scrolls and this is the panel someone reads a result off.
        lines.extend(getattr(self, '_provenance_notes', []))
        self.batch_status_label.setText('\n'.join(lines))

    def _series_at_level(self, metric_name, level=None, group_by=None):
        """Return {group_name: values} for a metric at a statistical level.

        adhesion / cell — raw rows.
        image           — median within each source image.
        mouse           — median of the per-image medians, so every image
                          counts equally regardless of how many objects it
                          happens to contain.
        Per-image ECM metrics are already native at image level and aggregate
        upward the same way.
        """
        import pandas as pd
        from napari_pipeline.analysis import METRIC_REGISTRY

        source, column = METRIC_REGISTRY[metric_name]
        level = level or self._current_level()
        gcol  = group_by or self._current_group_col()

        df = self._all.get(source)
        if df is None or len(df) == 0 or column not in df.columns:
            return {}
        if gcol not in df.columns:
            return {}

        d = df[[gcol, 'mouse_id', 'source_file', column]].copy()
        d[gcol] = _clean_factor(d[gcol])
        d = d[d[gcol].notna()]
        d[column] = pd.to_numeric(d[column], errors='coerce')
        d = d[np.isfinite(d[column])]
        if len(d) == 0:
            return {}

        if level in ('adhesion', 'cell'):
            grouped = d
        else:
            per_image = d.groupby(
                [gcol, 'mouse_id', 'source_file'], as_index=False)[column].median()
            if level == 'image':
                grouped = per_image
            else:  # mouse
                grouped = per_image.groupby(
                    [gcol, 'mouse_id'], as_index=False)[column].median()

        return {name: sub[column].to_numpy()
                for name, sub in grouped.groupby(gcol)}

    def _export_tidy_csvs(self):
        """Write the tidy frames, with identity columns, next to the outputs.

        These are what a mixed model outside the GUI needs: one row per
        object, carrying the image and mouse it belongs to.
        """
        try:
            self._batch_output_dir.mkdir(parents=True, exist_ok=True)
            for key, fname in (('cells', 'cells.csv'),
                               ('adhesions', 'adhesions.csv'),
                               ('ecm', 'ecm.csv')):
                df = self._all.get(key)
                if df is not None:
                    df.to_csv(self._batch_output_dir / fname, index=False)
            print(f"[BatchAnalysis] Wrote cells/adhesions/ecm CSVs to "
                  f"{self._batch_output_dir}")
        except OSError as exc:
            print(f"[BatchAnalysis] Could not write CSVs: {exc}")

    def _batch_stats_text(self, data_list, label_list):
        from scipy import stats as scipy_stats
        lines = []
        for data, label in zip(data_list, label_list):
            if len(data) == 0:
                lines.append(f"{label}: no data")
            else:
                lines.append(f"{label} n={len(data)} med={np.median(data):.3f}")
        valid = [d for d in data_list if len(d) >= 2]
        if len(valid) == 2:
            _, p_val = scipy_stats.mannwhitneyu(valid[0], valid[1], alternative='two-sided')
            lines.append(f"p={p_val:.3g}" if p_val >= 0.001 else "p<0.001")
        elif len(valid) > 2:
            _, p_val = scipy_stats.kruskal(*valid)
            lines.append(f"KW p={p_val:.3g}" if p_val >= 0.001 else "KW p<0.001")
        return '\n'.join(lines)

    _GROUP_PALETTE = [
        'steelblue', 'darkorange', 'seagreen', 'mediumpurple',
        'crimson', 'sienna', 'deeppink', 'teal',
    ]
    _BOX_PALETTE = [
        'lightblue', 'lightsalmon', 'lightgreen', 'plum',
        'lightcoral', 'wheat', 'lightpink', 'paleturquoise',
    ]

    def _plot_metric_batch(self, metric_name):
        from napari_pipeline.analysis import METRIC_PLOT_TYPE

        level = self._current_level()
        series = self._series_at_level(metric_name, level)
        group_names = [g for g in self._group_order if g in series] or \
            sorted(series.keys())
        data_list = [np.asarray(series[g]) for g in group_names]
        label_list = list(group_names)

        if all(len(d) == 0 for d in data_list):
            self.viewer.status = f"No batch data for {metric_name}"
            return

        n = len(group_names)
        colors     = self._GROUP_PALETTE[:n]
        box_colors = self._BOX_PALETTE[:n]
        # At mouse/image level there are only a handful of points per arm, so
        # a histogram+KDE is meaningless — show every point instead.
        plot_kind  = METRIC_PLOT_TYPE.get(metric_name, 'hist_kde')
        if level in ('mouse', 'image') and plot_kind == 'hist_kde':
            plot_kind = 'strip_box'
        stats_box  = self._batch_stats_text(data_list, label_list)
        xlabel     = _metric_xlabel(metric_name)
        title      = (f'{metric_name} — {" vs ".join(label_list)}'
                      f'  (per {level})')

        fig, canvas = self._ensure_plot_dock('Batch Comparison Plot')
        fig.clear()

        if plot_kind == 'angle_hist':
            ax = fig.add_subplot(1, 1, 1, projection='polar')
            self._draw_angle_hist(ax, data_list, label_list, colors, stats_box)
        elif plot_kind == 'count_bar':
            ax = fig.add_subplot(1, 1, 1)
            self._draw_count_bar(ax, data_list, label_list, colors, stats_box)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel('Fraction', fontsize=8)
            ax.set_title(title, fontsize=9)
        elif plot_kind == 'strip_box':
            ax = fig.add_subplot(1, 1, 1)
            self._draw_boxplot(ax, data_list, label_list, box_colors, stats_box)
            ax.set_ylabel(xlabel, fontsize=8)
            ax.set_title(title, fontsize=9)
        else:  # 'hist_kde'
            ax = fig.add_subplot(1, 1, 1)
            self._draw_hist_kde(ax, data_list, label_list, colors, stats_box)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_title(title, fontsize=9)

        fig.tight_layout()
        canvas.draw()

    @staticmethod
    def _min_two_sided_p(n1, n2):
        """Smallest two-sided Mann-Whitney p reachable at these sample sizes.

        With n = 3 vs 4 the most extreme possible rank split still only gives
        p = 0.057, so "not significant" at that n says nothing about the
        effect — it says the design cannot resolve one.
        """
        from math import comb
        if n1 < 1 or n2 < 1:
            return float('nan')
        return min(1.0, 2.0 / comb(n1 + n2, n1))

    def _on_rank_metrics(self):
        from scipy import stats as scipy_stats
        from napari_pipeline.analysis import METRIC_REGISTRY, METRIC_META
        from qtpy.QtWidgets import QTableWidgetItem

        group_names = list(self._group_order)
        n_groups = len(group_names)

        if n_groups == 0:
            self.viewer.status = "No batch data — load batch first"
            return

        level = self._current_level()
        include_ecm = self.include_ecm_cb.isChecked()
        n_excluded = 0
        results = []
        for metric_name in METRIC_REGISTRY:
            if (not include_ecm and
                    METRIC_META.get(metric_name, {}).get('depends_on') == 'ecm_mask'):
                n_excluded += 1
                continue
            series = self._series_at_level(metric_name, level)
            group_data = {name: np.asarray(series.get(name, []), dtype=float)
                          for name in group_names}

            valid = {k: v for k, v in group_data.items() if len(v) >= 2}
            if len(valid) < 2:
                continue

            valid_arrays = list(valid.values())
            if len(valid) == 2:
                a, b = valid_arrays
                U, p_raw = scipy_stats.mannwhitneyu(
                    a, b, alternative='two-sided')
                # Rank-biserial correlation: -1..1, independent of n.
                effect = 1.0 - (2.0 * U) / (len(a) * len(b))
                effect_kind = 'r'
            else:
                H, p_raw = scipy_stats.kruskal(*valid_arrays)
                k = len(valid_arrays)
                n_tot = sum(len(v) for v in valid_arrays)
                # epsilon-squared: the Kruskal-Wallis analogue of eta².
                effect = ((H - k + 1) / (n_tot - k)
                          if n_tot > k else float('nan'))
                effect_kind = 'eps2'

            # A metric that is constant across every group has no test to
            # report — the statistic comes back NaN. Drop it rather than
            # carry it, so it doesn't inflate the BH multiple-testing count
            # for the metrics that do say something.
            if not np.isfinite(p_raw):
                continue

            results.append({
                'name':    metric_name,
                'p_raw':   float(p_raw),
                'effect':  float(effect),
                'kind':    effect_kind,
                'n':       {k: len(v) for k, v in group_data.items()},
                'medians': {
                    k: float(np.median(v)) if len(v) > 0 else float('nan')
                    for k, v in group_data.items()
                },
                'unit':    METRIC_META.get(metric_name, {}).get('unit', ''),
            })

        if not results:
            self.viewer.status = (
                f"No metric has ≥2 {level}-level values in ≥2 groups")
            self.rank_table.setRowCount(0)
            return

        p_adj = _bh_correct([res['p_raw'] for res in results])
        for res, pa in zip(results, p_adj):
            res['p_adj'] = pa

        # Rank by effect size, not p: p is a function of n, so ranking by it
        # puts every per-adhesion metric above every per-image one no matter
        # how small the difference is. NaN effects sort last.
        results.sort(key=lambda x: (-abs(x['effect'])
                                    if np.isfinite(x['effect']) else np.inf))

        from qtpy.QtGui import QColor
        headers = (['Metric']
                   + [f'{g} n' for g in group_names]
                   + [f'{g} median' for g in group_names]
                   + ['Effect', 'p (raw)', 'p (BH)'])
        self.rank_table.setColumnCount(len(headers))
        self.rank_table.setHorizontalHeaderLabels(headers)

        def _fmt_p(val):
            if val < 0.001:
                return "<0.001 ***"
            if val < 0.01:
                return f"{val:.3f} **"
            if val < 0.05:
                return f"{val:.3f} *"
            return f"{val:.3f}"

        self.rank_table.setRowCount(len(results))
        for row_idx, res in enumerate(results):
            unit_str = f" ({res['unit']})" if res['unit'] else ''
            eff = res['effect']
            eff_str = ('—' if not np.isfinite(eff)
                       else f"{eff:.3f}"
                       + (' (ε²)' if res['kind'] == 'eps2' else ''))

            row_bg = QColor('#2a2a2a') if row_idx % 2 else QColor('#1f1f1f')
            items = (
                [QTableWidgetItem(res['name'])]
                + [QTableWidgetItem(str(res['n'].get(g, 0)))
                   for g in group_names]
                + [QTableWidgetItem(
                    f"{res['medians'].get(g, float('nan')):.3g}{unit_str}")
                   for g in group_names]
                + [QTableWidgetItem(eff_str),
                   QTableWidgetItem(_fmt_p(res['p_raw'])),
                   QTableWidgetItem(_fmt_p(res['p_adj']))]
            )
            for col, item in enumerate(items):
                item.setBackground(row_bg)
                self.rank_table.setItem(row_idx, col, item)

        # Footer: state the resolution limit so a table of non-significant
        # p-values reads as underpowered rather than as a negative result.
        ns = results[0]['n']
        sizes = [ns.get(g, 0) for g in group_names]
        size_str = ' vs '.join(str(s) for s in sizes)

        n_ecm_in = sum(1 for r in results
                       if METRIC_META.get(r['name'], {}).get(
                           'depends_on') == 'ecm_mask')
        if n_ecm_in:
            ecm_note = (f"  ⚠ {n_ecm_in} of these {len(results)} metrics come "
                        f"from the ECM mask, whose coverage differs between "
                        f"groups here; treat them as provisional.")
        elif n_excluded:
            ecm_note = (f"  {n_excluded} ECM-mask-derived metrics excluded, "
                        f"which also relaxes the BH correction for the rest.")
        else:
            ecm_note = ''

        if len(group_names) == 2:
            floor = self._min_two_sided_p(sizes[0], sizes[1])
            self.rank_footer_label.setText(
                f"Unit of analysis: {level} (n = {size_str}). Ranked by |effect "
                f"size|; p is Mann-Whitney (two-sided), BH-corrected across "
                f"{len(results)} metrics. At this n the smallest achievable "
                f"p is {floor:.3f} — nothing here can reach significance below "
                f"that, so a null table means underpowered, not equivalent."
                + ecm_note)
        else:
            self.rank_footer_label.setText(
                f"Unit of analysis: {level} (n = {size_str}). Ranked by |ε²|; "
                f"p is Kruskal-Wallis, BH-corrected across {len(results)} "
                f"metrics." + ecm_note)

        self.viewer.status = (
            f"Ranked {len(results)} metrics by effect size at {level} level")

    def _on_plot_batch(self):
        name = self.batch_metric_combo.currentText()
        from napari_pipeline.analysis import METRIC_META
        meta = METRIC_META.get(name, {})
        desc = meta.get('description', '')
        if meta.get('depends_on') == 'ecm_mask' and not meta.get('retired'):
            desc += ('  ⚠ Derived from the ECM mask, which covers a median 64% '
                     'of the field here. The skeleton-based metrics that track '
                     'that coverage at |rho| up to 0.87 have been retired; the '
                     'ones left are the least coupled, but a difference here '
                     'can still be produced by coverage alone. See '
                     'docs/AUDIT.md O1.')
        self.metric_desc_label.setText(desc)
        if name == 'Force vs Distance':
            self._plot_force_vs_distance()
        elif name == 'Force vs Adhesion Area':
            self._plot_force_vs_area()
        else:
            self._plot_metric_batch(name)

    # ------------------------------------------------------------------
    # Relational plots: Force vs Distance, Force vs Area
    # ------------------------------------------------------------------

    def _draw_force_vs_area(self, fig, adh_dfs, labels, colors, n_bins=20):
        """Scatter (downsampled) + binned mean±SEM: mean force vs adhesion area.

        Bins are spaced linearly up to the 99th-percentile area to avoid a few
        very large outliers stretching the x-axis.
        """
        ax = fig.add_subplot(1, 1, 1)
        rng = np.random.default_rng(0)
        MAX_SCATTER = 3000

        all_areas = np.concatenate([
            df['area_um2'].dropna().values for df in adh_dfs
            if df is not None and len(df) > 0
        ])
        max_area = float(np.percentile(all_areas, 99)) if len(all_areas) > 0 else 1.0
        bins = np.linspace(0, max_area, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2

        for df, label, color in zip(adh_dfs, labels, colors):
            if df is None or len(df) == 0:
                continue
            valid = df[['area_um2', 'mean_force']].dropna()
            if len(valid) == 0:
                continue
            areas  = valid['area_um2'].values
            forces = valid['mean_force'].values

            n = len(areas)
            idx = (rng.choice(n, MAX_SCATTER, replace=False)
                   if n > MAX_SCATTER else np.arange(n))
            ax.scatter(areas[idx], forces[idx],
                       alpha=0.12, s=3, c=color,
                       edgecolors='none', rasterized=True, zorder=1)

            means, sems, valid_bc = [], [], []
            for b0, b1, bc in zip(bins[:-1], bins[1:], bin_centers):
                mask = (areas >= b0) & (areas < b1)
                n_bin = mask.sum()
                if n_bin >= 3:
                    f = forces[mask]
                    means.append(f.mean())
                    sems.append(f.std() / np.sqrt(n_bin))
                    valid_bc.append(bc)
            if valid_bc:
                ax.errorbar(valid_bc, means, yerr=sems,
                            marker='o', markersize=4, capsize=3,
                            color=color, label=label,
                            linewidth=1.5, elinewidth=0.8, zorder=3)

        ax.set_xlabel('Adhesion Area (µm²)', fontsize=9)
        ax.set_ylabel('Adhesion Mean Force (pN)', fontsize=9)
        ax.set_title('Force vs Adhesion Area', fontsize=10)
        ax.set_xlim(left=0, right=max_area)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=8)

    def _plot_force_vs_distance(self):
        items = [(name, g['adhesions']) for name, g in self._groups.items()
                 if g['adhesions'] is not None and len(g['adhesions']) > 0]
        if not items:
            self.viewer.status = "No batch data — Load Batch first"
            return
        labels = [i[0] for i in items]
        dfs    = [i[1] for i in items]
        colors = self._GROUP_PALETTE[:len(dfs)]
        title  = 'Force vs Distance — ' + ' vs '.join(labels)

        fig, canvas = self._ensure_plot_dock('Relational Plot')
        fig.clear()
        fig.set_size_inches(15, 4)
        self._draw_force_vs_distance(fig, dfs, labels, colors)
        fig.suptitle(title, fontsize=10, y=1.01)
        fig.tight_layout()
        canvas.draw()

    def _plot_force_vs_area(self):
        items = [(name, g['adhesions']) for name, g in self._groups.items()
                 if g['adhesions'] is not None and len(g['adhesions']) > 0]
        if not items:
            self.viewer.status = "No batch data — Load Batch first"
            return
        labels = [i[0] for i in items]
        dfs    = [i[1] for i in items]
        colors = self._GROUP_PALETTE[:len(dfs)]
        title  = 'Force vs Adhesion Area — ' + ' vs '.join(labels)

        fig, canvas = self._ensure_plot_dock('Relational Plot')
        fig.clear()
        fig.set_size_inches(7, 5)
        self._draw_force_vs_area(fig, dfs, labels, colors)
        fig.suptitle(title, fontsize=10, y=1.01)
        fig.tight_layout()
        canvas.draw()
