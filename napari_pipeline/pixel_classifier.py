# -*- coding: utf-8 -*-
"""
2-D pixel classifier for ECM / cell / adhesion segmentation.

Multi-label design: each class has its own binary RF, predictions can overlap.
Per-class feature channels:
  ECM      — collagen features (56)
  Adhesion — clover/donor features (56)  -- clover is mandatory, no fallback
  Cell     — collagen + actinin (112) + adhesion-proba stack (6) = 118
             The adhesion-proba stack is built from the trained adhesion RF's
             predict_proba at scales [5, 10, 20] um (Gaussian + grad-mag each),
             giving the cell RF a learned view of adhesion localization.

Feature set per primary channel: 7 physical scales x 8 features = 56.
  Per scale: Gaussian, gradient magnitude, LoG, DoG,
             2 Hessian eigenvalues, 2 structure-tensor eigenvalues.
Pixel size: isotropic 2-D, in um/px. Each PixelClassifier instance carries its
own pixel_size_um (set at construction from the project's params.json,
persisted with the saved model) so um-scale features stay physically correct
across datasets shot at different magnifications/cameras.

Annotation format: (H, W, 3) uint8 per-class label array.
  Channel 0 = ECM, 1 = Cell, 2 = Adhesion.
  Label value 1 = positive (this class), 2 = negative (not this class), 0 = unlabeled.
  Each RF uses only its own channel, so a pixel can be ECM-positive and Cell-negative
  independently (useful for channel bleed-through).
"""

import os
import warnings
import numpy as np
import joblib
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter, gaussian_laplace
from skimage.feature import hessian_matrix_eigvals, structure_tensor_eigenvalues
from sklearn.ensemble import RandomForestClassifier


def _worker_count():
    """Physical cores minus 2 (leave headroom for UI + OS), minimum 1."""
    try:
        physical = len(os.sched_getaffinity(0))
        physical = max(1, physical // 2)
    except AttributeError:
        physical = max(1, (os.cpu_count() or 4) // 2)
    return max(1, physical - 2)


DEFAULT_PIXEL_SIZE_UM = 0.18   # fallback isotropic pixel size in um, matches
                                # the original cardiomyocyte dataset's calibration

# Ilastik-matched scales (um): 0.3, 0.7, 1.0, 1.6, 3.5, 5.0, 10.0
SCALES_UM = [0.3, 0.7, 1.0, 1.6, 3.5, 5.0, 10.0]

_N_PER_SCALE_2D = 8
_N_PER_CH_2D    = len(SCALES_UM) * _N_PER_SCALE_2D   # 56
N_FEATURES_2D   = _N_PER_CH_2D * 2                   # 112 (two channels)

# Adhesion-proba stack channel for cell RF
ADHESION_PROBA_SCALES_UM = [5.0, 10.0, 20.0]
N_FEATURES_ADHESION_PROBA = 6   # 3 scales × (Gaussian + gradient magnitude)
N_FEATURES_CELL_2D = N_FEATURES_2D + N_FEATURES_ADHESION_PROBA   # 112 + 6 = 118

# Per-class annotation channels
CLASS_ECM      = 0
CLASS_CELL     = 1
CLASS_ADHESION = 2
N_CLASSES      = 3
CLASS_NAMES    = ['ecm', 'cell', 'adhesion']


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _features_for_channel_2d(img, sigma_um, pixel_size_um=DEFAULT_PIXEL_SIZE_UM):
    """Compute 8 isotropic 2-D features for one channel image.

    0: Gaussian
    1: Gradient magnitude
    2: LoG
    3: DoG (sigma vs sigma*sqrt(2))
    4-5: Hessian eigenvalues
    6-7: Structure tensor eigenvalues
    """
    sigma_px = sigma_um / pixel_size_um
    H, W = img.shape
    out = np.empty((H, W, _N_PER_SCALE_2D), dtype=np.float32)

    s2 = sigma_px ** 2  # scale normalization for second-derivative features

    g1 = gaussian_filter(img, sigma_px)
    out[..., 0] = g1

    gy = gaussian_filter(img, sigma_px, order=[1, 0])
    gx = gaussian_filter(img, sigma_px, order=[0, 1])
    out[..., 1] = np.sqrt(gy**2 + gx**2)

    out[..., 2] = gaussian_laplace(img, sigma_px) * s2

    # DoG: difference between sigma and sigma*sqrt(2) — bandpass, good for blobs
    out[..., 3] = g1 - gaussian_filter(img, sigma_px * 1.414)

    Hyy = gaussian_filter(img, sigma_px, order=[2, 0]) * s2
    Hyx = gaussian_filter(img, sigma_px, order=[1, 1]) * s2
    Hxx = gaussian_filter(img, sigma_px, order=[0, 2]) * s2
    hess_eigs = hessian_matrix_eigvals([Hyy, Hyx, Hxx])
    out[..., 4] = hess_eigs[0]
    out[..., 5] = hess_eigs[1]

    Syy = gaussian_filter(gy * gy, sigma_px) * s2
    Syx = gaussian_filter(gy * gx, sigma_px) * s2
    Sxx = gaussian_filter(gx * gx, sigma_px) * s2
    st_eigs = structure_tensor_eigenvalues([Syy, Syx, Sxx])
    out[..., 6] = st_eigs[0]
    out[..., 7] = st_eigs[1]

    return out


def compute_features_2d_1ch(img, pixel_size_um=DEFAULT_PIXEL_SIZE_UM):
    """
    Compute 28-feature map for a single 2-D channel (parallelized).

    Parameters
    ----------
    img : (H, W) array-like
    pixel_size_um : float
        Isotropic pixel size in um, used to convert the physical SCALES_UM
        sigmas to pixel-space.

    Returns
    -------
    (H, W, 28) float32
    """
    img = np.asarray(img, dtype=np.float32)
    H, W = img.shape

    tasks = [(sc_idx, sigma_um)
             for sc_idx, sigma_um in enumerate(SCALES_UM)]

    results = Parallel(n_jobs=_worker_count(), prefer="threads")(
        delayed(_features_for_channel_2d)(img, sigma, pixel_size_um)
        for _, sigma in tasks
    )

    out = np.empty((H, W, _N_PER_CH_2D), dtype=np.float32)
    for (sc_idx, _), feat_block in zip(tasks, results):
        start = sc_idx * _N_PER_SCALE_2D
        out[..., start:start + _N_PER_SCALE_2D] = feat_block
    return out


def _proba_features_for_scale(proba, sigma_um, pixel_size_um=DEFAULT_PIXEL_SIZE_UM):
    """Gaussian + gradient magnitude at one scale for an adhesion-proba map."""
    sigma_px = sigma_um / pixel_size_um
    H, W = proba.shape
    out = np.empty((H, W, 2), dtype=np.float32)
    out[..., 0] = gaussian_filter(proba, sigma_px)
    gy = gaussian_filter(proba, sigma_px, order=[1, 0])
    gx = gaussian_filter(proba, sigma_px, order=[0, 1])
    out[..., 1] = np.sqrt(gy**2 + gx**2)
    return out


def _features_adhesion_proba_2d(proba, pixel_size_um=DEFAULT_PIXEL_SIZE_UM):
    """
    Build (H, W, 6) feature stack from an adhesion probability map.

    For each scale in ADHESION_PROBA_SCALES_UM: Gaussian + gradient magnitude.
    Skips LoG/DoG/Hessian/structure-tensor (redundant on an already-learned
    probability map).
    """
    proba = np.asarray(proba, dtype=np.float32)
    H, W = proba.shape

    results = Parallel(n_jobs=_worker_count(), prefer="threads")(
        delayed(_proba_features_for_scale)(proba, sigma_um, pixel_size_um)
        for sigma_um in ADHESION_PROBA_SCALES_UM
    )

    out = np.empty((H, W, N_FEATURES_ADHESION_PROBA), dtype=np.float32)
    for sc_idx, feat_block in enumerate(results):
        out[..., sc_idx * 2:sc_idx * 2 + 2] = feat_block
    return out


def compute_features_2d(img0, img1, pixel_size_um=DEFAULT_PIXEL_SIZE_UM):
    """
    Compute 56-feature map for a 2-D channel pair (parallelized).

    Parameters
    ----------
    img0, img1 : (H, W) array-like
    pixel_size_um : float
        Isotropic pixel size in um, used to convert the physical SCALES_UM
        sigmas to pixel-space.

    Returns
    -------
    (H, W, 56) float32
    """
    ch0 = np.asarray(img0, dtype=np.float32)
    ch1 = np.asarray(img1, dtype=np.float32)
    H, W = ch0.shape

    imgs = [ch0, ch1]
    tasks = [(ch_idx, sc_idx, imgs[ch_idx], sigma_um)
             for ch_idx in range(2)
             for sc_idx, sigma_um in enumerate(SCALES_UM)]

    results = Parallel(n_jobs=_worker_count(), prefer="threads")(
        delayed(_features_for_channel_2d)(img, sigma, pixel_size_um)
        for _, _, img, sigma in tasks
    )

    out = np.empty((H, W, N_FEATURES_2D), dtype=np.float32)
    for (ch_idx, sc_idx, _, _), feat_block in zip(tasks, results):
        start = ch_idx * _N_PER_CH_2D + sc_idx * _N_PER_SCALE_2D
        out[..., start:start + _N_PER_SCALE_2D] = feat_block
    return out


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class PixelClassifier:
    """
    Multi-label 2-D random-forest pixel classifier.

    Each foreground class (ECM, Cell, Adhesion) gets its own binary RF.
    Per-class feature channels:
      ECM      — collagen (56 features)
      Adhesion — clover/donor (56 features) — clover is mandatory
      Cell     — collagen + actinin (112) + adhesion-proba stack (6) = 118

    Typical workflow
    ----------------
    clf = PixelClassifier()
    clf.add_volume(key, col_2d, actin_2d, clover_2d=clover)
    clf.add_annotations(key, ann_hw3)    # (H, W, 3) per-class labels
    clf.train()
    pred = clf.predict(col_2d, actin_2d, clover_2d=clover)  # {'ecm': (H,W), ...}
    clf.save('model.pkl')
    """

    # 15 = P2: collagen, actinin and nuclei are background-subtracted before
    #      projection, like the FRET channels already were. Removes the camera
    #      offset (~500 counts in the CF set, varying 10-60 counts between
    #      images) from every intensity feature.
    # 14 = sum -> mean projection for collagen, actinin, clover and nuclei.
    #      Every feature is an absolute intensity, so this rescales all of them
    #      by 1/n_slices (36-97x in the CF data). A v13 model would predict on
    #      inputs ~50x dimmer than it was fitted on.
    # 13 = projections changed underneath the features: the FRET exclusion
    #      mask now gates the projection weights, background subtraction is
    #      honoured, and alpha correction is skipped when the ECM channel is a
    #      proxy. A v12 model was fitted on different inputs than it would now
    #      be asked to predict on, so it is rejected rather than silently used.
    _VERSION = 15

    def __init__(self, pixel_size_um=DEFAULT_PIXEL_SIZE_UM):
        self._rfs = {name: RandomForestClassifier(
            n_estimators=200, n_jobs=_worker_count(), random_state=42,
            class_weight='balanced', min_samples_leaf=10, max_features='sqrt')
            for name in CLASS_NAMES}
        self.pixel_size_um: float = pixel_size_um
        self._trained_classes: set = set()
        self._force_threshold: float = 0.0
        self._force_top_percentile: float = 100.0
        self._min_force_size: int = 0
        self._volumes:     dict = {}   # key -> (col_2d, actin_2d, clover_2d|None, nuclei_2d|None)
        self._annotations: dict = {}   # key -> (H, W, 3) uint8 per-class
        self._feat_cache:  dict = {}   # f"{key}:{class_name}" -> flat features
        self._feat_cache_order: list = []
        self._feat_cache_max: int = 9  # 3 volumes × 3 classes

    # ------------------------------------------------------------------
    # Volume store
    # ------------------------------------------------------------------

    @property
    def has_nuclei(self):
        """True if any stored volume has a nuclei channel."""
        return any(v[3] is not None for v in self._volumes.values())

    def add_volume(self, path_key, col_2d, actin_2d, nuclei_2d=None, clover_2d=None):
        """Store 2-D (H, W) channel arrays, optional nuclei, and optional clover map."""
        key = str(path_key)
        c2d = (np.asarray(clover_2d,  dtype=np.float32) if clover_2d  is not None else None)
        n2d = (np.asarray(nuclei_2d,  dtype=np.float32) if nuclei_2d  is not None else None)
        self._volumes[key] = (
            np.asarray(col_2d,   dtype=np.float32),
            np.asarray(actin_2d, dtype=np.float32),
            c2d,
            n2d,
        )
        # Invalidate all class cache entries for this volume
        for name in CLASS_NAMES:
            cache_key = f"{key}:{name}"
            self._feat_cache.pop(cache_key, None)
            if cache_key in self._feat_cache_order:
                self._feat_cache_order.remove(cache_key)

    def _get_features(self, key, class_name):
        """Return cached (N_pixels, F) features for (key, class_name)."""
        cache_key = f"{key}:{class_name}"
        if cache_key in self._feat_cache:
            if cache_key in self._feat_cache_order:
                self._feat_cache_order.remove(cache_key)
            self._feat_cache_order.append(cache_key)
            return self._feat_cache[cache_key]

        col_2d, actin_2d, clover_2d, nuclei_2d = self._volumes[key]

        import time
        print(f"[PixelClassifier] Computing 2D features for {key} / {class_name} ...")
        t0 = time.perf_counter()

        if class_name == 'ecm':
            feats = compute_features_2d_1ch(col_2d, self.pixel_size_um)
            flat = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
            del feats
        elif class_name == 'cell':
            # Primary channel: nuclei when available (fibroblasts), else collagen.
            # Both paths produce 112 features so the total stays at 118.
            if 'adhesion' not in self._trained_classes:
                raise RuntimeError(
                    "cell features require adhesion RF to be trained first; "
                    "provide adhesion annotations and train adhesion before cell")
            cell_ch0 = nuclei_2d if nuclei_2d is not None else col_2d
            base = compute_features_2d(cell_ch0, actin_2d, self.pixel_size_um)
            adh_flat = self._get_features(key, 'adhesion')
            proba_flat = self._rfs['adhesion'].predict_proba(adh_flat)[:, 1]
            H, W = col_2d.shape
            proba_2d = proba_flat.reshape(H, W).astype(np.float32)
            stack = _features_adhesion_proba_2d(proba_2d, self.pixel_size_um)
            feats = np.concatenate([base, stack], axis=-1)
            flat = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
            del feats, base, stack
        else:  # adhesion
            if clover_2d is None:
                raise ValueError(f"adhesion requires clover_2d for volume {key}")
            feats = compute_features_2d_1ch(clover_2d, self.pixel_size_um)
            flat = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
            del feats

        self._feat_cache[cache_key] = flat
        self._feat_cache_order.append(cache_key)
        while len(self._feat_cache_order) > self._feat_cache_max:
            old = self._feat_cache_order.pop(0)
            self._feat_cache.pop(old, None)
            print(f"[PixelClassifier] Evicted feature cache for {old}")

        dt = time.perf_counter() - t0
        print(f"[PixelClassifier] Features done in {dt:.1f}s (cached).")
        return flat

    def volume_count(self):
        return len(self._volumes)

    def volume_keys(self):
        return list(self._volumes.keys())

    # ------------------------------------------------------------------
    # Annotations  (multi-hot)
    # ------------------------------------------------------------------

    def add_annotations(self, path_key, ann_hw3):
        """
        Store a (H, W, 3) uint8 per-class annotation array.

        Channels: 0=ECM, 1=Cell, 2=Adhesion.
        Label values: 1 = positive, 2 = negative, 0 = unlabeled.
        """
        arr = np.asarray(ann_hw3, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(
                f"Expected (H, W, 3) annotation array, got shape {arr.shape}")
        self._annotations[str(path_key)] = arr

    def get_annotations(self, path_key, expected_shape=None):
        """Returns the stored (H, W, 3) uint8 annotation array, or None.

        Parameters
        ----------
        expected_shape : (H, W) or None
            When given, a stored array whose height/width disagree is treated
            as absent and ``None`` is returned, with a message.

        Annotations are keyed by absolute path and travel inside the .pkl, so
        a model trained on one machine or dataset can carry a key that matches
        a *different* image here -- the two datasets are 1022x1022 and
        1024x1024. Handing back a mis-sized array put the caller's layers out
        of step with its image, which surfaced as a broadcast error deep in
        the annotation-collection path rather than as a message about
        annotations.
        """
        arr = self._annotations.get(str(path_key))
        if arr is None or expected_shape is None:
            return arr
        if tuple(arr.shape[:2]) != tuple(expected_shape):
            print(f"[classifier] stored annotations for {path_key} are "
                  f"{arr.shape[:2]}, but this image is {tuple(expected_shape)} "
                  f"— ignoring them. They were painted on a different image; "
                  f"nothing has been deleted.")
            return None
        return arr

    def annotation_keys(self):
        return list(self._annotations.keys())

    def labeled_pixel_count(self):
        """Count of pixels with any annotation channel > 0."""
        return sum(int(v.any(axis=-1).sum()) for v in self._annotations.values())

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _build_targets(self, ann, class_idx):
        """
        Build binary target array for one class from manual annotations.

        Parameters
        ----------
        ann : (..., 3) uint8  -- per-class labels (1=pos, 2=neg, 0=unlabeled)
        class_idx : int

        Returns
        -------
        y : (N,) int8  -- 1 positive, 0 negative
        mask : (N,) bool -- True for labeled pixels
        """
        flat = ann.reshape(-1, 3)
        pos = flat[:, class_idx] == 1
        neg = flat[:, class_idx] == 2

        mask = pos | neg
        y    = np.where(pos, 1, np.where(neg, 0, -1)).astype(np.int8)
        return y, mask

    def train(self):
        """
        Fit per-class binary RFs on all annotated + stored volumes.

        Returns
        -------
        dict[str, bool] -- per-class training success
        """
        # Clear feature cache before training to avoid stale entries.
        self._feat_cache.clear()
        self._feat_cache_order.clear()
        # Reset trained-class set so it reflects only this call's successful
        # fits. Without this, a prior successful fit can leave a class in the
        # set while its RF's estimators_ were reset to [] by a later failed fit.
        self._trained_classes = set()

        usable = []
        for key, ann in self._annotations.items():
            if key not in self._volumes:
                print(f"[PixelClassifier] Skipping {key}: no volume registered")
                continue
            if ann.any():
                usable.append(key)

        if not usable:
            print("[PixelClassifier] No annotated volumes with labels found")
            return {name: False for name in CLASS_NAMES}

        result = {name: False for name in CLASS_NAMES}

        def _fit_one(name, per_key_X, per_key_y):
            if not per_key_X:
                print(f"[PixelClassifier] {name}: no labeled pixels, skipping")
                return False
            X = np.concatenate(per_key_X)
            y = np.concatenate(per_key_y)
            n_pos = (y == 1).sum()
            n_neg = (y == 0).sum()
            if n_pos == 0 or n_neg == 0:
                print(f"[PixelClassifier] {name}: need both positive and negative "
                      f"examples (pos={n_pos}, neg={n_neg})")
                return False
            MAX_PER_CLASS = 200_000
            rng = np.random.RandomState(42)
            pos_idx = np.where(y == 1)[0]
            neg_idx = np.where(y == 0)[0]
            if len(pos_idx) > MAX_PER_CLASS:
                pos_idx = rng.choice(pos_idx, MAX_PER_CLASS, replace=False)
            if len(neg_idx) > MAX_PER_CLASS:
                neg_idx = rng.choice(neg_idx, MAX_PER_CLASS, replace=False)
            idx = np.concatenate([pos_idx, neg_idx])
            X = X[idx]
            y = y[idx]
            n_pos = (y == 1).sum()
            n_neg = (y == 0).sum()

            print(f"[PixelClassifier] Training {name} RF: "
                  f"{n_pos} pos + {n_neg} neg = {len(y)} pixels ...")
            self._rfs[name].fit(X, y)
            self._trained_classes.add(name)
            print(f"[PixelClassifier] {name} RF done.")
            return True

        # ---- Pass 1: ecm + adhesion (independent of cell) ----
        pass1 = ['ecm', 'adhesion']
        per_class_X = {name: [] for name in pass1}
        per_class_y = {name: [] for name in pass1}
        for key in usable:
            ann = self._annotations[key]
            for name in pass1:
                ci = CLASS_NAMES.index(name)
                y, mask = self._build_targets(ann, ci)
                if mask.sum() == 0:
                    continue
                flat_f = self._get_features(key, name)
                per_class_X[name].append(flat_f[mask])
                per_class_y[name].append(y[mask])

        for name in pass1:
            result[name] = _fit_one(name, per_class_X[name], per_class_y[name])

        # Cell features built in Pass 2 depend on the freshly-trained adhesion
        # RF — drop any stale cell feature caches before computing them.
        for cache_key in [k for k in self._feat_cache_order if k.endswith(':cell')]:
            self._feat_cache.pop(cache_key, None)
            self._feat_cache_order.remove(cache_key)

        # ---- Pass 2: cell (uses freshly-trained adhesion RF) ----
        cell_has_labels = any(
            self._build_targets(self._annotations[key], CLASS_CELL)[1].sum() > 0
            for key in usable
        )
        if cell_has_labels:
            if 'adhesion' not in self._trained_classes:
                raise RuntimeError(
                    "training cell requires adhesion to be trained first; "
                    "provide adhesion annotations (both positive and negative)")
            cell_X, cell_y = [], []
            for key in usable:
                ann = self._annotations[key]
                y, mask = self._build_targets(ann, CLASS_CELL)
                if mask.sum() == 0:
                    continue
                flat_f = self._get_features(key, 'cell')
                cell_X.append(flat_f[mask])
                cell_y.append(y[mask])
            result['cell'] = _fit_one('cell', cell_X, cell_y)
        else:
            print("[PixelClassifier] cell: no labeled pixels, skipping")

        print("[PixelClassifier] Training complete.")
        return result

    @property
    def is_trained(self):
        return len(self._trained_classes) > 0

    @property
    def trained_classes(self):
        return set(self._trained_classes)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, col_2d, actin_2d, nuclei_2d=None, clover_2d=None, path_key=None):
        """
        Predict per-class binary masks for a 2-D image pair.

        Parameters
        ----------
        col_2d, actin_2d : (H, W) array-like
        nuclei_2d : (H, W) array-like, optional
            Nuclear stain projection for cell features (fibroblast datasets).
        clover_2d : (H, W) array-like, optional
            Clover (FRET donor) projection for adhesion features.
        path_key : str, optional
            If the volume was added via add_volume(), cached features reused.

        Returns
        -------
        dict[str, (H, W) uint8]  -- {'ecm', 'cell', 'adhesion'}
        """
        col   = np.asarray(col_2d,   dtype=np.float32)
        actin = np.asarray(actin_2d, dtype=np.float32)
        H, W  = col.shape

        if not self._trained_classes:
            return {name: np.zeros((H, W), dtype=np.uint8)
                    for name in CLASS_NAMES}

        key = str(path_key) if path_key is not None else None

        result = {name: np.zeros((H, W), dtype=np.uint8) for name in CLASS_NAMES}

        def _features_for(name):
            cache_key = f"{key}:{name}" if key else None
            if cache_key and cache_key in self._feat_cache:
                return self._feat_cache[cache_key]
            print(f"[PixelClassifier] Computing features for prediction ({name}) ...")
            if name == 'ecm':
                feats = compute_features_2d_1ch(col, self.pixel_size_um)
                flat_f = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
                del feats
            elif name == 'adhesion':
                if clover_2d is None:
                    raise ValueError(
                        "adhesion prediction requires clover_2d (no fallback)")
                feats = compute_features_2d_1ch(
                    np.asarray(clover_2d, dtype=np.float32), self.pixel_size_um)
                flat_f = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
                del feats
            else:  # cell — needs adhesion proba stack
                if 'adhesion' not in self._trained_classes:
                    raise RuntimeError(
                        "cell prediction requires adhesion RF to be trained "
                        "(cell features stack adhesion-proba channels)")
                cell_ch0 = (np.asarray(nuclei_2d, dtype=np.float32)
                            if nuclei_2d is not None else col)
                base = compute_features_2d(cell_ch0, actin, self.pixel_size_um)
                adh_flat = _features_for('adhesion')
                proba_flat = self._rfs['adhesion'].predict_proba(adh_flat)[:, 1]
                proba_2d = proba_flat.reshape(H, W).astype(np.float32)
                stack = _features_adhesion_proba_2d(proba_2d, self.pixel_size_um)
                feats = np.concatenate([base, stack], axis=-1)
                flat_f = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
                del feats, base, stack
            if cache_key:
                # Register with the LRU order and evict, exactly as
                # _get_features does. Writing to _feat_cache without touching
                # _feat_cache_order makes the entry permanently ineligible for
                # eviction — ~493 MB retained per reviewed image.
                self._feat_cache[cache_key] = flat_f
                if cache_key in self._feat_cache_order:
                    self._feat_cache_order.remove(cache_key)
                self._feat_cache_order.append(cache_key)
                while len(self._feat_cache_order) > self._feat_cache_max:
                    old = self._feat_cache_order.pop(0)
                    self._feat_cache.pop(old, None)
                    print(f"[PixelClassifier] Evicted feature cache for {old}")
            return flat_f

        # Order matters: adhesion before cell so cell can reuse adhesion features
        # (and the cell pathway depends on the adhesion RF).
        for name in ('ecm', 'adhesion', 'cell'):
            if name not in self._trained_classes:
                continue
            rf = self._rfs[name]
            if not getattr(rf, 'estimators_', None):
                raise RuntimeError(
                    f"{name} RF is marked trained but has no fitted estimators "
                    f"(likely an interrupted or failed fit). Please retrain.")
            flat_f = _features_for(name)
            pred = rf.predict(flat_f).astype(np.uint8)
            result[name] = pred.reshape(H, W)

        return result

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save(self, path):
        """Save all RF weights, annotations, and volume store via joblib."""
        joblib.dump({
            'version':            self._VERSION,
            'pixel_size_um':      self.pixel_size_um,
            'rfs':                self._rfs,
            'trained_classes':    self._trained_classes,
            'force_threshold':       self._force_threshold,
            'force_top_percentile':  self._force_top_percentile,
            'min_force_size':        self._min_force_size,
            'has_nuclei':         self.has_nuclei,
            'annotations':        self._annotations,
            'volumes':            self._volumes,
        }, str(path))
        print(f"[PixelClassifier] Saved to {path}")

    @classmethod
    def load(cls, path):
        """Load a previously saved classifier."""
        # sklearn raises InconsistentVersionWarning with no positional args
        # when the pickle was written by a different sklearn. napari's
        # NotificationManager.receive_warning does `message.args[0]` on every
        # warning it is handed, so that empty-args warning turns a loadable
        # model into an IndexError deep inside the unpickler. record=True
        # swaps out showwarning for the duration, so the warning never
        # reaches napari and we report the mismatch ourselves.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            payload = joblib.load(str(path))
        seen = set()
        for w in caught:
            text = str(w.message) or w.category.__name__
            if w.category.__name__ == 'InconsistentVersionWarning':
                text = (f"{path} was pickled by scikit-learn "
                        f"{getattr(w.message, 'original_sklearn_version', '?')}, "
                        f"running "
                        f"{getattr(w.message, 'current_sklearn_version', '?')} "
                        f"— the model still loads, but retrain if predictions "
                        f"look wrong.")
            # Unpickling repeats the same warning once per estimator.
            if (w.category.__name__, text) in seen:
                continue
            seen.add((w.category.__name__, text))
            print(f"[PixelClassifier] {w.category.__name__}: {text}")
        version = payload.get('version', 1)

        if version != cls._VERSION:
            raise ValueError(
                f"Model at '{path}' is version {version}, but version "
                f"{cls._VERSION} is required — please retrain. The projection "
                f"feeding the classifier changed, so this model's features no "
                f"longer match what it would be asked to predict on. "
                f"v15: collagen/actinin/nuclei are background-subtracted "
                f"before projection. v14: collagen/actinin/clover/nuclei are "
                f"projected as a mean over Z rather than a sum, which rescales "
                f"every intensity feature by 1/n_slices. "
                f"v13: FRET-masked projection weights, "
                f"honoured background subtraction, ECM-proxy-aware alpha "
                f"correction. Retrain with "
                f"docs/snippets/retrain_from_annotations.py — your painted "
                f"annotations are stored in the model and are reused, so you "
                f"do not need to re-paint."
            )

        clf = cls(pixel_size_um=payload.get('pixel_size_um', DEFAULT_PIXEL_SIZE_UM))
        clf._rfs                = payload['rfs']
        clf._trained_classes    = payload.get('trained_classes', set())
        clf._force_threshold      = float(payload.get('force_threshold', 0.0))
        clf._force_top_percentile = float(payload.get('force_top_percentile', 100.0))
        clf._min_force_size       = int(payload.get('min_force_size', 0))
        clf._annotations        = payload.get('annotations', {})
        clf._volumes            = payload.get('volumes', {})
        print(f"[PixelClassifier] Loaded from {path} "
              f"(trained: {sorted(clf._trained_classes)}, "
              f"has_nuclei: {clf.has_nuclei}, "
              f"pixel_size_um: {clf.pixel_size_um})")
        return clf
