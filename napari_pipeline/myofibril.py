# -*- coding: utf-8 -*-
"""Iterative myofibril tracing — stage 2 only, on `sarcomere`'s stage 1.

**Exploratory, like everything in `sarcomere.py`.** Nothing here is called by
``batch.py``, nothing is registered in ``analysis.METRIC_REGISTRY``, and no
column it could produce appears in any CSV. Read AUDIT §18–§21 before
believing a number it returns, and judge it against the negative controls of
§19.9 / §20.9 (`docs/snippets/myofibril_iterative/run_controls.py`) rather
than against how the chains look.

Why a second tracer
-------------------
`sarcomere.trace` finds real myofibrils and fake ones side by side, and real
ones stop while the striation visibly continues. Three properties of that
algorithm cause it, and each is answered here:

1. **Its gates are flat across sweeps.** A twelve-disk dead-straight chain
   searches under the same isotropic ``[1.2, 2.6] µm`` annulus, the same
   `DIR_TOL_DEG` and the same `DEFAULT_THRESHOLD` as an isolated pair.
   Evidence a chain has earned buys it nothing. Here a chain searches with
   its **own** axis, its **own** median spacing and an anisotropic window, and
   inside that window — and nowhere else — it may re-detect at a **lower**
   threshold. The global threshold, which §19.9 says is the whole ballgame,
   is untouched.
2. **``deg[i] >= 2`` is irreversible and the sweep is greedy largest-first.**
   §20.11 measured 28% of chain ends as ``'contended'``: cleared every rule,
   lost to a better partner, no undo. So one early wrong link permanently caps
   a real myofibril while the disk it took sits in a fake pair. `contend`
   is the backtrack that loop lacks.
3. **Everything is a per-link binary.** No chain-level score exists, so a
   two-disk coincidence and a fifteen-disk myofibril are the same kind of
   object to the code. Here a chain carries a score built from six terms, all
   individually reported, and `prune` is what filters.

What it does **not** claim
--------------------------
* The chain-derived sarcomere length is still not a length. §19.5 measured
  `trace`'s dependence on the midpoint of its own distance gate at slope
  0.38. Growth driven by the chain's own spacing rather than by the gate
  should lower that, and `gate_sweep.py` measures it — but until that number
  is in AUDIT §21, **quote `sarcomere.patch_maps`**, which has no tuning
  parameter.
* §20.12 is upstream of all of this and is untouched. The isotropic annulus
  imposes the sarcomere spacing in *every* direction, so a chain running
  **along** a z-line is identical to one crossing sarcomeres. Growing chains
  longer does not distinguish them; it grows both. `resp_ang` (§1.5 of the
  §21 plan, and the ``perp`` score term here) is the one signal that could,
  and it enters at **weight zero** until the controls say otherwise.
* Longer chains are worthless if the negative controls lengthen with them.
  The pass condition is chain length up **and** the actinin-to-clover link
  ratio unmoved. Both moving together means the growth is eating noise.

Conventions
-----------
Every angle here is ``atan2(dy, dx)`` mod 180 — `sarcomere.axis_diff` is the
only comparison used. Mixing that with `regionprops`' row-axis convention
silently inverted the perpendicularity rule once already (§20.2).

Every distance parameter is in **microns** and is scaled by ``px_um`` at use;
everything the module returns is in **pixels** except the sarcomere lengths,
which are microns, exactly as `sarcomere.trace` returns them.

Determinism is a requirement, not a nicety: iteration is over sorted indices
everywhere and never over a ``set``. `tests/test_myofibril.py` pins it.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import sarcomere as sarc
from .sarcomere import axis_diff, chain_step

__all__ = [
    'DEFAULT_WEIGHTS', 'N_REF', 'CV_REF', 'FIT_K',
    'GROW_ALONG_UM', 'GROW_ACROSS_UM', 'GROW_MAX_K', 'GROW_BEND_MIN',
    'GROW_THRESH_FRAC', 'GROW_MIN_AREA_UM2',
    'SEED_MIN_LEN', 'SEED_SCORE_MIN', 'SEED_DIR_YIELDS',
    'CONTEND_MARGIN', 'CONTEND_MAX',
    'PRUNE_SCORE_MIN', 'MAX_ITERS', 'PHASES', 'REASONS',
    'Step', 'trace_iterative',
]

# --------------------------------------------------------------------------
# Constants. Every one of these is a slider on the Myofibril tab; none is
# calibrated, and the ones with a measured justification say so.
# --------------------------------------------------------------------------

#: Score weights. ``perp`` is **off** — it is the one term built on a signal
#: nothing has measured here (`sarcomere.stage1`'s per-pixel ridge angle), and
#: it is switched on only if `run_controls.py` says it may be. The others are
#: equal at 1.0 except ``response``, at 0.5: the stage-1 response is what the
#: threshold already gated, so it is corroboration rather than evidence.
DEFAULT_WEIGHTS = dict(length=1.0, straight=1.0, spacing=1.0, direction=1.0,
                       response=0.5, perp=0.0)

#: A chain of this many z-disks scores full marks for length. Eight is where
#: §20.9's headline statistic sits ("z-disks in chains >= 8"), so the score
#: saturates at the length the audit already reports.
N_REF = 8

#: Spacing coefficient of variation at which the spacing term reaches zero.
#: 0.30 is three times the CV of a perfectly regular chain measured through
#: centroid noise on this data; it is a stated operating point, not a fit.
CV_REF = 0.30

#: How many centroids at the growing end the axis is fitted over. Four is one
#: more than the smallest chain `sarcomere.trace` can seed, so a fresh seed
#: contributes every disk it has and a long chain is not dragged around by its
#: far end.
FIT_K = 4

#: The growth window, in microns, as half-lengths **along** the chain's own
#: axis and **across** it. The whole point is that this is anisotropic: the
#: chain has earned a direction, and searching isotropically throws that away.
#: 0.55 µm along is 30% of the 1.84 µm spacing; 0.40 µm across is about two
#: z-disk thicknesses.
GROW_ALONG_UM = 0.55
GROW_ACROSS_UM = 0.40

#: Predict up to this many spacings ahead, so a missing z-disk is spanned
#: natively rather than by a separate joining pass. A ``k > 1`` link is a
#: bridge and is excluded from the returned sarcomeres, exactly as
#: `sarcomere.trace`'s bridges are: it spans a gap of unknown content and is
#: not a measured sarcomere.
GROW_MAX_K = 3

#: Straightness required of a growth link at the end it extends. Tighter than
#: `sarcomere.trace`'s 135° because a *predicted* link already claims to
#: continue the chain -- if it bends, the prediction was wrong.
GROW_BEND_MIN = 150.0

#: Local re-detection threshold, as a fraction of the global one -- used only
#: when ``grow_redetect`` is explicitly turned on, which **is not the default**
#: and must not become one. AUDIT §21.3 measured it: with re-detection on, the
#: actinin chains lengthen (median 4 -> 11, z-disks in chains >= 8 0.28 ->
#: 0.88) and **the clover negative control lengthens exactly as much** (4 ->
#: 11.2, 0.03 -> 0.88). The actinin:clover *link* ratio holds at 3.6 -> 3.5
#: only because both sides scale by the same factor, which is what a ratio
#: cannot see. The non-circular §20.4 test moves the wrong way too: the median
#: angle between a link and the independently measured spectral fibril
#: direction goes 32.3° -> 36.1°, back towards the 45° chance line.
#:
#: So this is §19.9's finding again, from the other side: a threshold that
#: adapts to its input passes structure wherever there is any. The window
#: being small and evidence-conditioned did **not** save it.
GROW_THRESH_FRAC = 0.6

#: Smallest re-detected blob, in µm². `sarcomere.zline_mask`'s own floor.
GROW_MIN_AREA_UM2 = 0.05

#: A growth candidate must carry at least this fraction of its chain's own
#: median stage-1 response. Growth had no response floor at all, so a chain
#: could be extended onto anything the geometry allowed: measured on CM
#: actinin, **23% of chain ends sat below 0.7x their chain's interior median
#: and 5% below 0.5x** -- the "noise at the end" of AUDIT §21.9. This is a
#: *relative* floor on purpose. An absolute one is the global threshold again,
#: and a dim myofibril is still a myofibril; what is not is a chain whose end
#: is much weaker than the rest of itself.
GROW_RESP_FRAC = 0.5

#: Seeding. `sarcomere.trace(reciprocal=True)` is reused **unchanged** as the
#: seeding rule -- §20.9 measured it as the thing that discriminates (collagen
#: links 31 -> 3 while actinin keeps two thirds), and reusing it keeps
#: continuity with the audit instead of inventing a new seed. Its four-disk
#: floor is inherited on purpose.
SEED_MIN_LEN = 4
SEED_SCORE_MIN = 0.0

#: Contention. A grower must beat the owner by this much before the owner
#: gives a disk up, and no disk changes hands more than `CONTEND_MAX` times --
#: which is what guarantees the loop terminates.
CONTEND_MARGIN = 0.05
CONTEND_MAX = 2

PRUNE_SCORE_MIN = 0.0
MAX_ITERS = 12

#: Whether the spectral direction map may be **overruled** at seed time by a
#: chain whose own arm disagrees with it -- `sarcomere.trace`'s ``dir_yields``.
#:
#: `trace` defaults it **on**, and §20.14 measured why: where two myofibrils
#: cross, the patch spectrum names whichever dominates and the other's links
#: are refused, so the chain ends at the crossing. Overruling the map there
#: recovers 9% of chain ends.
#:
#: But it overrules the map *precisely when the chain disagrees with it*, and
#: that is also the signature of a chain running the wrong way -- so **the
#: more wrong a chain is, the more readily the one rule that would stop it
#: disarms itself.** A chain crossing a bundle of parallel myofibrils
#: disagrees with the local direction by ~70 deg at every step, and sails
#: through. §20.14 measured what `dir_yields` recovers; nothing measured what
#: it lets in, because there was no instrument for cross-fibril chains until
#: §21.10 built one.
#:
#: With it off at seed time, on 4 CM images under the hybrid filter: chains
#: running across the fibrils **19.2% -> 7.1%**, and with §21.8's tie-break as
#: well **4.9%** -- while the *correct* chains go **up**, 84 -> 97, because
#: disks freed from bogus chains are picked up by the right ones. It costs
#: 2.6% of links and takes z-disks in chains >= 8 from 0.355 to 0.336.
#:
#: `sarcomere.trace`'s own default is **unchanged**; this is what
#: `trace_iterative` passes when seeding, and ``seed_kw`` overrides it.
SEED_DIR_YIELDS = False

PHASES = ('seed', 'grow', 'contend', 'prune')

#: Every reason a search window can come back empty-handed, in the order the
#: checks are applied. The window is drawn in the colour of its reason, which
#: is what answers "why did this chain stop here" (§21).
REASONS = ('no_candidate', 'below_thresh', 'across', 'along', 'bend',
           'direction', 'claimed', 'contend_lost', 'score')

#: Order of the checks, for naming a window by the furthest one any candidate
#: reached. A candidate that fails `bend` is reported as 'bend' even if it was
#: also claimed, because the rule is the more informative answer.
_REASON_RANK = {r: i for i, r in enumerate(
    ('no_candidate', 'below_thresh', 'across', 'along', 'bend', 'direction',
     'claimed', 'contend_lost', 'score'))}


@dataclass
class Step:
    """One phase-execution, recorded. The anti-black-box contract.

    `trace_iterative(history=[])` appends one of these per phase per
    iteration. ``history=None`` -- the default -- must change **not one
    link**, the same guarantee
    ``test_recording_does_not_change_a_single_link`` pins for
    `sarcomere.trace`'s ``record``.

    Attributes
    ----------
    chains : list of list of int
        Full snapshot **after** this phase, so the last entry of the history
        equals the returned chains.
    added : list of int
        Object indices created by local re-detection in this step.
    accepted : list of (chain_id, i, j, k)
        Links made. ``k`` is the step multiple: ``k > 1`` is a bridge.
    windows : list of dict
        **Every** search window, whatever its outcome: centre, axis,
        half-lengths, chain, end, k, outcome and reason. This is the layer
        that says why a chain stopped where it did.
    released : list of (chain_id, obj, neighbour, to_chain_id)
        One entry per **link broken** in `contend`, not one per disk: an
        interior disk splits its chain and so breaks two. ``obj`` is the
        disputed disk and ``neighbour`` the end of the link that was cut, so
        the pair is a real segment the GUI can draw. Recording only the disk
        left the layer drawing zero-length paths, which is degenerate
        geometry for a Shapes layer as well as showing nothing.
    dropped : list of (chain, score)
        Chains pruned here, with the score that condemned them.
    scores : dict
        ``chain_id -> {'score': float, <term>: float, ...}`` -- the full
        breakdown, so a score is never a single unexplained number.
    """

    iteration: int
    phase: str
    chains: list = field(default_factory=list)
    added: list = field(default_factory=list)
    accepted: list = field(default_factory=list)
    windows: list = field(default_factory=list)
    released: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Small geometry helpers, all in the atan2(dy, dx) mod 180 convention
# --------------------------------------------------------------------------

def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    return np.asarray(v, float) / n if n > 1e-12 else np.array([0.0, 0.0])


def _ang(v):
    """Axial angle of a vector, degrees mod 180 from the column (x) axis."""
    return float(np.degrees(np.arctan2(v[0], v[1])) % 180.0)


def _bend(a, b, c):
    """Interior angle at ``b``, in degrees: 180 is dead straight."""
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    cosang = float(np.dot(v1, v2) /
                   (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))


def _tls_axis(pts):
    """Total-least-squares direction of a point set, as a unit ``(dy, dx)``.

    The same SVD idiom `sarcomere.zline_objects` fits a skeleton with, so a
    vertical chain is not a special case.
    """
    a = np.asarray(pts, float)
    if len(a) < 2:
        return np.array([0.0, 0.0])
    return _unit(np.linalg.svd(a - a.mean(0), full_matrices=False)[2][0])


# --------------------------------------------------------------------------
# Chain state
# --------------------------------------------------------------------------

class _Chain:
    """An ordered run of object indices, plus everything derived from it.

    Every derived quantity is recomputed on change and every one is reported
    to the GUI as its own column, so the score is never a black box -- you can
    see which term condemned a chain.
    """

    def __init__(self, cid, idx, ctx, born=0):
        self.cid = int(cid)
        self.idx = list(idx)
        self.ctx = ctx
        self.born = int(born)
        self._terms = None

    # -- basics ----------------------------------------------------------
    def __len__(self):
        return len(self.idx)

    def touch(self):
        self._terms = None

    def pts(self, which=None):
        return self.ctx.pos(self.idx if which is None else which)

    def links(self):
        return list(zip(self.idx[:-1], self.idx[1:]))

    # -- derived quantities ----------------------------------------------
    def axis(self, end):
        """Unit direction at ``end`` (0 = head, -1 = tail), pointing *out*.

        A TLS fit over the last `FIT_K` centroids at that end, signed away
        from the chain. Fitting rather than taking the last link is what
        keeps a single noisy centroid from aiming the whole prediction.
        """
        k = min(self.ctx.fit_k, len(self.idx))
        sub = self.idx[:k] if end == 0 else self.idx[-k:]
        u = _tls_axis(self.pts(sub))
        if not u.any():
            return u
        tip = self.ctx.pos(self.idx[0] if end == 0 else self.idx[-1])
        inner = self.ctx.pos(sub[-1] if end == 0 else sub[0])
        return u if float(np.dot(u, tip - inner)) >= 0 else -u

    def steps(self):
        """Link lengths in pixels, with a bridged link divided by its span.

        A ``k > 1`` link spans ``k`` whole sarcomere spacings, so charging its
        full length to the spacing statistic is wrong twice over: it inflates
        the chain's median step, which aims the next prediction too far, and
        it inflates the CV, which is the score term that would then condemn a
        chain **for having successfully crossed a gap**. Measured on the
        crossing case in `tests/test_myofibril.py`, that alone was enough for
        a three-disk fragment to take a disk back off a seven-disk chain.

        ``k`` is recovered as the nearest whole multiple of the chain's own
        unbridged median, which is the same test `sarcomere.trace` applies
        before it will bridge at all.
        """
        P = self.pts()
        if len(P) < 2:
            return np.zeros(0)
        d = np.hypot(*(P[1:] - P[:-1]).T)
        links = self.links()
        marked = [i for i, (a, b) in enumerate(links)
                  if (min(a, b), max(a, b)) in self.ctx.bridges]
        if not marked:
            return d
        plain = [d[i] for i in range(len(links)) if i not in marked]
        m = float(np.median(plain)) if plain else self.ctx.default_step
        out = np.array(d, float)
        for i in marked:
            out[i] = d[i] / max(round(d[i] / max(m, 1e-9)), 1)
        return out

    def step(self):
        """The chain's **own** median link length, in pixels.

        `sarcomere.chain_step`'s quantity, and the reason growth does not read
        its spacing off the distance gate. §19.5 measured that circularity;
        this is the departure from it.
        """
        d = self.steps()
        return float(np.median(d)) if d.size else self.ctx.default_step

    def cv(self):
        d = self.steps()
        if d.size < 2 or d.mean() <= 0:
            # A two-disk chain has one spacing and therefore no variation to
            # measure. It is not credited for regularity it never showed --
            # the length term is what holds it down.
            return 0.0
        return float(d.std() / d.mean())

    def bend(self):
        """Mean interior bend angle; 180 is dead straight."""
        P = self.pts()
        if len(P) < 3:
            return 180.0
        return float(np.mean([_bend(P[i - 1], P[i], P[i + 1])
                              for i in range(1, len(P) - 1)]))

    def dir_agree(self):
        """Fraction of links within ``dir_tol`` of the local `dir_map`.

        ``None`` where the map names no direction over any link -- the term
        then drops out of the score entirely rather than scoring zero, because
        "the spectrum has no opinion here" is not evidence against a chain.
        """
        offs = [o for o in (self.ctx.dir_offset(a, b) for a, b in self.links())
                if o is not None]
        if not offs:
            return None
        return float(np.mean([o <= self.ctx.dir_tol for o in offs]))

    def resp(self):
        """Mean stage-1 response at the member centroids, or None."""
        if self.ctx.resp is None:
            return None
        return float(np.mean([self.ctx.response_at(i) for i in self.idx]))

    def resp_median(self):
        """Median response over the chain, the floor growth is measured against.

        The median, not the mean, and over the whole chain: a chain that has
        already grown a weak end should not have that end drag its own
        standard down and let the next one in.
        """
        if self.ctx.resp is None:
            return None
        return float(np.median([self.ctx.response_at(i) for i in self.idx]))

    def perp(self):
        """Mean angle between a link and the local ridge angle, 0-90, or None.

        `sarcomere.stage1` computes a per-pixel ridge orientation for the
        ``'ridge'`` and ``'hybrid'`` filters, `sarcomere.detect` returns it as
        ``resp_ang``, and **nothing has ever consumed it**. It bears on
        §20.12: `dir_map` is single-valued per 64-px patch and cannot separate
        a chain running *along* a z-line from one crossing sarcomeres, while
        this is per-pixel and measures the z-line's own long axis -- a real
        link crosses it, a fake chain along a z-line runs parallel to it.

        This is **not** the structure tensor §20.11 rejected; that was
        measured at chance (44.6° against an ideal 90°) and this is a
        different estimator with its own selectivity argument. It is
        nonetheless unmeasured here, which is why `DEFAULT_WEIGHTS` gives it
        weight zero.
        """
        if self.ctx.resp_ang is None:
            return None
        vals = []
        for a, b in self.links():
            pa, pb = self.ctx.pos(a), self.ctx.pos(b)
            r = self.ctx.angle_at((pa + pb) / 2.0)
            if r is not None:
                vals.append(axis_diff(_ang(pb - pa), r))
        return float(np.mean(vals)) if vals else None

    # -- the score -------------------------------------------------------
    def terms(self):
        """Every score term, plus the weighted score. Cached until `touch`.

        ``score = sum(w_i * term_i) / sum(w_i)`` over the terms that have a
        value. A term whose input is unavailable -- no `dir_map`, no response
        image -- drops out of **both** sums rather than scoring zero, so
        withholding an input never condemns a chain.
        """
        if self._terms is not None:
            return self._terms
        cv_ref = max(self.ctx.cv_ref, 1e-9)
        raw = dict(
            length=min(len(self.idx) / max(self.ctx.n_ref, 1), 1.0),
            straight=float(np.clip((self.bend() - 90.0) / 90.0, 0.0, 1.0)),
            spacing=1.0 - min(self.cv() / cv_ref, 1.0),
            direction=self.dir_agree(),
            response=None, perp=None)
        r = self.resp()
        if r is not None:
            raw['response'] = float(np.clip(r / max(self.ctx.thresh, 1e-9),
                                            0.0, 1.0))
        p = self.perp()
        if p is not None:
            raw['perp'] = float(np.clip(p / 90.0, 0.0, 1.0))

        num = den = 0.0
        for k, v in raw.items():
            w = float(self.ctx.weights.get(k, 0.0))
            if v is None or w == 0.0:
                continue
            num += w * v
            den += w
        out = {k: (float(v) if v is not None else float('nan'))
               for k, v in raw.items()}
        # No weighted term at all means nothing was asked of the chain, so
        # nothing has been shown against it: 1.0, not 0.0, which would prune
        # every chain the moment the weights were all zeroed.
        out['score'] = float(num / den) if den > 0 else 1.0
        out['n'] = len(self.idx)
        out['born'] = self.born
        # The raw quantities behind the terms, so the GUI table can show a
        # bend in degrees and a spacing in microns rather than only the
        # normalised term. Underscored: they are reported, not scored.
        out['_bend'] = self.bend()
        out['_cv'] = self.cv()
        out['_step_px'] = self.step()
        out['_step_um'] = self.step() * self.ctx.px_um
        self._terms = out
        return out

    def score(self):
        return self.terms()['score']


# --------------------------------------------------------------------------
# The shared context: positions, images, lookups, parameters
# --------------------------------------------------------------------------

class _Ctx:
    """Everything a chain needs that is not its own list of indices."""

    def __init__(self, objs, px_um, resp, resp_ang, thresh, dir_map,
                 dir_stride, dir_off, dir_tol, weights, n_ref, cv_ref,
                 fit_k, default_step, shape, bridges, dir_lock=None):
        self.objs = objs
        # The live set of bridged index pairs, shared with the tracer so a
        # chain can tell a spanned gap from an irregular spacing.
        self.bridges = bridges
        self.px_um = float(px_um)
        self.resp = resp
        self.resp_ang = resp_ang
        self.thresh = float(thresh)
        self.dir_map = dir_map
        self.dir_stride = float(dir_stride)
        self.dir_off = float(dir_off)
        self.dir_tol = float(dir_tol)
        #: Which cells of `dir_map` a hand-drawn hint governs, or None. See
        #: `napari_pipeline.dir_hints` and `dir_offset_at`.
        self.dir_lock = None if dir_lock is None else np.asarray(dir_lock,
                                                                 bool)
        self.weights = dict(weights)
        self.n_ref = int(n_ref)
        self.cv_ref = float(cv_ref)
        self.fit_k = int(fit_k)
        self.default_step = float(default_step)
        self.shape = shape
        self.iteration = 0
        self._pts = [(float(o['y']), float(o['x'])) for o in objs]
        self._tree = None

    # -- geometry --------------------------------------------------------
    def pos(self, i):
        if np.isscalar(i):
            return np.array(self._pts[int(i)], float)
        return np.array([self._pts[int(k)] for k in i], float)

    @property
    def n(self):
        return len(self._pts)

    def add_object(self, o):
        """Append a re-detected object and invalidate the search tree."""
        self.objs.append(o)
        self._pts.append((float(o['y']), float(o['x'])))
        self._tree = None
        return len(self._pts) - 1

    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(np.array(self._pts, float))
        return self._tree

    # -- image lookups ---------------------------------------------------
    def _at(self, arr, y, x):
        r, c = int(round(y)), int(round(x))
        if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
            v = float(arr[r, c])
            return v if np.isfinite(v) else None
        return None

    def response_at(self, i):
        y, x = self._pts[int(i)]
        v = self._at(self.resp, y, x)
        return 0.0 if v is None else v

    def angle_at(self, p):
        if self.resp_ang is None:
            return None
        return self._at(self.resp_ang, p[0], p[1])

    def inside(self, p):
        if self.shape is None:
            return True
        return (0 <= p[0] < self.shape[0]) and (0 <= p[1] < self.shape[1])

    # -- the spectral direction map, read exactly as `trace` reads it -----
    def _local_dirs(self, y, x):
        """Every patch direction measured **over** this point (§20.15).

        `fibril_direction` strides by half a patch, so a point lies inside up
        to four windows and the angle describes the window, not its centre.
        Same rescue-only contract as `sarcomere.trace`: where no patch is
        *centred* here the map says nothing at all.
        """
        if self.dir_map is None:
            return []
        patch_px = 2.0 * self.dir_off
        out = []
        i0 = max(0, int(np.ceil((y - patch_px) / self.dir_stride)))
        j0 = max(0, int(np.ceil((x - patch_px) / self.dir_stride)))
        for i in range(i0, min(self.dir_map.shape[0],
                               int(y // self.dir_stride) + 1)):
            for j in range(j0, min(self.dir_map.shape[1],
                                   int(x // self.dir_stride) + 1)):
                a = float(self.dir_map[i, j])
                if np.isfinite(a):
                    out.append(a)
        return out

    def _locked_dirs(self, y, x):
        """Every hand-drawn angle governing this point (`dir_lock`).

        Covering patches count, not just the centred one. That is the same
        departure from §20.15's rescue-only contract that `sarcomere.trace`
        makes for a hint, and for the same reason: a hand-drawn axis is not
        the weak evidence an off-centre spectral estimate is, and §21.10
        measured 67% of chains sitting where the spectrum says nothing.
        """
        if self.dir_lock is None or self.dir_map is None:
            return []
        patch_px = 2.0 * self.dir_off
        out = []
        i0 = max(0, int(np.ceil((y - patch_px) / self.dir_stride)))
        j0 = max(0, int(np.ceil((x - patch_px) / self.dir_stride)))
        for i in range(i0, min(self.dir_lock.shape[0],
                               int(y // self.dir_stride) + 1)):
            for j in range(j0, min(self.dir_lock.shape[1],
                                   int(x // self.dir_stride) + 1)):
                if self.dir_lock[i, j]:
                    a = float(self.dir_map[i, j])
                    if np.isfinite(a):
                        out.append(a)
        return out

    def dir_offset_at(self, mid, conn):
        """Smallest departure of a link angle from any direction over it.

        ``None`` where the map has no opinion. The minimum, not the mean: two
        overlapping patches that disagree are two structures, and a link only
        has to follow one.

        A **hand-drawn** patch is consulted first and alone: where one governs
        this point the spectral angles of unlocked neighbours do not get to
        dilute it, and no patch has to be *centred* here for it to speak.
        This reaches both the ``direction`` growth reason and the
        ``direction`` score term.
        """
        drawn = self._locked_dirs(mid[0], mid[1])
        if drawn:
            return float(min(axis_diff(conn, a) for a in drawn))
        if self.dir_map is None:
            return None
        i = int(round((mid[0] - self.dir_off) / self.dir_stride))
        j = int(round((mid[1] - self.dir_off) / self.dir_stride))
        if not (0 <= i < self.dir_map.shape[0] and
                0 <= j < self.dir_map.shape[1]):
            return None
        near = float(self.dir_map[i, j])
        if not np.isfinite(near):
            return None
        angs = self._local_dirs(mid[0], mid[1])
        if near not in angs:
            angs = angs + [near]
        return float(min(axis_diff(conn, a) for a in angs))

    def dir_offset(self, a, b):
        pa, pb = self.pos(a), self.pos(b)
        return self.dir_offset_at((pa + pb) / 2.0, _ang(pb - pa))


# --------------------------------------------------------------------------
# The tracer
# --------------------------------------------------------------------------

def trace_iterative(
        objs, px_um=0.18, resp=None, resp_ang=None, shape=None,
        thresh=sarc.DEFAULT_THRESHOLD,
        dir_map=None, dir_stride=sarc.STRIDE_PX,
        dir_off=sarc.PATCH_PX / 2.0, dir_tol=sarc.DIR_TOL_DEG,
        dir_lock=None,
        sl_um=sarc.DEFAULT_SL_UM,
        seed_min_len=SEED_MIN_LEN, seed_score_min=SEED_SCORE_MIN,
        grow_along_um=GROW_ALONG_UM, grow_across_um=GROW_ACROSS_UM,
        grow_max_k=GROW_MAX_K, grow_bend_min=GROW_BEND_MIN,
        grow_redetect=False, grow_thresh_frac=GROW_THRESH_FRAC,
        grow_min_area_um2=GROW_MIN_AREA_UM2,
        grow_resp_frac=GROW_RESP_FRAC,
        contend_margin=CONTEND_MARGIN, contend_max=CONTEND_MAX,
        prune_score_min=PRUNE_SCORE_MIN, max_iters=MAX_ITERS,
        weights=None, n_ref=N_REF, cv_ref=CV_REF, fit_k=FIT_K,
        seed_dir_yields=SEED_DIR_YIELDS,
        history=None, seed_kw=None):
    """Seed few and confident, then let each chain's own evidence widen its gates.

    The loop is four phases to a fixed point or ``max_iters``:

    **seed** — `sarcomere.trace` unchanged, run over the objects nothing owns
    yet, keeping only chains of at least ``seed_min_len`` that clear
    ``seed_score_min``. Everything else's disks return to the free pool. The
    audited reciprocal-support test is deliberately reused as the seeding rule
    rather than replaced: §20.9 measured it as the thing that discriminates.

    **grow** — at each chain end, predict ``P_end + k * step * u`` from the
    chain's **own** axis and **own** median spacing and search an anisotropic
    window, ``grow_along_um`` along the axis by ``grow_across_um`` across it.
    ``k`` runs 1..``grow_max_k`` so a missing z-disk is spanned natively; a
    ``k > 1`` link is a bridge and is excluded from the returned sarcomeres.
    If no object sits in the window and ``grow_redetect`` is on -- **it is
    off by default, and AUDIT §21.3 says leave it off** -- the stage-1
    response is thresholded **inside that window only** at
    ``grow_thresh_frac * thresh`` and the largest component of at least
    ``grow_min_area_um2`` becomes a new object with ``origin='grown'``. It is
    kept, off, because the mechanism is worth being able to see and because
    the number that condemns it is worth being able to reproduce.

    A candidate must also carry ``grow_resp_frac`` of the chain's **own**
    median stage-1 response, which is what stops a chain trailing off into
    noise at its ends (§21.9).

    **contend** — where the wanted disk is already claimed, the scores are
    compared. A grower exceeding the owner by ``contend_margin`` takes it; the
    owner splits, and fragments of two or more re-enter as chains. A per-disk
    ``contend_max`` cap is what guarantees termination.

    **prune** — chains below ``prune_score_min`` are dropped and their disks
    return free, so a later iteration can rebuild them differently. A chain
    that would come back **identical** is not re-seeded, which is what stops
    prune and seed oscillating forever.

    Parameters
    ----------
    objs : list of dict
        `sarcomere.zline_objects`' output. Not mutated -- a copy is grown.
    resp, resp_ang : ndarray or None
        Stage-1 response and its per-pixel ridge angle, from
        `sarcomere.stage1`. Without ``resp`` there is no local re-detection
        and the ``response`` score term drops out; without ``resp_ang`` the
        ``perp`` term drops out.
    dir_lock : ndarray of bool or None
        Which cells of ``dir_map`` a **hand-drawn** fibril axis governs --
        `dir_hints.rasterize` paints it and `dir_hints.merge` writes the
        angles into ``dir_map`` itself, so this only says which cells are
        authoritative. Left ``None`` -- the default -- **not one link
        changes**, and it is passed through to the seeding `sarcomere.trace`
        as well, so a hint constrains the seeds it constrains the growth of.

        It exists because both halves of §21.8-§21.12 route through
        ``dir_map``: where several myofibrils run in parallel their lateral
        packing lands in the same spectral band as the striation, so the
        argmax can return the packing angle and the ``direction`` rule then
        *endorses* a chain laid across the bundle; and where the map is NaN
        -- 67% of chains, §21.10 -- nothing constrains at all. See
        `napari_pipeline.dir_hints`.
    history : list or None
        Left ``None`` this function behaves exactly as it does without the
        parameter -- **not one link changes**. Pass a list and it is filled
        with one `Step` per phase-execution.
    seed_dir_yields : bool
        Whether a seed chain may overrule the spectral direction map by
        disagreeing with it. Default **False**, against `sarcomere.trace`'s
        own default of True -- see `SEED_DIR_YIELDS` for the measurement.
    seed_kw : dict or None
        Passed through to `sarcomere.trace`; use it to reach ``d_lo_um``,
        ``d_hi_um``, ``reciprocal`` and the rest. Anything set here wins over
        ``seed_dir_yields``.

    Returns
    -------
    dict
        ``chains`` (ordered object indices), ``sarc`` ((i, j, µm), bridges
        excluded), ``bridges``, ``objs`` (the input plus any re-detected
        object, each carrying ``origin``), ``scores`` (chain id -> the full
        term breakdown), ``ids`` (the chain id of each returned chain, so a
        row of the GUI table can be traced back through the history), and
        ``iterations``.
    """
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    seed_kw = dict(seed_kw or {})
    objs = [dict(o) for o in objs]
    for o in objs:
        o.setdefault('origin', 'detected')

    bridges = set()             # (min, max) index pairs spanning a gap
    ctx = _Ctx(objs, px_um, resp, resp_ang, thresh, dir_map, dir_stride,
               dir_off, dir_tol, weights, n_ref, cv_ref, fit_k,
               sl_um / px_um, shape, bridges, dir_lock=dir_lock)

    along_px = max(grow_along_um / px_um, 1.0)
    across_px = max(grow_across_um / px_um, 1.0)
    min_area_px = max(int(grow_min_area_um2 / px_um ** 2), 2)

    chains = {}                 # cid -> _Chain
    owner = {}                  # object index -> cid
    contended = {}              # object index -> how often it changed hands
    dropped_sigs = set()        # chains prune threw away, so seed can't loop
    seen_states = set()
    next_cid = [0]

    # -- bookkeeping -----------------------------------------------------
    def sig_of(idx):
        """A chain's identity, direction-free: the same run either way round."""
        t = tuple(idx)
        return min(t, t[::-1])

    def state_sig():
        return tuple(sorted(sig_of(c.idx) for c in chains.values()))

    def add_chain(idx, born):
        cid = next_cid[0]
        next_cid[0] += 1
        ch = _Chain(cid, idx, ctx, born)
        chains[cid] = ch
        for i in idx:
            owner[i] = cid
        return ch

    def drop_chain(cid):
        ch = chains.pop(cid)
        for i in ch.idx:
            if owner.get(i) == cid:
                del owner[i]
        for a, b in ch.links():
            bridges.discard((min(a, b), max(a, b)))
        return ch

    def free_indices():
        return [i for i in range(ctx.n) if i not in owner]

    def record(step):
        if history is not None:
            step.chains = [list(chains[c].idx) for c in sorted(chains)]
            step.scores = {c: dict(chains[c].terms()) for c in sorted(chains)}
            history.append(step)

    # -- phase 1: seed ---------------------------------------------------
    def phase_seed(it):
        step = Step(iteration=it, phase='seed')
        free = free_indices()
        if len(free) >= 2:
            sub = [objs[i] for i in free]
            kw = dict(seed_kw)
            kw.setdefault('dir_yields', seed_dir_yields)
            kw.setdefault('shape', shape)
            kw.setdefault('dir_map', dir_map)
            kw.setdefault('dir_stride', dir_stride)
            kw.setdefault('dir_off', dir_off)
            kw.setdefault('dir_tol', dir_tol)
            kw.setdefault('dir_lock', dir_lock)
            kw.setdefault('sl_um', sl_um)
            sub_chains, _sarc, sub_bridges = sarc.trace(sub, px_um, **kw)
            sub_bridge = {(min(a, b), max(a, b)) for a, b in sub_bridges}
            for c in sub_chains:
                idx = [free[k] for k in c]
                if len(idx) < seed_min_len or sig_of(idx) in dropped_sigs:
                    continue
                ch = _Chain(-1, idx, ctx, it)
                if ch.score() < seed_score_min:
                    if history is not None:
                        step.dropped.append((list(idx), ch.score()))
                    continue
                real = add_chain(idx, it)
                for a, b in zip(c[:-1], c[1:]):
                    if (min(a, b), max(a, b)) in sub_bridge:
                        u, v = free[a], free[b]
                        bridges.add((min(u, v), max(u, v)))
                    if history is not None:
                        step.accepted.append(
                            (real.cid, free[a], free[b],
                             2 if (min(a, b), max(a, b)) in sub_bridge else 1))
        record(step)

    # -- phase 2: grow ---------------------------------------------------
    def redetect(centre, u, k):
        """Threshold the stage-1 response inside one window and label it.

        Returns the new object index, or ``None``. **The global threshold is
        untouched**; what makes a lower one affordable here is that the window
        is a fraction of a sarcomere across and is conditioned on evidence the
        chain has already earned. §19.9's finding -- that a threshold which
        passes a fixed fraction of the input cannot tell actinin from collagen
        -- is about the global gate, and this is not it.
        """
        if ctx.resp is None:
            return None, 'below_thresh'
        h, w = ctx.resp.shape
        rad = int(np.ceil(np.hypot(along_px, across_px))) + 1
        r0 = max(int(centre[0]) - rad, 0)
        r1 = min(int(centre[0]) + rad + 1, h)
        c0 = max(int(centre[1]) - rad, 0)
        c1 = min(int(centre[1]) + rad + 1, w)
        if r1 - r0 < 2 or c1 - c0 < 2:
            return None, 'no_candidate'
        yy, xx = np.mgrid[r0:r1, c0:c1]
        dy, dx = yy - centre[0], xx - centre[1]
        up = np.array([-u[1], u[0]])
        inside = ((np.abs(dy * u[0] + dx * u[1]) <= along_px) &
                  (np.abs(dy * up[0] + dx * up[1]) <= across_px))
        sub = np.asarray(ctx.resp[r0:r1, c0:c1], float)
        hit = inside & np.isfinite(sub) & (sub >= grow_thresh_frac * thresh)
        if not hit.any():
            return None, 'below_thresh'
        lab, nlab = ndi.label(hit)
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        best = int(np.argmax(counts))
        if counts[best] < min_area_px:
            return None, 'below_thresh'
        piece = lab == best
        ys, xs = np.nonzero(piece)
        cy = float(ys.mean() + r0)
        cx = float(xs.mean() + c0)
        # A blob leaking into the window from an object that already exists is
        # not a new z-disk; that object was refused by a rule, and inventing a
        # duplicate of it beside itself would be the worst kind of growth.
        d, j = ctx.tree().query([cy, cx])
        if float(d) <= max(1.5, 0.25 * along_px):
            return None, 'no_candidate'
        obj = dict(y=cy, x=cx, area=int(piece.sum()), skel=0, ang=float('nan'),
                   major=float(max(np.ptp(ys), np.ptp(xs)) + 1), round=True,
                   origin='grown')
        return ctx.add_object(obj), None

    def window(ch, end, k, step_px):
        """One search window: where it looks, what it finds, why it gives up.

        Returns ``(candidate, claimed_by, cost, record_dict)``; ``candidate``
        is None when the window came back empty and ``record_dict['reason']``
        names the furthest check any candidate reached.
        """
        med = ch.resp_median()
        floor = (None if med is None or grow_resp_frac <= 0
                 else grow_resp_frac * med)
        u = ch.axis(end)
        tip_i = ch.idx[0] if end == 0 else ch.idx[-1]
        inner_i = ch.idx[1] if end == 0 else ch.idx[-2]
        tip = ctx.pos(tip_i)
        centre = tip + k * step_px * u
        up = np.array([-u[1], u[0]])
        rec = dict(iteration=ctx.iteration, chain=ch.cid, end=int(end), k=int(k),
                   centre=(float(centre[0]), float(centre[1])),
                   axis=_ang(u), along=float(along_px), across=float(across_px),
                   outcome='refused', reason='no_candidate', target=None)
        if not u.any() or not ctx.inside(centre):
            # Off the edge of the image: growth stops, and says so.
            return None, None, None, rec

        rank = _REASON_RANK['no_candidate']
        best = None
        radius = float(np.hypot(along_px, across_px)) * 1.5
        for j in sorted(ctx.tree().query_ball_point(centre, radius)):
            if j == tip_i or j == inner_i:
                continue
            if owner.get(j) == ch.cid:
                continue                       # already ours: not a candidate
            d = ctx.pos(j) - centre
            across = abs(float(np.dot(d, up)))
            along = abs(float(np.dot(d, u)))
            why = None
            if across > across_px:
                why = 'across'
            elif along > along_px:
                why = 'along'
            elif _bend(ctx.pos(inner_i), tip, ctx.pos(j)) <= grow_bend_min:
                why = 'bend'
            elif floor is not None and ctx.response_at(j) < floor:
                why = 'below_thresh'
            else:
                off = ctx.dir_offset_at((tip + ctx.pos(j)) / 2.0,
                                        _ang(ctx.pos(j) - tip))
                if off is not None and off > dir_tol:
                    why = 'direction'
                elif j in owner:
                    why = 'claimed'
            if why is not None:
                if _REASON_RANK[why] > rank:
                    rank, rec['reason'], rec['target'] = _REASON_RANK[why], why, j
                if why != 'claimed':
                    continue
            resp_term = 0.0
            if ctx.resp is not None:
                resp_term = 1.0 - float(np.clip(
                    ctx.response_at(j) / max(thresh, 1e-9), 0.0, 1.0))
            cost = ((along / along_px) ** 2 + (across / across_px) ** 2 +
                    (1.0 - _bend(ctx.pos(inner_i), tip, ctx.pos(j)) / 180.0) +
                    resp_term)
            cand = (cost, j, owner.get(j))
            if best is None or cand < best:
                best = cand
        if best is None:
            return None, None, None, rec
        cost, j, claimed_by = best
        if claimed_by is None:
            rec['outcome'] = 'accepted'
            rec['reason'] = ''
            rec['target'] = j
        else:
            rec['reason'], rec['target'] = 'claimed', j
        return j, claimed_by, cost, rec

    def phase_grow(it, requests):
        step = Step(iteration=it, phase='grow')
        for cid in sorted(chains):
            ch = chains.get(cid)
            if ch is None:
                continue
            step_px = ch.step()
            for end in (0, -1):
                if len(ch) < 2:
                    continue
                took = False
                claims = []
                # `k` ascends and each step is *finished* before the next is
                # tried: an existing object first, then a local re-detection
                # in the same window. Re-detecting at k=1 is a better
                # explanation of a gap than bridging to something at k=2, and
                # looking for every existing object first would make the
                # re-detection branch unreachable whenever anything at all sat
                # further out.
                for k in range(1, grow_max_k + 1):
                    j, claimed_by, cost, rec = window(ch, end, k, step_px)
                    if history is not None:
                        step.windows.append(rec)
                    if j is not None and claimed_by is None:
                        attach(ch, end, j, k, step, it)
                        took = True
                        break
                    if j is not None:
                        # Deferred to `contend`, which is the only phase that
                        # may undo someone else's link -- growth never does it
                        # inline. A free candidate further out is still
                        # preferred to a fight, so the loop continues.
                        claims.append((cost, cid, claimed_by, j, k, end))
                        continue
                    if not grow_redetect or ctx.resp is None:
                        continue
                    u = ch.axis(end)
                    tip = ctx.pos(ch.idx[0] if end == 0 else ch.idx[-1])
                    centre = tip + k * step_px * u
                    if not u.any() or not ctx.inside(centre):
                        break
                    new, why = redetect(centre, u, k)
                    if history is not None:
                        step.windows.append(dict(
                            iteration=it, chain=cid, end=int(end), k=int(k),
                            centre=(float(centre[0]), float(centre[1])),
                            axis=_ang(u), along=float(along_px),
                            across=float(across_px),
                            outcome='redetected' if new is not None else 'refused',
                            reason='' if new is not None else why, target=new))
                    if new is not None:
                        if history is not None:
                            step.added.append(new)
                        attach(ch, end, new, k, step, it)
                        took = True
                        break
                if not took and claims:
                    requests.append(sorted(claims)[0])
        record(step)
        return step

    def attach(ch, end, j, k, step, it):
        if end == 0:
            tip = ch.idx[0]
            ch.idx.insert(0, j)
        else:
            tip = ch.idx[-1]
            ch.idx.append(j)
        owner[j] = ch.cid
        ch.touch()
        if k > 1:
            bridges.add((min(tip, j), max(tip, j)))
        if history is not None:
            step.accepted.append((ch.cid, tip, j, int(k)))

    # -- phase 3: contend ------------------------------------------------
    def phase_contend(it, requests):
        step = Step(iteration=it, phase='contend')
        for cost, cid, owner_cid, j, k, end in sorted(requests):
            ch = chains.get(cid)
            oc = chains.get(owner_cid)
            if ch is None or oc is None or owner.get(j) != owner_cid:
                continue
            if contended.get(j, 0) >= contend_max:
                continue                      # the cap that ends the loop
            if ch.score() <= oc.score() + contend_margin:
                if history is not None:
                    step.windows.append(dict(
                        iteration=it, chain=cid, end=int(end), k=int(k),
                        centre=(float(ctx.pos(j)[0]), float(ctx.pos(j)[1])),
                        axis=_ang(ch.axis(end)), along=float(along_px),
                        across=float(across_px), outcome='refused',
                        reason='contend_lost', target=j))
                continue
            # The owner gives it up. An interior disk splits the owner in two;
            # fragments of two or more re-enter as chains and a lone disk
            # returns to the free pool, so nothing is silently destroyed.
            idx = list(oc.idx)
            pos = idx.index(j)
            left, right = idx[:pos], idx[pos + 1:]
            if history is not None:
                # The links actually cut, so the layer draws segments rather
                # than a point pretending to be one. An interior disk cuts
                # two; an end disk cuts one.
                for frag in (left, right):
                    if frag:
                        step.released.append(
                            (owner_cid, int(j),
                             int(frag[-1] if frag is left else frag[0]), cid))
            drop_chain(owner_cid)
            for frag in (left, right):
                if len(frag) >= 2:
                    add_chain(frag, it)
            contended[j] = contended.get(j, 0) + 1
            attach(ch, end, j, k, step, it)
        record(step)

    # -- phase 4: prune --------------------------------------------------
    def phase_prune(it):
        step = Step(iteration=it, phase='prune')
        for cid in sorted(chains):
            ch = chains[cid]
            if ch.score() >= prune_score_min and len(ch) >= 2:
                continue
            if history is not None:
                step.dropped.append((list(ch.idx), ch.score()))
            dropped_sigs.add(sig_of(ch.idx))
            drop_chain(cid)
        record(step)

    # -- the loop --------------------------------------------------------
    iterations = 0
    for it in range(int(max_iters)):
        ctx.iteration = it
        iterations = it + 1
        phase_seed(it)
        requests = []
        phase_grow(it, requests)
        phase_contend(it, requests)
        phase_prune(it)
        sig = state_sig()
        if sig in seen_states:
            # Either a fixed point, or prune and seed trading the same chain
            # back and forth. Both are done; neither is progress.
            break
        seen_states.add(sig)

    out_ids = sorted(chains)
    out = [list(chains[c].idx) for c in out_ids]
    sarcs = []
    for c in out:
        for a, b in zip(c[:-1], c[1:]):
            if (min(a, b), max(a, b)) in bridges:
                continue
            sarcs.append((a, b, float(np.hypot(*(ctx.pos(a) - ctx.pos(b))))
                          * px_um))
    return dict(chains=out, sarc=sarcs,
                bridges=sorted(p for p in bridges
                               if any(p[0] in c and p[1] in c for c in out)),
                objs=objs, ids=out_ids,
                scores={c: dict(chains[c].terms()) for c in out_ids},
                iterations=iterations)
