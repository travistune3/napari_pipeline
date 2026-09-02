"""Visual check on the ECM orientation field that feeds Adhesion-Matrix Angle Deviation.

Draws, per image:
  1. the ECM intensity with the structure-tensor orientation as a quiver, one
     stick per PATCH px, drawn only where the energy gate passes (that gate is
     what the metric itself uses), length scaled by local coherence;
  2. orientation as hue with coherence as saturation, so the whole field is
     visible at once rather than sampled;
  3. a zoom crop with the adhesion major axes drawn over the ECM sticks -- the
     panel that actually lets you judge whether "aligned" looks aligned.

Images are chosen to span ECM coverage, so a matrix that fills the frame can be
compared against a sparse one.

Usage:  python check.py [<project_folder>] [<output_dir>] [n_images]
"""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops

from napari_pipeline.analysis import (_extract, _ecm_orientation_field,
                                      _ECM_ORIENT_ENERGY_FRAC)
from napari_pipeline.analysis import _structure_tensor

PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'project_folder_bella_summer_2026'
OUT  = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / 'output'
NIMG = int(sys.argv[3]) if len(sys.argv) > 3 else 6
HERE = Path(__file__).parent
PATCH = 24          # quiver spacing, px
CROP  = 260         # zoom crop side, px


def coherence(ecm_raw, sigma=2.0, rho_sigma=6.0):
    """(l1-l2)/(l1+l2) from the same tensor the orientation comes from."""
    Jxx, Jyy, Jxy = _structure_tensor(ecm_raw, sigma, rho_sigma)
    tr = Jxx + Jyy
    det_term = np.sqrt(np.maximum((Jxx - Jyy) ** 2 + 4 * Jxy ** 2, 0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.nan_to_num(det_term / tr), tr


def lic(theta, mask, length=13, seed=0):
    """Line-integral convolution: smear white noise ALONG the orientation field.

    The result reads like the structure itself -- streaks run the way the
    matrix runs -- so it can be judged by eye without decoding a colour key.
    Orientation is axial (mod pi), so at each step the direction vector is
    flipped when it disagrees with the step before, keeping a streamline from
    reversing on itself.
    """
    from scipy.ndimage import map_coordinates
    rng = np.random.default_rng(seed)
    noise = rng.random(theta.shape).astype(np.float32)
    H, W = theta.shape
    gr, gc = np.mgrid[0:H, 0:W].astype(np.float32)
    vr0, vc0 = np.sin(theta).astype(np.float32), np.cos(theta).astype(np.float32)

    acc = noise.copy()
    wsum = np.ones_like(noise)
    for sign in (1.0, -1.0):
        r, c = gr.copy(), gc.copy()
        pr, pc = sign * vr0, sign * vc0
        for _ in range(length):
            ri = np.clip(np.rint(r), 0, H - 1).astype(np.intp)
            ci = np.clip(np.rint(c), 0, W - 1).astype(np.intp)
            vr, vc = vr0[ri, ci], vc0[ri, ci]
            flip = (vr * pr + vc * pc) < 0
            vr = np.where(flip, -vr, vr)
            vc = np.where(flip, -vc, vc)
            r = np.clip(r + vr, 0, H - 1)
            c = np.clip(c + vc, 0, W - 1)
            acc += map_coordinates(noise, [r, c], order=1, mode='nearest')
            wsum += 1.0
            pr, pc = vr, vc
    out = acc / wsum
    lo, hi = np.percentile(out[mask] if mask.any() else out, [2, 98])
    return np.clip((out - lo) / max(hi - lo, 1e-9), 0, 1)


def sticks(ax, theta, ok, coh, step=PATCH, color='#00e5ff', scale=0.62):
    """One short segment per patch, along theta. theta is arctan2(row,col)."""
    H, W = theta.shape
    rr = np.arange(step // 2, H, step)
    cc = np.arange(step // 2, W, step)
    L = step * scale
    segs_r, segs_c = [], []
    for r in rr:
        for c in cc:
            if not ok[r, c]:
                continue
            t = theta[r, c]
            half = 0.5 * L * max(coh[r, c], 0.25)
            dr, dc = half * np.sin(t), half * np.cos(t)
            segs_r += [r - dr, r + dr, np.nan]
            segs_c += [c - dc, c + dc, np.nan]
    ax.plot(segs_c, segs_r, color=color, lw=1.1, alpha=0.9, solid_capstyle='round')


def main():
    man = []
    for g in ('con_dox', 'con_nodox', 'i61q_dox', 'i61q_nodox'):
        p = OUT / f'{g}_segmented.manifest.csv'
        if p.exists():
            m = pd.read_csv(p); m['genotype'] = g; man.append(m)
    man = pd.concat(man, ignore_index=True)

    # pass 1: ECM coverage per slice, to pick a spread
    cov = []
    for g in man.genotype.unique():
        st = tifffile.imread(str(OUT / f'{g}_segmented.tiff'))
        sub = man[man.genotype == g].reset_index(drop=True)
        for i in range(st.shape[0]):
            ch = _extract(st[i])
            cov.append(dict(genotype=g, idx=i,
                            name=str(sub.iloc[i].get('filename', f'{g}_{i}')),
                            cov=float((ch['ecm_mask'] > 0).mean())))
        del st
    cov = pd.DataFrame(cov).sort_values('cov').reset_index(drop=True)
    pick = cov.iloc[np.linspace(0, len(cov) - 1, NIMG).astype(int)]
    print("chosen images (ECM coverage):")
    print(pick[['genotype', 'idx', 'name', 'cov']].to_string(index=False))

    for _, row in pick.iterrows():
        st = tifffile.imread(str(OUT / f"{row['genotype']}_segmented.tiff"))
        ch = _extract(st[int(row['idx'])]); del st
        ecm = ch['ecm_raw'].astype(np.float32)
        theta, energy = _ecm_orientation_field(ecm)
        coh, _ = coherence(ecm)
        gate = (_ECM_ORIENT_ENERGY_FRAC * float(np.median(energy[energy > 0]))
                if np.any(energy > 0) else np.inf)
        ok = energy >= gate

        lo, hi = np.percentile(ecm, [1, 99.5])
        show = np.clip((ecm - lo) / max(hi - lo, 1e-9), 0, 1)

        fig, axes = plt.subplots(1, 3, figsize=(19, 6.6))
        ax = axes[0]
        ax.imshow(show, cmap='gray')
        sticks(ax, theta, ok, coh)
        ax.set_title(f"ECM intensity + orientation sticks\n"
                     f"gate passes {ok.mean()*100:.0f}% of px", fontsize=10)

        ax = axes[1]
        tex = lic(theta, ok)
        # Confidence is brightness, not a second colour axis: where the tensor
        # is nearly isotropic the streaks fade out instead of asserting a
        # direction. Below the gate it goes flat grey.
        conf = np.clip(coh / max(np.percentile(coh, 98), 1e-9), 0, 1)
        # Contrast = coherence only. Folding ECM intensity in as well was
        # tried and reverted: it washed the panel out, because the dim areas
        # are exactly where the swirl worth seeing is.
        panel = np.where(ok, 0.5 + (tex - 0.5) * (0.35 + 0.65 * conf), 0.5)
        ax.imshow(panel, cmap='gray', vmin=0, vmax=1)
        ax.set_title("orientation field, drawn as flow (LIC)\n"
                     "streaks run along the matrix; faint = low coherence",
                     fontsize=10)

        # zoom on the densest patch of adhesions
        lab = ch['adhesion_labels'].astype(np.int32)
        regs = [r for r in regionprops(lab)
                if r.axis_minor_length > 0
                and r.axis_major_length / r.axis_minor_length >= 1.5]
        if regs:
            cy = int(np.median([r.centroid[0] for r in regs]))
            cx = int(np.median([r.centroid[1] for r in regs]))
        else:
            cy, cx = np.array(theta.shape) // 2
        H, W = theta.shape
        r0 = int(np.clip(cy - CROP // 2, 0, H - CROP)); r1 = r0 + CROP
        c0 = int(np.clip(cx - CROP // 2, 0, W - CROP)); c1 = c0 + CROP

        ax = axes[2]
        ax.imshow(show[r0:r1, c0:c1], cmap='gray')
        sticks(ax, theta[r0:r1, c0:c1], ok[r0:r1, c0:c1], coh[r0:r1, c0:c1],
               step=16, scale=0.75)
        n_drawn = 0
        for r in regs:
            y, x = r.centroid
            if not (r0 <= y < r1 and c0 <= x < c1):
                continue
            at = np.mod(np.pi / 2.0 - r.orientation, np.pi)
            L = 0.5 * r.axis_major_length
            dy, dx = L * np.sin(at), L * np.cos(at)
            ax.plot([x - c0 - dx, x - c0 + dx], [y - r0 - dy, y - r0 + dy],
                    color='#ff2d55', lw=2.0, solid_capstyle='round')
            n_drawn += 1
        ax.set_title(f"zoom: adhesion major axes (red) over ECM sticks (cyan)\n"
                     f"{n_drawn} adhesion(s); red ~parallel to cyan = aligned",
                     fontsize=10)
        for a in axes:
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"{row['name']}   ECM coverage {row['cov']:.3f}", fontsize=12)
        fig.tight_layout()
        stem = Path(str(row['name'])).stem or f"{row['genotype']}_{row['idx']}"
        out = HERE / f"orient_{row['cov']:.3f}_{stem}.png"
        fig.savefig(out, dpi=115, bbox_inches='tight')
        plt.close(fig)
        print("wrote", out.name)


if __name__ == '__main__':
    main()
