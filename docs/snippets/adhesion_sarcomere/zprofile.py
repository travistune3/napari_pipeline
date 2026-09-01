"""Slice-by-slice correlation of bandpassed actinin against bandpassed clover.

The one measurement that separates real costameres from optical crosstalk.
Costameres sit at the cell-substrate interface, so their contribution is
concentrated at the coverslip end of the stack; crosstalk is proportional at
every slice and produces a flat profile, or one that simply tracks brightness.

The stacks are 11-30 slices with no recorded z-step, which is fine: this needs
a trend across slice index, not a thin optical section.

**Blocked on one fact that is not in the data.** Identifying the substrate end
from the collagen channel does not work -- collagen peaks mid-stack as well,
because the acquisition brackets the specimen with empty space above and
below. So the profile can be measured but not oriented. Supply
``--ventral first`` or ``--ventral last`` once the microscope's z convention
is known.

Usage:  python zprofile.py [n_images] [--ventral first|last]

Results and reasoning: AUDIT §23.4.
"""
import os
import sys

import numpy as np
import tifffile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "myofibril_iterative"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))
import harness as C                                       # noqa: E402
from harness import sarc                                  # noqa: E402

# CM raw layout: clover 0, FRET 1, ruby 2, collagen 3, actinin 4
CLOVER, COLLAGEN, ACTININ = 0, 3, 4
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3
VENTRAL = None
if '--ventral' in sys.argv:
    VENTRAL = sys.argv[sys.argv.index('--ventral') + 1]


def _bgsub(a):
    """Mode subtraction, as `projection._bg_subtract` does."""
    v, c = np.unique(a.astype(np.int32), return_counts=True)
    return np.clip(a.astype(np.float64) - float(v[np.argmax(c)]), 0, None)


def profile(path):
    with tifffile.TiffFile(path) as t:
        vol = t.series[0].asarray()                # (Z, C, Y, X)
    cells = C.sd.cell_labels(os.path.basename(path)) > 0
    nz = vol.shape[0]
    out = []
    for z in range(nz):
        ba, _ = sarc.bandpass(_bgsub(vol[z, ACTININ]).astype(np.float32), C.PX)
        bc, _ = sarc.bandpass(_bgsub(vol[z, CLOVER]).astype(np.float32), C.PX)
        A, B = ba[cells], bc[cells]
        A, B = A - A.mean(), B - B.mean()
        d = np.sqrt((A * A).sum() * (B * B).sum())
        out.append(dict(
            z=z, r=(float((A * B).sum() / d) if d > 0 else np.nan),
            actinin=float(_bgsub(vol[z, ACTININ])[cells].mean()),
            collagen=float(_bgsub(vol[z, COLLAGEN])[cells].mean())))
    return out


if __name__ == '__main__':
    for f in C.images(1)[:N]:
        rows = profile(f)
        nz = len(rows)
        print(f"\n{os.path.basename(f)[:40]}  nz={nz}")
        print(f"   {'z':>3s} {'collagen':>9s} {'actinin':>9s} {'r':>7s}")
        for d in rows:
            print(f"   {d['z']:3d} {d['collagen']:9.0f} {d['actinin']:9.0f} "
                  f"{d['r']:7.3f}  " + '#' * int(max(d['r'], 0) * 40))
        r = np.array([d['r'] for d in rows])
        half = nz // 2
        if VENTRAL in ('first', 'last'):
            v, o = ((r[:half], r[half:]) if VENTRAL == 'first'
                    else (r[half:], r[:half]))
            print(f"   ventral {np.nanmedian(v):.3f}  distal "
                  f"{np.nanmedian(o):.3f}  ratio "
                  f"{np.nanmedian(v) / max(np.nanmedian(o), 1e-9):.2f}")
        else:
            print("   (pass --ventral first|last to orient this; the collagen "
                  "channel cannot supply it -- it peaks mid-stack too)")
