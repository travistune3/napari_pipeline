"""§21 controls — the §19.9 / §20.9 instrument, pointed at the new tracer.

**This is the test that decides whether any of §21 is real.** Longer chains
are worthless if the negative controls lengthen with them.

    Pass: chain length up, the actinin:clover link ratio unmoved.
    Fail: both move together — the growth is eating noise.

Collagen is here for continuity with §20.9, but it is pinned near zero and
cannot price anything. **Clover is the control that can**: §19.9 found it is
*not* cleanly rejected, being punctate at the same spatial scale, so it is the
channel that would light up first if the growth phases were inventing
structure.

One absolute threshold — `sarcomere.DEFAULT_THRESHOLD`, the value §19.9
calibrated on CM actinin — is applied unchanged to all three channels. A
percentile threshold would pass the same fraction of pixels whatever the
input, which is the failure §19.9 exists to record.

Usage:  python run_controls.py [n_images_per_mouse] [perp_weight]
                              [redetect] [stage1_kind]

``stage1_kind`` is separate from ``perp_weight`` on purpose. ``perp`` needs a
per-pixel ridge angle and the annulus has none, so raising the weight forces
the hybrid filter -- which changes the mask, and would confound the two. Pass
the kind explicitly to run the ``perp = 0`` baseline **at the same stage 1**,
which is the only comparison that measures the term rather than the filter.

``redetect`` (1 or 0) separates the two things growth does. Prediction from a
chain's own axis and spacing is one mechanism; **lowering the detection
threshold inside the predicted window is a different one**, and it is the one
§19.9 would be suspicious of. Running with it off says which of the two any
movement in the table belongs to.

The second argument answers §1.5 of the §21 plan: re-run with the ``perp``
score weight raised and see whether the ratio moves. It is 0 by default
because `resp_ang` is an unmeasured signal here.

Results and reasoning: AUDIT §21.3.
"""
import sys

import numpy as np

import harness as C
from harness import myo, sarc

N_PER_MOUSE = int(sys.argv[1]) if len(sys.argv) > 1 else 2
PERP_W = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
REDETECT = bool(int(sys.argv[3])) if len(sys.argv) > 3 else True
THRESH = sarc.DEFAULT_THRESHOLD

weights = dict(myo.DEFAULT_WEIGHTS)
weights['perp'] = PERP_W
# `perp` needs a per-pixel ridge angle, and the annulus has none -- so asking
# for it means running stage 1 as the hybrid filter, which changes the mask
# and therefore both tracers equally. Stated rather than silent.
KIND = sys.argv[4] if len(sys.argv) > 4 else ('hybrid' if PERP_W > 0
                                              else 'annulus')
if KIND != 'annulus':
    THRESH = sarc.RIDGE_DEFAULT_THRESHOLD

files = C.images(N_PER_MOUSE)
print(f"{len(files)} images, stage 1 = {KIND}, threshold {THRESH:.4f}, "
      f"perp weight {PERP_W}, local re-detection {REDETECT}\n")

rows = {}
for name, ch in C.CHANNELS.items():
    tot = {k: [] for k in ('objs', 'links', 'chains', 'med_len', 'p90_len',
                           'frac8')}
    tot_i = {k: [] for k in tot}
    n_grown = 0
    for f in files:
        s = C.stage1(f, ch, THRESH, kind=KIND)
        chains, _sarcs, _br = sarc.trace(s['objs'], C.PX, shape=s['img'].shape,
                                         dir_map=s['dir_map'])
        a = C.chain_stats(chains, len(s['objs']))

        res = myo.trace_iterative(
            s['objs'], C.PX, resp=s['resp'], resp_ang=s['resp_ang'],
            shape=s['img'].shape, thresh=THRESH, dir_map=s['dir_map'],
            weights=weights, grow_redetect=REDETECT)
        b = C.chain_stats(res['chains'], len(res['objs']))
        n_grown += sum(1 for o in res['objs'] if o.get('origin') == 'grown')

        for k in tot:
            tot[k].append(a[k])
            tot_i[k].append(b[k])
        print(f"  {name:8s} {f.split('/')[-1][:34]:34s} "
              f"trace {a['links']:5d} links / {a['chains']:4d} chains "
              f"-> iter {b['links']:5d} / {b['chains']:4d}", flush=True)

    rows[name] = (
        {k: float(np.nanmedian(v)) for k, v in tot.items()},
        {k: float(np.nanmedian(v)) for k, v in tot_i.items()},
        {k: float(np.nansum(v)) for k, v in tot.items()},
        {k: float(np.nansum(v)) for k, v in tot_i.items()},
        n_grown)

hdr = f"\n{'channel':10s} {'tracer':10s} {'objs':>7s} {'links':>7s} " \
      f"{'chains':>7s} {'med':>5s} {'p90':>5s} {'frac>=8':>8s}"
print(hdr)
print("-" * len(hdr))
for name in C.CHANNELS:
    med_a, med_b, sum_a, sum_b, grown = rows[name]
    for label, m, t in (('trace', med_a, sum_a), ('iterative', med_b, sum_b)):
        print(f"{name:10s} {label:10s} {t['objs']:7.0f} {t['links']:7.0f} "
              f"{t['chains']:7.0f} {m['med_len']:5.1f} {m['p90_len']:5.1f} "
              f"{m['frac8']:8.3f}")
    print(f"{'':10s} {'(grown objects, iterative)':>36s} {grown:7d}")

print("\nSPECIFICITY -- the number the pass condition is about:")
for ctrl in ('collagen', 'clover'):
    a_links = rows['actinin'][2]['links'], rows['actinin'][3]['links']
    c_links = rows[ctrl][2]['links'], rows[ctrl][3]['links']
    r0 = a_links[0] / max(c_links[0], 1)
    r1 = a_links[1] / max(c_links[1], 1)
    print(f"  actinin:{ctrl:9s} trace {r0:7.1f}   iterative {r1:7.1f}"
          f"   ({'unmoved' if abs(r1 - r0) <= 0.15 * r0 else 'MOVED'})")

print("\nAND THE OTHER HALF OF THE QUESTION -- does the control lengthen too?")
print("  The pass condition above is about the LINK ratio. A ratio can hold")
print("  while both sides grow, so the control's own chain statistics are")
print("  reported here in full rather than summarised into it.")
for name in C.CHANNELS:
    med_a, med_b, _sa, _sb, _g = rows[name]
    if not np.isfinite(med_a['med_len']):
        continue
    print(f"  {name:9s} median chain length {med_a['med_len']:5.1f} ->"
          f" {med_b['med_len']:5.1f}    z-disks in chains >=8 "
          f"{med_a['frac8']:.3f} -> {med_b['frac8']:.3f}")
