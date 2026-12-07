"""Ablation comparison (maps+shapes minus maps-only, detector only) after
dropping the sources whose figures were examined while the shape dataset was
designed. Tiers are cumulative; evidence: design-session transcript
edbdb990 (figures opened as images / named), docs/township_combo_handoff.md.
"""
import csv, json
import numpy as np

T1 = ['data_0814', 'data_0819', 'data_0832', 'data_0939', 'data_1448', 'data_3085',
      'data_3088', 'data_3133', 'data_3354', 'data_5664']   # opened one by one / raised by user / drove a change
T2 = ['data_0984', 'data_1450', 'data_2006', 'data_3081', 'data_3086', 'data_7179']  # named in the session
T3 = ['data_0492', 'data_0820']                                  # only on a contact sheet that was viewed
TIERS = {'all 80': [], 'drop T1': T1, 'drop T1+T2': T1 + T2, 'drop T1+T2+T3': T1 + T2 + T3}
COLS = ['det_cty_iou', 'det_twn_iou', 'det_cty_fp', 'det_top1']

def load(p): return {r['image']: r for r in csv.DictReader(open(p, encoding='utf-8'))}
A, B, P = load('abl_maps_only/real_figures_per_image.csv'), load('abl_maps_shapes/real_figures_per_image.csv'), load('baseline/real_figures_per_image.csv')
f = lambda v: float(v) if v not in ('', 'nan') else 0.0
def strat(r):
    n = int(r['n_gt_county']); return '1' if n == 1 else ('2-3' if n <= 3 else '4+')

out = {}
for name, drop in TIERS.items():
    imgs = sorted(i for i in A if A[i]['source'] not in drop)
    srcs = sorted({A[i]['source'] for i in imgs})
    by = {s: [k for k, i in enumerate(imgs) if A[i]['source'] == s] for s in srcs}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[srcs[j]] for j in rng.integers(0, len(srcs), len(srcs))]) for _ in range(10000)]
    res = {'figures': len(imgs), 'sources': len(srcs),
           'strata': {s: sum(strat(A[i]) == s for i in imgs) for s in ('1', '2-3', '4+')}}
    for c in COLS:
        a = np.array([f(A[i][c]) for i in imgs]); b = np.array([f(B[i][c]) for i in imgs]); p = np.array([f(P[i][c]) for i in imgs])
        d = b - a; bs = [d[x].mean() for x in boots]
        res[c] = {'previous': round(p.mean(), 3), 'maps_only': round(a.mean(), 3), 'maps_shapes': round(b.mean(), 3),
                  'diff': round(d.mean(), 3), 'ci': [round(v, 3) for v in np.percentile(bs, [2.5, 97.5])]}
    for s in ('1', '2-3', '4+'):
        w = np.array([strat(A[i]) == s for i in imgs], float)
        if w.sum() == 0: continue
        d = np.array([f(B[i]['det_cty_iou']) - f(A[i]['det_cty_iou']) for i in imgs])
        bs = [(d[x] * w[x]).sum() / w[x].sum() for x in boots if w[x].sum() > 0]
        res[f'cty_iou_{s}'] = {'diff': round((d * w).sum() / w.sum(), 3), 'ci': [round(v, 3) for v in np.percentile(bs, [2.5, 97.5])]}
    out[name] = res

json.dump(out, open('holdout_check.json', 'w'), indent=1)
for name, r in out.items():
    print(f"\n== {name}: {r['figures']} figures, {r['sources']} sources, strata {r['strata']}")
    for c in COLS:
        x = r[c]; print(f"  {c:12s} prev {x['previous']:.3f}  maps {x['maps_only']:.3f}  maps+shapes {x['maps_shapes']:.3f}  diff {x['diff']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]")
    for s in ('1', '2-3', '4+'):
        if f'cty_iou_{s}' in r:
            x = r[f'cty_iou_{s}']; print(f"  cty_iou {s:>3} counties  diff {x['diff']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]")
