"""Print the numbers behind the figures and the text, from data/*.npz."""
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
np.set_printoptions(precision=4, suppress=True, linewidth=150)
L = lambda n: np.load(os.path.join(HERE, 'data', f'{n}.npz'))
d = L('affinity'); cs = d['c']
print('AFFINITY c', cs)
print('exp(-c2/2)', np.exp(-cs**2/2))
for m in (10, 14, 18):
    if f'a1_{m}' in d.files:
        print('a1', m, d[f'a1_{m}']); print('se', m, d[f'a1se_{m}']); print('r2', m, d[f'r2_{m}'])
d = L('rescale2'); cs, lam = d['c'], d['lam']
print('RESCALE c', cs, 'q', np.exp(-cs**2/2))
for m in (8, 11, 14):
    y = d[f'mean_{m}']
    print(m, 'best lam', lam[np.argmin(y, 1)], 'min', y.min(1), 'at lam=q', [np.interp(np.exp(-c**2/2), lam, y[i]) for i, c in enumerate(cs)], 'at lam=1', y[:, 100])
d = L('distance2')
print('DIST m', d['m'], 'c', d['c'], d['n'])
print('scaled', d['scaled']); print('se', d['se']); print('unscaled', d['unscaled']); print('gap', d['gap'])
t = L('test')
print('TEST')
for m in (5, 8, 11, 14, 17):
    for f in (0, 1):
        k = f'{m}_{f}'
        if f'mean_{k}' in t.files:
            ex = t[f'mean_{k}'] - np.array([t[f'clean_{k}_{int(10*c)}'] for c in (0.6, 1.0, 1.8)])
            print(k, 'n', t[f'n_{k}'], 'excess', ex, 'se', t[f'meanse_{k}'], 'sd', t[f'sd_{k}'], 'sdse', t[f'sdse_{k}'], 'leadrms', t[f'leadrms_{k}'], 'corr', t[f'corr_{k}'])
    for f in (0, 1):
        print(' clean', m, f, [float(t[f'clean_{m}_{f}_{int(10*c)}']) for c in (0.6, 1.0, 1.8) if f'clean_{m}_{f}_{int(10*c)}' in t.files])
print('limit clean', [(5 - 3*np.cos(np.pi/2*np.exp(-c**2/2)))/8 for c in (0.6, 1.0, 1.8)])
th = L('theta')
for k in ('6', '18'):
    F = th[f'F_{k}']; i = len(th['theta'])//4
    print('THETA', k, 'mean at pi/2', F[:, i].mean(), 'sd', F[:, i].std(), 'clean', th[f'clean_{k}'][i], 'sd at pi', F[:, 2*i].std(), F[:, 2*i].mean(), th[f'clean_{k}'][2*i])
for n in ('pinned_pinned', 'pinned_free'):
    p = L(n); F, w = p['F'], p['w']
    print(n, len(F), 'mean', F.mean(), 'sd', F.std(), 'min max', F.min(), F.max(), 'w>.75', (w > .75).mean(), 'w<.1', (w < .1).mean(), 'corr', np.corrcoef(F, w)[0, 1], 'hist', np.histogram(F, 8)[0], np.histogram(F, 8)[1], 'whist', np.histogram(w, 5, (0, 1))[0])
