"""Turn the raw output in runs/ into the files in data/ that figs.py and
report.py read. Only needed after rerunning experiments.py or experiments2.py:
a file absent from runs/ leaves the saved file in data/ as it is."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, 'runs')
OUT = os.path.join(HERE, 'data')
os.makedirs(OUT, exist_ok=True)


def f32(a):
    a = np.asarray(a)
    return a.astype(np.float32) if a.dtype == np.float64 else a


def raw(name):
    path = os.path.join(RAW, name + '.npz')
    return np.load(path) if os.path.exists(path) else None


def write(name, out):
    np.savez_compressed(os.path.join(OUT, name + '.npz'), **out)
    print('wrote', name)


for name in ('affinity', 'theta', 'pinned_pinned', 'pinned_free'):
    d = raw(name)
    if d is not None:
        write(name, {k: f32(d[k]) for k in d.files})

for name in ('rescale2', 'distance2'):
    d = raw(name)
    if d is not None:
        write(name, {k: d[k] for k in d.files})

d = raw('test')
if d is not None:
    out = {'c': d['c']}
    for k in d.files:
        if k.startswith('clean_'):
            out[k] = d[k]
    for k in [k for k in d.files if k.startswith('F_')]:
        tag = k[2:]
        F, L = d[k], d['lead_' + tag]
        n = F.shape[1]
        sd = F.std(1, ddof=1)
        v = (F - F.mean(1)[:, None]) ** 2
        out['n_' + tag] = n
        out['mean_' + tag] = F.mean(1)
        out['meanse_' + tag] = sd / np.sqrt(n)
        out['sd_' + tag] = sd
        out['sdse_' + tag] = v.std(1, ddof=1) / np.sqrt(n) / (2 * sd)
        out['leadrms_' + tag] = np.sqrt(((F - L) ** 2).mean(1))
        out['corr_' + tag] = [np.corrcoef(F[i], d['C12_' + tag][i])[0, 1] for i in range(len(F))]
        if tag == '14_1':
            out['sF'] = f32(F[2])
            out['sC'] = f32(d['C12_' + tag][2])
    write('test', out)
