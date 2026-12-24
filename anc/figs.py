"""Draw the figures of the paper from data/*.npz into ../figs.

    python figs.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm',
                     'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'lines.linewidth': 1.3, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False,
                     'pdf.fonttype': 42})
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = ('#1f5f99', '#d9822b', '#2e8b57',
                                          '#b03a48', '#6a4c93', '#777777')
SEQ = [BLUE, ORANGE, GREEN, RED, PURPLE]
HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(os.path.dirname(HERE), 'figs')
os.makedirs(FIGS, exist_ok=True)


def load(n):
    return np.load(os.path.join(HERE, 'data', f'{n}.npz'))


def done(fig, name):
    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIGS, f'{name}.pdf'), metadata={'CreationDate': None})
    plt.close(fig)


def two(h=2.45):
    return plt.subplots(1, 2, figsize=(6.3, h))


def calib():
    d = load('rescale2')
    cs, lam = d['c'], d['lam']
    fig, (a, b) = two()
    for i, c in enumerate([0.5, 1.0, 1.5, 2.0]):
        k = int(np.argmin(abs(cs - c)))
        y = d['mean_14'][k]
        a.plot(lam, y, color=SEQ[i], label=f'$c={c}$')
        q = np.exp(-c ** 2 / 2)
        a.plot(q, np.interp(q, lam, y), 'o', color=SEQ[i], ms=4)
    a.set_xlabel(r'$\lambda$')
    a.set_ylabel('mean trace distance')
    a.legend()
    cc = np.linspace(0, 2, 200)
    b.plot(cc, np.exp(-cc ** 2 / 2), color='k', lw=1, label=r'$e^{-c^2/2}$')
    for i, (m, mk) in enumerate(((8, 's'), (11, '^'), (14, 'o'))):
        y = d[f'mean_{m}']
        b.plot(cs, lam[np.argmin(y, axis=1)], mk + '-', ms=4, lw=0.8,
               color=SEQ[i], label=f'$m={m}$')
    b.axvline(1, color=GREY, lw=0.6, ls=':')
    b.set_xlabel('$c$')
    b.set_ylabel(r'best factor $\lambda$')
    b.legend()
    done(fig, 'fig_calib')


def affinity():
    d = load('affinity')
    cs = d['c']
    fig, (a, b) = two()
    cc = np.linspace(0, cs.max(), 200)
    a.plot(cc, np.exp(-cc ** 2 / 2), color='k', lw=1, label=r'$e^{-c^2/2}$')
    for i, m in enumerate((10, 14, 18)):
        a.errorbar(cs, d[f'a1_{m}'], 2 * d[f'a1se_{m}'], color=SEQ[i],
                   label=f'$m={m}$')
        b.errorbar(cs, d[f'r2_{m}'], 2 * d[f'r2se_{m}'], color=SEQ[i],
                   label=f'$m={m}$')
    for ax in (a, b):
        ax.axvline(1, color=GREY, lw=0.6, ls=':')
        ax.set_xlabel('$c$')
        ax.legend()
    a.set_ylabel('$a_1$')
    b.set_ylabel(r'$\mathbb{E}\,\langle R_m^2\rangle$')
    done(fig, 'fig_affinity')


def distance():
    d = load('distance2')
    m, cs = d['m'], d['c']
    fig, (a, b) = two()
    for i, c in enumerate(cs):
        a.errorbar(m, d['scaled'][:, i], 2 * d['se'][:, i], color=SEQ[i],
                   marker='o', ms=3, label=f'$c={c:g}$')
        b.plot(m, d['unscaled'][:, i], color=SEQ[i], marker='o', ms=3,
               label=f'$c={c:g}$')
    lo = min(d['scaled'].min(), d['unscaled'].min()) / 1.3
    hi = max(d['scaled'].max(), d['unscaled'].max()) * 1.15
    for ax, t in ((a, r'$\lambda=e^{-c^2/2}$'), (b, r'$\lambda=1$')):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(lo, hi)
        ax.set_xticks(list(m), [str(int(k)) for k in m])
        ax.minorticks_off()
        ax.set_yticks([v for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1) if lo <= v <= hi],
                      [str(v) for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1) if lo <= v <= hi])
        ax.set_xlabel('$m$')
        ax.set_title(t)
    a.set_ylabel('mean trace distance')
    b.legend(ncol=3, loc='lower center')
    done(fig, 'fig_distance')


def theta():
    d = load('theta')
    th = d['theta']
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.45), sharey=True)
    for a, key, c, col in ((ax[0], '6', 0.6, BLUE), (ax[1], '18', 1.8, RED)):
        a.plot(th, d[f'F_{key}'].T, color=col, alpha=0.3, lw=0.6)
        a.plot(th, d[f'clean_{key}'], color='k', lw=1.6, label='clean, pulse $qg$')
        a.set_title(f'$c={c}$')
        a.set_xlabel(r'$\theta$')
        a.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi],
                     ['0', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
    ax[0].set_ylabel('$F_H$')
    ax[0].legend(loc='lower center')
    done(fig, 'fig_theta')


MS = [5, 8, 11, 14, 17]


def test():
    d = load('test')
    fig, (a, b) = two()
    for i, c in enumerate([0.6, 1.0, 1.8]):
        y = [d[f'mean_{m}_0'][i] - d[f'clean_{m}_0_{int(10*c)}'] for m in MS]
        a.errorbar(MS, y, [2 * d[f'meanse_{m}_0'][i] for m in MS], color=SEQ[i],
                   marker='o', ms=3, label=f'$c={c}$')
        b.errorbar(MS, [d[f'sd_{m}_1'][i] for m in MS], [2 * d[f'sdse_{m}_1'][i] for m in MS],
                   color=SEQ[i], marker='o', ms=3, label=f'$c={c}$')
    a.set_ylabel(r'$\mathbb{E}F_H-F_{H_0}(qg,t)$')
    b.set_ylabel(r'standard deviation of $F_H$')
    for ax in (a, b):
        ax.set_xlabel('$m$')
        ax.set_xticks(MS)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    a.legend()
    done(fig, 'fig_test')


def lead():
    d = load('test')
    fig, (a, b) = two()
    for i, c in enumerate([0.6, 1.0, 1.8]):
        a.plot(MS, [d[f'leadrms_{m}_1'][i] for m in MS], color=SEQ[i], marker='o', ms=3,
               label=f'$c={c}$')
    a.set_yscale('log')
    a.set_xlabel('$m$')
    a.set_xticks(MS)
    a.set_ylabel('rms difference')
    a.minorticks_off()
    a.set_yticks([0.005, 0.01, 0.02, 0.05], ['0.005', '0.01', '0.02', '0.05'])
    a.legend()
    b.plot(d['sC'], d['sF'], '.', color=RED, ms=3, alpha=0.6)
    b.set_xlabel(r'$C_{12}$')
    b.set_ylabel('$F_H$')
    done(fig, 'fig_lead')


def pinned():
    p, f = load('pinned_pinned'), load('pinned_free')
    fig, (a, b) = two()
    bins = np.linspace(min(p['F'].min(), f['F'].min()), max(p['F'].max(), f['F'].max()), 36)
    a.hist(p['F'], bins, color=PURPLE, alpha=0.75, label='with penalty')
    a.hist(f['F'], bins, color=GREY, alpha=0.6, label='without')
    a.set_xlabel('$F_H$')
    a.set_ylabel('samples')
    a.legend()
    b.plot(p['w'], p['F'], '.', color=PURPLE, ms=3, alpha=0.6)
    b.set_xlabel(r'$\pi_+$')
    b.set_ylabel('$F_H$')
    done(fig, 'fig_pinned')


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:] or ['calib', 'affinity', 'distance', 'theta', 'test', 'lead', 'pinned']:
        try:
            globals()[name]()
            print('ok', name)
        except FileNotFoundError as e:
            print('missing', name, e.filename)
