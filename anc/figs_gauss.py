"""Figure for Gaussian couplings, drawn in black ink from data/gauss.npz.

    python gauss.py
    python figs_gauss.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "lines.linewidth": 1.1, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42})
HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(os.path.dirname(HERE), "figs")

d = np.load(os.path.join(HERE, "data", "gauss.npz"))
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.55))

c = np.linspace(0.0, 3.0, 301)
a.plot(c, np.exp(-c * c / 2), color="black", ls="--", label=r"$q=e^{-c^2/2}$")
low = c[c <= 1]
above = d["c_sk"] >= 1
a.plot(np.concatenate([low, d["c_sk"][above]]),
       np.concatenate([np.exp(-low * low / 2), d["a_sk"][above]]),
       color="black", label=r"$a_\star(c)$")
a.plot(d["c_sk"][above], d["a_sk"][above], "o", color="black", ms=3)
a.axvline(1.0, color="0.6", lw=0.7, ls=":")
a.set_xlabel(r"$c$")
a.set_ylim(0, 1.02)
a.set_xlim(0, 3)
a.legend(loc="upper right")
a.set_title("(a) pulse factor, SK covariance")

m, mean, err = d["m"], d["mean"], d["err"]
b.errorbar(m, mean[:, 0], yerr=err[:, 0], fmt="o", color="black", ms=4, capsize=2,
           lw=0.9, label=r"$\mathbb{E}\langle B,L_1B\rangle$")
b.plot(m, np.sqrt(mean[:, 1]), "s", mfc="white", mec="black", ms=4,
       label=r"$(\mathbb{E}\langle B,L_1L_2B\rangle)^{1/2}$")
b.plot(m, d["dist"], "^", color="0.4", ms=4,
       label=r"$\mathbb{E}\Vert(T-a_\star)B\Vert^2$")
mm = np.linspace(8, 18, 100)
b.plot(mm, d["dist"][-1] * m[-1] / mm, color="0.4", lw=0.8, ls=":")
b.axhline(float(d["a_gen"]), color="black", lw=0.9)
b.text(8.0, float(d["a_gen"]) + 0.008, r"$a_\star$", fontsize=9)
b.set_xlabel(r"$m$")
b.set_xticks(m)
b.set_ylim(0, 0.62)
handles, labels = b.get_legend_handles_labels()
order = sorted(range(len(labels)), key=lambda i: ("L_1B" not in labels[i], "L_1L_2" not in labels[i]))
b.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper right")
b.set_title("(b) finite sizes, generic covariance")

fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(FIGS, "fig_gauss.pdf"), metadata={"CreationDate": None})
plt.close(fig)
