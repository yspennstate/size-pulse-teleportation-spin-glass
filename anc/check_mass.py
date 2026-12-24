"""Walsh mass of B at the empty set, (mu B)^2, at small size (tiny check)."""
import numpy as np
from engine import amplitude, energy, signs

m, c = 14, 0.6
rng = np.random.default_rng(1)
v = [amplitude(c / np.sqrt(m) * energy(m, signs(m, rng))).mean() ** 2 for _ in range(50)]
print(round(float(np.mean(v)), 3), round(float(np.exp(-c * c * m / 8)), 3))
