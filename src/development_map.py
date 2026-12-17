
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Parameterraum
Om_values = np.linspace(0.0, 2.0, 500)
Ol_values = np.linspace(-0.5, 2.0, 500)

Om, Ol = np.meshgrid(Om_values, Ol_values)

# Krümmungsparameter
Ok = 1 - Om - Ol

# Klassifikation:
# 0 = Unbegrenzte Expansion
# 1 = Big Crunch
# 2 = Kritischer Grenzfall

result = np.zeros_like(Om)

# Negative kosmologische Konstante
result[Ol < 0] = 1

# Lambda = 0: Rekollaps für Om > 1
result[(Ol == 0) & (Ok < 0)] = 1

# Positive Lambda und negative Krümmung
mask = (Ol > 0) & (Ok < 0)

a_min = np.zeros_like(Om)
a_min[mask] = np.sqrt(
    -Ok[mask] / (3 * Ol[mask])
)

# Wert des Polynoms am Minimum
p_min = Om - 2 * Ol * a_min**3

# Rekollaps nur, wenn das Minimum in der Zukunft liegt
future = mask & (a_min > 1)

result[future & (p_min < 0)] = 1

# Kritische Grenzlinie
tolerance = 1e-5
result[
    future & (np.abs(p_min) < tolerance)
] = 2


# Plot
fig, ax = plt.subplots(figsize=(11, 8))

cmap = ListedColormap([
    "#4C9BE8",  # Unbegrenzte Expansion
    "#E76F51",  # Big Crunch
    "#F4D35E"   # Kritischer Grenzfall
])

ax.pcolormesh(
    Om_values,
    Ol_values,
    result,
    cmap=cmap,
    shading="auto",
    vmin=0,
    vmax=2
)

# Analytische kritische Kurve
a_crit = np.linspace(1.001, 10, 10000)

denominator = (
    1 + 2 * a_crit**3 - 3 * a_crit**2
)

Ol_crit = 1 / denominator
Om_crit = 2 * Ol_crit * a_crit**3

valid = (
    (Om_crit <= Om_values[-1])
    & (Ol_crit <= Ol_values[-1])
)

ax.plot(
    Om_crit[valid],
    Ol_crit[valid],
    "k--",
    linewidth=2,
    label="Analytische Separatrix"
)

# Lambda = 0 Grenze
ax.axhline(0, color="black", linewidth=1)

ax.set_xlabel(r"$\Omega_m$")
ax.set_ylabel(r"$\Omega_\Lambda$")
ax.set_title("Kosmologische Schicksale im Parameterraum")

ax.legend()
ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()