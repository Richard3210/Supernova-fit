import matplotlib.pyplot as plt
from likelihood import negloglike
import numpy as np

x = np.linspace(0.0, 0.5, 100)
y = np.linspace(0.0, 1.1, 220)
X, Y = np.meshgrid(x, y)
Z = np.zeros_like(X)

for i in range(len(y)):
    for j in range(len(x)):
        Om = X[i, j]
        Ol = Y[i, j]
        Ok = 0.99995 - Om - Ol
        Z[i, j] = negloglike([Om, Ol, Ok])
        
Z_delta = Z - np.min(Z)

fig, ax = plt.subplots(figsize=(8, 10))

ax.plot(
    [0, 0.5],
    [1, 0.5],
    color='black',
    linestyle='-',
    label="flaches Universum",
    linewidth=1,
    zorder=1
)

ax.text(
    0.1, 
    0.8, 
    "flaches Universum", 
    color='black', 
    rotation=-35, 
    fontsize=10,
    zorder=5
)

ax.text(
    0.02,
    0.73,
    "offenes Universum",
    color='black',
    rotation=-35,
    fontsize=10,
    zorder=5   
)

ax.text(
    0.12,
    0.9,
    "geschlossenes Universum",
    color='black',
    rotation=-35,
    fontsize=10,
    zorder=5
)
#ax.contains_point((0.276, 0.719), radius=0.1)

levels = [1.15, 3.09, 5.91]  
levels2 = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.15, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.91, 6.0]
contourf = ax.contourf(X, Y, Z_delta, levels=levels2, cmap='viridis', alpha=0.8, zorder=2)
contours = ax.contour(X, Y, Z_delta, levels=levels, colors='black', linewidths=0.5, zorder=3)

fig.colorbar(contourf, ax=ax, label='Negativer Log-Likelihood')

ax.clabel(contours, inline=True, fontsize=8)
ax.set_xlabel(r"$\Omega_m$", fontsize=12)
ax.set_ylabel(r"$\Omega_\lambda$", fontsize=12)
plt.title("Negativer Log-Likelihood", fontsize=14)


plt.show()