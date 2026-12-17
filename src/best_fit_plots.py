from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

data_file = Path("results/best_fit_results.txt")
data = np.loadtxt(data_file, skiprows=1)

# Erwartete Spalten: Om, Ol, Ok, -log(L)
if data.ndim == 1:
    data = data.reshape(1, -1)

if data.shape[1] < 4:
    raise ValueError(f"Erwartet mindestens 4 Spalten, gefunden: {data.shape[1]}")

om, ol, ok = data[:, 0], data[:, 1], data[:, 2]
neg_log_l = data[:, 3]
orad = 1 - om - ol - ok

values = [om, ol, ok, orad]
labels = ["Om", "Ol", "Ok", "Or"]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for ax, xpoints, label in zip(axes, values, labels):
    ax.scatter(xpoints, neg_log_l)
    ax.set_xlabel(label)
    ax.set_ylabel("-log(L)")

plt.tight_layout()
plt.show()