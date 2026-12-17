import numpy as np
from pathlib import Path

data = np.asarray(np.loadtxt(Path("results/mcmc_samples_without_Or.txt")), dtype=float)

data = np.column_stack((
    data[:, 0],
    data[:, 1],
    1 - data[:, 0] - data[:, 1]
))

cov_OmOl = np.cov(data[:, [0, 1]], rowvar=False)
cov_OlOk = np.cov(data[:, [1, 2]], rowvar=False)
cov_OmOk = np.cov(data[:, [0, 2]], rowvar=False)

cov_all = np.cov(data, rowvar=False)

Mean = np.mean(data, axis=0)

print("Covariance matrix for (Om, Ol):")
print(cov_OmOl)
print("\nCovariance matrix for (Ol, Ok):")
print(cov_OlOk)
print("\nCovariance matrix for (Om, Ok):")
print(cov_OmOk)
print("\nCovariance matrix for all parameters:")
print(cov_all)

print("\nMean values:")
print(f"Mean Omega_m: {Mean[0]:.6f}")
print(f"Mean Omega_Lambda: {Mean[1]:.6f}")
print(f"Mean Omega_k: {Mean[2]:.6f}")
