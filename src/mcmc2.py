import numpy as np
import numdifftools as nd
from likelihood import negloglike
from scipy.optimize import minimize
from best_fit import find_best_fit
import read_supernova_data

N_samples = 100000
Burn_in = 10000
Output_file = "results/mcmc_samples_without_Or.txt"

data = read_supernova_data.load_supernova_data("data/Supernovadaten.txt")

Or = 0.00005  # Strahlungsanteil auf 5*e-5 gesetzt

def negloglike_without_Or(params):
    Om, Ol = params
    Ok = 1.0 - Om - Ol - Or
    
    if Om < 0:
        return np.inf
    
    physical_params = np.array([Om, Ol, Ok])
    
    value = negloglike(physical_params)
    
    if not np.isfinite(value):
        return np.inf
    
    return value

def find_best_fit_without_Or(initial_guess):
    print("Starte Optimierung ohne Or...")
    print()

    z_max = max(row[0] for row in data)
    print("Maximale Rotverschiebung:", z_max)

    bounds = [
        (0.0, None), # Omega_m
        (None, None)  # Omega_lambda
    ]

    constraints = [
        {
            "type": "ineq",
            "fun": lambda params: 1.0 - params[0] - params[1] - Or
        }
    ]

    result = minimize(
        negloglike_without_Or,
        x0=initial_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if result.success:
        print("Optimierung erfolgreich abgeschlossen.")
        print("Beste Parameterschätzung (Om, Ol):", result.x)
        print("Negativer Log-Likelihood-Wert:", result.fun)
    else:
        print("Optimierung fehlgeschlagen:", result.message)

    return result

def calculate_hessian_without_Or(best_fit_params):
    print("Berechne Hesse-Matrix ohne Or...")
    hessian_func = nd.Hessian(
        negloglike_without_Or,
        method='central'
    )
    hessian_matrix = hessian_func(best_fit_params)
    
    print("Hesse-Matrix:")
    print(hessian_matrix)
    print()
    
    eigenvalues = np.linalg.eigvalsh(hessian_matrix)
    print("Eigenwerte der Hesse-Matrix:")
    print(eigenvalues)
    print()
    
    covariance_matrix = np.linalg.inv(hessian_matrix)
    print("Kovarianzmatrix:")
    print(covariance_matrix)
    print()
    
    return covariance_matrix

def validate_params(params):
    Om, Ol = params
    
    if Om < 0:
        return False
    return True

def run_mcmc_without_Or(initial_guess, covariance_matrix):
    print("Starte MCMC-Sampling ohne Or...")
    samples = np.zeros((N_samples, len(initial_guess)))
    current_params = initial_guess
    current_negloglike = negloglike_without_Or(current_params)
    
    accepted_samples = 0
    rejected_samples = 0
    rejected_invalid_samples = 0
    
    d = len(initial_guess)
    scaling_factor = 2.38 / np.sqrt(d)
    
    proposal_covariance = scaling_factor**2 * covariance_matrix
    
    
    for i in range(N_samples):
        proposal = np.random.multivariate_normal(
            current_params, 
            proposal_covariance
        )
        
        proposal_negloglike = negloglike_without_Or(proposal)
        
        acceptance_ratio = np.exp(current_negloglike - proposal_negloglike)
        
        if not validate_params(proposal):
            rejected_invalid_samples += 1
            samples[i] = current_params
            continue
        
        if np.random.rand() < acceptance_ratio:
            current_params = proposal
            current_negloglike = proposal_negloglike
            accepted_samples += 1
        else:
            rejected_samples += 1
        
        samples[i] = current_params
        if (i + 1) % 1000 == 0:
            j=(i + 1) // 1000
            print(f"Iteration {j}/{N_samples // 1000} abgeschlossen.")
    
    print(f"Anzahl akzeptierter Samples: {accepted_samples}")
    print(f"Anzahl abgelehnter Samples: {rejected_samples}")
    acceptance_rate = accepted_samples / N_samples
    print(f"Akzeptanzrate: {acceptance_rate:.4f}")
    return samples[Burn_in:]

if __name__ == "__main__":
    initial_guess = [0.29, 0.69]  # Beispielinitialisierung für Om, Ol, Ok
    best_fit = find_best_fit_without_Or(initial_guess).x
    best_fit_params = best_fit[:2]  # Nur Om und Ol, Or wird auf 0 gesetzt
    covariance_matrix = calculate_hessian_without_Or(best_fit_params)
    mcmc_samples = run_mcmc_without_Or(best_fit_params, covariance_matrix)
    
    np.savetxt(Output_file, mcmc_samples)
    print(f"MCMC-Samples wurden in '{Output_file}' gespeichert.")
    
    print(f"Mean of MCMC samples: {np.mean(mcmc_samples, axis=0)}")
    print(f"Standard deviation of MCMC samples: {np.std(mcmc_samples, axis=0)}")