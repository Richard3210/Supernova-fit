import numpy as np 
from scipy.optimize import minimize
import matplotlib.pyplot as plt

from likelihood import negloglike
from likelihood import data
#from student_likelihood import negloglike_student

#nu = 4.0  # Freiheitsgrade der Student-t-Verteilung


# Zielfunktion für Minimize
def objective(params):
    
    try:
        value = negloglike(params)
        #value = negloglike_student(params, nu=nu)
        
    except (ValueError, ZeroDivisionError, FloatingPointError):
        # ungültiger Parametersatz
        return 1e100
    
    if not np.isfinite(value):
        return 1e100
    
    return value    


def constraint_radiation(params):
    Om, Ol, Ok = params
    return 1.0 - Om - Ol - Ok

def find_best_fit(initial_guess):

    '''
    print("Starte Optimierung...")
    print()
    '''

    z_max = max(row[0] for row in data)
    # print("Maximale Rotverschiebung:", z_max)

    bounds = [
        (0.0, None), # Omega_m
        (None, None), # Omega_lambda
        (None, None)  # Omega_k
    ]

    constraints = [
        {
            "type": "ineq",
            "fun": constraint_radiation
        }
    ]

    # Optimierung
    result = minimize(
        objective,
        x0 = initial_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 5000,
            "ftol": 1e-10,
            "disp": False
           # "maxls": 50
        }
    )
    '''
    if not result.success:
        return result
    else:
        return result
    '''

     # Ergebnisse
    Om, Ol, Ok = result.x
    Or = 1 - Om - Ol - Ok
    print("Optimierung beendet.")
    print()
    
    print("Erfolg:", result.success)
    print("Meldung:", result.message)
    print()
    #print("Student-t Freiheitsgrade:", nu)
    print("Beste Parameter:")
    print("-----------------")
    print(f"Omega_m      = {Om:.10f}")
    print(f"Omega_Lambda = {Ol:.10f}")
    print(f"Omega_r      = {Or:.20f}")
    print(f"Omega_k      = {Ok:.10f}")
    print()
    
    start_value = objective(initial_guess)
    
    print("Vergleich mit Startpunkt:")
    print("-------------------------")
    print(f"-log(L) Startpunkt = {start_value:.6f}")
    print(f"-log(L) Minimum    = {result.fun:.6f}")
    print(f"Verbesserung        = {start_value - result.fun:.6f}")
    print()
    
    print("Anzahl Iterationen:")
    print(result.nit)

    return result

if __name__ == "__main__":
    initial_guess=(
        0.29, # Om
        0.69, # Ol
        0.01 # Ok
    )
    result = find_best_fit(initial_guess)
    
    '''
    N=0
    K=0
    
    best_fit_results = []
    
    for Om in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]:
        for Ol in [-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9]:
            for Ok in [-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9]:
                initial_guess = [Om, Ol, Ok]
                K += 1
                result = find_best_fit(initial_guess)
                if result.success and result.fun < 40:
                    best_fit_results.append((*result.x, result.fun))
        N += 1
        print(f"Iteration {N}/15 completed.")
    
    print("Alle Optimierungen abgeschlossen.")
    print(f"Anzahl der Ergebnisse: {len(best_fit_results)}")
    print(f"Anzahl der durchgeführten Optimierungen: {K}")
    
    print("Die Ergebnisse lauten:")
    for i, (Om, Ol, Ok, fun) in enumerate(best_fit_results):
        Or = 1 - Om - Ol - Ok
        print(f"{i+1:3d}: Om={Om:.4f}, Ol={Ol:.4f}, Ok={Ok:.4f}, Or={Or:.4f}, -log(L)={fun:.6f}")
    
    #np.savetxt("results/best_fit_results.txt", best_fit_results, fmt="%.6f", header="Om\tOl\tOk\t-log(L)", comments="")
    #print("Ergebnisse in 'results/best_fit_results.txt' gespeichert.")
    
    results = np.asarray(best_fit_results)  # Spalten: Om, Ol, Ok, funktion value

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    for i, (name, ax) in enumerate(zip(["Om", "Ol", "Ok", "fun"], axes)):
        ax.hist(results[:, i], bins=30, edgecolor="black")
        ax.set_title(f"Verteilung von {name}")
        ax.set_xlabel(name)
        ax.set_ylabel("Anzahl")

    plt.tight_layout()
    plt.show()
    '''