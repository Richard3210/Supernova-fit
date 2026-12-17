import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def plot_scale_factors(models, H0=70.0, a_min=1e-5, t_max=100):
    """
    Plots the complete cosmological evolution a(t).

    models: List of (Om, Or, Ok, label)
    H0: Hubble constant in km/s/Mpc
    a_min: Numerical approximation of a = 0
    t_max: Maximum integration time in units of H0^-1
    """

    h0_gyr = H0 * 1.022712165e-3

    fig, ax = plt.subplots(figsize=(10, 6))

    for Om, Or, Ok, label in models:

        # Cosmological constant from closure
        Ol = 1.0 - Om - Or - Ok

        # Initial velocity from Friedmann equation
        e2 = (
            Om / a_min**3
            + Or / a_min**4
            + Ok / a_min**2
            + Ol
        )

        if e2 <= 0:
            print(f"{label}: Ungültiger Anfangszustand.")
            continue

        v0 = a_min * np.sqrt(e2)

        # Acceleration equation
        def equations(tau, y):
            a, v = y

            acceleration = (
                -0.5 * Om / a**2
                - Or / a**3
                + Ol * a
            )

            return [v, acceleration]

        # Stop when a returns to a_min during contraction
        def crunch_event(tau, y):
            return y[0] - a_min

        crunch_event.terminal = True
        crunch_event.direction = -1

        # Numerical integration
        sol = solve_ivp(
            equations,
            (0, t_max),
            [a_min, v0],
            method="DOP853",
            events=crunch_event,
            rtol=1e-9,
            atol=1e-11,
            max_step=0.02
        )

        time_gyr = sol.t / h0_gyr
        a = sol.y[0]

        ax.plot(time_gyr, a, label=label)

        if len(sol.t_events[0]) > 0:
            age = sol.t_events[0][0] / h0_gyr
            print(f"{label}: Big Crunch nach {age:.3f} Gyr")
        else:
            print(f"{label}: Kein Big Crunch innerhalb des Integrationszeitraums.")

    ax.set_xlabel("Kosmische Zeit [Gyr]")
    ax.set_ylabel("Skalenfaktor a(t)")
    ax.set_title("Kosmologische Entwicklung")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    models = [
        #(0.28, 0.0, 0.0, "Lambda-CDM"),
        (0.30, 0.0, 0.8, "Negative Lambda"),
        (0.30, 0.0, 1.0, "Stärker negative Lambda"),
    ]

    plot_scale_factors(models)