import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import gamma
from pathlib import Path


def new_c_value(cumulative_hazard, t, *args):
    return 1 - np.exp(cumulative_hazard(t, *args) - cumulative_hazard(t + 1, *args))


def cumulative_hazard_weibull(t, k, l):
    return (t / l) ** k


def cumulative_hazard_exp(t, l):
    return t * l


def cumulative_hazard_log_logistic(t, a, b):
    return np.log(1 + (t / a) ** b)


def cumulative_hazard_gamma(t, a, b):
    return -gamma.logsf(t, a, scale=b)


def cumulative_hazard_gompertz_makeham(t, a, b, l):
    return (a / b) * (np.exp(b*t) - 1) + l * t


# Optymializator
def residuals(params, cumulative_hazard, t, c_data):
    return new_c_value(cumulative_hazard, t, *params) - c_data


# Zwraca tabelę rozkładów posortowaną po AIC
def fit_all(t, c_data):
    n = len(t)
    rows = []
    for name, (hazard, x0, lower, upper) in DISTRIBUTIONS.items():
        try:
            res = least_squares(residuals, x0, bounds=(lower, upper),
                                args=(hazard, t, c_data))
        except Exception as e:                     # np. nie udało się dopasować
            print(f"{name}: pominięty ({e})")
            continue
        sse = np.sum(res.fun ** 2)
        rows.append({
            "rozkład": name,
            "parametry": res.x,                    
            "RMSE": np.sqrt(sse / n),
            "max |błąd|": np.max(np.abs(res.fun)),
            "AIC": n * np.log(sse / n) + 2 * len(x0),
        })
    table = pd.DataFrame(rows)
    table = table[np.isfinite(table["AIC"])]
    return table.sort_values("AIC").reset_index(drop=True)


def new_c(data, t_col="age", c_col="tr_adv_preclin", verbose=True, distribution = None):
    data = data.dropna(subset=[t_col, c_col])
    t = data[t_col].to_numpy(dtype=float)
    c = data[c_col].to_numpy(dtype=float)
 
    table = fit_all(t, c)
    if distribution is None:
        best = table.iloc[0]
    else:
        best = table[table["rozkład"] == distribution].iloc[0]

    hazard = DISTRIBUTIONS[best["rozkład"]][0]
    c_new = new_c_value(hazard, t, *best["parametry"])
 
    if verbose:
        show = table.assign(parametry=table["parametry"].apply(lambda p: np.round(p, 4)))
        print(show.to_string())
        print(f"\nWybrany rozkład: {best['rozkład']}, parametry: {np.round(best['parametry'], 4)}")
    return c_new


# 'nazwa_rozkładu': (hazard_function, start, dolna_granica, górna_granica)
DISTRIBUTIONS = { 
                "Weibull": (cumulative_hazard_weibull, [2.0, 60.0], [0.1, 1.0], [10.0, 500.0]),
                "Exponential": (cumulative_hazard_exp, [0.03], [1e-6], [1.0]),
                "Log-logistic": (cumulative_hazard_log_logistic, [60.0, 3.0], [1.0, 0.1], [500.0, 20.0]),
                "Gamma": (cumulative_hazard_gamma, [5.0, 10.0], [0.1, 0.1], [100.0, 200.0]),
                "Gompertz-Makeham": (cumulative_hazard_gompertz_makeham, [1e-3, 0.05, 0.01], [1e-8, 1e-4, 0.0], [1.0, 0.5, 1.0]),
}
