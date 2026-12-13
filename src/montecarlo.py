import numpy as np
import pandas as pd

from src.data import TRADING_DAYS


def _cholesky_or_spectral_factor(cov_matrix: np.ndarray) -> np.ndarray:
    """Obtiene factor L tal que L @ L.T ≈ cov_matrix, con respaldo espectral."""
    try:
        return np.linalg.cholesky(cov_matrix)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov_matrix)
        eigvals = np.clip(eigvals, 1e-10, None)
        return eigvecs @ np.diag(np.sqrt(eigvals))


def run_monte_carlo_simulation(
    weights: pd.Series,
    log_returns: pd.DataFrame,
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    initial_capital: float = 10000.0,
    horizon_days: int = 252,
    n_sims: int = 5000,
    method: str = "GBM Multivariado (Cholesky)",
    risk_free_rate: float = 0.04,
    block_size: int = 5,
    seed: int = 42,
) -> dict:
    """
    Simula trayectorias futuras de riqueza del portafolio y calcula métricas
    de distribución terminal y riesgo de trayectoria (Drawdown / CVaR).
    """
    rng = np.random.default_rng(seed)
    w = weights.values
    n_assets = len(w)
    dt = 1.0 / TRADING_DAYS

    if method == "GBM Multivariado (Cholesky)":
        chol = _cholesky_or_spectral_factor(cov_matrix.values)
        nu = expected_returns.values
        # Choques normales estándar: (n_sims, horizon_days, n_assets)
        z = rng.standard_normal(size=(n_sims, horizon_days, n_assets))
        correlated_shocks = z @ chol.T
        sim_log_ret = (nu * dt) + np.sqrt(dt) * correlated_shocks
    else:
        # Block Bootstrap Histórico para preservar colas pesadas y clustering de volatilidad
        hist_vals = log_returns.values
        t_hist = hist_vals.shape[0]
        eff_block = min(block_size, t_hist)
        n_blocks = int(np.ceil(horizon_days / eff_block))
        max_start = max(1, t_hist - eff_block + 1)

        starts = rng.integers(0, max_start, size=(n_sims, n_blocks))
        offsets = np.arange(eff_block)
        idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_sims, -1)[
            :, :horizon_days
        ]
        sim_log_ret = hist_vals[idx]

    # Retornos simples diarios de cada activo y retorno agregado del portafolio
    sim_simple_ret = np.expm1(sim_log_ret)
    port_daily_ret = sim_simple_ret @ w  # (n_sims, horizon_days)

    # Construcción de curvas de capital incluyendo el punto inicial t=0
    wealth_paths = np.empty((n_sims, horizon_days + 1), dtype=np.float64)
    wealth_paths[:, 0] = initial_capital
    wealth_paths[:, 1:] = initial_capital * np.cumprod(1.0 + port_daily_ret, axis=1)

    # Percentiles diarios para el gráfico de abanico (Fan Chart)
    days_axis = np.arange(horizon_days + 1)
    fan_df = pd.DataFrame(
        {
            "Día": days_axis,
            "P5 (Pesimista)": np.percentile(wealth_paths, 5, axis=0),
            "P25": np.percentile(wealth_paths, 25, axis=0),
            "Mediana (P50)": np.percentile(wealth_paths, 50, axis=0),
            "P75": np.percentile(wealth_paths, 75, axis=0),
            "P95 (Optimista)": np.percentile(wealth_paths, 95, axis=0),
        }
    )

    # Métricas de riqueza terminal (t = T)
    terminal_wealth = wealth_paths[:, -1]
    mean_final = float(np.mean(terminal_wealth))
    median_final = float(np.median(terminal_wealth))
    prob_loss = float(np.mean(terminal_wealth < initial_capital))

    rf_target = initial_capital * np.exp(risk_free_rate * (horizon_days / TRADING_DAYS))
    prob_underperform_rf = float(np.mean(terminal_wealth < rf_target))

    # VaR y CVaR terminal al 95% de confianza
    var_95_wealth = float(np.percentile(terminal_wealth, 5))
    tail_wealth = terminal_wealth[terminal_wealth <= var_95_wealth]
    cvar_95_wealth = (
        float(np.mean(tail_wealth)) if len(tail_wealth) > 0 else var_95_wealth
    )

    # Distribución de Maximum Drawdown a lo largo de cada trayectoria simulada
    running_max = np.maximum.accumulate(wealth_paths, axis=1)
    drawdowns = (wealth_paths / running_max) - 1.0
    max_dd_per_sim = drawdowns.min(axis=1)
    median_max_dd = float(np.median(max_dd_per_sim))
    worst_5pct_dd = float(np.percentile(max_dd_per_sim, 5))

    # Muestra de 25 trayectorias individuales para visualizar dispersión
    sample_count = min(25, n_sims)
    sample_paths = wealth_paths[:sample_count, :]

    return {
        "fan_df": fan_df,
        "terminal_wealth": terminal_wealth,
        "sample_paths": sample_paths,
        "initial_capital": initial_capital,
        "rf_target": rf_target,
        "mean_final": mean_final,
        "median_final": median_final,
        "prob_loss": prob_loss,
        "prob_underperform_rf": prob_underperform_rf,
        "var_95_wealth": var_95_wealth,
        "cvar_95_wealth": cvar_95_wealth,
        "median_max_dd": median_max_dd,
        "worst_5pct_dd": worst_5pct_dd,
    }
