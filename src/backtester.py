import numpy as np
import pandas as pd

from src.data import TRADING_DAYS, compute_covariance_matrices
from src.optimizer import (
    optimize_black_litterman,
    optimize_hrp,
    optimize_max_sharpe,
    optimize_min_cvar,
    optimize_min_variance,
)


def run_walk_forward_backtest(
    log_returns: pd.DataFrame,
    est_window: int = 252,
    rebalance_freq: int = 21,
    tc_bps: float = 10.0,
    use_ledoit_wolf: bool = True,
    min_weight: float = 0.0,
    max_weight: float = 0.5,
    risk_free_rate: float = 0.04,
    cvar_beta: float = 0.95,
    bl_params: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Ejecuta un backtest Walk-Forward (Out-of-Sample) con deriva diaria de pesos
    y costos de transacción por rotación (turnover).
    """
    n_obs, n_assets = log_returns.shape
    assets = log_returns.columns.tolist()
    simple_returns = np.expm1(log_returns)
    tc_rate = tc_bps / 10000.0

    strategy_names = [
        "Black-Litterman",
        "Máximo Sharpe",
        "Mínima Varianza",
        "Mínimo CVaR",
        "HRP (Grafos)",
        "Equiponderado (1/N)",
    ]

    rebalance_indices = list(range(est_window, n_obs, rebalance_freq))

    daily_returns_store: dict[str, list[float]] = {name: [] for name in strategy_names}
    oos_dates: list[pd.Timestamp] = []
    current_weights: dict[str, np.ndarray] = {}
    total_turnover: dict[str, float] = {name: 0.0 for name in strategy_names}
    weight_history: dict[str, list[dict]] = {name: [] for name in strategy_names}

    eq_weights = np.repeat(1.0 / n_assets, n_assets)

    for step_idx, start_idx in enumerate(rebalance_indices):
        end_idx = (
            rebalance_indices[step_idx + 1]
            if step_idx + 1 < len(rebalance_indices)
            else n_obs
        )
        rebal_date = log_returns.index[start_idx]

        # Ventana estrictamente pasada (sin look-ahead bias)
        train_log = log_returns.iloc[start_idx - est_window : start_idx]
        mu_train = train_log.mean() * TRADING_DAYS
        sample_cov, shrunk_cov = compute_covariance_matrices(train_log)
        cov_train = shrunk_cov if use_ledoit_wolf else sample_cov

        # Estabilización numérica mínima en caso de covarianza muestral casi singular
        cov_vals = cov_train.values + 1e-7 * np.eye(n_assets)
        cov_train = pd.DataFrame(cov_vals, index=assets, columns=assets)

        target_weights_map: dict[str, np.ndarray] = {}

        # 1. Mínima Varianza
        try:
            w_gmv, _ = optimize_min_variance(
                mu_train, cov_train, min_weight, max_weight, risk_free_rate
            )
            target_weights_map["Mínima Varianza"] = w_gmv.values
        except Exception:
            target_weights_map["Mínima Varianza"] = current_weights.get(
                "Mínima Varianza", eq_weights
            )

        # 2. Máximo Sharpe
        try:
            w_msr, _ = optimize_max_sharpe(
                mu_train, cov_train, min_weight, max_weight, risk_free_rate
            )
            target_weights_map["Máximo Sharpe"] = w_msr.values
        except Exception:
            target_weights_map["Máximo Sharpe"] = current_weights.get(
                "Máximo Sharpe", eq_weights
            )

        # 3. Mínimo CVaR
        try:
            w_cvar, _, _ = optimize_min_cvar(
                train_log,
                mu_train,
                cov_train,
                cvar_beta,
                min_weight,
                max_weight,
                risk_free_rate,
            )
            target_weights_map["Mínimo CVaR"] = w_cvar.values
        except Exception:
            target_weights_map["Mínimo CVaR"] = current_weights.get(
                "Mínimo CVaR", eq_weights
            )

        # 4. HRP
        try:
            w_hrp, _, _ = optimize_hrp(train_log, mu_train, cov_train, risk_free_rate)
            target_weights_map["HRP (Grafos)"] = w_hrp.values
        except Exception:
            target_weights_map["HRP (Grafos)"] = current_weights.get(
                "HRP (Grafos)", eq_weights
            )

        # 5. Black-Litterman
        try:
            params = bl_params or {}
            w_bl, _, _, _ = optimize_black_litterman(
                expected_returns=mu_train,
                cov_matrix=cov_train,
                market_weights=params.get(
                    "market_weights", pd.Series(eq_weights, index=assets)
                ),
                views=params.get("views", []),
                risk_aversion=params.get("risk_aversion", 2.5),
                tau=params.get("tau", 0.05),
                min_weight=min_weight,
                max_weight=max_weight,
                risk_free_rate=risk_free_rate,
            )
            target_weights_map["Black-Litterman"] = w_bl.values
        except Exception:
            target_weights_map["Black-Litterman"] = current_weights.get(
                "Black-Litterman", eq_weights
            )

        # 6. Equiponderado 1/N
        target_weights_map["Equiponderado (1/N)"] = eq_weights.copy()

        # Aplicar rebalanceo, registrar turnover y simular deriva diaria
        for name in strategy_names:
            target_w = target_weights_map[name]
            if step_idx == 0:
                turnover = 0.0
            else:
                turnover = float(np.sum(np.abs(target_w - current_weights[name])))
                total_turnover[name] += turnover

            current_weights[name] = target_w.copy()
            weight_history[name].append(
                {"Fecha": rebal_date, **dict(zip(assets, target_w * 100.0))}
            )

            for t in range(start_idx, end_idx):
                r_vec = simple_returns.iloc[t].values
                port_ret = float(np.dot(current_weights[name], r_vec))
                if t == start_idx and turnover > 0:
                    port_ret -= tc_rate * turnover

                daily_returns_store[name].append(port_ret)

                # Deriva de pesos al cierre del día
                denom = 1.0 + port_ret
                if denom > 1e-8:
                    current_weights[name] = (
                        current_weights[name] * (1.0 + r_vec)
                    ) / denom

        oos_dates.extend(log_returns.index[start_idx:end_idx])

    oos_returns_df = pd.DataFrame(daily_returns_store, index=oos_dates)
    equity_curves = 100.0 * (1.0 + oos_returns_df).cumprod()

    # Calcular métricas consolidadas Out-of-Sample
    total_oos_days = len(oos_returns_df)
    years = max(total_oos_days / TRADING_DAYS, 1e-6)
    summary_rows = []

    for name in strategy_names:
        r_series = oos_returns_df[name]
        curve = equity_curves[name]

        total_ret = float((curve.iloc[-1] / 100.0) - 1.0)
        cagr = float((curve.iloc[-1] / 100.0) ** (1.0 / years) - 1.0)
        ann_vol = float(r_series.std() * np.sqrt(TRADING_DAYS))
        sharpe = (cagr - risk_free_rate) / ann_vol if ann_vol > 1e-8 else 0.0

        downside = r_series[r_series < 0]
        downside_std = (
            float(downside.std() * np.sqrt(TRADING_DAYS)) if len(downside) > 1 else 1e-8
        )
        sortino = (cagr - risk_free_rate) / downside_std if downside_std > 1e-8 else 0.0

        running_max = curve.cummax()
        max_dd = float(((curve / running_max) - 1.0).min())

        losses = -r_series.values
        var_th = np.quantile(losses, cvar_beta)
        tail = losses[losses >= var_th]
        emp_cvar = float(tail.mean()) if len(tail) > 0 else float(var_th)

        ann_turnover = total_turnover[name] / years

        summary_rows.append(
            {
                "Estrategia": name,
                "Retorno Total": f"{total_ret:.2%}",
                "CAGR (Anual)": f"{cagr:.2%}",
                "Volatilidad": f"{ann_vol:.2%}",
                "Sharpe (OOS)": f"{sharpe:.2f}",
                "Sortino (OOS)": f"{sortino:.2f}",
                "Max Drawdown": f"{max_dd:.2%}",
                f"CVaR Diario ({cvar_beta:.0%})": f"-{emp_cvar:.2%}",
                "Turnover Anual": f"{ann_turnover:.2f}x",
            }
        )

    summary_df = pd.DataFrame(summary_rows).set_index("Estrategia")
    weight_history_dfs = {
        name: pd.DataFrame(rows).set_index("Fecha")
        for name, rows in weight_history.items()
    }

    return equity_curves, summary_df, weight_history_dfs
