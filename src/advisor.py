import numpy as np
import pandas as pd

from src.data import TRADING_DAYS


def compute_effective_n(weights: pd.Series) -> float:
    """Calcula el Número Efectivo de Activos (1 / sum(w_i^2)) como medida de diversificación."""
    w = weights.values
    hhi = float(np.sum(w**2))
    return 1.0 / hhi if hhi > 1e-8 else 0.0


def generate_quantitative_recommendations(
    valid_assets: list[str],
    log_returns: pd.DataFrame,
    expected_returns: pd.Series,
    sample_cov: pd.DataFrame,
    shrunk_cov: pd.DataFrame,
    models_weights: dict[str, pd.Series],
    models_metrics: dict[str, dict[str, float]],
    oos_curves: pd.DataFrame | None,
    oos_summary: pd.DataFrame | None,
    risk_profile: str,
    capital: float,
    max_dd_tolerance: float,
    tc_bps: float,
    use_ledoit_wolf: bool,
    cvar_beta: float = 0.95,
) -> dict:
    """
    Evalúa diagnósticos estructurales del universo y puntúa los modelos matemáticos
    según evidencia Out-of-Sample, control de drawdown, rotación y diversificación.
    """
    alerts: list[dict[str, str]] = []
    action_steps: list[str] = []

    # 1. Diagnóstico de correlación estructural del universo
    corr_mat = log_returns.corr().values
    n_assets = len(valid_assets)
    off_diag = corr_mat[~np.eye(n_assets, dtype=bool)]
    avg_corr = float(np.mean(off_diag)) if len(off_diag) > 0 else 0.0

    if avg_corr > 0.65:
        alerts.append(
            {
                "nivel": "warning",
                "titulo": f"Alta correlación promedio entre activos ({avg_corr:.2f})",
                "detalle": (
                    "Los activos seleccionados tienden a moverse en la misma dirección. "
                    "En caídas sistémicas, la diversificación intra-sector pierde efectividad."
                ),
            }
        )
        action_steps.append(
            "Incorporar al menos 1 activo descorrelacionado (ej. bonos del Tesoro `TLT`/`IEF` u oro `GLD`) para reducir la correlación media por debajo de 0.50."
        )
    else:
        alerts.append(
            {
                "nivel": "success",
                "titulo": f"Buena diversificación estructural (correlación media: {avg_corr:.2f})",
                "detalle": "El universo combina activos con dinámicas distintas, permitiendo reducir varianza sin sacrificar todo el retorno.",
            }
        )

    # 2. Diagnóstico de Álgebra Lineal (Estabilidad de Covarianza)
    cond_sample = float(np.linalg.cond(sample_cov.values))
    cond_shrunk = float(np.linalg.cond(shrunk_cov.values))
    if not use_ledoit_wolf and cond_sample > 25.0:
        alerts.append(
            {
                "nivel": "warning",
                "titulo": f"Matriz muestral mal condicionada (κ = {cond_sample:.1f})",
                "detalle": (
                    f"Activar Ledoit-Wolf reduce el número de condición a κ = {cond_shrunk:.1f}, "
                    "evitando pesos extremos sensibles al ruido histórico."
                ),
            }
        )
        action_steps.append(
            "Cambiar el estimador en el panel izquierdo a **Ledoit-Wolf Shrinkage** para estabilizar la inversión de la matriz."
        )

    # 3. Extracción de métricas Out-of-Sample (si el Walk-Forward tiene suficientes datos)
    oos_stats: dict[str, dict[str, float]] = {}
    if oos_curves is not None and oos_summary is not None and len(oos_curves) > 5:
        oos_rets = oos_curves.pct_change().dropna()
        years = max(len(oos_rets) / TRADING_DAYS, 1e-6)

        for name in models_weights.keys():
            if name not in oos_curves.columns:
                continue
            curve = oos_curves[name]
            r_ser = oos_rets[name]
            cagr = float((curve.iloc[-1] / 100.0) ** (1.0 / years) - 1.0)
            vol = float(r_ser.std() * np.sqrt(TRADING_DAYS))
            sharpe_oos = cagr / vol if vol > 1e-8 else 0.0
            max_dd = float(((curve / curve.cummax()) - 1.0).min())

            losses = -r_ser.values
            var_th = np.quantile(losses, cvar_beta)
            tail = losses[losses >= var_th]
            cvar_d = float(tail.mean()) if len(tail) > 0 else float(var_th)

            turnover_str = str(oos_summary.loc[name, "Turnover Anual"]).replace("x", "")
            turnover = float(turnover_str)

            oos_stats[name] = {
                "cagr": cagr,
                "vol": vol,
                "sharpe": sharpe_oos,
                "max_dd": max_dd,
                "cvar_daily": cvar_d,
                "turnover": turnover,
            }

    # Alerta por brecha In-Sample vs Out-of-Sample en Máximo Sharpe
    if "Máximo Sharpe" in oos_stats and "HRP (Grafos)" in oos_stats:
        msr_oos = oos_stats["Máximo Sharpe"]
        hrp_oos = oos_stats["HRP (Grafos)"]
        if msr_oos["turnover"] > 1.5 and tc_bps >= 10:
            alerts.append(
                {
                    "nivel": "warning",
                    "titulo": f"Alta rotación en Máximo Sharpe ({msr_oos['turnover']:.2f}x anual)",
                    "detalle": (
                        f"Con costos de {tc_bps:.0f} bps, rotar el portafolio {msr_oos['turnover']:.1f} veces al año "
                        f"erosiona el retorno neto frente a modelos estables como HRP ({hrp_oos['turnover']:.2f}x)."
                    ),
                }
            )
            action_steps.append(
                "Evaluar rebalanceo **Trimestral (63 días)** en lugar de mensual si se utiliza optimización cuadrática."
            )

    # 4. Ponderación por Perfil de Riesgo para Puntuar cada Modelo
    profile_weights = {
        "Conservador (Preservación y Baja Caída)": {
            "sharpe": 0.20,
            "drawdown": 0.35,
            "cvar": 0.25,
            "diversification": 0.10,
            "low_turnover": 0.10,
        },
        "Moderado / Balanceado (Estabilidad Out-of-Sample)": {
            "sharpe": 0.30,
            "drawdown": 0.25,
            "cvar": 0.15,
            "diversification": 0.15,
            "low_turnover": 0.15,
        },
        "Crecimiento (Mayor Retorno Ajustado por Riesgo)": {
            "sharpe": 0.45,
            "drawdown": 0.20,
            "cvar": 0.10,
            "diversification": 0.15,
            "low_turnover": 0.10,
        },
        "Táctico (Basado en Views Bayesianos)": {
            "sharpe": 0.30,
            "drawdown": 0.20,
            "cvar": 0.15,
            "diversification": 0.15,
            "low_turnover": 0.20,
        },
    }
    w_crit = profile_weights.get(
        risk_profile, profile_weights["Moderado / Balanceado (Estabilidad Out-of-Sample)"]
    )

    candidate_models = [
        "HRP (Grafos)",
        "Black-Litterman",
        "Mínimo CVaR",
        "Mínima Varianza",
        "Máximo Sharpe",
    ]

    # Recolectar métricas crudas para normalización relativa [0, 1]
    raw_table = {}
    for m_name in candidate_models:
        w_vec = models_weights[m_name]
        eff_n = compute_effective_n(w_vec)

        if m_name in oos_stats:
            st_m = oos_stats[m_name]
            sharpe_val = st_m["sharpe"]
            dd_val = st_m["max_dd"]  # Negativo (ej. -0.18)
            cvar_val = st_m["cvar_daily"]  # Positivo (ej. 0.015)
            turn_val = st_m["turnover"]
        else:
            m_static = models_metrics[m_name]
            sharpe_val = m_static["sharpe"]
            dd_val = -m_static["volatility"] * 1.5
            cvar_val = m_static["volatility"] / np.sqrt(TRADING_DAYS) * 2.0
            turn_val = 0.5 if m_name in ["HRP (Grafos)", "Black-Litterman"] else 1.5

        raw_table[m_name] = {
            "sharpe": sharpe_val,
            "dd": dd_val,
            "cvar": cvar_val,
            "eff_n": eff_n,
            "turnover": turn_val,
        }

    def _norm(vals: list[float], higher_is_better: bool = True) -> list[float]:
        arr = np.array(vals, dtype=float)
        span = float(arr.max() - arr.min())
        if span < 1e-8:
            return [0.75] * len(arr)
        scaled = (arr - arr.min()) / span if higher_is_better else (arr.max() - arr) / span
        return scaled.tolist()

    n_sharpe = _norm([raw_table[m]["sharpe"] for m in candidate_models], True)
    n_dd = _norm([raw_table[m]["dd"] for m in candidate_models], True)  # -0.10 > -0.35
    n_cvar = _norm([raw_table[m]["cvar"] for m in candidate_models], False)
    n_div = _norm([raw_table[m]["eff_n"] for m in candidate_models], True)
    n_turn = _norm([raw_table[m]["turnover"] for m in candidate_models], False)

    ranking_rows = []
    for idx, m_name in enumerate(candidate_models):
        score = 100.0 * (
            w_crit["sharpe"] * n_sharpe[idx]
            + w_crit["drawdown"] * n_dd[idx]
            + w_crit["cvar"] * n_cvar[idx]
            + w_crit["diversification"] * n_div[idx]
            + w_crit["low_turnover"] * n_turn[idx]
        )
        # Bono estructural si el usuario eligió perfil Táctico y evaluamos Black-Litterman
        if risk_profile == "Táctico (Basado en Views Bayesianos)" and m_name == "Black-Litterman":
            score = min(100.0, score + 12.0)

        # Penalización si el Drawdown supera la tolerancia declarada
        dd_actual = raw_table[m_name]["dd"]
        if dd_actual < max_dd_tolerance:
            score = max(0.0, score - 10.0)

        ranking_rows.append(
            {
                "Modelo": m_name,
                "Puntaje (0-100)": round(score, 1),
                "Activos Efectivos (N_eff)": round(raw_table[m_name]["eff_n"], 2),
                "Max Drawdown": f"{dd_actual:.2%}",
                "Sharpe Ref.": round(raw_table[m_name]["sharpe"], 2),
                "Rotación Anual": f"{raw_table[m_name]['turnover']:.2f}x",
            }
        )

    ranking_df = (
        pd.DataFrame(ranking_rows)
        .sort_values(by="Puntaje (0-100)", ascending=False)
        .reset_index(drop=True)
    )

    best_model = str(ranking_df.iloc[0]["Modelo"])
    runner_up_model = str(ranking_df.iloc[1]["Modelo"])
    best_weights = models_weights[best_model]
    best_eff_n = compute_effective_n(best_weights)

    if best_eff_n < 2.2:
        alerts.append(
            {
                "nivel": "warning",
                "titulo": f"Concentración elevada en {best_model} (N_eff = {best_eff_n:.2f} activos)",
                "detalle": "El portafolio depende de muy pocos activos. Considera reducir el límite de peso máximo por activo.",
            }
        )
        action_steps.append(
            "Reducir el **Peso máximo por activo** a `30%–35%` en el panel izquierdo para evitar riesgo idiosincrático."
        )

    # Tabla de asignación monetaria concreta para el modelo recomendado
    allocation_df = pd.DataFrame(
        {
            "Activo": valid_assets,
            "Peso Recomendado (%)": (best_weights.values * 100.0).round(2),
            "Asignación ($)": (best_weights.values * capital).round(2),
        }
    )
    allocation_df = allocation_df[allocation_df["Peso Recomendado (%)"] > 0.05].sort_values(
        by="Peso Recomendado (%)", ascending=False
    )

    # Pasos accionables finales
    top_assets_str = ", ".join(
        [
            f"{row['Activo']} ({row['Peso Recomendado (%)']:.1f}% / ${row['Asignación ($)']:,.0f})"
            for _, row in allocation_df.head(3).iterrows()
        ]
    )
    action_steps.insert(
        0,
        f"Implementar la estructura base de **{best_model}** concentrando las posiciones principales en: {top_assets_str}.",
    )
    action_steps.append(
        f"Monitorear el umbral de riesgo: si la caída acumulada supera tu tolerancia de **{max_dd_tolerance:.0%}**, rotar hacia **{runner_up_model}** o incrementar renta fija de corta duración."
    )

    return {
        "best_model": best_model,
        "runner_up_model": runner_up_model,
        "ranking_df": ranking_df,
        "allocation_df": allocation_df,
        "alerts": alerts,
        "action_steps": action_steps,
        "has_oos": len(oos_stats) > 0,
    }
