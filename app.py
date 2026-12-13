import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.advisor import generate_quantitative_recommendations
from src.backtester import run_walk_forward_backtest
from src.data import (
    TRADING_DAYS,
    compute_covariance_matrices,
    compute_return_metrics,
    fetch_price_data,
)
from src.montecarlo import run_monte_carlo_simulation
from src.optimizer import (
    compute_efficient_frontier,
    optimize_black_litterman,
    optimize_hrp,
    optimize_max_sharpe,
    optimize_min_cvar,
    optimize_min_variance,
    portfolio_performance,
)

st.set_page_config(
    page_title="Optimizador Cuantitativo de Portafolios",
    layout="wide",
)

st.title("Optimizador Cuantitativo de Portafolios")
st.caption(
    "Markowitz • Black-Litterman • CVaR • HRP • Walk-Forward Backtest • Monte Carlo • Diagnóstico"
)


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    return fetch_price_data(list(tickers), period=period)


def compute_in_sample_metrics(
    log_returns: pd.DataFrame,
    weights: pd.Series,
    risk_free_rate: float,
    beta: float = 0.95,
) -> tuple[pd.Series, float, float, float]:
    """Calcula curva Base 100, Maximum Drawdown, Sortino y CVaR empírico (In-Sample)."""
    simple_returns = np.expm1(log_returns.values)
    port_simple_ret = simple_returns @ weights.values
    port_log_ret = pd.Series(np.log1p(port_simple_ret), index=log_returns.index)

    cum_curve = 100.0 * np.exp(port_log_ret.cumsum())
    running_max = cum_curve.cummax()
    max_dd = float(((cum_curve / running_max) - 1.0).min())

    ann_ret = float(port_log_ret.mean() * TRADING_DAYS)
    downside = port_log_ret[port_log_ret < 0]
    downside_std = (
        float(downside.std() * np.sqrt(TRADING_DAYS)) if len(downside) > 1 else 1e-8
    )
    sortino = (ann_ret - risk_free_rate) / downside_std if downside_std > 1e-8 else 0.0

    losses = -port_simple_ret
    var_threshold = np.quantile(losses, beta)
    tail_losses = losses[losses >= var_threshold]
    emp_cvar = float(tail_losses.mean()) if len(tail_losses) > 0 else float(var_threshold)

    return cum_curve, max_dd, sortino, emp_cvar


# --- PANEL LATERAL DE CONFIGURACIÓN ---
with st.sidebar:
    st.header("Parámetros del Modelo")

    default_universe = [
        "SPY", "QQQ", "IWM", "TLT", "IEF", "GLD", "SLV",
        "AAPL", "MSFT", "NVDA", "TSM", "AMZN", "EEM", "VNQ",
    ]
    selected_tickers = st.multiselect(
        "Universo de activos:",
        options=default_universe,
        default=["SPY", "QQQ", "TLT", "GLD", "IEF", "NVDA"],
    )

    custom_tickers_raw = st.text_input(
        "Agregar otros tickers (separados por coma):",
        placeholder="Ej: BRK-B, XLE, BTC-USD",
    )
    if custom_tickers_raw.strip():
        extra = [t.strip().upper() for t in custom_tickers_raw.split(",") if t.strip()]
        selected_tickers = list(dict.fromkeys(selected_tickers + extra))

    period = st.selectbox("Ventana histórica:", ["1y", "2y", "3y", "5y"], index=3)
    risk_free_rate = (
        st.slider(
            "Tasa libre de riesgo anual (%):",
            min_value=0.0,
            max_value=8.0,
            value=4.0,
            step=0.25,
        )
        / 100.0
    )

    st.subheader("Restricciones de Peso")
    min_weight = st.slider("Peso mínimo por activo (%):", 0, 20, 0, step=1) / 100.0
    max_weight = st.slider("Peso máximo por activo (%):", 15, 100, 50, step=5) / 100.0

    cvar_beta = (
        st.slider(
            "Nivel de confianza CVaR (%):",
            min_value=90,
            max_value=99,
            value=95,
            step=1,
        )
        / 100.0
    )

    cov_method = st.radio(
        "Estimador de Covarianza:",
        options=["Ledoit-Wolf Shrinkage", "Covarianza Muestral"],
        index=0,
    )
    use_ledoit_wolf = cov_method == "Ledoit-Wolf Shrinkage"

# --- VALIDACIONES DE FACTIBILIDAD ---
n_assets = len(selected_tickers)
if n_assets < 2:
    st.warning("Selecciona al menos 2 activos en el panel izquierdo para optimizar.")
    st.stop()

if n_assets * min_weight > 1.0 + 1e-6 or n_assets * max_weight < 1.0 - 1e-6:
    st.error(
        f"Restricciones infactibles para {n_assets} activos: "
        f"la suma mínima es {n_assets * min_weight:.0%} y la máxima es {n_assets * max_weight:.0%}."
    )
    st.stop()

# --- DESCARGA Y CÁLCULO DE DATOS BASE ---
with st.spinner("Descargando precios y calculando modelos..."):
    prices = load_market_data(tuple(selected_tickers), period)
    if prices.shape[1] < 2:
        st.error("No se pudieron descargar suficientes series válidas.")
        st.stop()

    log_returns, expected_returns = compute_return_metrics(prices)
    sample_cov, shrunk_cov = compute_covariance_matrices(log_returns)
    cov_matrix = shrunk_cov if use_ledoit_wolf else sample_cov
    valid_assets = expected_returns.index.tolist()
    n_valid = len(valid_assets)

    w_gmv, m_gmv = optimize_min_variance(
        expected_returns, cov_matrix, min_weight, max_weight, risk_free_rate
    )
    w_msr, m_msr = optimize_max_sharpe(
        expected_returns, cov_matrix, min_weight, max_weight, risk_free_rate
    )
    w_cvar, m_cvar, opt_cvar = optimize_min_cvar(
        log_returns,
        expected_returns,
        cov_matrix,
        cvar_beta,
        min_weight,
        max_weight,
        risk_free_rate,
    )
    w_hrp, m_hrp, hrp_order = optimize_hrp(
        log_returns, expected_returns, cov_matrix, risk_free_rate
    )

    w_eq = pd.Series(np.repeat(1.0 / n_valid, n_valid), index=expected_returns.index)
    m_eq = portfolio_performance(
        w_eq.values, expected_returns, cov_matrix, risk_free_rate
    )

    frontier_df = compute_efficient_frontier(
        expected_returns, cov_matrix, min_weight, max_weight, risk_free_rate, num_points=30
    )

# --- PESTAÑAS DE ANÁLISIS ---
(
    tab_mc,
    tab_wf,
    tab_bl,
    tab_frontier,
    tab_insample,
    tab_matrix,
    tab_rec,
) = st.tabs(
    [
        "Simulación Monte Carlo (Proyección)",
        "Walk-Forward Backtest (Out-of-Sample)",
        "Black-Litterman (Views Bayesianos)",
        "Frontera Eficiente y Pesos",
        "Simulación Estática (In-Sample)",
        "Clustering Jerárquico (HRP) y Álgebra Lineal",
        "Diagnóstico y Recomendaciones",
    ]
)

# ==========================================
# PESTAÑA 3: BLACK-LITTERMAN (Definida antes para alimentar Walk-Forward, MC y Recomendaciones)
# ==========================================
with tab_bl:
    st.subheader("Configuración del Prior de Mercado y Views Bayesianos")
    bl_c1, bl_c2 = st.columns(2)
    with bl_c1:
        risk_aversion = st.slider(
            "Aversión al riesgo del mercado (δ):",
            min_value=1.0,
            max_value=5.0,
            value=2.5,
            step=0.25,
        )
    with bl_c2:
        tau = st.slider(
            "Incertidumbre del equilibrio (τ):",
            min_value=0.01,
            max_value=0.10,
            value=0.05,
            step=0.01,
        )

    ed_left, ed_right = st.columns([1, 1.8])

    with ed_left:
        st.markdown("**1. Pesos de Equilibrio de Mercado ($w_{mkt}$)**")
        mkt_init_df = pd.DataFrame(
            {
                "Activo": valid_assets,
                "Peso Mercado (%)": np.round(np.repeat(100.0 / n_valid, n_valid), 2),
            }
        )
        edited_mkt_df = st.data_editor(
            mkt_init_df,
            hide_index=True,
            disabled=["Activo"],
            key=f"mkt_editor_{'_'.join(valid_assets)}",
            use_container_width=True,
        )
        raw_mkt = edited_mkt_df["Peso Mercado (%)"].fillna(0.0).values
        mkt_weights = pd.Series(
            raw_mkt / np.sum(raw_mkt)
            if np.sum(raw_mkt) > 0
            else np.repeat(1.0 / n_valid, n_valid),
            index=valid_assets,
        )

    with ed_right:
        st.markdown("**2. Proyecciones del Inversionista (Views)** — *Agrega o edita filas*")
        default_views = [
            {
                "Activo 1": valid_assets[0],
                "Tipo": "Relativa (supera a)",
                "Activo 2": valid_assets[1],
                "Retorno / Spread Anual (%)": 4.0,
                "Confianza (%)": 65,
            }
        ]
        if n_valid >= 3:
            default_views.append(
                {
                    "Activo 1": valid_assets[2],
                    "Tipo": "Absoluta",
                    "Activo 2": valid_assets[0],
                    "Retorno / Spread Anual (%)": 8.0,
                    "Confianza (%)": 55,
                }
            )

        views_df = pd.DataFrame(default_views)
        edited_views_df = st.data_editor(
            views_df,
            num_rows="dynamic",
            hide_index=True,
            key=f"views_editor_{'_'.join(valid_assets)}",
            column_config={
                "Activo 1": st.column_config.SelectboxColumn(
                    "Activo 1", options=valid_assets, required=True
                ),
                "Tipo": st.column_config.SelectboxColumn(
                    "Tipo de View",
                    options=["Relativa (supera a)", "Absoluta"],
                    required=True,
                ),
                "Activo 2": st.column_config.SelectboxColumn(
                    "Activo 2 (si es Relativa)", options=valid_assets
                ),
                "Retorno / Spread Anual (%)": st.column_config.NumberColumn(
                    "Retorno / Spread (%)",
                    min_value=-50.0,
                    max_value=100.0,
                    step=0.5,
                    format="%.1f",
                ),
                "Confianza (%)": st.column_config.NumberColumn(
                    "Confianza (%)", min_value=5, max_value=99, step=5, format="%d"
                ),
            },
            use_container_width=True,
        )

    parsed_views = []
    for _, row in edited_views_df.iterrows():
        if pd.notna(row.get("Activo 1")) and pd.notna(
            row.get("Retorno / Spread Anual (%)")
        ):
            parsed_views.append(
                {
                    "asset1": row["Activo 1"],
                    "type": row.get("Tipo", "Absoluta"),
                    "asset2": row.get("Activo 2"),
                    "return_val": float(row["Retorno / Spread Anual (%)"]) / 100.0,
                    "confidence": float(row.get("Confianza (%)", 50)) / 100.0,
                }
            )

    w_bl, m_bl, pi_returns, mu_bl_returns = optimize_black_litterman(
        expected_returns=expected_returns,
        cov_matrix=cov_matrix,
        market_weights=mkt_weights,
        views=parsed_views,
        risk_aversion=risk_aversion,
        tau=tau,
        min_weight=min_weight,
        max_weight=max_weight,
        risk_free_rate=risk_free_rate,
    )

    st.divider()
    bl_chart_left, bl_chart_right = st.columns([1.2, 1])

    with bl_chart_left:
        ret_comp_df = pd.DataFrame(
            {
                "Activo": valid_assets,
                "Histórico (%)": (expected_returns.values * 100).round(2),
                "Equilibrio Π (%)": (pi_returns.values * 100).round(2),
                "Posterior BL (%)": (mu_bl_returns.values * 100).round(2),
            }
        )
        ret_melted = ret_comp_df.melt(
            id_vars="Activo", var_name="Fuente", value_name="Retorno Esperado (%)"
        )
        fig_bl_ret = px.bar(
            ret_melted,
            x="Activo",
            y="Retorno Esperado (%)",
            color="Fuente",
            barmode="group",
            title="Actualización Bayesiana de Retornos Esperados (%)",
            height=380,
        )
        st.plotly_chart(fig_bl_ret, use_container_width=True)

    with bl_chart_right:
        bl_weights_df = pd.DataFrame(
            {
                "Activo": valid_assets,
                "Equilibrio Mercado (%)": (mkt_weights.values * 100).round(2),
                "Black-Litterman (%)": (w_bl.values * 100).round(2),
            }
        )
        bl_w_melted = bl_weights_df.melt(
            id_vars="Activo", var_name="Portafolio", value_name="Peso (%)"
        )
        fig_bl_w = px.bar(
            bl_w_melted,
            x="Activo",
            y="Peso (%)",
            color="Portafolio",
            barmode="group",
            title="Inclinación (Tilt) de Pesos por Views (%)",
            height=380,
        )
        st.plotly_chart(fig_bl_w, use_container_width=True)

# ==========================================
# PESTAÑA 1: SIMULACIÓN MONTE CARLO
# ==========================================
with tab_mc:
    st.subheader("Proyección Estocástica de Trayectorias (Monte Carlo)")

    mc_c1, mc_c2, mc_c3, mc_c4, mc_c5 = st.columns([1.2, 1.3, 1, 0.9, 0.9])

    portfolio_options = {
        "HRP (Teoría de Grafos)": w_hrp,
        "Black-Litterman (Bayesiano)": w_bl,
        "Máximo Sharpe (Cuadrático)": w_msr,
        "Mínima Varianza (GMV)": w_gmv,
        "Mínimo CVaR (Lineal)": w_cvar,
        "Equiponderado (1/N)": w_eq,
    }

    with mc_c1:
        mc_model_name = st.selectbox(
            "Portafolio a simular:",
            options=list(portfolio_options.keys()),
            index=0,
        )
    with mc_c2:
        mc_method = st.selectbox(
            "Proceso estocástico:",
            options=[
                "GBM Multivariado (Cholesky)",
                "Block Bootstrap Histórico (Colas Pesadas)",
            ],
            index=0,
        )
    with mc_c3:
        horizon_label = st.selectbox(
            "Horizonte de proyección:",
            options=[
                "126 días (6 meses)",
                "252 días (1 año)",
                "756 días (3 años)",
                "1260 días (5 años)",
            ],
            index=1,
        )
        horizon_days = int(horizon_label.split()[0])
    with mc_c4:
        n_sims = st.selectbox(
            "Trayectorias:",
            options=[1000, 2500, 5000, 10000],
            index=2,
        )
    with mc_c5:
        initial_cap = st.number_input(
            "Capital inicial ($):",
            min_value=100.0,
            max_value=10000000.0,
            value=10000.0,
            step=1000.0,
        )

    selected_w_mc = portfolio_options[mc_model_name]
    mc_exp_returns = (
        mu_bl_returns if mc_model_name == "Black-Litterman (Bayesiano)" else expected_returns
    )

    mc_res = run_monte_carlo_simulation(
        weights=selected_w_mc,
        log_returns=log_returns,
        expected_returns=mc_exp_returns,
        cov_matrix=cov_matrix,
        initial_capital=float(initial_cap),
        horizon_days=horizon_days,
        n_sims=int(n_sims),
        method=mc_method,
        risk_free_rate=risk_free_rate,
        block_size=5,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    med_ret_pct = (mc_res["median_final"] / initial_cap) - 1.0
    mean_ret_pct = (mc_res["mean_final"] / initial_cap) - 1.0
    cvar_loss_pct = (mc_res["cvar_95_wealth"] / initial_cap) - 1.0

    with k1:
        st.metric(
            "Riqueza Mediana (P50)",
            f"${mc_res['median_final']:,.0f}",
            delta=f"{med_ret_pct:+.2%}",
        )
    with k2:
        st.metric(
            "Riqueza Esperada (Media)",
            f"${mc_res['mean_final']:,.0f}",
            delta=f"{mean_ret_pct:+.2%}",
        )
    with k3:
        st.metric(
            "Prob. de Pérdida (< Inicial)",
            f"{mc_res['prob_loss']:.1%}",
            delta=f"Prob < Rf: {mc_res['prob_underperform_rf']:.1%}",
            delta_color="off",
        )
    with k4:
        st.metric(
            "CVaR Terminal (Peor 5%)",
            f"${mc_res['cvar_95_wealth']:,.0f}",
            delta=f"{cvar_loss_pct:+.2%}",
            delta_color="inverse",
        )
    with k5:
        st.metric(
            "Max Drawdown Mediano",
            f"{mc_res['median_max_dd']:.2%}",
            delta=f"Peor 5%: {mc_res['worst_5pct_dd']:.2%}",
            delta_color="inverse",
        )

    st.divider()
    mc_left, mc_right = st.columns([1.35, 1])

    with mc_left:
        fan_df = mc_res["fan_df"]
        fig_fan = go.Figure()

        fig_fan.add_trace(
            go.Scatter(
                x=fan_df["Día"],
                y=fan_df["P95 (Optimista)"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_fan.add_trace(
            go.Scatter(
                x=fan_df["Día"],
                y=fan_df["P5 (Pesimista)"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.14)",
                name="Banda 90% (P5 – P95)",
            )
        )

        fig_fan.add_trace(
            go.Scatter(
                x=fan_df["Día"],
                y=fan_df["P75"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_fan.add_trace(
            go.Scatter(
                x=fan_df["Día"],
                y=fan_df["P25"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.28)",
                name="Rango Intercuartil (P25 – P75)",
            )
        )

        sample_paths = mc_res["sample_paths"]
        for i in range(min(15, sample_paths.shape[0])):
            fig_fan.add_trace(
                go.Scatter(
                    x=fan_df["Día"],
                    y=sample_paths[i],
                    mode="lines",
                    line=dict(color="rgba(148, 163, 184, 0.22)", width=1),
                    showlegend=(i == 0),
                    name="Trayectorias individuales (muestra)",
                    hoverinfo="skip",
                )
            )

        fig_fan.add_trace(
            go.Scatter(
                x=fan_df["Día"],
                y=fan_df["Mediana (P50)"],
                mode="lines",
                line=dict(color="#38bdf8", width=3),
                name="Mediana (P50)",
            )
        )

        fig_fan.add_hline(
            y=initial_cap,
            line_dash="dot",
            line_color="#94a3b8",
            annotation_text="Capital Inicial",
        )

        fig_fan.update_layout(
            title=f"Abanico de Proyección ({n_sims:,} simulaciones) — {mc_model_name}",
            xaxis_title="Días Bursátiles Futuros",
            yaxis_title="Valor del Portafolio ($)",
            height=450,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_fan, use_container_width=True)

    with mc_right:
        term_vals = mc_res["terminal_wealth"]
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Histogram(
                x=term_vals,
                nbinsx=45,
                marker_color="#38bdf8",
                opacity=0.78,
                name="Riqueza Final",
            )
        )

        fig_hist.add_vline(
            x=initial_cap,
            line_dash="dot",
            line_color="#94a3b8",
            annotation_text="Inicial",
            annotation_position="top right",
        )
        fig_hist.add_vline(
            x=mc_res["median_final"],
            line_dash="dash",
            line_color="#22c55e",
            annotation_text="Mediana",
            annotation_position="top right",
        )
        fig_hist.add_vline(
            x=mc_res["var_95_wealth"],
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text="VaR 95%",
            annotation_position="top left",
        )
        fig_hist.add_vline(
            x=mc_res["cvar_95_wealth"],
            line_dash="solid",
            line_color="#ef4444",
            annotation_text="CVaR 95%",
            annotation_position="bottom left",
        )

        fig_hist.update_layout(
            title=f"Distribución de Riqueza Final al Día {horizon_days}",
            xaxis_title="Valor Final del Portafolio ($)",
            yaxis_title="Frecuencia (Simulaciones)",
            height=450,
            showlegend=False,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# ==========================================
# PESTAÑA 2: WALK-FORWARD OUT-OF-SAMPLE
# ==========================================
oos_curves = None
oos_summary = None

with tab_wf:
    st.subheader("Simulación Walk-Forward con Rebalanceo Periódico y Costos")
    wf_c1, wf_c2, wf_c3 = st.columns(3)

    with wf_c1:
        est_window_label = st.selectbox(
            "Ventana móvil de entrenamiento:",
            options=["63 días (~3 meses)", "126 días (~6 meses)", "252 días (~1 año)"],
            index=2,
        )
        est_window = int(est_window_label.split()[0])

    with wf_c2:
        rebal_label = st.selectbox(
            "Frecuencia de rebalanceo:",
            options=["21 días (Mensual)", "63 días (Trimestral)", "126 días (Semestral)"],
            index=0,
        )
        rebalance_freq = int(rebal_label.split()[0])

    with wf_c3:
        tc_bps = st.slider(
            "Costo de transacción (puntos base / bps):",
            min_value=0,
            max_value=50,
            value=10,
            step=5,
            help="10 bps = 0.10% de comisión + deslizamiento sobre el volumen rotado.",
        )

    if len(log_returns) <= est_window + 10:
        st.warning(
            f"La ventana histórica descargada ({len(log_returns)} días) es muy corta para una "
            f"ventana de entrenamiento de {est_window} días. Selecciona '3y' o '5y' en el panel izquierdo."
        )
    else:
        with st.spinner("Ejecutando simulación Walk-Forward paso a paso..."):
            bl_config = {
                "market_weights": mkt_weights,
                "views": parsed_views,
                "risk_aversion": risk_aversion,
                "tau": tau,
            }
            oos_curves, oos_summary, weight_hist_map = run_walk_forward_backtest(
                log_returns=log_returns,
                est_window=est_window,
                rebalance_freq=rebalance_freq,
                tc_bps=float(tc_bps),
                use_ledoit_wolf=use_ledoit_wolf,
                min_weight=min_weight,
                max_weight=max_weight,
                risk_free_rate=risk_free_rate,
                cvar_beta=cvar_beta,
                bl_params=bl_config,
            )

        fig_oos = px.line(
            oos_curves,
            title=f"Crecimiento Out-of-Sample (Base 100) • Rebalanceo cada {rebalance_freq}d • Costo {tc_bps} bps",
            labels={
                "value": "Capital Acumulado",
                "index": "Fecha",
                "variable": "Modelo",
            },
            height=430,
        )
        st.plotly_chart(fig_oos, use_container_width=True)

        st.markdown("**Métricas Reales Out-of-Sample (Netas de Costos de Transacción)**")
        st.dataframe(oos_summary, use_container_width=True)

        st.divider()
        wf_bottom_left, wf_bottom_right = st.columns([1.15, 1])

        with wf_bottom_left:
            selected_model_weights = st.selectbox(
                "Inspeccionar evolución dinámica de pesos para:",
                options=list(weight_hist_map.keys()),
                index=4,
            )
            w_hist_df = weight_hist_map[selected_model_weights]
            fig_area = px.area(
                w_hist_df,
                title=f"Asignación en Cada Rebalanceo — {selected_model_weights} (%)",
                labels={
                    "value": "Peso (%)",
                    "Fecha": "Fecha de Rebalanceo",
                    "variable": "Activo",
                },
                height=360,
            )
            fig_area.update_yaxes(range=[0, 100])
            st.plotly_chart(fig_area, use_container_width=True)

        with wf_bottom_right:
            drawdowns_oos = ((oos_curves / oos_curves.cummax()) - 1.0) * 100.0
            fig_dd = px.line(
                drawdowns_oos,
                title="Caídas desde Máximos Históricos — Drawdown (%)",
                labels={
                    "value": "Drawdown (%)",
                    "index": "Fecha",
                    "variable": "Modelo",
                },
                height=435,
            )
            st.plotly_chart(fig_dd, use_container_width=True)

# ==========================================
# PESTAÑA 4: FRONTERA EFICIENTE Y PESOS
# ==========================================
with tab_frontier:
    left_chart, right_chart = st.columns([1.25, 1])

    with left_chart:
        fig_ef = go.Figure()

        if not frontier_df.empty:
            fig_ef.add_trace(
                go.Scatter(
                    x=frontier_df["volatility"] * 100,
                    y=frontier_df["return"] * 100,
                    mode="lines",
                    name="Frontera Eficiente",
                    line=dict(color="#38bdf8", width=3),
                )
            )

        asset_vols = np.sqrt(np.diag(cov_matrix.values)) * 100
        asset_rets = expected_returns.values * 100
        fig_ef.add_trace(
            go.Scatter(
                x=asset_vols,
                y=asset_rets,
                mode="markers+text",
                name="Activos",
                text=expected_returns.index,
                textposition="top center",
                marker=dict(size=8, color="#94a3b8"),
            )
        )

        m_bl_hist = portfolio_performance(
            w_bl.values, expected_returns, cov_matrix, risk_free_rate
        )

        portfolios_plot = [
            ("Máximo Sharpe", m_msr, "#22c55e", "star", 14),
            ("Black-Litterman", m_bl_hist, "#ec4899", "hexagon", 14),
            ("Mínima Varianza", m_gmv, "#f59e0b", "diamond", 13),
            ("Mínimo CVaR", m_cvar, "#a855f7", "pentagon", 13),
            ("HRP (Grafos)", m_hrp, "#06b6d4", "triangle-up", 14),
            ("Equiponderado (1/N)", m_eq, "#f43f5e", "x", 11),
        ]
        for name, metrics, color, symbol, size in portfolios_plot:
            fig_ef.add_trace(
                go.Scatter(
                    x=[metrics["volatility"] * 100],
                    y=[metrics["return"] * 100],
                    mode="markers",
                    name=name,
                    marker=dict(size=size, color=color, symbol=symbol),
                )
            )

        fig_ef.update_layout(
            title="Comparación en el Plano Riesgo–Retorno",
            xaxis_title="Volatilidad Anualizada (%)",
            yaxis_title="Retorno Esperado Anual (%)",
            height=480,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_ef, use_container_width=True)

    with right_chart:
        weights_df = pd.DataFrame(
            {
                "Activo": valid_assets,
                "Black-Litterman (%)": (w_bl.values * 100).round(2),
                "Max Sharpe (%)": (w_msr.values * 100).round(2),
                "Min Varianza (%)": (w_gmv.values * 100).round(2),
                "Min CVaR (%)": (w_cvar.values * 100).round(2),
                "HRP (%)": (w_hrp.values * 100).round(2),
            }
        )
        weights_melted = weights_df.melt(
            id_vars="Activo", var_name="Modelo", value_name="Peso (%)"
        )
        fig_w = px.bar(
            weights_melted,
            x="Activo",
            y="Peso (%)",
            color="Modelo",
            barmode="group",
            title="Asignación Estática de Pesos (%)",
            height=310,
        )
        st.plotly_chart(fig_w, use_container_width=True)
        st.dataframe(weights_df.set_index("Activo"), use_container_width=True)

# ==========================================
# PESTAÑA 5: SIMULACIÓN IN-SAMPLE
# ==========================================
with tab_insample:
    strategies = {
        "Black-Litterman": w_bl,
        "Máximo Sharpe": w_msr,
        "Mínima Varianza": w_gmv,
        f"Mínimo CVaR ({cvar_beta:.0%})": w_cvar,
        "HRP (Grafos)": w_hrp,
        "Equiponderado (1/N)": w_eq,
    }

    curves = {}
    summary_rows = []
    for label, w_vec in strategies.items():
        curve, mdd, sortino, emp_cvar = compute_in_sample_metrics(
            log_returns, w_vec, risk_free_rate, cvar_beta
        )
        curves[label] = curve
        summary_rows.append(
            {
                "Estrategia": label,
                "Retorno Acumulado": f"{(curve.iloc[-1] - 100):.2f}%",
                "Maximum Drawdown": f"{mdd:.2%}",
                f"CVaR Diario ({cvar_beta:.0%})": f"-{emp_cvar:.2%}",
                "Ratio de Sortino": f"{sortino:.2f}",
            }
        )

    fig_bt = px.line(
        pd.DataFrame(curves),
        title="Simulación Estática In-Sample (Base 100 — Pesos Fijos Retrospectivos)",
        labels={"value": "Valor del Portafolio", "index": "Fecha", "variable": "Modelo"},
        height=420,
    )
    st.plotly_chart(fig_bt, use_container_width=True)
    st.dataframe(pd.DataFrame(summary_rows).set_index("Estrategia"), use_container_width=True)

# ==========================================
# PESTAÑA 6: CLUSTERING JERÁRQUICO Y ÁLGEBRA LINEAL
# ==========================================
with tab_matrix:
    col_raw, col_hrp = st.columns(2)

    with col_raw:
        corr_raw = log_returns.corr()
        fig_corr_raw = px.imshow(
            corr_raw,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matriz de Correlación Original",
            height=410,
        )
        st.plotly_chart(fig_corr_raw, use_container_width=True)

    with col_hrp:
        corr_hrp = log_returns[hrp_order].corr()
        fig_corr_hrp = px.imshow(
            corr_hrp,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matriz Cuasi-Diagonalizada por HRP (Clústeres)",
            height=410,
        )
        st.plotly_chart(fig_corr_hrp, use_container_width=True)

    cond_sample = float(np.linalg.cond(sample_cov.values))
    cond_shrunk = float(np.linalg.cond(shrunk_cov.values))
    st.info(
        f"**Diagnóstico de Álgebra Lineal:** Número de condición de Covarianza Muestral = `{cond_sample:.1f}` "
        f"vs. Ledoit-Wolf = `{cond_shrunk:.1f}`. "
        f"Orden jerárquico descubierto por HRP: `{' → '.join(hrp_order)}`."
    )

# ==========================================
# PESTAÑA 7: DIAGNÓSTICO Y RECOMENDACIONES
# ==========================================
with tab_rec:
    st.subheader("Síntesis Cuantitativa y Recomendaciones de Asignación")

    rec_c1, rec_c2 = st.columns([1.4, 1])
    with rec_c1:
        risk_profile = st.selectbox(
            "Objetivo / Perfil de Riesgo para ponderar los modelos:",
            options=[
                "Moderado / Balanceado (Estabilidad Out-of-Sample)",
                "Conservador (Preservación y Baja Caída)",
                "Crecimiento (Mayor Retorno Ajustado por Riesgo)",
                "Táctico (Basado en Views Bayesianos)",
            ],
            index=0,
        )
    with rec_c2:
        max_dd_tol_pct = st.slider(
            "Tolerancia máxima de caída (Drawdown %):",
            min_value=10,
            max_value=60,
            value=25,
            step=5,
        )
        max_dd_tolerance = -float(max_dd_tol_pct) / 100.0

    models_weights_dict = {
        "HRP (Grafos)": w_hrp,
        "Black-Litterman": w_bl,
        "Mínimo CVaR": w_cvar,
        "Mínima Varianza": w_gmv,
        "Máximo Sharpe": w_msr,
        "Equiponderado (1/N)": w_eq,
    }
    models_metrics_dict = {
        "HRP (Grafos)": m_hrp,
        "Black-Litterman": m_bl,
        "Mínimo CVaR": m_cvar,
        "Mínima Varianza": m_gmv,
        "Máximo Sharpe": m_msr,
        "Equiponderado (1/N)": m_eq,
    }

    rec_output = generate_quantitative_recommendations(
        valid_assets=valid_assets,
        log_returns=log_returns,
        expected_returns=expected_returns,
        sample_cov=sample_cov,
        shrunk_cov=shrunk_cov,
        models_weights=models_weights_dict,
        models_metrics=models_metrics_dict,
        oos_curves=oos_curves,
        oos_summary=oos_summary,
        risk_profile=risk_profile,
        capital=float(initial_cap),
        max_dd_tolerance=max_dd_tolerance,
        tc_bps=float(tc_bps),
        use_ledoit_wolf=use_ledoit_wolf,
        cvar_beta=cvar_beta,
    )

    # Banner de Modelo Sugerido
    b1, b2 = st.columns([1.4, 1])
    with b1:
        st.success(
            f"**Modelo Matemático Sugerido:** `{rec_output['best_model']}` "
            f"(Alternativa defensiva/complementaria: `{rec_output['runner_up_model']}`)"
        )
    with b2:
        eval_basis = (
            "Evidencia Out-of-Sample (Walk-Forward) + Estructura"
            if rec_output["has_oos"]
            else "Optimización Estática + Estructura"
        )
        st.info(f"**Base de evaluación:** {eval_basis}")

    st.divider()

    # Alertas de Diagnóstico Estructural
    st.markdown("### 1. Diagnóstico del Universo y Estabilidad Numérica")
    for alert in rec_output["alerts"]:
        msg = f"**{alert['titulo']}:** {alert['detalle']}"
        if alert["nivel"] == "warning":
            st.warning(msg)
        else:
            st.success(msg)

    st.divider()

    # Ranking Multicriterio y Plan de Asignación
    r_left, r_right = st.columns([1.25, 1])

    with r_left:
        st.markdown("### 2. Ranking Multicriterio de Modelos (0–100 pts)")
        st.dataframe(
            rec_output["ranking_df"].set_index("Modelo"),
            use_container_width=True,
        )

    with r_right:
        st.markdown(
            f"### 3. Asignación Sugerida — {rec_output['best_model']} (${initial_cap:,.0f})"
        )
        st.dataframe(
            rec_output["allocation_df"].set_index("Activo"),
            use_container_width=True,
        )

    st.markdown("### 4. Plan de Acción Sugerido")
    for idx, step in enumerate(rec_output["action_steps"], start=1):
        st.markdown(f"**{idx}.** {step}")

    st.caption(
        "Nota metodológica: Este módulo entrega apoyo cuantitativo a la decisión basado en datos históricos, "
        "álgebra lineal y simulaciones estocásticas; no constituye asesoría financiera regulada."
    )
