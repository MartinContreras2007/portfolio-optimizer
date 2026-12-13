import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def portfolio_performance(
    weights: np.ndarray,
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.04,
) -> dict[str, float]:
    """Calcula retorno esperado, volatilidad anualizada y ratio de Sharpe."""
    ret = float(np.dot(weights, expected_returns.values))
    vol = float(np.sqrt(weights.T @ cov_matrix.values @ weights))
    sharpe = (ret - risk_free_rate) / vol if vol > 1e-8 else 0.0
    return {"return": ret, "volatility": vol, "sharpe": sharpe}


def _clean_weights(
    raw_weights: np.ndarray,
    assets: pd.Index,
    min_weight: float,
    max_weight: float,
) -> pd.Series:
    """Elimina ruido numérico del solver y normaliza los pesos a suma 1."""
    w = np.clip(raw_weights, min_weight, max_weight)
    w[np.abs(w) < 1e-5] = 0.0
    w = w / np.sum(w)
    return pd.Series(w, index=assets)


def optimize_min_variance(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    risk_free_rate: float = 0.04,
) -> tuple[pd.Series, dict[str, float]]:
    """Calcula el portafolio de Mínima Varianza Global (GMV)."""
    n = len(expected_returns)
    w = cp.Variable(n)
    sigma = cp.psd_wrap(cov_matrix.values)

    objective = cp.Minimize(cp.quad_form(w, sigma))
    constraints = [cp.sum(w) == 1, w >= min_weight, w <= max_weight]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    weights = _clean_weights(w.value, expected_returns.index, min_weight, max_weight)
    metrics = portfolio_performance(
        weights.values, expected_returns, cov_matrix, risk_free_rate
    )
    return weights, metrics


def optimize_max_sharpe(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    risk_free_rate: float = 0.04,
) -> tuple[pd.Series, dict[str, float]]:
    """Calcula el portafolio de Máximo Sharpe vía transformación de Charnes-Cooper."""
    n = len(expected_returns)
    y = cp.Variable(n)
    kappa = cp.Variable(nonneg=True)
    sigma = cp.psd_wrap(cov_matrix.values)
    excess_returns = expected_returns.values - risk_free_rate

    objective = cp.Minimize(cp.quad_form(y, sigma))
    constraints = [
        excess_returns @ y == 1,
        cp.sum(y) == kappa,
        y >= min_weight * kappa,
        y <= max_weight * kappa,
        kappa >= 1e-6,
    ]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    if (
        problem.status in ["optimal", "optimal_inaccurate"]
        and kappa.value is not None
        and kappa.value > 1e-7
    ):
        raw_w = y.value / kappa.value
        weights = _clean_weights(raw_w, expected_returns.index, min_weight, max_weight)
        metrics = portfolio_performance(
            weights.values, expected_returns, cov_matrix, risk_free_rate
        )
        return weights, metrics

    return optimize_min_variance(
        expected_returns, cov_matrix, min_weight, max_weight, risk_free_rate
    )


def optimize_min_cvar(
    log_returns: pd.DataFrame,
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    beta: float = 0.95,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    risk_free_rate: float = 0.04,
) -> tuple[pd.Series, dict[str, float], float]:
    """Minimiza el Conditional Value-at-Risk (Expected Shortfall) mediante Programación Lineal."""
    simple_returns = np.expm1(log_returns.values)
    t_obs, n = simple_returns.shape

    w = cp.Variable(n)
    alpha = cp.Variable()
    u = cp.Variable(t_obs, nonneg=True)

    portfolio_losses = -simple_returns @ w
    objective = cp.Minimize(alpha + (1.0 / ((1.0 - beta) * t_obs)) * cp.sum(u))
    constraints = [
        u >= portfolio_losses - alpha,
        cp.sum(w) == 1,
        w >= min_weight,
        w <= max_weight,
    ]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    weights = _clean_weights(w.value, expected_returns.index, min_weight, max_weight)
    metrics = portfolio_performance(
        weights.values, expected_returns, cov_matrix, risk_free_rate
    )
    daily_cvar = float(problem.value)
    return weights, metrics, daily_cvar


def _get_cluster_var(cov: np.ndarray, cluster_items: list[int]) -> float:
    """Calcula la varianza de un sub-clúster usando pesos de varianza inversa."""
    sub_cov = cov[np.ix_(cluster_items, cluster_items)]
    inv_diag = 1.0 / np.diag(sub_cov)
    ivp_weights = inv_diag / np.sum(inv_diag)
    return float(ivp_weights.T @ sub_cov @ ivp_weights)


def optimize_hrp(
    log_returns: pd.DataFrame,
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.04,
) -> tuple[pd.Series, dict[str, float], list[str]]:
    """Asigna pesos mediante Hierarchical Risk Parity (Teoría de Grafos y Bisección Recursiva)."""
    corr = log_returns.corr().values
    dist_matrix = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist_matrix, 0.0)

    condensed_dist = squareform(dist_matrix, checks=False)
    link = linkage(condensed_dist, method="single")
    sort_ix = leaves_list(link).tolist()

    cov_vals = cov_matrix.values
    weights = np.ones(len(sort_ix))
    clusters = [sort_ix]

    while len(clusters) > 0:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) > 1:
                mid = len(cluster) // 2
                left_cluster = cluster[:mid]
                right_cluster = cluster[mid:]

                var_left = _get_cluster_var(cov_vals, left_cluster)
                var_right = _get_cluster_var(cov_vals, right_cluster)

                alpha = 1.0 - var_left / (var_left + var_right)
                weights[left_cluster] *= alpha
                weights[right_cluster] *= 1.0 - alpha

                if len(left_cluster) > 1:
                    next_clusters.append(left_cluster)
                if len(right_cluster) > 1:
                    next_clusters.append(right_cluster)
        clusters = next_clusters

    hrp_weights = pd.Series(weights / np.sum(weights), index=expected_returns.index)
    ordered_assets = [expected_returns.index[i] for i in sort_ix]
    metrics = portfolio_performance(
        hrp_weights.values, expected_returns, cov_matrix, risk_free_rate
    )
    return hrp_weights, metrics, ordered_assets


def optimize_black_litterman(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    market_weights: pd.Series,
    views: list[dict],
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    risk_free_rate: float = 0.04,
) -> tuple[pd.Series, dict[str, float], pd.Series, pd.Series]:
    """Calcula retornos posteriores bayesianos y pesos óptimos bajo Black-Litterman."""
    assets = expected_returns.index.tolist()
    n = len(assets)
    sigma = cov_matrix.values

    w_mkt = market_weights.reindex(assets).fillna(0.0).values
    w_mkt = w_mkt / np.sum(w_mkt) if np.sum(w_mkt) > 0 else np.repeat(1.0 / n, n)

    # 1. Retornos implícitos de equilibrio (CAPM inverso)
    pi_vals = risk_free_rate + risk_aversion * (sigma @ w_mkt)
    pi_series = pd.Series(pi_vals, index=assets)

    # 2. Construcción de matrices P, Q y Omega desde las views válidas
    p_rows = []
    q_vals = []
    omega_diag = []

    for v in views:
        a1 = v.get("asset1")
        v_type = v.get("type")
        a2 = v.get("asset2")
        q_val = v.get("return_val")
        conf = v.get("confidence")

        if a1 not in assets or q_val is None or conf is None:
            continue

        row = np.zeros(n)
        idx1 = assets.index(a1)
        row[idx1] = 1.0

        if v_type == "Relativa (supera a)":
            if a2 not in assets or a2 == a1:
                continue
            idx2 = assets.index(a2)
            row[idx2] = -1.0

        c_clipped = float(np.clip(conf, 0.05, 0.99))
        view_var = float(row @ sigma @ row.T)
        omega_k = max(((1.0 - c_clipped) / c_clipped) * tau * view_var, 1e-8)

        p_rows.append(row)
        q_vals.append(float(q_val))
        omega_diag.append(omega_k)

    # 3. Actualización bayesiana
    if len(p_rows) > 0:
        P = np.vstack(p_rows)
        Q = np.array(q_vals)
        omega_inv = np.diag(1.0 / np.array(omega_diag))

        tau_sigma_inv = np.linalg.solve(tau * sigma, np.eye(n))
        precision = tau_sigma_inv + P.T @ omega_inv @ P
        rhs = tau_sigma_inv @ pi_vals + P.T @ omega_inv @ Q

        mu_bl_vals = np.linalg.solve(precision, rhs)
        sigma_bl_vals = sigma + np.linalg.solve(precision, np.eye(n))
    else:
        mu_bl_vals = pi_vals.copy()
        sigma_bl_vals = (1.0 + tau) * sigma

    mu_bl_series = pd.Series(mu_bl_vals, index=assets)
    sigma_bl_df = pd.DataFrame(sigma_bl_vals, index=assets, columns=assets)

    # 4. Optimización de utilidad cuadrática posterior
    w = cp.Variable(n)
    sigma_bl_psd = cp.psd_wrap(sigma_bl_vals)
    excess_bl = mu_bl_vals - risk_free_rate

    objective = cp.Maximize(
        excess_bl @ w - 0.5 * risk_aversion * cp.quad_form(w, sigma_bl_psd)
    )
    constraints = [cp.sum(w) == 1, w >= min_weight, w <= max_weight]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    weights = _clean_weights(w.value, expected_returns.index, min_weight, max_weight)
    metrics = portfolio_performance(
        weights.values, mu_bl_series, sigma_bl_df, risk_free_rate
    )
    return weights, metrics, pi_series, mu_bl_series


def compute_efficient_frontier(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    risk_free_rate: float = 0.04,
    num_points: int = 30,
) -> pd.DataFrame:
    """Genera los puntos de la Frontera Eficiente de Markowitz."""
    n = len(expected_returns)
    sigma = cp.psd_wrap(cov_matrix.values)

    _, gmv_metrics = optimize_min_variance(
        expected_returns, cov_matrix, min_weight, max_weight, risk_free_rate
    )
    min_ret = gmv_metrics["return"]

    w_max = cp.Variable(n)
    max_ret_prob = cp.Problem(
        cp.Maximize(expected_returns.values @ w_max),
        [cp.sum(w_max) == 1, w_max >= min_weight, w_max <= max_weight],
    )
    max_ret_prob.solve()
    max_ret = float(max_ret_prob.value)

    target_returns = np.linspace(min_ret, max_ret, num_points)
    frontier_rows = []

    for target in target_returns:
        w = cp.Variable(n)
        prob = cp.Problem(
            cp.Minimize(cp.quad_form(w, sigma)),
            [
                cp.sum(w) == 1,
                expected_returns.values @ w >= target - 1e-6,
                w >= min_weight,
                w <= max_weight,
            ],
        )
        prob.solve()

        if prob.status in ["optimal", "optimal_inaccurate"] and w.value is not None:
            weights = _clean_weights(
                w.value, expected_returns.index, min_weight, max_weight
            )
            metrics = portfolio_performance(
                weights.values, expected_returns, cov_matrix, risk_free_rate
            )
            row = {**metrics, **weights.to_dict()}
            frontier_rows.append(row)

    return pd.DataFrame(frontier_rows)
