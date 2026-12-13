import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def fetch_price_data(tickers: list[str], period: str = "3y") -> pd.DataFrame:
    """Descarga precios de cierre ajustados y limpia datos faltantes."""
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    prices = raw["Close"]

    # Garantiza formato DataFrame incluso si se selecciona un solo ticker
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.dropna(how="all").ffill().dropna()
    return prices


def compute_return_metrics(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Calcula retornos logarítmicos diarios y retornos esperados anualizados."""
    log_returns = np.log(prices / prices.shift(1)).dropna()
    expected_returns = log_returns.mean() * TRADING_DAYS
    return log_returns, expected_returns


def compute_covariance_matrices(
    log_returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula la covarianza muestral y la covarianza estabilizada de Ledoit-Wolf."""
    sample_cov = log_returns.cov() * TRADING_DAYS

    lw = LedoitWolf()
    lw.fit(log_returns.values)
    shrunk_cov = pd.DataFrame(
        lw.covariance_ * TRADING_DAYS,
        index=log_returns.columns,
        columns=log_returns.columns,
    )
    return sample_cov, shrunk_cov
