"""
Tier 3 Integration & Regression Tests: App Integrity, Optional sklearn Fallback,
Manual Upload Signature, Bootstrap Dimension Alignment, Risk Metrics Alignment,
Excel Export Formulas, and Headless Streamlit AppTest Verification.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.analytics.risk_metrics import compute_portfolio_risk_metrics
from src.data.loader import fetch_asset_data, load_manual_file, parse_manual_data
from src.export.exporter import export_full_excel
from src.models import covariance as cov_module
from src.models.covariance import (
    _ledoit_wolf_diagonal_numpy,
    estimate_covariance_matrix,
    ledoit_wolf_diagonal,
)
from src.simulation.trajectory_monte_carlo import run_trajectory_monte_carlo


# ===========================================================================
# 1. Pure-NumPy Ledoit-Wolf Diagonal Shrinkage (sklearn-free) Oracle & Edge Cases
# ===========================================================================

def _independent_lw2004_scaled_identity_oracle(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Independent reference implementation of Ledoit & Wolf (2004) Theorem 3.3."""
    t_obs, n_assets = x.shape
    y = x - np.mean(x, axis=0, keepdims=True)
    s = (y.T @ y) / t_obs
    m = np.trace(s) / n_assets
    d2 = np.sum((s - m * np.eye(n_assets)) ** 2) / n_assets
    if d2 <= 1e-30:
        return s, 0.0
    # Explicit sum over t of ||y_t y_t^T - S||_F^2 / N
    b2_sum = 0.0
    for t in range(t_obs):
        outer_t = np.outer(y[t], y[t])
        b2_sum += np.sum((outer_t - s) ** 2) / n_assets
    b2_bar = b2_sum / (t_obs ** 2)
    b2 = min(b2_bar, d2)
    delta = b2 / d2
    sigma = (1.0 - delta) * s + delta * m * np.eye(n_assets)
    return sigma, float(delta)


def test_ledoit_wolf_diagonal_numpy_matches_independent_oracle(monkeypatch):
    """Verify fallback matches independent Ledoit-Wolf (2004) oracle to machine precision."""
    rng = np.random.default_rng(7)
    x = rng.normal(0.0005, 0.015, size=(120, 6))
    x[:, 1] = 0.7 * x[:, 0] + 0.3 * x[:, 1]

    expected_sigma, expected_delta = _independent_lw2004_scaled_identity_oracle(x)

    monkeypatch.setattr(cov_module, "_SklearnLedoitWolf", None)
    cov_ann, delta = ledoit_wolf_diagonal(x, ann_factor=252)

    np.testing.assert_allclose(delta, expected_delta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_ann, expected_sigma * 252, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_ann, cov_ann.T, atol=1e-14)
    assert np.min(np.linalg.eigvalsh(cov_ann)) > 0.0


def test_ledoit_wolf_diagonal_edge_cases_without_sklearn(monkeypatch):
    """Verify T < N, all-constant, mixed-constant, and extreme scaling without sklearn."""
    monkeypatch.setattr(cov_module, "_SklearnLedoitWolf", None)

    # 1. Underdetermined T < N (T=4, N=8)
    rng = np.random.default_rng(11)
    x_small = rng.normal(0.0, 0.02, size=(4, 8))
    cov_small, delta_small = ledoit_wolf_diagonal(x_small, ann_factor=252)
    assert 0.0 < delta_small <= 1.0
    assert np.min(np.linalg.eigvalsh(cov_small)) > 0.0

    # 2. All constant returns (zero variance)
    x_zero = np.full((20, 4), 0.001)
    cov_zero, delta_zero = ledoit_wolf_diagonal(x_zero, ann_factor=252)
    assert delta_zero == 0.0
    assert np.all(cov_zero == 0.0)
    assert not np.isnan(cov_zero).any()

    # 3. Scale invariance across 20 orders of magnitude (no overflow/underflow)
    x_base = rng.normal(0.0, 0.01, size=(60, 4))
    cov_base, delta_base = _ledoit_wolf_diagonal_numpy(x_base)
    cov_tiny, delta_tiny = _ledoit_wolf_diagonal_numpy(x_base * 1e-10)
    cov_huge, delta_huge = _ledoit_wolf_diagonal_numpy(x_base * 1e10)
    np.testing.assert_allclose(delta_tiny, delta_base, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(delta_huge, delta_base, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_tiny, cov_base * 1e-20, rtol=1e-12, atol=1e-32)
    np.testing.assert_allclose(cov_huge, cov_base * 1e20, rtol=1e-12, atol=1e-12)

    # 4. Dispatcher integration with CASH asset
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    df_mixed = pd.DataFrame(
        {"AAPL": x_base[:, 0], "MSFT": x_base[:, 1], "CASH": np.zeros(60)},
        index=dates,
    )
    cov_df, meta = estimate_covariance_matrix(df_mixed, method="ledoit_wolf_diag")
    assert cov_df.shape == (3, 3)
    assert cov_df.loc["CASH", "CASH"] == 0.0
    assert 0.0 <= meta["shrinkage_delta"] <= 1.0


def test_ledoit_wolf_diagonal_matches_sklearn_if_installed():
    """If scikit-learn is installed in the environment, assert exact numerical equivalence."""
    sklearn_cov = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(99)
    x = rng.normal(0.0003, 0.018, size=(150, 7))
    lw = sklearn_cov.LedoitWolf(assume_centered=False).fit(x)
    sigma_np, delta_np = _ledoit_wolf_diagonal_numpy(x)
    np.testing.assert_allclose(delta_np, lw.shrinkage_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sigma_np, lw.covariance_, rtol=1e-12, atol=1e-12)


# ===========================================================================
# 2. Manual File Upload `filename=` Parameter & Case-Insensitive Fetch
# ===========================================================================

def test_load_manual_file_accepts_filename_kwarg_for_csv_and_excel():
    """Verify load_manual_file / parse_manual_data accepts filename= as called by app.py."""
    csv_bytes = (
        b"Date,aapl,msft\n"
        b"2024-01-02,185.5,370.2\n"
        b"2024-01-03,186.1,372.0\n"
        b"2024-01-04,187.0,374.5\n"
    )
    df_csv = load_manual_file(csv_bytes, filename="prices.csv")
    assert list(df_csv.columns) == ["aapl", "msft"]
    assert len(df_csv) == 3

    buf = io.BytesIO()
    pd.DataFrame({
        "Date": pd.date_range("2024-01-02", periods=5, freq="B"),
        "SPY": [470.0, 472.0, 471.0, 475.0, 478.0],
        "TLT": [95.0, 96.0, 95.5, 97.0, 96.5],
    }).to_excel(buf, index=False)
    df_xlsx = parse_manual_data(buf.getvalue(), filename="portfolio.xlsx")
    assert list(df_xlsx.columns) == ["SPY", "TLT"]
    assert len(df_xlsx) == 5


def test_fetch_asset_data_lowercase_tickers_and_cash():
    """Verify lowercase tickers are matched cleanly against uppercased price columns."""
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    cols = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Close", "MSFT")], names=["Price", "Ticker"])
    mock_df = pd.DataFrame(
        [[150.0, 300.0], [151.0, 302.0], [152.0, 301.0], [153.0, 305.0], [154.0, 306.0]],
        index=dates,
        columns=cols,
    )
    with patch("yfinance.download", return_value=mock_df):
        df = fetch_asset_data(["aapl", "msft", "cash"], "2024-01-01", "2024-01-10")
    assert list(df.columns) == ["AAPL", "MSFT", "CASH"]
    assert len(df) == 5


# ===========================================================================
# 3. Bootstrap Monte Carlo Column Validation
# ===========================================================================

def test_bootstrap_monte_carlo_mismatched_columns_raises_clear_error():
    """Verify clear ValueError when historical_returns columns != weights length."""
    rng = np.random.default_rng(42)
    hist_6 = rng.normal(0.0005, 0.01, size=(100, 6))
    with pytest.raises(ValueError, match="column count"):
        run_trajectory_monte_carlo(
            expected_returns=np.full(5, 0.08),
            cov_matrix=np.eye(5) * 0.02,
            weights=np.full(5, 0.2),
            years=1,
            num_simulations=100,
            model="bootstrap",
            historical_returns=hist_6,
            seed=42,
        )


# ===========================================================================
# 4. Risk Metrics Benchmark Alignment & Constant-Series Safety
# ===========================================================================

def test_risk_metrics_benchmark_index_alignment_and_zero_variance_safety():
    """Verify R^2 and Jensen alpha align benchmark by date index and handle zero-std cleanly."""
    rng = np.random.default_rng(77)
    full_dates = pd.date_range("2023-01-02", periods=200, freq="B")
    bm_series = pd.Series(rng.normal(0.0004, 0.012, size=200), index=full_dates, name="SPY")

    # Portfolio starts 80 trading days later and perfectly tracks benchmark
    sub_dates = full_dates[80:]
    port_df = pd.DataFrame({"TRACK": bm_series.loc[sub_dates].values}, index=sub_dates)

    metrics = compute_portfolio_risk_metrics(
        weights=[1.0],
        daily_returns=port_df,
        rf=0.04,
        benchmark_returns=bm_series,
        benchmark_ticker="SPY",
    )
    assert abs(metrics.beta - 1.0) < 1e-9
    assert abs(metrics.r_squared - 1.0) < 1e-9
    assert abs(metrics.alpha_jensen) < 1e-9

    # Constant (100% CASH) portfolio must produce R^2 == 0.0 with zero warnings
    cash_df = pd.DataFrame({"CASH": np.zeros(len(sub_dates))}, index=sub_dates)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cash_metrics = compute_portfolio_risk_metrics(
            weights=[1.0],
            daily_returns=cash_df,
            rf=0.04,
            benchmark_returns=bm_series,
            benchmark_ticker="SPY",
        )
    assert cash_metrics.r_squared == 0.0
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warns) == 0


# ===========================================================================
# 5. Excel Export Weights Sheet Formulas & Number Formats
# ===========================================================================

def test_excel_weights_sheet_sum_formulas_and_formats():
    """Verify Ponderaciones sheet puts =SUM() and 0.00% on weight columns including Máximo Sharpe."""
    df_weights_raw = pd.DataFrame({
        "Ticker": ["AAPL", "MSFT", "TLT"],
        "Nombre / Descripción": ["Apple Inc.", "Microsoft Corp.", "iShares 20+ Year Treasury"],
        "Cartera Usuario": [0.40, 0.35, 0.25],
        "Máximo Sharpe": [0.50, 0.30, 0.20],
        "Mínima Varianza (GMV)": [0.10, 0.20, 0.70],
        "Equiponderada (1/N)": [1 / 3, 1 / 3, 1 / 3],
        "Retorno Anual (μ)": [0.18, 0.16, 0.04],
        "Volatilidad Anual (σ)": [0.24, 0.22, 0.14],
        "Sharpe Individual": [0.583, 0.545, 0.000],
        "Beta Individual (β vs SPY)": [1.20, 1.10, -0.15],
    })

    xlsx_bytes = export_full_excel(weights_dict=df_weights_raw)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    ws = wb["Ponderaciones"]

    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    totals = [ws.cell(ws.max_row, c).value for c in range(1, ws.max_column + 1)]
    data_formats = [ws.cell(2, c).number_format for c in range(1, ws.max_column + 1)]

    header_to_total = dict(zip(headers, totals))
    header_to_fmt = dict(zip(headers, data_formats))

    # Text column must NOT get a SUM formula
    assert header_to_total["Nombre / Descripción"] == "-"

    # All 4 portfolio weight columns MUST get =SUM(...) and 0.00% format
    for col in ["Cartera Usuario", "Máximo Sharpe", "Mínima Varianza (GMV)", "Equiponderada (1/N)"]:
        assert str(header_to_total[col]).startswith("=SUM("), f"{col} missing SUM formula"
        assert header_to_fmt[col] == "0.00%", f"{col} wrong format: {header_to_fmt[col]}"

    # Individual stat columns MUST NOT get =SUM(...)
    for col in ["Retorno Anual (μ)", "Volatilidad Anual (σ)", "Sharpe Individual", "Beta Individual (β vs SPY)"]:
        assert header_to_total[col] == "-", f"{col} should not have SUM formula"
    assert header_to_fmt["Sharpe Individual"] == "0.000"
    assert header_to_fmt["Beta Individual (β vs SPY)"] == "0.000"
    assert header_to_fmt["Retorno Anual (μ)"] == "0.00%"


# ===========================================================================
# 6. Headless Streamlit AppTest End-to-End Verification
# ===========================================================================

def test_streamlit_app_e2e_presets_estimators_and_bootstrap():
    """Run app.py end-to-end via Streamlit AppTest covering Big Tech + Bootstrap + Ledoit-Wolf Diag + CAPM."""
    from streamlit.testing.v1 import AppTest

    dates = pd.date_range("2023-01-02", periods=260, freq="B")

    def fake_yf_download(tickers, **kwargs):
        tlist = [tickers] if isinstance(tickers, str) else list(tickers)
        data = {}
        for idx, t in enumerate(tlist):
            rng = np.random.default_rng(1000 + idx)
            rets = rng.normal(0.0005, 0.015, size=len(dates))
            data[("Close", t)] = 100.0 * np.exp(np.cumsum(rets))
        df = pd.DataFrame(data, index=dates)
        df.columns = pd.MultiIndex.from_tuples(df.columns, names=["Price", "Ticker"])
        return df

    fake_ticker = MagicMock()
    fake_ticker.info = {
        "sector": "Technology",
        "industry": "Software",
        "country": "United States",
        "quoteType": "EQUITY",
        "marketCap": 500e9,
        "shortName": "Mock Corp",
    }

    captured_excel: list[bytes] = []
    real_export_full_excel = export_full_excel

    def spy_export_full_excel(*args, **kwargs):
        result = real_export_full_excel(*args, **kwargs)
        captured_excel.append(result)
        return result

    with (
        patch("yfinance.download", side_effect=fake_yf_download),
        patch("yfinance.Ticker", return_value=fake_ticker),
        patch("src.export.exporter.export_full_excel", side_effect=spy_export_full_excel),
    ):
        app_path = Path(__file__).resolve().parents[2] / "app.py"
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        assert len(at.exception) == 0, f"Default startup failed: {at.exception}"

        # Click Big Tech preset (benchmark SPY is NOT in portfolio)
        big_tech_btn = next(b for b in at.button if "Big Tech" in b.label)
        big_tech_btn.click().run()
        assert len(at.exception) == 0, f"Big Tech preset failed: {at.exception}"

        # Switch MC model to Block Bootstrap (previously crashed with 5 vs 6 matmul mismatch)
        mc_sb = next(sb for sb in at.selectbox if "Modelo Estoc" in sb.label)
        mc_sb.select("bootstrap").run()
        assert len(at.exception) == 0, f"Bootstrap MC failed: {at.exception}"

        # Switch to Ledoit-Wolf Diagonal and CAPM
        at.sidebar.selectbox[0].select(("capm", "Modelo CAPM")).run()
        assert len(at.exception) == 0, f"CAPM estimator failed: {at.exception}"

        at.sidebar.selectbox[1].select(("ledoit_wolf_diag", "Ledoit-Wolf Shrinkage (Diagonal)")).run()
        assert len(at.exception) == 0, f"Ledoit-Wolf Diagonal failed: {at.exception}"

        # Apply Max Sharpe weights and verify sum is ~100%
        ms_btn = next(b for b in at.button if "Aplicar Máx Sharpe" in b.label)
        ms_btn.click().run()
        assert len(at.exception) == 0, f"Apply Max Sharpe failed: {at.exception}"
        weights_sum = sum(at.session_state["weights"].values())
        assert abs(weights_sum - 1.0) < 1e-2

        # Verify captured 10-sheet Excel workbook integrity from the live app run
        assert len(captured_excel) > 0
        wb = openpyxl.load_workbook(io.BytesIO(captured_excel[-1]))
        assert len(wb.sheetnames) == 10

        # Config sheet must accurately describe Ledoit-Wolf Diagonal (not Constant Correlation)
        ws_cfg = wb["Configuración y Modelos"]
        cfg_text = " ".join(
            str(ws_cfg.cell(r, c).value or "")
            for r in range(1, ws_cfg.max_row + 1)
            for c in range(1, ws_cfg.max_column + 1)
        )
        assert "Shrinkage Ledoit-Wolf hacia Diagonal" in cfg_text

        # Historical wealth sheet must have all 5 portfolio series on $10,000 USD base (not $1.00)
        ws_hist = wb["Evolución Histórica"]
        first_row_vals = [ws_hist.cell(2, c).value for c in range(2, 7)]
        for val in first_row_vals:
            assert isinstance(val, (int, float))
            assert 5000.0 <= val <= 15000.0, f"Unexpected wealth scale on day 1: {val}"


# ===========================================================================
# 7. Deep Integrity Regressions (Round 2 Audit Findings)
# ===========================================================================

def test_ledoit_wolf_diagonal_numpy_rejects_cash_ulp_noise_and_inf(monkeypatch):
    """Verify pct_change ULP noise on synthetic CASH returns yields exact zero cov & delta=0."""
    monkeypatch.setattr(cov_module, "_SklearnLedoitWolf", None)
    t_steps = np.arange(260, dtype=np.float64)
    cash_p = 100.0 * np.exp((0.04 / 252.0) * t_steps)
    cash_r = pd.Series(cash_p).pct_change().dropna().values
    x_cash2 = np.column_stack([cash_r, cash_r])

    cov_ann, delta = ledoit_wolf_diagonal(x_cash2, ann_factor=252)
    assert delta == 0.0
    assert np.all(cov_ann == 0.0)

    x_inf = np.array([[0.01, np.inf], [0.02, 0.01], [0.03, -0.01]])
    with pytest.raises(ValueError, match="non-finite"):
        ledoit_wolf_diagonal(x_inf)


def test_risk_metrics_disjoint_benchmark_series_different_lengths():
    """Verify disjoint-index portfolio and benchmark Series of different lengths do not crash."""
    rng = np.random.default_rng(123)
    d1 = pd.date_range("2023-01-02", periods=50, freq="B")
    d2 = pd.date_range("2024-01-02", periods=40, freq="B")
    port_df = pd.DataFrame({"A": rng.normal(0.0005, 0.01, size=50)}, index=d1)
    bm_s = pd.Series(rng.normal(0.0004, 0.012, size=40), index=d2, name="SPY")

    m = compute_portfolio_risk_metrics([1.0], port_df, benchmark_returns=bm_s)
    assert m.r_squared == 0.0
    assert np.isfinite(m.beta)
    assert np.isfinite(m.alpha_jensen)


def test_broker_parser_pandas3_string_fallback_and_decimal_weights():
    """Verify broker parser fallback detects StringDtype columns and preserves decimal weights."""
    from src.data.broker_parser import parse_broker_holdings

    # 1. Non-standard ticker header under pandas 3 StringDtype
    df_nonstd = pd.DataFrame({
        "Papel": ["AAPL", "MSFT"],
        "Cantidad": [10, 20],
        "Valor Actual": [1500.0, 3000.0],
    })
    buf1 = io.BytesIO()
    df_nonstd.to_excel(buf1, index=False)
    rep1 = parse_broker_holdings(buf1.getvalue(), filename="nonstd.xlsx", mode="global_usd")
    assert rep1.tickers == ["AAPL", "MSFT"]
    assert abs(rep1.weights_pct["AAPL"] - 33.33) < 0.02
    assert abs(rep1.weights_pct["MSFT"] - 66.67) < 0.02

    # 2. Decimal weights (sum == 1.0) without valuation column must NOT fall back to 50/50
    df_dec = pd.DataFrame({
        "Ticker": ["AAPL", "MSFT"],
        "Porcentaje de tenencia": [0.80, 0.20],
    })
    buf2 = io.BytesIO()
    df_dec.to_excel(buf2, index=False)
    rep2 = parse_broker_holdings(buf2.getvalue(), filename="decimal.xlsx", mode="global_usd")
    assert rep2.weights_pct == {"AAPL": 80.0, "MSFT": 20.0}


def test_parse_manual_data_long_format_with_duplicate_date_ticker():
    """Verify Long/Tidy manual CSV with duplicate (date, ticker) rows does not crash pivot."""
    csv_text = (
        "Date,Ticker,Price\n"
        "2024-01-02,AAPL,185.0\n"
        "2024-01-02,AAPL,185.5\n"
        "2024-01-02,MSFT,370.0\n"
        "2024-01-03,AAPL,186.0\n"
        "2024-01-03,MSFT,372.0\n"
        "2024-01-04,AAPL,187.0\n"
        "2024-01-04,MSFT,375.0\n"
    )
    df = parse_manual_data(csv_text)
    assert set(df.columns) == {"AAPL", "MSFT"}
    assert len(df) == 3


def test_excel_all_sheets_formatting_and_numeric_types():
    """Verify number formats, numeric Col 1 types, inf handling, and cone currency formats across sheets."""
    t_steps = np.arange(50, dtype=np.float64)
    cash_r = pd.Series(100.0 * np.exp((0.04 / 252.0) * t_steps)).pct_change().dropna().values
    cash_df = pd.DataFrame({"CASH": cash_r}, index=pd.date_range("2023-01-02", periods=len(cash_r), freq="B"))
    m_cash = compute_portfolio_risk_metrics([1.0], cash_df, rf=0.04)

    xlsx = export_full_excel(
        metrics_dict={"Cash": m_cash},
        model_metadata={"total_activos": 5, "dias_habiles_observados": 259, "universo_tickers": ["SPY", "TLT"]},
        frontier_data={
            "frontier_curve": pd.DataFrame({
                "Volatilidad de Markowitz": [0.10, 0.15],
                "Retorno Objetivo": [0.08, 0.12],
                "Ratio de Sharpe": [0.40, 0.53],
            }),
            "cal_line": pd.DataFrame({"Nivel Volatilidad": [0.0, 0.20], "Retorno CAL": [0.04, 0.18]}),
        },
        diversification_data={
            "summary_metrics": pd.DataFrame({
                "Indicador Cuantitativo": [
                    "Número Efectivo de Activos (ENC)",
                    "Concentración HHI Sectorial (0-10,000)",
                    "Concentración Top 3 Activos (%)",
                ],
                "Cartera Usuario": [4.5, 2500.0, 0.60],
                "Máximo Sharpe": [2.7, 3600.0, 1.00],
            }),
            "sector_breakdown": pd.DataFrame({
                "Sector Económico (GICS)": ["Tecnología", "Salud"],
                "Cartera Usuario": [0.60, 0.40],
                "Máximo Sharpe": [0.80, 0.20],
            }),
        },
        monte_carlo_data={
            "horizon_years": 3,
            "num_simulations": 500,
            "model": "GBM",
            "terminal_scenarios": pd.DataFrame([{
                "Escenario Proyectado": "Percentil 50%",
                "Capital Final Proyectado ($10k Inicial)": 13243.9,
                "Rendimiento Acumulado Total": 0.3244,
            }]),
            "cones_df": pd.DataFrame({
                "Paso de Simulación": [0, 15],
                "Percentil 5% (P5)": [10000.0, 9625.5],
                "Percentil 50% (Mediana)": [10000.0, 10056.4],
                "Percentil 95% (P95)": [10000.0, 10502.2],
            }),
        },
        comparator_data={
            "summary_table": pd.DataFrame([{
                "Portafolio": "Usuario",
                "Retorno Anual": 0.12,
                "Volatilidad": 0.15,
                "Ratio Sharpe": 0.533,
                "Máx Drawdown": 0.08,
            }]),
            "weights_table": pd.DataFrame({
                "Ticker": ["SPY", "TLT"],
                "Cartera Usuario": [0.60, 0.40],
                "Máximo Sharpe": [0.75, 0.25],
            }),
        },
    )
    wb = openpyxl.load_workbook(io.BytesIO(xlsx))

    # Sheet 1: integer counts formatted as #,##0
    ws_cfg = wb["Configuración y Modelos"]
    cfg_rows = {ws_cfg.cell(r, 1).value: (ws_cfg.cell(r, 2).value, ws_cfg.cell(r, 2).number_format) for r in range(1, ws_cfg.max_row + 1)}
    assert cfg_rows["Número Total de Activos (N)"] == (5, "#,##0")
    assert cfg_rows["Observaciones Diarias (Días Hábiles)"] == (259, "#,##0")

    # Sheet 2: recovery days formatted as #,##0 (not 0.00%), inf rendered as ∞, Spanish labels present
    ws_m = wb["Resumen de Métricas"]
    m_rows = {ws_m.cell(r, 1).value: (ws_m.cell(r, 2).value, ws_m.cell(r, 2).number_format) for r in range(1, ws_m.max_row + 1)}
    assert m_rows["Días de Recuperación de Drawdown"][1] == "#,##0"
    assert m_rows["Ratio de Sortino"][0] == "∞"
    assert m_rows["Ratio de Calmar"][0] == "∞"
    assert "Fecha Pico de Drawdown" in m_rows
    assert "Fecha Valle de Drawdown" in m_rows
    assert "peak_date" not in m_rows

    # Sheet 4: Frontier curve Col 1 stored as real float with 0.00% format (not text string)
    ws_f = wb["Frontera Eficiente y CAL"]
    vol_row = next(r for r in range(1, ws_f.max_row + 1) if ws_f.cell(r, 1).value == "Volatilidad de Markowitz") + 1
    assert isinstance(ws_f.cell(vol_row, 1).value, (int, float))
    assert ws_f.cell(vol_row, 1).number_format == "0.00%"

    # Sheet 5: Diversification summary & breakdown formatting consistent across Máximo Sharpe
    ws_d = wb["Diversificación Real"]
    d_rows = {ws_d.cell(r, 1).value: [ws_d.cell(r, c).number_format for c in (2, 3)] for r in range(1, ws_d.max_row + 1)}
    assert d_rows["Número Efectivo de Activos (ENC)"] == ["0.00", "0.00"]
    assert d_rows["Concentración HHI Sectorial (0-10,000)"] == ["#,##0", "#,##0"]
    assert d_rows["Concentración Top 3 Activos (%)"] == ["0.00%", "0.00%"]
    assert d_rows["Tecnología"] == ["0.00%", "0.00%"]

    # Sheet 7: Monte Carlo cones MUST be currency ($#,##0.00) and step MUST be int (#,##0), not 0.00% / str
    ws_mc = wb["Simulación Monte Carlo"]
    mc_scen_row = next(r for r in range(1, ws_mc.max_row + 1) if ws_mc.cell(r, 1).value == "Percentil 50%")
    assert ws_mc.cell(mc_scen_row, 2).number_format == "$#,##0.00"
    assert ws_mc.cell(mc_scen_row, 3).number_format == "0.00%"
    cone_hdr_row = next(r for r in range(1, ws_mc.max_row + 1) if ws_mc.cell(r, 1).value == "Paso de Simulación")
    assert isinstance(ws_mc.cell(cone_hdr_row + 1, 1).value, int)
    assert ws_mc.cell(cone_hdr_row + 1, 1).number_format == "#,##0"
    for c in (2, 3, 4):
        assert ws_mc.cell(cone_hdr_row + 1, c).number_format == "$#,##0.00"

    # Sheet 10: Comparator MDD and weights_table formatted as 0.00%
    ws_cmp = wb["Comparador Multi-Portafolio"]
    cmp_kpi_row = next(r for r in range(1, ws_cmp.max_row + 1) if ws_cmp.cell(r, 1).value == "Usuario")
    assert ws_cmp.cell(cmp_kpi_row, 5).number_format == "0.00%"
    cmp_w_row = next(r for r in range(1, ws_cmp.max_row + 1) if ws_cmp.cell(r, 1).value == "SPY")
    assert ws_cmp.cell(cmp_w_row, 2).number_format == "0.00%"
    assert ws_cmp.cell(cmp_w_row, 3).number_format == "0.00%"


def test_streamlit_app_edge_cases_resilience():
    """Verify app.py handles duplicate tickers, inverted bounds, short dates, 23-asset rounding,
    corner 0% optimal weights, Manual<->Yahoo source switching, and JSON upload without looping."""
    import datetime
    from streamlit.testing.v1 import AppTest

    dates = pd.date_range("2023-01-02", periods=60, freq="B")

    def fake_yf_download(tickers, start=None, end=None, **kwargs):
        if start and start >= "2025-06-01":
            raise ValueError("Short range trigger")
        tlist = [tickers] if isinstance(tickers, str) else list(tickers)
        data = {}
        for idx, t in enumerate(tlist):
            rng = np.random.default_rng(2000 + abs(hash(t)) % 10000)
            rets = rng.normal(0.0005, 0.015, size=len(dates))
            data[("Close", t)] = 100.0 * np.exp(np.cumsum(rets))
        df = pd.DataFrame(data, index=dates)
        df.columns = pd.MultiIndex.from_tuples(df.columns, names=["Price", "Ticker"])
        return df

    fake_ticker = MagicMock()
    fake_ticker.info = {
        "sector": "Technology",
        "country": "United States",
        "quoteType": "EQUITY",
        "marketCap": 500e9,
        "shortName": "Mock Corp",
    }
    app_path = Path(__file__).resolve().parents[2] / "app.py"

    with patch("yfinance.download", side_effect=fake_yf_download), patch("yfinance.Ticker", return_value=fake_ticker):
        # 1. Duplicate tickers in matrix -> consolidated without crash
        at1 = AppTest.from_file(app_path, default_timeout=30)
        at1.session_state["portfolio_matrix_df"] = pd.DataFrame({
            "Ticker": ["SPY", "SPY", "AAPL"],
            "Ponderación (%)": [30.0, 30.0, 40.0],
        })
        at1.session_state["tickers"] = ["SPY", "SPY", "AAPL"]
        at1.session_state["num_assets"] = 3
        at1.session_state["num_assets_selector"] = 3
        at1.run()
        assert len(at1.exception) == 0, f"Duplicate tickers crashed: {at1.exception}"
        assert at1.session_state["tickers"] == ["SPY", "AAPL"]
        assert abs(at1.session_state["weights"]["SPY"] - 0.60) < 1e-6

        # 2. Inverted min/max weight bounds -> clamped with warning, no crash
        at2 = AppTest.from_file(app_path, default_timeout=30).run()
        min_inp = next(ni for ni in at2.sidebar.number_input if "Mínimo por Activo" in ni.label)
        max_inp = next(ni for ni in at2.sidebar.number_input if "Máximo por Activo" in ni.label)
        min_inp.set_value(40.0)
        max_inp.set_value(20.0).run()
        assert len(at2.exception) == 0, f"Inverted bounds crashed: {at2.exception}"

        # 3. Short 2-day date window (1 return) and inverted dates -> graceful warning stop
        di_start = next(di for di in at2.date_input if "Inicio" in di.label)
        di_end = next(di for di in at2.date_input if "Fin" in di.label)
        di_start.set_value(datetime.date(2025, 6, 2))
        di_end.set_value(datetime.date(2025, 6, 3)).run()
        assert len(at2.exception) == 0, f"Short window crashed: {at2.exception}"
        di_start.set_value(datetime.date(2025, 6, 5))
        di_end.set_value(datetime.date(2025, 6, 3)).run()
        assert len(at2.exception) == 0, f"Inverted dates crashed: {at2.exception}"

        # 4. 23 assets + Equiponderar -> exact 100.00% sum; corner 0% optimal weights -> no negatives
        at3 = AppTest.from_file(app_path, default_timeout=30)
        tickers_23 = [f"T{i:02d}" for i in range(23)]
        at3.session_state["portfolio_matrix_df"] = pd.DataFrame({
            "Ticker": tickers_23,
            "Ponderación (%)": [round(100.0 / 23, 2)] * 23,
        })
        at3.session_state["tickers"] = tickers_23
        at3.session_state["num_assets"] = 23
        at3.session_state["num_assets_selector"] = 23
        at3.run()
        eq_btn = next(b for b in at3.button if "Equiponderar" in b.label)
        eq_btn.click().run()
        assert len(at3.exception) == 0
        w23 = list(at3.session_state["portfolio_matrix_df"]["Ponderación (%)"])
        assert abs(sum(w23) - 100.0) < 1e-6
        assert all(v >= 0.0 for v in w23)

        # Corner 0% last asset with negative rounding diff -> never goes negative
        at4 = AppTest.from_file(app_path, default_timeout=30)
        at4.session_state["portfolio_matrix_df"] = pd.DataFrame({
            "Ticker": ["A", "B", "C", "D"],
            "Ponderación (%)": [25.0, 25.0, 25.0, 25.0],
        })
        at4.session_state["tickers"] = ["A", "B", "C", "D"]
        at4.session_state["num_assets"] = 4
        at4.session_state["num_assets_selector"] = 4
        at4.run()
        at4.session_state["opt_weights_max_sharpe_map"] = {"A": 0.33336, "B": 0.33336, "C": 0.33328, "D": 0.0}
        ms_btn = next(b for b in at4.button if "Aplicar Máx Sharpe" in b.label)
        ms_btn.click().run()
        assert len(at4.exception) == 0
        w4 = list(at4.session_state["portfolio_matrix_df"]["Ponderación (%)"])
        assert abs(sum(w4) - 100.0) < 1e-6
        assert all(v >= 0.0 for v in w4)

        # 5. Carga Manual -> Yahoo -> Big Tech -> Carga Manual re-syncs cleanly
        csv_lines = ["Date,AAA,BBB,CCC"]
        for i, d in enumerate(pd.date_range("2023-01-02", periods=40, freq="B")):
            csv_lines.append(f"{d.strftime('%Y-%m-%d')},{100+i*0.5+np.sin(i):.2f},{50+i*0.3+np.cos(i):.2f},{80+i*0.2+np.sin(i*2):.2f}")
        csv_bytes = "\n".join(csv_lines).encode("utf-8")

        class _FakeUploadedFile:
            def __init__(self, name: str, data: bytes):
                self.name = name
                self._data = data
            def read(self) -> bytes:
                return self._data

        fake_csv = _FakeUploadedFile("manual.csv", csv_bytes)
        with patch("streamlit.file_uploader", side_effect=lambda lbl, *a, **kw: fake_csv if "precios históricos" in lbl else None):
            at5 = AppTest.from_file(app_path, default_timeout=30).run()
            at5.sidebar.radio[0].set_value("Carga Manual (CSV / Excel)").run()
            assert list(at5.session_state["portfolio_matrix_df"]["Ticker"]) == ["AAA", "BBB", "CCC"]
            at5.sidebar.radio[0].set_value("Yahoo Finance (En Vivo)").run()
            next(b for b in at5.button if "Big Tech" in b.label).click().run()
            at5.sidebar.radio[0].set_value("Carga Manual (CSV / Excel)").run()
            assert len(at5.exception) == 0
            assert list(at5.session_state["portfolio_matrix_df"]["Ticker"]) == ["AAA", "BBB", "CCC"]
            assert at5.session_state["tickers"] == ["AAA", "BBB", "CCC"]

        # 6. JSON backup upload executes import_portfolios_json exactly ONCE (no infinite rerun loop)
        json_bytes = b'{"p1": {"id": "p1", "name": "Backup", "tickers": ["SPY", "TLT"], "weights": {"SPY": 0.6, "TLT": 0.4}}}'
        fake_json = _FakeUploadedFile("backup.json", json_bytes)
        import_calls = [0]

        def _count_import(*args, **kwargs):
            import_calls[0] += 1
            return 1

        with (
            patch("streamlit.file_uploader", side_effect=lambda lbl, *a, **kw: fake_json if "Backup JSON" in lbl else None),
            patch("src.presets.storage.import_portfolios_json", side_effect=_count_import),
            patch("src.presets.import_portfolios_json", side_effect=_count_import),
        ):
            at6 = AppTest.from_file(app_path, default_timeout=30).run()
            assert len(at6.exception) == 0
            assert import_calls[0] == 1, f"Expected exactly 1 import call, got {import_calls[0]}"

