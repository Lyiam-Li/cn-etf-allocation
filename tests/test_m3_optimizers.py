"""Milestone 3 MVO、Ledoit-Wolf 收缩、Risk Parity 与 HRP 优化器单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_alloc.backtest.engine import BacktestParams, run_backtest, save_backtest_to_db
from etf_alloc.config import load_config
from etf_alloc.data.db import get_connection
from etf_alloc.data.loader import load_aligned_returns_wide, load_trade_calendar
from etf_alloc.models.covariance import estimate_covariance, slice_window
from etf_alloc.models.hrp import HRPAllocator, solve_hrp
from etf_alloc.models.mvo import MVOAllocator
from etf_alloc.models.risk_parity import (
    RiskParityAllocator,
    compute_risk_contributions,
    solve_risk_parity,
)


@pytest.fixture(scope="module")
def real_data():
    cfg = load_config("configs/default.yaml")
    ret_wide = load_aligned_returns_wide(cfg.db_path, cfg.queries_dir / "01_aligned_returns.sql")
    cal_df = load_trade_calendar(cfg.db_path)
    return cfg, ret_wide, cal_df


def test_risk_parity_exact_equal_risk_contribution(real_data):
    """验证 7 只风险资产下 Risk Parity 严格满足欧拉分解与等风险贡献条件。"""
    _, ret_wide, _ = real_data
    win = slice_window(ret_wide.loc[:"2025-12-31"], 252, exclude_assets=("511880",))
    cov = estimate_covariance(win, method="ledoit_wolf", annualize=True).to_numpy()
    w = solve_risk_parity(cov)

    assert np.isclose(w.sum(), 1.0, atol=1e-10)
    assert (w > 0.0).all()

    port_vol, _, crc, prc = compute_risk_contributions(w, cov)
    assert np.isclose(crc.sum(), port_vol, atol=1e-10)
    target = np.full(len(w), 1.0 / len(w))
    assert np.max(np.abs(prc - target)) < 1e-6


def test_risk_parity_cash_pitfall(real_data):
    """验证若误将低波货币 ETF 511880 纳入风险平价，会吸走绝大部分仓位。"""
    _, ret_wide, _ = real_data
    hist = ret_wide.loc[:"2024-12-31"].dropna(how="all")

    rp_no_cash = RiskParityAllocator("RP_NoCash", exclude_assets=("511880",))
    w_clean = rp_no_cash.target_weights(pd.Timestamp("2024-12-31"), hist)
    assert np.isclose(w_clean["511880"], 0.0, atol=1e-12)

    rp_with_cash_sample = RiskParityAllocator("RP_WithCash_Sample", cov_method="sample", exclude_assets=())
    w_sample = rp_with_cash_sample.target_weights(pd.Timestamp("2024-12-31"), hist)
    assert w_sample["511880"] > 0.85

    rp_with_cash_lw = RiskParityAllocator("RP_WithCash_LW", cov_method="ledoit_wolf", exclude_assets=())
    w_lw = rp_with_cash_lw.target_weights(pd.Timestamp("2024-12-31"), hist)
    assert w_lw["511880"] > 0.25


def test_mvo_constraints_and_bear_market_fallback(real_data):
    """验证 MinVar 方差严格低于等权、权重上下限成立，以及全负收益下 MaxSharpe 安全退化。"""
    _, ret_wide, _ = real_data
    hist = ret_wide.loc[:"2024-12-31"].dropna(how="all")
    win = slice_window(hist, 252, exclude_assets=("511880",))
    cov = estimate_covariance(win, method="ledoit_wolf", annualize=True).to_numpy()

    min_var = MVOAllocator("MV", objective="min_var", max_weight=0.40, exclude_assets=("511880",))
    w_mv = min_var.target_weights(pd.Timestamp("2024-12-31"), hist)
    assert np.isclose(w_mv.sum(), 1.0, atol=1e-8)
    assert (w_mv >= -1e-10).all() and (w_mv <= 0.40 + 1e-8).all()

    w_mv_act = w_mv.drop("511880").to_numpy()
    w_ew_act = np.full(len(w_mv_act), 1.0 / len(w_mv_act))
    assert float(w_mv_act @ cov @ w_mv_act) <= float(w_ew_act @ cov @ w_ew_act) + 1e-10

    # 人工构造全熊市窗口（所有资产日收益均低于无风险利率）
    bear_dates = pd.date_range("2024-01-01", periods=60, freq="B")
    rng = np.random.default_rng(42)
    bear_rets = pd.DataFrame(
        rng.normal(-0.003, 0.01, size=(60, 4)),
        index=bear_dates,
        columns=["A", "B", "C", "D"],
    )
    ms_bear = MVOAllocator("MS_Bear", objective="max_sharpe", max_weight=0.50, rf_annual=0.02, exclude_assets=())
    mv_bear = MVOAllocator("MV_Bear", objective="min_var", max_weight=0.50, rf_annual=0.02, exclude_assets=())
    w_ms_bear = ms_bear.target_weights(bear_dates[-1], bear_rets)
    w_mv_bear = mv_bear.target_weights(bear_dates[-1], bear_rets)
    assert np.allclose(w_ms_bear.to_numpy(), w_mv_bear.to_numpy(), atol=1e-8)


def test_hrp_properties_and_near_singular_stability():
    """验证 HRP 权重合法性及在近奇异高度共线矩阵下的分散稳定表现。"""
    # 构造 4 个资产，其中资产 0 与资产 1 相关系数高达 0.999999（近似共线），资产 2/3 独立低波
    stds = np.array([0.20, 0.20, 0.15, 0.05])
    corr = np.array([
        [1.0, 0.999999, 0.0, 0.0],
        [0.999999, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    cov = np.outer(stds, stds) * corr
    w = solve_hrp(cov, linkage_method="ward")

    assert np.isfinite(w).all()
    assert np.isclose(w.sum(), 1.0, atol=1e-10)
    assert (w > 0.0).all()
    # 两个高度共线的高波资产应分摊同一风险预算，权重均应显著小于低波独立资产 3
    assert w[0] + w[1] < w[3]
    assert np.isclose(w[0], w[1], atol=1e-4)


def test_m3_real_backtest_end_to_end(real_data):
    """端到端检验 M3 代表模型在真实数据库上跑通并成功落库。"""
    cfg, ret_wide, cal_df = real_data
    params = BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, rf_annual=cfg.backtest.rf_annual)

    models = [
        MVOAllocator("MVO_MinVar_LW", objective="min_var", cov_method="ledoit_wolf", max_weight=0.40),
        RiskParityAllocator("RiskParity_ERC", cov_method="ledoit_wolf"),
        HRPAllocator("HRP_Ward", cov_method="ledoit_wolf", linkage_method="ward"),
    ]
    res_map = {}
    for m in models:
        res = run_backtest(m, ret_wide, calendar_df=cal_df, params=params, start_date=cfg.backtest.oos_start_date)
        save_backtest_to_db(cfg.db_path, res)
        res_map[m.name] = res
        assert np.isfinite(res.daily_df["nav"]).all()
        assert res.metrics["sharpe"] > 0.3

    # 风险平价与最小方差的波动率应明显低于 8 资产等权（~10.57%）
    assert res_map["RiskParity_ERC"].metrics["ann_vol"] < 0.07
    assert res_map["MVO_MinVar_LW"].metrics["ann_vol"] < 0.07

    with get_connection(cfg.db_path) as conn:
        for res in res_map.values():
            n = conn.execute("SELECT COUNT(*) AS n FROM bt_portfolio_daily WHERE run_id = ?", (res.run_id,)).fetchone()["n"]
            assert n == len(res.daily_df)
