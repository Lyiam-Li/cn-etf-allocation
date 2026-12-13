"""Milestone 4 分域宏观信号、Black-Litterman 与机构固收+约束单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_alloc.backtest.constraints import (
    BOND_CASH_ASSETS,
    EQUITY_ASSETS,
    GOLD_ASSETS,
    apply_premium_brake,
    apply_vol_targeting,
    project_fixed_income_plus_constraints,
)
from etf_alloc.backtest.engine import BacktestParams, run_backtest
from etf_alloc.config import load_config
from etf_alloc.data.db import get_connection
from etf_alloc.data.loader import load_aligned_returns_wide, load_trade_calendar, run_sql_file
from etf_alloc.models.macro_bl import (
    BlackLittermanAllocator,
    MacroFIPlusConstrainedAllocator,
    MacroTiltedRPAllocator,
    solve_black_litterman,
)
from etf_alloc.models.macro_signals import build_macro_signal_panel, load_premium_panel


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/default.yaml")


def test_us_10y_yield_pit_loaded(cfg):
    """验证 US_10Y_YIELD 已通过本地缓存入库且严格满足 PIT 生效日顺序。"""
    with get_connection(cfg.db_path) as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) AS n FROM fact_macro_indicator WHERE indicator_code = 'US_10Y_YIELD'"
        ).fetchone()["n"]
        assert cnt > 2000

        bad = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM fact_macro_indicator
            WHERE indicator_code = 'US_10Y_YIELD'
              AND (effective_date <= release_date OR release_date < period_date)
            """
        ).fetchone()["n"]
        assert bad == 0


def test_macro_deadzone_and_rate_direction():
    """验证：1) PMI与M1-M2打架时落入中性缓冲区；2) 国债高利率但边际下行时输出正债市分数。"""
    dates = pd.date_range("2021-01-31", periods=24, freq="ME").strftime("%Y-%m-%d").tolist()
    # 构造前18个月平稳、后6个月 PMI 明显上升但 M1-M2 剪刀差同步恶化的冲突情景
    pmi = [50.0] * 18 + [50.4, 50.8, 51.2, 51.6, 52.0, 52.4]
    scis = [-2.0] * 18 + [-2.5, -3.0, -3.5, -4.0, -4.5, -5.0]
    # 国债利率处于高水平（4.0% -> 3.3%），但近半年持续边际下行
    cn10 = [3.0] * 15 + [3.8, 3.9, 4.0, 3.9, 3.8, 3.7, 3.6, 3.45, 3.3]
    us10 = [2.0] * 18 + [2.2, 2.4, 2.6, 2.8, 3.0, 3.2]

    df_in = pd.DataFrame({
        "trade_date": dates,
        "pmi_mfg": pmi,
        "m1_m2_scissor": scis,
        "cn_10y_yield": cn10,
        "us_10y_yield": us10,
    })
    panel = build_macro_signal_panel(df_in, zscore_window=36, min_periods=12, deadzone=0.35)
    last = panel.iloc[-1]

    # 冲突下增长合成得分相互抵消，落入中性缓冲区
    assert abs(last["cn_growth_raw"]) < 0.35
    assert last["cn_growth_score"] == 0.0
    # 尽管中债绝对水平高于早年均值(3.0)，但近3M/6M边际下行，cn_bond_score 必须为正
    assert last["cn_bond_score"] > 0.0
    # 美债持续上行，us_rate_score 必须为负
    assert last["us_rate_score"] < 0.0


def test_black_litterman_zero_view_recovers_prior():
    """验证无主观观点时，Black-Litterman 后验收益等于隐含均衡收益且最优解还原先验权重。"""
    cov = np.array([
        [0.04, 0.01, 0.00],
        [0.01, 0.03, 0.005],
        [0.00, 0.005, 0.002],
    ])
    w_prior = np.array([0.25, 0.25, 0.50])
    delta = 2.5
    pi = delta * (cov @ w_prior)

    mu_bl, cov_bl = solve_black_litterman(cov, w_prior=w_prior, P=None, Q=None, delta=delta)
    assert np.allclose(mu_bl, pi, atol=1e-12)
    assert np.allclose(cov_bl, cov, atol=1e-12)

    # 无约束二次效用最优解 w* = (delta * cov_bl)^-1 mu_bl == w_prior
    w_star = np.linalg.solve(delta * cov_bl, mu_bl)
    assert np.allclose(w_star, w_prior, atol=1e-10)


def test_premium_brake_and_vol_targeting():
    """验证高溢价刹车折减及目标波动率现金缓冲逻辑。"""
    w = pd.Series({"510300": 0.4, "513100": 0.4, "511260": 0.2})
    # 513100 溢价 15% (> 5%)，510300 溢价 1% (不触发)
    w_braked = apply_premium_brake(w, premiums={"510300": 0.01, "513100": 0.15}, threshold=0.05, max_haircut=0.50)
    assert np.isclose(w_braked.sum(), 1.0, atol=1e-12)
    assert w_braked["513100"] < w["513100"]
    assert w_braked["510300"] > w["510300"]

    # 波动率刹车测试：风险组合年化波动 10%，目标 4%，应缩减至 0.4 倍风险敞口 + 0.6 货币
    assets = ["510300", "511260", "511880"]
    cov = pd.DataFrame(
        np.diag([0.04, 0.0004, 1e-8]),
        index=assets,
        columns=assets,
    )
    w_risky = pd.Series({"510300": 0.5, "511260": 0.5, "511880": 0.0})
    w_vt = apply_vol_targeting(w_risky, cov_full=cov, target_vol=0.04, cash_asset="511880")
    assert np.isclose(w_vt.sum(), 1.0, atol=1e-12)
    assert w_vt["511880"] > 0.55
    vol_after = float(np.sqrt(w_vt.to_numpy() @ cov.to_numpy() @ w_vt.to_numpy()))
    assert vol_after <= 0.04 + 1e-6


def test_macro_fi_plus_contract_limits_hold_every_day(cfg):
    """在真实数据库跑完 8 年回测，断言每个调仓日均严格满足固收+合同比例红线。"""
    ret_wide = load_aligned_returns_wide(cfg.db_path, cfg.queries_dir / "01_aligned_returns.sql")
    cal_df = load_trade_calendar(cfg.db_path)
    macro_pit = run_sql_file(cfg.db_path, cfg.queries_dir / "03_macro_pit_join.sql")
    prem_df = load_premium_panel(cfg.db_path)
    sig_panel = build_macro_signal_panel(macro_pit, premium_df=prem_df)

    strat = MacroFIPlusConstrainedAllocator(
        "Macro_FIPlus_Constrained",
        target_vol=cfg.macro_taa.fi_plus_target_vol,
    )
    res = run_backtest(
        strat,
        ret_wide,
        calendar_df=cal_df,
        params=BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, rf_annual=cfg.backtest.rf_annual),
        start_date=cfg.backtest.oos_start_date,
        macro_panel=sig_panel,
    )
    assert np.isfinite(res.daily_df["nav"]).all()

    rebal_rows = res.daily_df["rebalanced"] == 1
    w_rebal = res.weights_df.loc[rebal_rows.to_numpy()]
    assert len(w_rebal) >= 90

    bc_sum = w_rebal[list(BOND_CASH_ASSETS)].sum(axis=1)
    eq_sum = w_rebal[list(EQUITY_ASSETS)].sum(axis=1)
    eq_max = w_rebal[list(EQUITY_ASSETS)].max(axis=1)
    gd_sum = w_rebal[list(GOLD_ASSETS)].sum(axis=1)

    assert (bc_sum >= 0.70 - 1e-4).all()
    assert (eq_sum <= 0.25 + 1e-4).all()
    assert (eq_max <= 0.10 + 1e-4).all()
    assert (gd_sum <= 0.10 + 1e-4).all()
