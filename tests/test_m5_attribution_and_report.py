"""Milestone 5 收益归因、欧拉风险分解、ETF 微观质量与研报导出单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from etf_alloc.analytics.attribution import (
    compute_carino_return_attribution,
    compute_euler_risk_attribution,
)
from etf_alloc.analytics.etf_quality import compute_etf_micro_quality
from etf_alloc.backtest.engine import BacktestParams, run_backtest
from etf_alloc.config import load_config
from etf_alloc.data.loader import load_aligned_returns_wide, load_trade_calendar, run_sql_file
from etf_alloc.models.benchmarks import StaticWeightAllocator
from etf_alloc.models.macro_bl import MacroFIPlusConstrainedAllocator
from etf_alloc.models.macro_signals import build_macro_signal_panel, load_premium_panel
from etf_alloc.models.risk_parity import RiskParityAllocator


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/default.yaml")


def test_carino_return_attribution_exact_additivity(cfg):
    """验证 Carino 链接法各资产收益贡献加交易成本严格等于样本外总收益。"""
    ret_wide = load_aligned_returns_wide(cfg.db_path, cfg.queries_dir / "01_aligned_returns.sql")
    cal_df = load_trade_calendar(cfg.db_path)
    macro_pit = run_sql_file(cfg.db_path, cfg.queries_dir / "03_macro_pit_join.sql")
    prem_df = load_premium_panel(cfg.db_path)
    sig_panel = build_macro_signal_panel(macro_pit, premium_df=prem_df)
    params = BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, rf_annual=cfg.backtest.rf_annual)

    for strat in [
        RiskParityAllocator("RiskParity_ERC"),
        MacroFIPlusConstrainedAllocator("Macro_FIPlus_Constrained", target_vol=cfg.macro_taa.fi_plus_target_vol),
    ]:
        res = run_backtest(
            strat,
            ret_wide,
            calendar_df=cal_df,
            params=params,
            start_date=cfg.backtest.oos_start_date,
            macro_panel=sig_panel,
        )
        attr = compute_carino_return_attribution(res, ret_wide)
        assets = list(ret_wide.columns)
        reconstructed = float(attr[assets].sum() + attr["tx_cost_drag"])
        assert np.isclose(reconstructed, attr["oos_total_return"], atol=1e-10)
        assert attr["tx_cost_drag"] <= 0.0


def test_euler_risk_attribution_6040_vs_rp(cfg):
    """验证欧拉风险分解之和为 100%，且 60/40 权益扛了 >90% 风险而 RP 显著分散。"""
    ret_wide = load_aligned_returns_wide(cfg.db_path, cfg.queries_dir / "01_aligned_returns.sql")
    cal_df = load_trade_calendar(cfg.db_path)
    params = BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, rf_annual=cfg.backtest.rf_annual)

    bm_6040 = StaticWeightAllocator("Classic_60_40", cfg.backtest.benchmarks["Classic_60_40"])
    res_6040 = run_backtest(bm_6040, ret_wide, calendar_df=cal_df, params=params, start_date=cfg.backtest.oos_start_date)
    euler_6040 = compute_euler_risk_attribution(res_6040, ret_wide)
    assert np.isclose(euler_6040["prc_pct"].sum(), 100.0, atol=1e-8)

    eq_codes = {"510300", "510500", "510880", "159920", "513100"}
    eq_prc_6040 = euler_6040.loc[euler_6040["etf_code"].isin(eq_codes), "prc_pct"].sum()
    assert eq_prc_6040 > 90.0

    rp = RiskParityAllocator("RiskParity_ERC")
    res_rp = run_backtest(rp, ret_wide, calendar_df=cal_df, params=params, start_date=cfg.backtest.oos_start_date)
    euler_rp = compute_euler_risk_attribution(res_rp, ret_wide)
    assert np.isclose(euler_rp["prc_pct"].sum(), 100.0, atol=1e-8)
    eq_prc_rp = euler_rp.loc[euler_rp["etf_code"].isin(eq_codes), "prc_pct"].sum()
    assert eq_prc_rp < 80.0


def test_etf_quality_weekly_te_smoothing_and_amihud(cfg):
    """验证 8 只 ETF 微观质量指标齐备，且 513100 周频跟踪误差显著低于日频。"""
    qa_df, _ = compute_etf_micro_quality(cfg.db_path, start_date=cfg.core_sample_start)
    assert len(qa_df) == 8

    non_cash = qa_df[qa_df["asset_class"] != "Cash"]
    assert (non_cash["amihud_bps_per_yi"] > 0.0).all()
    assert non_cash["weekly_te_pct"].notna().all()

    row_513100 = qa_df[qa_df["etf_code"] == "513100"].iloc[0]
    assert row_513100["weekly_te_pct"] < row_513100["daily_te_pct"]


def test_report_artifacts_generated(cfg):
    """验证 M5 导出的研报、6 份 CSV 与 6 张可视化 PNG 图片均真实生成且非空。"""
    out_dir = cfg.backtest.output_dir / "m5_report"
    assert (out_dir / "research_report.md").exists()
    assert (out_dir / "research_report.md").stat().st_size > 2000

    expected_csvs = [
        "performance_summary.csv",
        "annual_returns.csv",
        "return_attribution.csv",
        "risk_attribution_prc.csv",
        "capital_vs_risk_by_class.csv",
        "etf_micro_quality.csv",
    ]
    for fn in expected_csvs:
        assert (out_dir / fn).exists(), f"缺少 CSV: {fn}"

    expected_figs = [
        "01_nav_and_drawdown.png",
        "02_annual_returns_heatmap.png",
        "03_capital_vs_risk_contribution.png",
        "04_dynamic_weights_evolution.png",
        "05_return_attribution.png",
        "06_etf_micro_quality.png",
    ]
    for fn in expected_figs:
        p = out_dir / "figures" / fn
        assert p.exists(), f"缺少图表: {fn}"
        assert p.stat().st_size > 10_000, f"图表体积异常偏小: {fn}"
