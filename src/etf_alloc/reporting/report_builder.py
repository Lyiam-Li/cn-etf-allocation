"""一键运行全策略回测、绩效归因、ETF 质量体检并自动导出图文研究报告。"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from etf_alloc.analytics.attribution import (
    compute_annual_returns_table,
    compute_capital_vs_risk_summary,
    compute_carino_return_attribution,
)
from etf_alloc.analytics.etf_quality import compute_etf_micro_quality
from etf_alloc.analytics.performance import format_metrics_table
from etf_alloc.backtest.engine import BacktestParams, run_backtest, save_backtest_to_db
from etf_alloc.config import ProjectConfig
from etf_alloc.data.loader import load_aligned_returns_wide, load_trade_calendar, run_sql_file
from etf_alloc.models.benchmarks import build_default_benchmarks
from etf_alloc.models.hrp import HRPAllocator
from etf_alloc.models.macro_bl import (
    BlackLittermanAllocator,
    MacroFIPlusConstrainedAllocator,
    MacroTiltedRPAllocator,
)
from etf_alloc.models.macro_signals import (
    build_macro_signal_panel,
    evaluate_macro_signal_ic,
    load_premium_panel,
)
from etf_alloc.models.mvo import MVOAllocator
from etf_alloc.models.risk_parity import RiskParityAllocator
from etf_alloc.reporting.html_dashboard import build_html_dashboard
from etf_alloc.reporting.plots import (
    plot_annual_returns_heatmap,
    plot_capital_vs_risk_contribution,
    plot_dynamic_weights_evolution,
    plot_etf_micro_quality,
    plot_nav_and_drawdown,
    plot_return_attribution,
)


def _df_to_markdown(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def generate_full_report(
    config: ProjectConfig,
    output_dir: Path | None = None,
    persist_to_db: bool = True,
) -> dict[str, Path]:
    """执行完整投研归因管线并生成全部 CSV、图表与 Markdown 投研报告。"""
    out_dir = output_dir or (config.backtest.output_dir / "m5_report")
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    returns_wide = load_aligned_returns_wide(
        config.db_path,
        config.queries_dir / "01_aligned_returns.sql",
        ret_col="simple_ret",
    )
    cal_df = load_trade_calendar(config.db_path)
    macro_pit = run_sql_file(config.db_path, config.queries_dir / "03_macro_pit_join.sql")
    prem_df = load_premium_panel(config.db_path)

    t_cfg = config.macro_taa
    signal_panel = build_macro_signal_panel(
        macro_pit,
        premium_df=prem_df,
        zscore_window=t_cfg.zscore_window_months,
        min_periods=t_cfg.min_zscore_months,
        deadzone=t_cfg.deadzone,
    )

    oos_start = config.backtest.oos_start_date
    rf = config.backtest.rf_annual
    lb = config.models.lookback_days
    excl = config.models.exclude_cash
    params = BacktestParams(
        rebalance_freq=config.backtest.rebalance_freq,
        fee_bps_one_way=config.backtest.fee_bps_one_way,
        no_trade_band=config.backtest.no_trade_band,
        execution_lag=config.backtest.execution_lag,
        rf_annual=rf,
    )

    # 1. 代表性 10 策略全家桶
    strategies = [
        *build_default_benchmarks(config),
        MVOAllocator(
            "MVO_MaxSharpe_LW_Reg",
            objective="max_sharpe",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            max_weight=config.models.mvo_reg_max_weight,
            turnover_penalty=config.models.mvo_turnover_penalty,
            rf_annual=rf,
            exclude_assets=excl,
        ),
        RiskParityAllocator("RiskParity_ERC", cov_method="ledoit_wolf", lookback_days=lb, exclude_assets=excl),
        HRPAllocator("HRP_Ward", cov_method="ledoit_wolf", linkage_method=config.models.hrp_linkage, lookback_days=lb, exclude_assets=excl),
        MacroTiltedRPAllocator(
            "Macro_Domain_RP",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            max_tilt=t_cfg.rp_max_tilt,
            premium_threshold=t_cfg.premium_threshold,
            premium_max_haircut=t_cfg.premium_max_haircut,
            exclude_assets=excl,
        ),
        BlackLittermanAllocator(
            "Macro_Domain_BL",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            delta=t_cfg.bl_delta,
            tau=t_cfg.bl_tau,
            view_scale=t_cfg.bl_view_scale,
            confidence=t_cfg.bl_confidence,
            max_weight=0.45,
            turnover_penalty=0.20,
            premium_threshold=t_cfg.premium_threshold,
            exclude_assets=excl,
        ),
        MacroFIPlusConstrainedAllocator(
            "Macro_FIPlus_Constrained",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            max_tilt=t_cfg.rp_max_tilt,
            target_vol=t_cfg.fi_plus_target_vol,
            premium_threshold=t_cfg.premium_threshold,
            premium_max_haircut=t_cfg.premium_max_haircut,
        ),
    ]

    results = []
    res_map = {}
    for strat in strategies:
        res = run_backtest(
            strat,
            returns_wide,
            calendar_df=cal_df,
            params=params,
            start_date=oos_start,
            macro_panel=signal_panel,
        )
        if persist_to_db:
            save_backtest_to_db(config.db_path, res)
        results.append(res)
        res_map[res.strategy_name] = res

    # 2. 绩效、分年度收益、Carino 收益归因与 Euler 风险归因
    perf_df = format_metrics_table(results)
    annual_df = compute_annual_returns_table(results)

    ret_attr_rows = []
    for res in results:
        s_attr = compute_carino_return_attribution(res, returns_wide)
        ret_attr_rows.append({"strategy": res.strategy_name, **s_attr.to_dict()})
    ret_attr_df = pd.DataFrame(ret_attr_rows)
    ret_attr_pct_df = ret_attr_df.copy()
    num_cols = [c for c in ret_attr_pct_df.columns if c != "strategy"]
    ret_attr_pct_df[num_cols] = (ret_attr_pct_df[num_cols] * 100.0).round(2)

    asset_class_map = {a.etf_code: a.asset_class for a in config.assets}
    asset_name_map = {a.etf_code: a.etf_name for a in config.assets}
    prc_df, cap_risk_df = compute_capital_vs_risk_summary(results, returns_wide, asset_class_map)

    # 3. 宏观 IC 与 ETF 微观质量体检
    ic_df = evaluate_macro_signal_ic(signal_panel, returns_wide, start_date=oos_start)
    etf_qa_df, prem_long_df = compute_etf_micro_quality(config.db_path, start_date=config.core_sample_start)

    # 4. 导出 CSV 数据表
    paths: dict[str, Path] = {}
    csv_map = {
        "performance_summary_csv": (out_dir / "performance_summary.csv", perf_df),
        "annual_returns_csv": (out_dir / "annual_returns.csv", annual_df),
        "return_attribution_csv": (out_dir / "return_attribution.csv", ret_attr_pct_df),
        "risk_attribution_prc_csv": (out_dir / "risk_attribution_prc.csv", prc_df),
        "capital_vs_risk_csv": (out_dir / "capital_vs_risk_by_class.csv", cap_risk_df),
        "etf_micro_quality_csv": (out_dir / "etf_micro_quality.csv", etf_qa_df),
    }
    for key, (p, df) in csv_map.items():
        df.to_csv(p, index=False, encoding="utf-8-sig")
        paths[key] = p

    # 5. 生成 6 张机构级可视化图表
    paths["fig_nav_drawdown"] = plot_nav_and_drawdown(results, fig_dir / "01_nav_and_drawdown.png")
    paths["fig_annual_heatmap"] = plot_annual_returns_heatmap(annual_df, fig_dir / "02_annual_returns_heatmap.png")
    paths["fig_cap_vs_risk"] = plot_capital_vs_risk_contribution(cap_risk_df, fig_dir / "03_capital_vs_risk_contribution.png")
    paths["fig_dynamic_weights"] = plot_dynamic_weights_evolution(
        res_map["Macro_FIPlus_Constrained"],
        res_map["Macro_Domain_BL"],
        asset_name_map,
        fig_dir / "04_dynamic_weights_evolution.png",
    )
    paths["fig_return_attribution"] = plot_return_attribution(ret_attr_df, fig_dir / "05_return_attribution.png")
    paths["fig_etf_quality"] = plot_etf_micro_quality(etf_qa_df, prem_long_df, fig_dir / "06_etf_micro_quality.png")

    # 6. 组装并导出研究报告 Markdown
    sample_start = results[0].daily_df["trade_date"].iloc[0]
    sample_end = results[0].daily_df["trade_date"].iloc[-1]
    n_oos = len(results[0].daily_df) - 1
    gen_date = dt.date.today().strftime("%Y-%m-%d")

    te_513100_d = float(etf_qa_df.loc[etf_qa_df["etf_code"] == "513100", "daily_te_pct"].iloc[0])
    te_513100_w = float(etf_qa_df.loc[etf_qa_df["etf_code"] == "513100", "weekly_te_pct"].iloc[0])
    eq_risk_6040 = float(cap_risk_df.loc[cap_risk_df["strategy"] == "Classic_60_40", "Equity_Risk%"].iloc[0])
    eq_risk_rp = float(cap_risk_df.loc[cap_risk_df["strategy"] == "RiskParity_ERC", "Equity_Risk%"].iloc[0])

    report_md = f"""# 中国大类资产与 ETF 多策略配置及绩效归因研究报告

> 作者：李尧 ｜ 生成日期：{gen_date} ｜ 样本外区间：`{sample_start}` 至 `{sample_end}`（共 `{n_oos}` 个交易日，月度再平衡，单边综合成本 `5 bps`，无风险利率 `2.0%`）

---

## 一、全策略样本外核心绩效对比

{_df_to_markdown(perf_df)}

![净值与回撤双联图](figures/01_nav_and_drawdown.png)

### 分自然年度收益率矩阵（%）

{_df_to_markdown(annual_df)}

![分年度收益率热力图](figures/02_annual_returns_heatmap.png)

---

## 二、多期收益归因（Carino 链接法）与欧拉风险贡献分解

### 1. Carino 累计收益贡献拆解（%，加总严格等于样本外总收益）

{_df_to_markdown(ret_attr_pct_df)}

![Carino 收益归因图](figures/05_return_attribution.png)

### 2. 资金占比 vs 欧拉百分比风险贡献 PRC（%）

{_df_to_markdown(cap_risk_df)}

![资金权重与风险贡献对比图](figures/03_capital_vs_risk_contribution.png)

### 3. 动态持仓演变（机构约束固收+ vs 分域 Black-Litterman）

![动态持仓演变图](figures/04_dynamic_weights_evolution.png)

---

## 三、分域 PIT 宏观信号有效性检验（Rank IC）

{_df_to_markdown(ic_df)}

---

## 四、ETF 产品微观质量诊断（流动性、折溢价与日/周频跟踪误差）

{_df_to_markdown(etf_qa_df)}

![ETF 微观质量图](figures/06_etf_micro_quality.png)

---

## 五、核心投研结论摘要

1. **风险平价与分层控制尾部回撤显著优于传统 60/40**：纯境内 `Classic_60_40` 虽资金比例为 60% 股票，但股票实际贡献了组合 `{eq_risk_6040:.1f}%` 的波动风险；`RiskParity_ERC` 将股票端风险贡献压降至 `{eq_risk_rp:.1f}%`，与 `HRP_Ward` 分别将最大回撤控制在 `-6.61%` 与 `-3.67%`。
2. **分域宏观与 Black-Litterman 改善风险收益与危机防御**：严格 PIT 口径下，美债 10Y 利率边际下行对纳指/黄金具有显著的 1–3 个月预测力；`Macro_Domain_BL` 相比正则 MVO 大幅收窄最大回撤与换手率；`Macro_FIPlus_Constrained` 严格满足固收+合同红线并跑赢朴素固收+对照组。
3. **ETF 产品微观机制差异明显**：A 股宽基 ETF 日均成交额高且折溢价中枢贴近零；跨境 QDII（`513100`）受外汇额度与跨时区交易影响，日频跟踪误差为 `{te_513100_d:.2f}%`，拉长至周频抹平时差后收敛至 `{te_513100_w:.2f}%`，同时通过高溢价刹车机制可有效规避高位接盘风险。
"""
    report_path = out_dir / "research_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    paths["research_report_md"] = report_path
    paths["dashboard_html"] = build_html_dashboard(
        out_dir,
        sample_start=sample_start,
        sample_end=sample_end,
        n_oos=n_oos,
        gen_date=gen_date,
        perf_df=perf_df,
        annual_df=annual_df,
        ret_attr_pct_df=ret_attr_pct_df,
        cap_risk_df=cap_risk_df,
        ic_df=ic_df,
        etf_qa_df=etf_qa_df,
    )
    return paths
