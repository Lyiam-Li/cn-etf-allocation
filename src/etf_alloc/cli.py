"""命令行入口（CLI）：数据库初始化、数据采集与 SQL 验证。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from tabulate import tabulate
import pandas as pd

from etf_alloc.analytics.performance import format_metrics_table
from etf_alloc.backtest.engine import BacktestParams, run_backtest, save_backtest_to_db
from etf_alloc.config import load_config
from etf_alloc.data.db import export_sample_db, get_connection, init_db
from etf_alloc.data.fetcher import populate_database
from etf_alloc.data.loader import load_aligned_returns_wide, load_trade_calendar, run_sql_file
from etf_alloc.models.benchmarks import EqualWeightAllocator, StaticWeightAllocator, build_default_benchmarks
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
from etf_alloc.reporting.report_builder import generate_full_report


def _cmd_init_db(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    init_db(cfg.db_path, cfg.schema_path)
    print(f"[OK] SQLite 数据库已初始化: {cfg.db_path}")


def _cmd_fetch(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    counts = populate_database(cfg, use_cache=args.use_cache)
    print("\n=== 数据入库汇总 ===")
    print(tabulate(counts.items(), headers=["表名", "写入行数"], tablefmt="github"))

    with get_connection(cfg.db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                f.etf_code,
                a.etf_name,
                MIN(f.trade_date) AS start_date,
                MAX(f.trade_date) AS end_date,
                COUNT(*) AS rows,
                SUM(CASE WHEN f.unit_nav IS NULL THEN 1 ELSE 0 END) AS missing_nav
            FROM fact_etf_daily f
            JOIN dim_asset a ON f.etf_code = a.etf_code
            GROUP BY f.etf_code, a.etf_name
            ORDER BY a.asset_class, f.etf_code
            """
        ).fetchall()
    print("\n=== ETF 覆盖区间核验 ===")
    print(tabulate([dict(r) for r in summary], headers="keys", tablefmt="github"))


def _cmd_check_sql(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    sql_files = sorted(Path(cfg.queries_dir).glob("*.sql"))
    for sql_file in sql_files:
        df = run_sql_file(cfg.db_path, sql_file)
        print(f"\n=== {sql_file.name} (rows={len(df)}) ===")
        if sql_file.name.startswith("04_"):
            print(tabulate(df, headers="keys", tablefmt="github", showindex=False))
        else:
            print(tabulate(df.tail(5), headers="keys", tablefmt="github", showindex=False))


def _cmd_backtest_benchmarks(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    returns_wide = load_aligned_returns_wide(
        cfg.db_path,
        cfg.queries_dir / "01_aligned_returns.sql",
        ret_col="simple_ret",
    )
    cal_df = load_trade_calendar(cfg.db_path)
    oos_start = cfg.backtest.oos_start_date
    rf = cfg.backtest.rf_annual

    # 实验 A：等权基准再平衡频率、交易费率、缓冲带与执行滞后消融实验
    ew = EqualWeightAllocator("EW_8Assets")
    ablation_specs = [
        ("EW_BuyHold_5bps", BacktestParams(rebalance_freq="NONE", fee_bps_one_way=5.0, rf_annual=rf)),
        ("EW_Monthly_0bps", BacktestParams(rebalance_freq="M", fee_bps_one_way=0.0, rf_annual=rf)),
        ("EW_Monthly_5bps", BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, rf_annual=rf)),
        ("EW_Monthly_15bps", BacktestParams(rebalance_freq="M", fee_bps_one_way=15.0, rf_annual=rf)),
        ("EW_Quarterly_5bps", BacktestParams(rebalance_freq="Q", fee_bps_one_way=5.0, rf_annual=rf)),
        ("EW_Band2pct_5bps", BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, no_trade_band=0.02, rf_annual=rf)),
        ("EW_Lag1_5bps", BacktestParams(rebalance_freq="M", fee_bps_one_way=5.0, execution_lag=1, rf_annual=rf)),
    ]
    exp_a_results = []
    for label, params in ablation_specs:
        res = run_backtest(
            ew,
            returns_wide,
            calendar_df=cal_df,
            params=params,
            start_date=oos_start,
            run_name_override=label,
        )
        save_backtest_to_db(cfg.db_path, res)
        exp_a_results.append(res)

    # 实验 B：三大机构静态基准横向对比（月度再平衡，单边 5 bps）
    base_params = BacktestParams(
        rebalance_freq=cfg.backtest.rebalance_freq,
        fee_bps_one_way=cfg.backtest.fee_bps_one_way,
        no_trade_band=cfg.backtest.no_trade_band,
        execution_lag=cfg.backtest.execution_lag,
        rf_annual=rf,
    )
    exp_b_results = []
    for bm in build_default_benchmarks(cfg):
        res = run_backtest(
            bm,
            returns_wide,
            calendar_df=cal_df,
            params=base_params,
            start_date=oos_start,
        )
        save_backtest_to_db(cfg.db_path, res)
        exp_b_results.append(res)

    df_a = format_metrics_table(exp_a_results)
    df_b = format_metrics_table(exp_b_results)

    out_dir = cfg.backtest.output_dir / "m2_benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_a.to_csv(out_dir / "exp_a_rebalance_ablation.csv", index=False, encoding="utf-8-sig")
    df_b.to_csv(out_dir / "exp_b_benchmarks.csv", index=False, encoding="utf-8-sig")

    sample_start = exp_b_results[0].daily_df["trade_date"].iloc[0]
    sample_end = exp_b_results[0].daily_df["trade_date"].iloc[-1]
    n_oos = len(exp_b_results[0].daily_df) - 1
    print(f"\n样本外区间: {sample_start} -> {sample_end} (共 {n_oos} 个交易日)")
    print("\n=== 实验 A：再平衡频率 / 费率 / 缓冲带 / 执行滞后敏感性对比 ===")
    print(tabulate(df_a, headers="keys", tablefmt="github", showindex=False))
    print("\n=== 实验 B：三大机构基准策略横向对比（月度再平衡，单边 5 bps） ===")
    print(tabulate(df_b, headers="keys", tablefmt="github", showindex=False))


def _cmd_backtest_models(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    returns_wide = load_aligned_returns_wide(
        cfg.db_path,
        cfg.queries_dir / "01_aligned_returns.sql",
        ret_col="simple_ret",
    )
    cal_df = load_trade_calendar(cfg.db_path)
    oos_start = cfg.backtest.oos_start_date
    rf = cfg.backtest.rf_annual
    lb = cfg.models.lookback_days
    excl = cfg.models.exclude_cash

    base_params = BacktestParams(
        rebalance_freq=cfg.backtest.rebalance_freq,
        fee_bps_one_way=cfg.backtest.fee_bps_one_way,
        no_trade_band=cfg.backtest.no_trade_band,
        execution_lag=cfg.backtest.execution_lag,
        rf_annual=rf,
    )

    # 参考基准 + M3 核心优化模型
    ref_bms = [
        bm for bm in build_default_benchmarks(cfg)
        if bm.name in {"EW_8Assets", "Classic_60_40", "Plain_FIPlus_80_20"}
    ]
    m3_models = [
        MVOAllocator(
            "MVO_MaxSharpe_Raw",
            objective="max_sharpe",
            cov_method="sample",
            lookback_days=lb,
            max_weight=1.0,
            turnover_penalty=0.0,
            rf_annual=rf,
            exclude_assets=excl,
        ),
        MVOAllocator(
            "MVO_MinVar_LW",
            objective="min_var",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            max_weight=cfg.models.mvo_max_weight,
            turnover_penalty=0.0,
            rf_annual=rf,
            exclude_assets=excl,
        ),
        MVOAllocator(
            "MVO_MaxSharpe_LW_Reg",
            objective="max_sharpe",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            max_weight=cfg.models.mvo_reg_max_weight,
            turnover_penalty=cfg.models.mvo_turnover_penalty,
            rf_annual=rf,
            exclude_assets=excl,
        ),
        RiskParityAllocator(
            "RiskParity_ERC",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            exclude_assets=excl,
        ),
        RiskParityAllocator(
            "RiskParity_WithCash_Pitfall",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            exclude_assets=(),
        ),
        HRPAllocator(
            "HRP_Ward",
            cov_method="ledoit_wolf",
            linkage_method=cfg.models.hrp_linkage,
            lookback_days=lb,
            exclude_assets=excl,
        ),
    ]

    all_results = []
    avg_weight_rows = []
    for strat in [*ref_bms, *m3_models]:
        res = run_backtest(
            strat,
            returns_wide,
            calendar_df=cal_df,
            params=base_params,
            start_date=oos_start,
        )
        save_backtest_to_db(cfg.db_path, res)
        all_results.append(res)
        w_mean = (res.weights_df.mean(axis=0) * 100.0).round(2).to_dict()
        avg_weight_rows.append({"strategy": res.strategy_name, **w_mean})

    # 费率敏感性实验（0 / 5 / 15 bps）
    fee_models = [m3_models[0], m3_models[2], m3_models[3], m3_models[5]]
    fee_results = []
    for strat in fee_models:
        for fee_bps in (0.0, 5.0, 15.0):
            fp = BacktestParams(
                rebalance_freq=cfg.backtest.rebalance_freq,
                fee_bps_one_way=fee_bps,
                rf_annual=rf,
            )
            res = run_backtest(
                strat,
                returns_wide,
                calendar_df=cal_df,
                params=fp,
                start_date=oos_start,
            )
            save_backtest_to_db(cfg.db_path, res)
            fee_results.append(res)

    df_comp = format_metrics_table(all_results)
    df_weights = pd.DataFrame(avg_weight_rows)
    df_fee = format_metrics_table(fee_results)

    out_dir = cfg.backtest.output_dir / "m3_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_comp.to_csv(out_dir / "m3_models_comparison.csv", index=False, encoding="utf-8-sig")
    df_weights.to_csv(out_dir / "m3_avg_weights.csv", index=False, encoding="utf-8-sig")
    df_fee.to_csv(out_dir / "m3_fee_sensitivity.csv", index=False, encoding="utf-8-sig")

    print("\n=== M3 经典优化模型 vs 基准横向对比（月度再平衡，单边 5 bps） ===")
    print(tabulate(df_comp, headers="keys", tablefmt="github", showindex=False))
    print("\n=== 各策略样本外平均持仓权重（%） ===")
    print(tabulate(df_weights, headers="keys", tablefmt="github", showindex=False))
    print("\n=== M3 核心模型费率敏感性（0 / 5 / 15 bps） ===")
    print(tabulate(df_fee, headers="keys", tablefmt="github", showindex=False))


def _compute_crisis_table(results: list) -> pd.DataFrame:
    windows = [
        ("2020_COVID_Shock", "2020-01-20", "2020-03-31"),
        ("2020_Bond_Selloff", "2020-04-30", "2020-11-30"),
        ("2022_Global_Tightening", "2022-01-04", "2022-10-31"),
        ("2022_Nov_Bond_Redemption", "2022-10-31", "2022-12-15"),
        ("2024_924_Reversal", "2024-09-23", "2024-10-15"),
        ("2026_Pullback", "2026-01-05", "2026-12-09"),
    ]
    rows: list[dict[str, object]] = []
    for res in results:
        df = res.daily_df
        row: dict[str, object] = {"strategy": res.strategy_name}
        for label, d0, d1 in windows:
            sub = df[(df["trade_date"] >= d0) & (df["trade_date"] <= d1)]
            if len(sub) < 2:
                row[f"{label}_ret%"] = None
                continue
            r_win = (sub["nav"].iloc[-1] / sub["nav"].iloc[0] - 1.0) * 100.0
            mdd_win = ((sub["nav"] / sub["nav"].cummax()) - 1.0).min() * 100.0
            row[f"{label}_ret%"] = f"{r_win:+.2f} ({mdd_win:.2f})"
        rows.append(row)
    return pd.DataFrame(rows)


def _cmd_backtest_macro(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    returns_wide = load_aligned_returns_wide(
        cfg.db_path,
        cfg.queries_dir / "01_aligned_returns.sql",
        ret_col="simple_ret",
    )
    cal_df = load_trade_calendar(cfg.db_path)
    macro_pit = run_sql_file(cfg.db_path, cfg.queries_dir / "03_macro_pit_join.sql")
    prem_df = load_premium_panel(cfg.db_path)
    t_cfg = cfg.macro_taa

    signal_panel = build_macro_signal_panel(
        macro_pit,
        premium_df=prem_df,
        zscore_window=t_cfg.zscore_window_months,
        min_periods=t_cfg.min_zscore_months,
        deadzone=t_cfg.deadzone,
    )

    oos_start = cfg.backtest.oos_start_date
    rf = cfg.backtest.rf_annual
    lb = cfg.models.lookback_days
    excl = cfg.models.exclude_cash

    ic_df = evaluate_macro_signal_ic(signal_panel, returns_wide, start_date=oos_start)

    base_params = BacktestParams(
        rebalance_freq=cfg.backtest.rebalance_freq,
        fee_bps_one_way=cfg.backtest.fee_bps_one_way,
        no_trade_band=cfg.backtest.no_trade_band,
        execution_lag=cfg.backtest.execution_lag,
        rf_annual=rf,
    )

    ref_bms = [
        bm for bm in build_default_benchmarks(cfg)
        if bm.name in {"Plain_FIPlus_80_20", "FixedIncomePlus_80_20"}
    ]
    saa_models = [
        MVOAllocator(
            "MVO_MaxSharpe_LW_Reg",
            objective="max_sharpe",
            cov_method="ledoit_wolf",
            lookback_days=lb,
            max_weight=cfg.models.mvo_reg_max_weight,
            turnover_penalty=cfg.models.mvo_turnover_penalty,
            rf_annual=rf,
            exclude_assets=excl,
        ),
        RiskParityAllocator("RiskParity_ERC", cov_method="ledoit_wolf", lookback_days=lb, exclude_assets=excl),
        HRPAllocator("HRP_Ward", cov_method="ledoit_wolf", linkage_method=cfg.models.hrp_linkage, lookback_days=lb, exclude_assets=excl),
    ]
    m4_models = [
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

    all_results = []
    avg_weight_rows = []
    for strat in [*ref_bms, *saa_models, *m4_models]:
        res = run_backtest(
            strat,
            returns_wide,
            calendar_df=cal_df,
            params=base_params,
            start_date=oos_start,
            macro_panel=signal_panel,
        )
        save_backtest_to_db(cfg.db_path, res)
        all_results.append(res)
        w_mean = (res.weights_df.mean(axis=0) * 100.0).round(2).to_dict()
        avg_weight_rows.append({"strategy": res.strategy_name, **w_mean})

    df_comp = format_metrics_table(all_results)
    df_weights = pd.DataFrame(avg_weight_rows)
    df_crisis = _compute_crisis_table(all_results)

    out_dir = cfg.backtest.output_dir / "m4_macro"
    out_dir.mkdir(parents=True, exist_ok=True)
    ic_df.to_csv(out_dir / "m4_macro_ic.csv", index=False, encoding="utf-8-sig")
    df_comp.to_csv(out_dir / "m4_macro_comparison.csv", index=False, encoding="utf-8-sig")
    df_weights.to_csv(out_dir / "m4_avg_weights.csv", index=False, encoding="utf-8-sig")
    df_crisis.to_csv(out_dir / "m4_crisis_windows.csv", index=False, encoding="utf-8-sig")

    print("\n=== 1. 分域 PIT 宏观信号有效性体检（Rank IC 与方向胜率） ===")
    print(tabulate(ic_df, headers="keys", tablefmt="github", showindex=False))
    print("\n=== 2. M4 宏观动态策略 / 机构固收+约束 vs SAA 基准横向对比 ===")
    print(tabulate(df_comp, headers="keys", tablefmt="github", showindex=False))
    print("\n=== 3. 各策略样本外平均持仓权重（%） ===")
    print(tabulate(df_weights, headers="keys", tablefmt="github", showindex=False))
    print("\n=== 4. 重点市场冲击与反转区间表现：区间收益% (区间最大回撤%) ===")
    print(tabulate(df_crisis, headers="keys", tablefmt="github", showindex=False))


def _cmd_report(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    out_dir = Path(args.output_dir) if args.output_dir else None
    paths = generate_full_report(cfg, output_dir=out_dir)

    print("\n=== Carino 累计收益归因（%） ===")
    print(tabulate(pd.read_csv(paths["return_attribution_csv"]), headers="keys", tablefmt="github", showindex=False))
    print("\n=== 资金占比 vs 欧拉风险贡献占比 PRC（%） ===")
    print(tabulate(pd.read_csv(paths["capital_vs_risk_csv"]), headers="keys", tablefmt="github", showindex=False))
    print("\n=== ETF 产品微观质量诊断（流动性 / 折溢价 / 日周频跟踪误差） ===")
    print(tabulate(pd.read_csv(paths["etf_micro_quality_csv"]), headers="keys", tablefmt="github", showindex=False))
    print(f"\n[OK] 完整研报已生成: {paths['research_report_md']}")
    print(f"[OK] 交互看板已生成: {paths['dashboard_html']}")


def _cmd_export_sample(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    target = Path(args.target) if args.target else (cfg.root_dir / "data" / "sample" / "etf_sample.db")
    counts = export_sample_db(cfg.db_path, target, cfg.schema_path)
    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"\n=== 离线演示库导出完成: {target} ({size_mb:.2f} MB) ===")
    print(tabulate(counts.items(), headers=["核心表名", "导出行数"], tablefmt="github"))


def _cmd_demo(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    print("=== [1/2] 离线校验 SQL 窗口函数查询 ===")
    for sql_file in sorted(Path(cfg.queries_dir).glob("*.sql")):
        df = run_sql_file(cfg.db_path, sql_file)
        print(f"  - {sql_file.name}: {len(df)} 行")

    print("\n=== [2/2] 离线运行全策略回测、归因与图文看板生成 ===")
    out_dir = cfg.backtest.output_dir / "m5_report"
    paths = generate_full_report(cfg, output_dir=out_dir, persist_to_db=False)
    print(f"[OK] 离线演示完成！可直接在浏览器打开: {paths['dashboard_html']}")
    print(f"[OK] Markdown 研报路径: {paths['research_report_md']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etf-alloc",
        description="中国大类资产与 ETF 多策略配置及绩效归因系统 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="初始化 SQLite 表结构")
    p_init.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    p_init.set_defaults(func=_cmd_init_db)

    p_fetch = sub.add_parser("fetch", help="采集 AKShare 数据并写入 SQLite")
    p_fetch.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    p_fetch.add_argument("--use-cache", action="store_true", help="优先使用 data/raw/ 本地缓存")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_sql = sub.add_parser("check-sql", help="执行全部核心 SQL 窗口函数脚本并打印预览")
    p_sql.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    p_sql.set_defaults(func=_cmd_check_sql)

    p_bm = sub.add_parser("backtest-benchmarks", help="运行 M2 再平衡消融实验与三大机构基准回测")
    p_bm.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    p_bm.set_defaults(func=_cmd_backtest_benchmarks)

    p_m3 = sub.add_parser("backtest-models", help="运行 M3 经典优化模型（MVO / RP / HRP）对比实验")
    p_m3.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    p_m3.set_defaults(func=_cmd_backtest_models)

    p_m4 = sub.add_parser("backtest-macro", help="运行 M4 分域宏观信号体检、BL/动态风险预算与机构固收+约束实验")
    p_m4.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    p_m4.set_defaults(func=_cmd_backtest_macro)

    p_rep = sub.add_parser("report", help="运行 M5 归因分析、ETF 微观质量体检并生成图文研报")
    p_rep.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    p_rep.add_argument("--output-dir", default=None, help="报告输出目录（默认 outputs/m5_report）")
    p_rep.set_defaults(func=_cmd_report)

    p_exp = sub.add_parser("export-sample", help="导出轻量离线演示 SQLite 数据库 (data/sample/etf_sample.db)")
    p_exp.add_argument("--config", default="configs/default.yaml", help="源数据库 YAML 配置文件路径")
    p_exp.add_argument("--target", default=None, help="导出目标路径（默认 data/sample/etf_sample.db）")
    p_exp.set_defaults(func=_cmd_export_sample)

    p_demo = sub.add_parser("demo", help="零联网一键运行完整离线演示管线（SQL 校验 + 全策略 + 图文 HTML 看板）")
    p_demo.add_argument("--config", default="configs/demo_offline.yaml", help="离线演示 YAML 配置文件路径")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
