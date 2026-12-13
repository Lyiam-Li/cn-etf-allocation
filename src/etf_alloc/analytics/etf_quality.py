"""ETF 产品微观质量诊断模块（日频/周频跟踪误差、折溢价分布与 Amihud 非流动性）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from etf_alloc.data.db import get_connection


def compute_etf_micro_quality(
    db_path: Path,
    start_date: str = "2017-08-24",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """计算核心 ETF 的流动性（成交额与 Amihud）、折溢价分布及日/周频跟踪偏离与跟踪误差。"""
    with get_connection(db_path) as conn:
        assets = pd.read_sql_query(
            """
            SELECT etf_code, etf_name, asset_class, benchmark_index_code, benchmark_index_name
            FROM dim_asset
            WHERE is_core = 1
            ORDER BY asset_class, etf_code
            """,
            conn,
        )
        etf_df = pd.read_sql_query(
            """
            SELECT trade_date, etf_code, close, adj_close, unit_nav, amount, premium_rate
            FROM fact_etf_daily
            WHERE trade_date >= ?
            ORDER BY etf_code, trade_date
            """,
            conn,
            params=(start_date,),
        )
        idx_df = pd.read_sql_query(
            """
            SELECT trade_date, index_code, close
            FROM fact_index_daily
            WHERE trade_date >= ?
            ORDER BY index_code, trade_date
            """,
            conn,
            params=(start_date,),
        )

    etf_df["dt"] = pd.to_datetime(etf_df["trade_date"])
    idx_df["dt"] = pd.to_datetime(idx_df["trade_date"])

    summary_rows: list[dict[str, object]] = []
    prem_frames: list[pd.DataFrame] = []

    for _, meta in assets.iterrows():
        code = str(meta["etf_code"])
        idx_code = str(meta["benchmark_index_code"])
        sub = etf_df[etf_df["etf_code"] == code].sort_values("dt").copy()
        sub["etf_ret"] = sub["adj_close"].pct_change(fill_method=None)

        # 日均成交额（亿元）与 Amihud 非流动性中位数（避免新基金初期超低成交额放大均值畸变）
        amt_yi = sub["amount"] / 1e8
        avg_amt_yi = float(amt_yi.mean())
        valid_ami = (amt_yi > 1e-4) & sub["etf_ret"].notna()
        amihud_bps = (
            float((sub.loc[valid_ami, "etf_ret"].abs() / amt_yi.loc[valid_ami]).median() * 10000.0)
            if valid_ami.any()
            else np.nan
        )

        # 二级市场折溢价分布统计
        prem = sub["premium_rate"].dropna()
        if not prem.empty:
            prem_frames.append(
                pd.DataFrame({
                    "etf_code": code,
                    "etf_name": meta["etf_name"],
                    "premium_pct": prem * 100.0,
                })
            )
            prem_median = float(prem.median() * 100.0)
            prem_mean = float(prem.mean() * 100.0)
            prem_p5 = float(prem.quantile(0.05) * 100.0)
            prem_p95 = float(prem.quantile(0.95) * 100.0)
            prem_max = float(prem.max() * 100.0)
            prem_gt5_pct = float((prem > 0.05).mean() * 100.0)
        else:
            prem_median = prem_mean = prem_p5 = prem_p95 = prem_max = prem_gt5_pct = np.nan

        # 日频与周频跟踪偏离度（TD）及年化跟踪误差（TE）
        idx_sub = idx_df[idx_df["index_code"] == idx_code].sort_values("dt").copy()
        if not idx_sub.empty:
            idx_sub["idx_ret"] = idx_sub["close"].pct_change(fill_method=None)
            daily_m = sub[["dt", "etf_ret"]].merge(
                idx_sub[["dt", "idx_ret"]], on="dt", how="inner"
            ).dropna()
            daily_td = daily_m["etf_ret"] - daily_m["idx_ret"]
            daily_td_bps = float(daily_td.mean() * 252.0 * 10000.0) if len(daily_td) >= 30 else np.nan
            daily_te_pct = float(daily_td.std(ddof=1) * np.sqrt(252.0) * 100.0) if len(daily_td) >= 30 else np.nan

            # 周频（W-FRI）对齐抹平跨市场夜盘交易时差
            w_etf = sub.set_index("dt")["adj_close"].resample("W-FRI").last().pct_change(fill_method=None)
            w_idx = idx_sub.set_index("dt")["close"].resample("W-FRI").last().pct_change(fill_method=None)
            w_join = pd.concat([w_etf.rename("e"), w_idx.rename("i")], axis=1).dropna()
            w_td = w_join["e"] - w_join["i"]
            weekly_td_bps = float(w_td.mean() * 52.0 * 10000.0) if len(w_td) >= 20 else np.nan
            weekly_te_pct = float(w_td.std(ddof=1) * np.sqrt(52.0) * 100.0) if len(w_td) >= 20 else np.nan
        else:
            daily_td_bps = daily_te_pct = weekly_td_bps = weekly_te_pct = np.nan

        summary_rows.append({
            "etf_code": code,
            "etf_name": meta["etf_name"],
            "asset_class": meta["asset_class"],
            "benchmark": idx_code,
            "obs_days": len(sub),
            "avg_amount_yi": round(avg_amt_yi, 2),
            "amihud_bps_per_yi": round(amihud_bps, 2) if np.isfinite(amihud_bps) else np.nan,
            "prem_median_pct": round(prem_median, 3) if np.isfinite(prem_median) else np.nan,
            "prem_mean_pct": round(prem_mean, 3) if np.isfinite(prem_mean) else np.nan,
            "prem_p5_pct": round(prem_p5, 2) if np.isfinite(prem_p5) else np.nan,
            "prem_p95_pct": round(prem_p95, 2) if np.isfinite(prem_p95) else np.nan,
            "prem_max_pct": round(prem_max, 2) if np.isfinite(prem_max) else np.nan,
            "prem_gt5_pct": round(prem_gt5_pct, 2) if np.isfinite(prem_gt5_pct) else np.nan,
            "daily_td_bps": round(daily_td_bps, 1) if np.isfinite(daily_td_bps) else np.nan,
            "daily_te_pct": round(daily_te_pct, 2) if np.isfinite(daily_te_pct) else np.nan,
            "weekly_td_bps": round(weekly_td_bps, 1) if np.isfinite(weekly_td_bps) else np.nan,
            "weekly_te_pct": round(weekly_te_pct, 2) if np.isfinite(weekly_te_pct) else np.nan,
        })

    prem_long = pd.concat(prem_frames, ignore_index=True) if prem_frames else pd.DataFrame()
    return pd.DataFrame(summary_rows), prem_long
