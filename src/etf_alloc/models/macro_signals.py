"""中国与全球分域 Point-in-Time 宏观信号构建与有效性检验（Rank IC）模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from etf_alloc.data.db import get_connection


def _rolling_zscore(series: pd.Series, window: int = 36, min_periods: int = 12) -> pd.Series:
    """严格因果的滚动标准化得分（Z-Score），并截断在 [-2, +2]。"""
    s = pd.to_numeric(series, errors="coerce")
    mean = s.rolling(window=window, min_periods=min_periods).mean()
    std = s.rolling(window=window, min_periods=min_periods).std(ddof=1)
    z = (s - mean) / std.replace(0.0, np.nan)
    return z.clip(lower=-2.0, upper=2.0).fillna(0.0)


def _apply_deadzone_tanh(raw_score: pd.Series, deadzone: float = 0.35) -> pd.Series:
    """加入中性缓冲区：信号互相抵消或太弱时直接归零不动，否则平滑映射至 [-1, 1]。"""
    s = pd.to_numeric(raw_score, errors="coerce").fillna(0.0)
    active = s.abs() >= deadzone
    out = pd.Series(0.0, index=s.index, dtype=float)
    out.loc[active] = np.tanh(s.loc[active])
    return out


def load_premium_panel(db_path: Path) -> pd.DataFrame:
    """从 SQLite 读取各 ETF 日频二级市场折溢价率宽表（仅前向填充，防未来函数）。"""
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT trade_date, etf_code, premium_rate
            FROM fact_etf_daily
            ORDER BY trade_date, etf_code
            """,
            conn,
        )
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot(index="trade_date", columns="etf_code", values="premium_rate").sort_index()
    return wide.ffill()


def build_macro_signal_panel(
    macro_pit_df: pd.DataFrame,
    premium_df: pd.DataFrame | None = None,
    zscore_window: int = 36,
    min_periods: int = 12,
    deadzone: float = 0.35,
) -> pd.DataFrame:
    """基于严格 PIT 宏观表构建三大分域连续宏观信号：
    1. cn_growth_score: 中国增长信用景气（PMI 3M变化/水平 + M1-M2剪刀差3M变化）
    2. cn_bond_score:   中债利率边际方向（10Y中债收益率3M/6M下行幅度，下行=正分）
    3. us_rate_score:   美债利率边际方向（10Y美债收益率3M/6M下行幅度，专用于纳指与黄金）
    """
    df = macro_pit_df.sort_values("trade_date").reset_index(drop=True).copy()

    # 1. 中国增长信用域
    pmi = pd.to_numeric(df["pmi_mfg"], errors="coerce")
    scis = pd.to_numeric(df["m1_m2_scissor"], errors="coerce")
    z_pmi_chg = _rolling_zscore(pmi.diff(3), window=zscore_window, min_periods=min_periods)
    z_pmi_lvl = _rolling_zscore(pmi - 50.0, window=zscore_window, min_periods=min_periods)
    z_pmi = 0.6 * z_pmi_chg + 0.4 * z_pmi_lvl
    z_scis = _rolling_zscore(scis.diff(3), window=zscore_window, min_periods=min_periods)
    cn_growth_raw = 0.5 * z_pmi + 0.5 * z_scis
    df["cn_growth_raw"] = cn_growth_raw
    df["cn_growth_score"] = _apply_deadzone_tanh(cn_growth_raw, deadzone=deadzone)

    # 2. 中国利率边际方向域（决策核心为变化方向而非绝对水平）
    cn10 = pd.to_numeric(df["cn_10y_yield"], errors="coerce")
    z_cn3 = _rolling_zscore(cn10.diff(3), window=zscore_window, min_periods=min_periods)
    z_cn6 = _rolling_zscore(cn10.diff(6), window=zscore_window, min_periods=min_periods)
    cn_bond_raw = -(0.6 * z_cn3 + 0.4 * z_cn6)
    df["cn_bond_raw"] = cn_bond_raw
    df["cn_bond_score"] = _apply_deadzone_tanh(cn_bond_raw, deadzone=deadzone)

    # 3. 境外美债利率方向域（独立作用于纳指 513100 与黄金 518880）
    us10 = pd.to_numeric(df["us_10y_yield"], errors="coerce")
    z_us3 = _rolling_zscore(us10.diff(3), window=zscore_window, min_periods=min_periods)
    z_us6 = _rolling_zscore(us10.diff(6), window=zscore_window, min_periods=min_periods)
    us_rate_raw = -(0.6 * z_us3 + 0.4 * z_us6)
    df["us_rate_raw"] = us_rate_raw
    df["us_rate_score"] = _apply_deadzone_tanh(us_rate_raw, deadzone=deadzone)

    # 宏观状态可读标签（仅作归因记录，策略按连续分数平滑倾斜）
    labels: list[str] = []
    for g, b in zip(df["cn_growth_score"], df["cn_bond_score"]):
        if abs(g) < 1e-12 and abs(b) < 1e-12:
            labels.append("Neutral")
        elif g > 0.0 and b >= 0.0:
            labels.append("Recovery")
        elif g > 0.0 and b < 0.0:
            labels.append("Overheat")
        elif g <= 0.0 and b > 0.0:
            labels.append("Recession")
        else:
            labels.append("Stagflation")
    df["regime_label"] = labels

    # 附加每个调仓日当时已知的最新 ETF 折溢价率字典
    if premium_df is not None and not premium_df.empty:
        prem_aligned = premium_df.reindex(df["trade_date"], method="ffill")
        prem_dicts: list[dict[str, float]] = []
        for row in prem_aligned.to_dict(orient="records"):
            prem_dicts.append({k: float(v) for k, v in row.items() if pd.notna(v)})
        df["premiums"] = prem_dicts
    else:
        df["premiums"] = [{} for _ in range(len(df))]

    return df


def evaluate_macro_signal_ic(
    signal_panel: pd.DataFrame,
    returns_wide: pd.DataFrame,
    start_date: str,
) -> pd.DataFrame:
    """诚实检验分域 PIT 宏观信号对对应资产未来 1M / 3M 收益的 Rank IC 与方向胜率。"""
    sp = signal_panel[signal_panel["trade_date"] >= start_date].copy()
    sp["dt"] = pd.to_datetime(sp["trade_date"])
    sp = sp.sort_values("dt").reset_index(drop=True)

    ret_df = returns_wide.sort_index().copy()
    ret_df.index = pd.to_datetime(ret_df.index)

    domain_pairs = [
        ("cn_growth_score", "510300", "沪深300"),
        ("cn_growth_score", "510500", "中证500"),
        ("cn_growth_score", "159920", "恒生ETF"),
        ("cn_bond_score", "511260", "十年国债"),
        ("us_rate_score", "513100", "纳指100"),
        ("us_rate_score", "518880", "黄金ETF"),
    ]

    dates = sp["dt"].tolist()
    records: list[dict[str, Any]] = []

    for sig_col, etf_code, etf_label in domain_pairs:
        if etf_code not in ret_df.columns:
            continue

        for horizon_m in (1, 3):
            sig_vals: list[float] = []
            fwd_rets: list[float] = []
            for i in range(len(dates) - horizon_m):
                d0 = dates[i]
                d1 = dates[i + horizon_m]
                sub = ret_df.loc[(ret_df.index > d0) & (ret_df.index <= d1), etf_code].dropna()
                if sub.empty:
                    continue
                cum_r = float((1.0 + sub).prod() - 1.0)
                sig_vals.append(float(sp.loc[i, sig_col]))
                fwd_rets.append(cum_r)

            s_arr = np.asarray(sig_vals, dtype=float)
            r_arr = np.asarray(fwd_rets, dtype=float)
            if len(s_arr) < 10 or np.std(s_arr) < 1e-12:
                ic, pval = np.nan, np.nan
            else:
                ic, pval = spearmanr(s_arr, r_arr)

            nz_mask = np.abs(s_arr) > 1e-12
            if nz_mask.sum() > 0:
                hit_rate = float(np.mean(np.sign(s_arr[nz_mask]) == np.sign(r_arr[nz_mask])))
                active_ratio = float(nz_mask.mean())
            else:
                hit_rate = np.nan
                active_ratio = 0.0

            records.append({
                "signal": sig_col,
                "etf_code": etf_code,
                "etf_name": etf_label,
                "horizon_m": horizon_m,
                "n_obs": len(s_arr),
                "active_pct": round(active_ratio * 100.0, 1),
                "rank_ic": round(float(ic), 4) if np.isfinite(ic) else np.nan,
                "p_value": round(float(pval), 4) if np.isfinite(pval) else np.nan,
                "hit_rate_pct": round(hit_rate * 100.0, 1) if np.isfinite(hit_rate) else np.nan,
            })

    return pd.DataFrame(records)
