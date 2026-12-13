"""多资产组合再平衡回测引擎与 SQLite 结果落库模块。"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from etf_alloc.analytics.performance import compute_performance_metrics
from etf_alloc.data.db import get_connection
from etf_alloc.models.base import BaseAllocator, normalize_weights


@dataclass(frozen=True)
class BacktestParams:
    rebalance_freq: str = "M"      # "W" / "M" / "Q" / "NONE"
    fee_bps_one_way: float = 5.0   # 单边交易成本（基点，1 bps = 0.0001）
    no_trade_band: float = 0.0     # 缓冲带阈值：仅当 max(|w_target - w_drift|) > band 时才交易
    execution_lag: int = 0         # 0 = 信号日收盘调仓（次日生效）；1 = 次日收盘调仓（隔日生效）
    initial_nav: float = 1.0
    charge_initial_entry: bool = True
    rf_annual: float = 0.02


@dataclass
class BacktestResult:
    run_id: str
    strategy_name: str
    params: BacktestParams
    daily_df: pd.DataFrame
    weights_df: pd.DataFrame
    metrics: dict[str, float]


def _resolve_signal_dates(
    dates: pd.DatetimeIndex,
    calendar_df: pd.DataFrame | None,
    rebalance_freq: str,
) -> set[pd.Timestamp]:
    """根据交易日历或收益率日期索引确定计划调仓信号日集合。"""
    freq = rebalance_freq.upper()
    if freq == "NONE":
        return set()

    flag_map = {"W": "is_week_end", "M": "is_month_end", "Q": "is_quarter_end"}
    if freq not in flag_map:
        raise ValueError(f"不支持的调仓频率: {rebalance_freq}（仅支持 W / M / Q / NONE）")

    if calendar_df is not None and not calendar_df.empty:
        col = flag_map[freq]
        cal = calendar_df.copy()
        cal["dt"] = pd.to_datetime(cal["trade_date"])
        date_set = set(dates)
        return {d for d in cal.loc[cal[col] == 1, "dt"] if d in date_set}

    # 兜底：当传入人工合成测试收益且无日历表时，按自然周期最后一个可用交易日判定
    s = pd.Series(dates, index=dates)
    if freq == "W":
        grp = dates.to_period("W")
    elif freq == "M":
        grp = dates.to_period("M")
    else:
        grp = dates.to_period("Q")
    return set(s.groupby(grp).max().tolist())


def _build_run_id(strategy_name: str, params: BacktestParams, start_str: str, end_str: str) -> tuple[str, str]:
    payload = json.dumps(
        {"strategy": strategy_name, "params": asdict(params), "start": start_str, "end": end_str},
        sort_keys=True,
    )
    cfg_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    run_id = f"{strategy_name}__{params.rebalance_freq}__fee{params.fee_bps_one_way:.0f}__band{params.no_trade_band*100:.1f}__lag{params.execution_lag}"
    return run_id, cfg_hash


def run_backtest(
    allocator: BaseAllocator,
    returns_wide: pd.DataFrame,
    calendar_df: pd.DataFrame | None = None,
    params: BacktestParams | None = None,
    start_date: str | None = None,
    macro_panel: pd.DataFrame | None = None,
    run_name_override: str | None = None,
) -> BacktestResult:
    """运行多资产日频仓位漂移回测，严格防止未来函数与重复扣费。"""
    cfg = params or BacktestParams()
    ret_df = returns_wide.sort_index().copy()
    ret_df.index = pd.to_datetime(ret_df.index)
    assets = list(ret_df.columns)
    all_dates = ret_df.index

    if len(all_dates) < 2:
        raise ValueError("收益率序列长度不足，无法运行回测")

    if start_date is not None:
        anchor = pd.Timestamp(start_date)
        eligible = all_dates[all_dates <= anchor]
        if len(eligible) == 0:
            raise ValueError(f"回测起始日 {start_date} 早于可用数据起点 {all_dates[0].date()}")
        start_idx = int(all_dates.get_loc(eligible[-1]))
    else:
        start_idx = 0

    if start_idx >= len(all_dates) - 1:
        raise ValueError("回测起始日之后没有足够的样本外交易日")

    init_date = all_dates[start_idx]
    oos_dates = all_dates[start_idx:]
    signal_dates = _resolve_signal_dates(all_dates, calendar_df, cfg.rebalance_freq)

    macro_lookup: dict[pd.Timestamp, dict[str, Any]] = {}
    if macro_panel is not None and not macro_panel.empty:
        mp = macro_panel.copy()
        mp["dt"] = pd.to_datetime(mp["trade_date"])
        for row in mp.to_dict(orient="records"):
            macro_lookup[row["dt"]] = row

    fee_rate = cfg.fee_bps_one_way / 10000.0
    strategy_label = run_name_override or allocator.name

    # 第 0 天（建仓日）：严格只传入截至 init_date 的历史数据
    hist_init = ret_df.iloc[: start_idx + 1].dropna(how="all")
    w_init_s = normalize_weights(
        allocator.target_weights(
            as_of_date=init_date,
            returns_history=hist_init,
            macro_state=macro_lookup.get(init_date),
            current_weights=None,
        ),
        assets=assets,
    )
    w_curr = w_init_s.to_numpy(dtype=float)

    entry_to = float(np.abs(w_curr).sum()) if cfg.charge_initial_entry else 0.0
    entry_cost = entry_to * fee_rate
    nav = cfg.initial_nav * (1.0 - entry_cost)
    peak = nav

    daily_records: list[dict[str, Any]] = [{
        "trade_date": init_date.strftime("%Y-%m-%d"),
        "nav": nav,
        "gross_return": 0.0,
        "daily_return": -entry_cost if cfg.charge_initial_entry else 0.0,
        "drawdown": 0.0,
        "turnover": entry_to,
        "tx_cost": entry_cost,
        "rebalanced": 1 if cfg.charge_initial_entry else 0,
        "regime_label": (macro_lookup.get(init_date) or {}).get("regime_label"),
        "weights_json": json.dumps({a: round(float(w), 6) for a, w in zip(assets, w_curr)}),
    }]
    weight_records: list[np.ndarray] = [w_curr.copy()]

    pending_exec: dict[int, np.ndarray] = {}
    ret_matrix = ret_df.to_numpy(dtype=float)

    for idx in range(start_idx + 1, len(all_dates)):
        cur_date = all_dates[idx]
        r_t = ret_matrix[idx]
        if not np.isfinite(r_t).all():
            raise ValueError(f"{cur_date.strftime('%Y-%m-%d')} 存在非有限收益率，请先检查数据对齐")

        # 1. 收盘前仓位随当日涨跌自然漂移
        gross_ret = float(np.dot(w_curr, r_t))
        denom = 1.0 + gross_ret
        if denom <= 0.0:
            raise ValueError(f"{cur_date.strftime('%Y-%m-%d')} 组合单日毛净值归零")
        w_drift = w_curr * (1.0 + r_t) / denom

        # 2. 若当前为计划信号日，仅使用截至 cur_date 的历史计算目标权重，并按 execution_lag 排程
        if cur_date in signal_dates and cfg.rebalance_freq.upper() != "NONE":
            hist_slice = ret_df.iloc[: idx + 1].dropna(how="all")
            w_sig_s = normalize_weights(
                allocator.target_weights(
                    as_of_date=cur_date,
                    returns_history=hist_slice,
                    macro_state=macro_lookup.get(cur_date),
                    current_weights=pd.Series(w_drift, index=assets),
                ),
                assets=assets,
            )
            exec_idx = idx + cfg.execution_lag
            if exec_idx < len(all_dates):
                pending_exec[exec_idx] = w_sig_s.to_numpy(dtype=float)

        # 3. 检查今日是否到达调仓执行日，并应用缓冲带判断
        if idx in pending_exec:
            w_target = pending_exec.pop(idx)
            max_dev = float(np.max(np.abs(w_target - w_drift)))
            if cfg.no_trade_band > 0.0 and max_dev <= cfg.no_trade_band:
                two_way_to = 0.0
                tx_cost = 0.0
                w_end = w_drift
                rebalanced = 0
            else:
                two_way_to = float(np.sum(np.abs(w_target - w_drift)))
                # 单边费率 × 双边换手率，避免重复计算两倍交易费用
                tx_cost = two_way_to * fee_rate
                w_end = w_target
                rebalanced = 1
        else:
            two_way_to = 0.0
            tx_cost = 0.0
            w_end = w_drift
            rebalanced = 0

        # 4. 结算净收益与净值
        net_ret = (1.0 + gross_ret) * (1.0 - tx_cost) - 1.0
        nav = nav * (1.0 + net_ret)
        peak = max(peak, nav)
        drawdown = (nav / peak) - 1.0
        w_curr = w_end

        daily_records.append({
            "trade_date": cur_date.strftime("%Y-%m-%d"),
            "nav": nav,
            "gross_return": gross_ret,
            "daily_return": net_ret,
            "drawdown": drawdown,
            "turnover": two_way_to,
            "tx_cost": tx_cost,
            "rebalanced": rebalanced,
            "regime_label": (macro_lookup.get(cur_date) or {}).get("regime_label"),
            "weights_json": json.dumps({a: round(float(w), 6) for a, w in zip(assets, w_curr)}),
        })
        weight_records.append(w_curr.copy())

    daily_df = pd.DataFrame(daily_records)
    weights_df = pd.DataFrame(weight_records, index=oos_dates, columns=assets)
    metrics = compute_performance_metrics(daily_df, rf_annual=cfg.rf_annual, initial_nav=cfg.initial_nav)
    run_id, _ = _build_run_id(strategy_label, cfg, daily_df["trade_date"].iloc[0], daily_df["trade_date"].iloc[-1])

    return BacktestResult(
        run_id=run_id,
        strategy_name=strategy_label,
        params=cfg,
        daily_df=daily_df,
        weights_df=weights_df,
        metrics=metrics,
    )


def save_backtest_to_db(db_path: Path, result: BacktestResult) -> None:
    """将单次回测元信息与逐日净值流水幂等写入 SQLite。"""
    _, cfg_hash = _build_run_id(
        result.strategy_name,
        result.params,
        result.daily_df["trade_date"].iloc[0],
        result.daily_df["trade_date"].iloc[-1],
    )
    created_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start_date = result.daily_df["trade_date"].iloc[0]
    end_date = result.daily_df["trade_date"].iloc[-1]

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM bt_portfolio_daily WHERE run_id = ?", (result.run_id,))
        conn.execute("DELETE FROM bt_run_meta WHERE run_id = ?", (result.run_id,))

        conn.execute(
            """
            INSERT INTO bt_run_meta (
                run_id, strategy_name, config_hash, start_date, end_date,
                rebalance_freq, fee_bps, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.run_id,
                result.strategy_name,
                cfg_hash,
                start_date,
                end_date,
                result.params.rebalance_freq,
                result.params.fee_bps_one_way,
                created_at,
            ),
        )

        rows = [
            (
                result.run_id,
                r["trade_date"],
                float(r["nav"]),
                float(r["daily_return"]),
                float(r["drawdown"]),
                float(r["turnover"]),
                float(r["tx_cost"]),
                r["regime_label"],
                r["weights_json"],
            )
            for r in result.daily_df.to_dict(orient="records")
        ]
        conn.executemany(
            """
            INSERT INTO bt_portfolio_daily (
                run_id, trade_date, nav, daily_return, drawdown,
                turnover, tx_cost, regime_label, weights_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
