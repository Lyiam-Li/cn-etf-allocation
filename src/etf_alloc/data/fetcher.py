"""基于 AKShare 的中国 ETF、基准指数、交易日历与宏观指标采集模块。

所有接口均支持本地 CSV 原始缓存（data/raw/），确保后续运行与复现不依赖实时网络。
"""

from __future__ import annotations

import calendar
import datetime as dt
import logging
import re
import time
from pathlib import Path
from typing import Callable

import akshare as ak
import numpy as np
import pandas as pd

from etf_alloc.config import AssetConfig, ProjectConfig
from etf_alloc.data.db import get_connection, init_db, upsert_dataframe

logger = logging.getLogger(__name__)


def _retry_call(func: Callable[[], pd.DataFrame], desc: str, retries: int = 3, delay: float = 0.6) -> pd.DataFrame:
    """带指数退避的礼貌重试封装。"""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            df = func()
            if df is None:
                raise ValueError(f"{desc} 返回 None")
            time.sleep(0.25)
            return df
        except Exception as exc:
            last_err = exc
            wait = delay * (2 ** (attempt - 1))
            logger.warning("%s 第 %d/%d 次请求失败 (%s)，%.1fs 后重试...", desc, attempt, retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"{desc} 多次请求均失败: {last_err}")


def _load_or_fetch_csv(
    cache_path: Path,
    fetch_fn: Callable[[], pd.DataFrame],
    desc: str,
    use_cache: bool = False,
) -> pd.DataFrame:
    """优先读取本地原始缓存（当 use_cache=True 且文件存在时），否则联网抓取并落盘。"""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if use_cache and cache_path.exists():
        return pd.read_csv(cache_path)
    df = _retry_call(fetch_fn, desc=desc)
    df.to_csv(cache_path, index=False, encoding="utf-8-sig")
    return df


def fetch_trade_calendar(raw_dir: Path, start_date: str, end_date: str | None = None, use_cache: bool = False) -> pd.DataFrame:
    """获取 A 股历史交易日历并生成周/月/季末标记与前后交易日指针。"""
    raw = _load_or_fetch_csv(
        raw_dir / "trade_calendar.csv",
        ak.tool_trade_date_hist_sina,
        desc="A股交易日历",
        use_cache=use_cache,
    )
    dates = pd.to_datetime(raw["trade_date"]).sort_values().drop_duplicates()
    today_str = end_date or dt.date.today().strftime("%Y-%m-%d")
    dates = dates[(dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(today_str))]

    df = pd.DataFrame({"dt": dates}).reset_index(drop=True)
    df["trade_date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["is_open"] = 1

    # 按 ISO 年周、年月、年季计算是否最后一个交易日
    iso = df["dt"].dt.isocalendar()
    df["yw"] = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
    df["ym"] = df["dt"].dt.to_period("M").astype(str)
    df["yq"] = df["dt"].dt.to_period("Q").astype(str)

    df["is_week_end"] = (df["yw"] != df["yw"].shift(-1)).astype(int)
    df["is_month_end"] = (df["ym"] != df["ym"].shift(-1)).astype(int)
    df["is_quarter_end"] = (df["yq"] != df["yq"].shift(-1)).astype(int)
    df["prev_trade_date"] = df["trade_date"].shift(1)
    df["next_trade_date"] = df["trade_date"].shift(-1)

    return df[["trade_date", "is_open", "is_week_end", "is_month_end", "is_quarter_end", "prev_trade_date", "next_trade_date"]]


def _sina_symbol(etf_code: str) -> str:
    prefix = "sz" if etf_code.startswith(("15", "16")) else "sh"
    return f"{prefix}{etf_code}"


def fetch_etf_daily(
    asset: AssetConfig,
    raw_dir: Path,
    start_date: str,
    use_cache: bool = False,
) -> pd.DataFrame:
    """采集单只 ETF 的场内 OHLCV、单位净值与累计净值，并重建复权全收益价格 adj_close。"""
    code = asset.etf_code

    px = _load_or_fetch_csv(
        raw_dir / f"etf_px_{code}.csv",
        lambda: ak.fund_etf_hist_sina(symbol=_sina_symbol(code)),
        desc=f"ETF行情 {code}",
        use_cache=use_cache,
    )
    px["trade_date"] = pd.to_datetime(px["date"]).dt.strftime("%Y-%m-%d")
    for col in ["open", "high", "low", "close", "volume"]:
        px[col] = pd.to_numeric(px[col], errors="coerce")
    px = px.sort_values("trade_date").drop_duplicates("trade_date")

    nav = _load_or_fetch_csv(
        raw_dir / f"etf_nav_{code}.csv",
        lambda: ak.fund_open_fund_info_em(symbol=code, indicator="单位净值走势"),
        desc=f"ETF单位净值 {code}",
        use_cache=use_cache,
    )
    nav["trade_date"] = pd.to_datetime(nav["净值日期"]).dt.strftime("%Y-%m-%d")
    nav["unit_nav"] = pd.to_numeric(nav["单位净值"], errors="coerce")
    nav["rep_ret"] = pd.to_numeric(nav["日增长率"], errors="coerce") / 100.0

    acc = _load_or_fetch_csv(
        raw_dir / f"etf_acc_{code}.csv",
        lambda: ak.fund_open_fund_info_em(symbol=code, indicator="累计净值走势"),
        desc=f"ETF累计净值 {code}",
        use_cache=use_cache,
    )
    acc["trade_date"] = pd.to_datetime(acc["净值日期"]).dt.strftime("%Y-%m-%d")
    acc["acc_nav"] = pd.to_numeric(acc["累计净值"], errors="coerce")

    nav_merged = (
        nav[["trade_date", "unit_nav", "rep_ret"]]
        .merge(acc[["trade_date", "acc_nav"]], on="trade_date", how="outer")
        .sort_values("trade_date")
        .drop_duplicates("trade_date")
        .reset_index(drop=True)
    )

    if asset.asset_class == "Cash":
        # 场内货币 ETF 每年年终集中派息并将单位净值重置回 100 元，
        # 使用累计净值增量除以昨日单位净值构建连续无跳跃的全收益价格序列。
        d_acc = nav_merged["acc_nav"].diff()
        prev_u = nav_merged["unit_nav"].shift(1)
        mmf_ret = (d_acc / prev_u).fillna(0.0).clip(lower=-0.002, upper=0.005)
        nav_merged["total_nav_idx"] = 100.0 * (1.0 + mmf_ret).cumprod()
        merged = px.merge(
            nav_merged[["trade_date", "unit_nav", "acc_nav", "total_nav_idx"]],
            on="trade_date",
            how="left",
        )
        merged["adj_close"] = merged["total_nav_idx"].ffill().bfill()
    else:
        # 基于“官方复权日增长率 vs 单位净值裸涨跌幅”识别分红除息与份额折算事件，
        # 累乘后复权因子得到兼具真实二级市场波动与全收益属性的 adj_close。
        nav_merged["raw_nav_ret"] = nav_merged["unit_nav"].pct_change()
        ratio = (1.0 + nav_merged["rep_ret"]) / (1.0 + nav_merged["raw_nav_ret"])
        step_factor = np.where(
            ratio.notna()
            & nav_merged["rep_ret"].notna()
            & nav_merged["raw_nav_ret"].notna()
            & ((ratio - 1.0).abs() > 0.0025),
            ratio,
            1.0,
        )
        nav_merged["adj_factor"] = pd.Series(step_factor, index=nav_merged.index).cumprod()
        merged = px.merge(
            nav_merged[["trade_date", "unit_nav", "acc_nav", "adj_factor"]],
            on="trade_date",
            how="left",
        )
        merged["adj_factor"] = merged["adj_factor"].ffill().bfill()
        merged["adj_close"] = merged["close"] * merged["adj_factor"]

    merged["etf_code"] = code
    # 新浪历史接口无成交额字段，使用 close * volume 估算名义成交额（元）
    merged["amount"] = merged["close"] * merged["volume"]
    merged["premium_rate"] = np.where(
        merged["unit_nav"].notna() & (merged["unit_nav"] > 0),
        (merged["close"] - merged["unit_nav"]) / merged["unit_nav"],
        np.nan,
    )

    merged = merged[merged["trade_date"] >= start_date].copy()
    cols = [
        "trade_date",
        "etf_code",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "unit_nav",
        "acc_nav",
        "volume",
        "amount",
        "premium_rate",
    ]
    return merged[cols].sort_values("trade_date").reset_index(drop=True)


def fetch_benchmark_indices(raw_dir: Path, start_date: str, use_cache: bool = False) -> pd.DataFrame:
    """采集核心资产对应的跟踪基准指数日频数据。"""
    index_specs: list[tuple[str, Callable[[], pd.DataFrame], str]] = [
        ("000300", lambda: ak.stock_zh_index_daily(symbol="sh000300"), "date"),
        ("000905", lambda: ak.stock_zh_index_daily(symbol="sh000905"), "date"),
        ("000015", lambda: ak.stock_zh_index_daily(symbol="sh000015"), "date"),
        ("000012", lambda: ak.stock_zh_index_daily(symbol="sh000012"), "date"),
        ("HSI", lambda: ak.stock_hk_index_daily_sina(symbol="HSI"), "date"),
        ("NDX", lambda: ak.index_us_stock_sina(symbol=".NDX"), "date"),
        ("AU9999", lambda: ak.spot_hist_sge(symbol="Au99.99"), "date"),
    ]

    frames: list[pd.DataFrame] = []
    for index_code, fn, date_col in index_specs:
        try:
            df = _load_or_fetch_csv(
                raw_dir / f"index_{index_code}.csv",
                fn,
                desc=f"基准指数 {index_code}",
                use_cache=use_cache,
            )
            out = pd.DataFrame()
            out["trade_date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
            out["index_code"] = index_code
            out["close"] = pd.to_numeric(df["close"], errors="coerce")
            out = out.dropna(subset=["trade_date", "close"]).sort_values("trade_date").drop_duplicates("trade_date")
            out["pct_chg"] = out["close"].pct_change()
            out = out[out["trade_date"] >= start_date]
            frames.append(out[["trade_date", "index_code", "close", "pct_chg"]])
        except Exception as exc:
            logger.warning("基准指数 %s 采集跳过: %s", index_code, exc)

    if not frames:
        return pd.DataFrame(columns=["trade_date", "index_code", "close", "pct_chg"])
    return pd.concat(frames, ignore_index=True)


def _parse_cn_month_end(month_str: str) -> str:
    """将 '2026年11月份' 解析为该月自然日最后一天 '2026-11-30'。"""
    m = re.search(r"(\d{4})\D+(\d{1,2})", str(month_str))
    if not m:
        raise ValueError(f"无法解析月份字符串: {month_str}")
    year, month = int(m.group(1)), int(m.group(2))
    last_day = calendar.monthrange(year, month)[1]
    return f"{year:04d}-{month:02d}-{last_day:02d}"


def _next_open_trade_date(sorted_trade_dates: np.ndarray, ref_date: str) -> str | None:
    """返回严格大于 ref_date 的首个 A 股开市交易日（T+1 防前视偏差）。"""
    idx = int(np.searchsorted(sorted_trade_dates, ref_date, side="right"))
    if idx < len(sorted_trade_dates):
        return str(sorted_trade_dates[idx])
    return None


def _next_month_release_date(period_date: str, day_of_month: int) -> str:
    """根据统计归属月末计算次月保守公布日期。"""
    d = dt.date.fromisoformat(period_date)
    if d.month == 12:
        ny, nm = d.year + 1, 1
    else:
        ny, nm = d.year, d.month + 1
    day = min(day_of_month, calendar.monthrange(ny, nm)[1])
    return dt.date(ny, nm, day).strftime("%Y-%m-%d")


def fetch_macro_indicators(
    config: ProjectConfig,
    sorted_trade_dates: np.ndarray,
    use_cache: bool = False,
) -> pd.DataFrame:
    """采集中国国债收益率曲线及核心月度宏观指标，并严格映射 effective_date。"""
    raw_dir = config.raw_dir
    rules = config.macro_lag_rules
    rows: list[dict[str, object]] = []

    # 1. 日频中债国债收益率（2Y / 10Y / 10Y-2Y 利差）
    bond_raw = _load_or_fetch_csv(
        raw_dir / "macro_bond_zh_us.csv",
        lambda: ak.bond_zh_us_rate(start_date=config.start_date.replace("-", "")),
        desc="中债国债收益率曲线",
        use_cache=use_cache,
    )
    bond_raw["period_date"] = pd.to_datetime(bond_raw["日期"]).dt.strftime("%Y-%m-%d")
    bond_raw = bond_raw.sort_values("period_date").drop_duplicates("period_date")

    bond_col_map = {
        "CN_10Y_YIELD": "中国国债收益率10年",
        "CN_2Y_YIELD": "中国国债收益率2年",
        "CN_10Y_2Y_SPREAD": "中国国债收益率10年-2年",
        "US_10Y_YIELD": "美国国债收益率10年",
    }
    for code, col_name in bond_col_map.items():
        rule = rules.get(code, {})
        sub = bond_raw[["period_date", col_name]].dropna()
        for p_date, val in zip(sub["period_date"], sub[col_name]):
            eff = _next_open_trade_date(sorted_trade_dates, p_date)
            if eff is None:
                continue
            rows.append({
                "indicator_code": code,
                "period_date": p_date,
                "indicator_name": rule.get("name", code),
                "release_date": p_date,
                "effective_date": eff,
                "value": float(val),
                "unit": rule.get("unit", "%"),
                "frequency": "D",
            })

    # 2. 月度宏观指标：PMI / CPI / M2 / M1 / M1-M2 剪刀差
    pmi_raw = _load_or_fetch_csv(
        raw_dir / "macro_pmi.csv",
        ak.macro_china_pmi,
        desc="中国制造业PMI",
        use_cache=use_cache,
    )
    cpi_raw = _load_or_fetch_csv(
        raw_dir / "macro_cpi.csv",
        ak.macro_china_cpi,
        desc="中国CPI同比",
        use_cache=use_cache,
    )
    m2_raw = _load_or_fetch_csv(
        raw_dir / "macro_money_supply.csv",
        ak.macro_china_money_supply,
        desc="中国货币供应量M1/M2",
        use_cache=use_cache,
    )

    def _append_monthly(df: pd.DataFrame, code: str, val_series: pd.Series, month_col: str = "月份") -> None:
        rule = rules.get(code, {})
        rel_day = int(rule.get("release_day_of_next_month", 15))
        tmp = pd.DataFrame({"month_str": df[month_col], "val": pd.to_numeric(val_series, errors="coerce")}).dropna()
        for m_str, val in zip(tmp["month_str"], tmp["val"]):
            p_date = _parse_cn_month_end(m_str)
            if p_date < "2016-01-01":
                continue
            rel_date = _next_month_release_date(p_date, rel_day)
            eff = _next_open_trade_date(sorted_trade_dates, rel_date)
            if eff is None:
                continue
            rows.append({
                "indicator_code": code,
                "period_date": p_date,
                "indicator_name": rule.get("name", code),
                "release_date": rel_date,
                "effective_date": eff,
                "value": float(val),
                "unit": rule.get("unit", ""),
                "frequency": "M",
            })

    _append_monthly(pmi_raw, "CN_PMI_MFG", pmi_raw["制造业-指数"])
    _append_monthly(cpi_raw, "CN_CPI_YOY", cpi_raw["全国-同比增长"])
    _append_monthly(m2_raw, "CN_M2_YOY", m2_raw["货币和准货币(M2)-同比增长"])
    _append_monthly(m2_raw, "CN_M1_YOY", m2_raw["货币(M1)-同比增长"])
    scissor = pd.to_numeric(m2_raw["货币(M1)-同比增长"], errors="coerce") - pd.to_numeric(
        m2_raw["货币和准货币(M2)-同比增长"], errors="coerce"
    )
    _append_monthly(m2_raw, "CN_M1_M2_SCISSOR", scissor)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["indicator_code", "period_date"]).drop_duplicates(
        subset=["indicator_code", "period_date"]
    ).reset_index(drop=True)


def populate_database(config: ProjectConfig, use_cache: bool = False) -> dict[str, int]:
    """执行全流程数据采集、清洗与 SQLite 投研库入库。"""
    init_db(config.db_path, config.schema_path)

    # 1. 维度表：资产元数据
    dim_asset_df = pd.DataFrame([
        {
            "etf_code": a.etf_code,
            "etf_name": a.etf_name,
            "asset_class": a.asset_class,
            "sub_class": a.sub_class,
            "benchmark_index_code": a.benchmark_index_code,
            "benchmark_index_name": a.benchmark_index_name,
            "inception_date": a.inception_date,
            "mgmt_fee_bps": a.mgmt_fee_bps,
            "custody_fee_bps": a.custody_fee_bps,
            "is_core": a.is_core,
        }
        for a in config.assets
    ])

    # 2. 维度表：A股交易日历
    cal_df = fetch_trade_calendar(config.raw_dir, config.start_date, config.end_date, use_cache=use_cache)
    sorted_trade_dates = cal_df["trade_date"].to_numpy(dtype=str)

    # 3. 事实表：ETF 日频数据
    etf_frames = [fetch_etf_daily(a, config.raw_dir, config.start_date, use_cache=use_cache) for a in config.assets]
    etf_df = pd.concat(etf_frames, ignore_index=True)

    # 4. 事实表：跟踪基准指数
    idx_df = fetch_benchmark_indices(config.raw_dir, config.start_date, use_cache=use_cache)

    # 5. 事实表：宏观与利率指标（含 PIT 生效日映射）
    macro_df = fetch_macro_indicators(config, sorted_trade_dates, use_cache=use_cache)

    with get_connection(config.db_path) as conn:
        # 先清理可能引用 dim_asset 的事实表再重写维度表
        conn.execute("DELETE FROM fact_etf_daily")
        n_asset = upsert_dataframe(conn, "dim_asset", dim_asset_df)
        n_cal = upsert_dataframe(conn, "dim_trade_calendar", cal_df)
        n_etf = upsert_dataframe(conn, "fact_etf_daily", etf_df)
        n_idx = upsert_dataframe(conn, "fact_index_daily", idx_df)
        n_macro = upsert_dataframe(conn, "fact_macro_indicator", macro_df)

    return {
        "dim_asset": n_asset,
        "dim_trade_calendar": n_cal,
        "fact_etf_daily": n_etf,
        "fact_index_daily": n_idx,
        "fact_macro_indicator": n_macro,
    }
