"""SQL 查询加载与宽表转换模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from etf_alloc.data.db import get_connection


def run_sql_file(
    db_path: Path,
    sql_path: Path,
    params: dict[str, Any] | tuple[Any, ...] | None = None,
) -> pd.DataFrame:
    """读取并执行指定 SQL 文件，返回 DataFrame。"""
    query = sql_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def load_aligned_returns_wide(
    db_path: Path,
    sql_path: Path,
    ret_col: str = "simple_ret",
    start_date: str | None = None,
) -> pd.DataFrame:
    """执行对齐收益率 SQL 并透视为 (trade_date x etf_code) 宽表。"""
    df = run_sql_file(db_path, sql_path)
    if start_date:
        df = df[df["trade_date"] >= start_date]
    wide = df.pivot(index="trade_date", columns="etf_code", values=ret_col)
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def load_trade_calendar(db_path: Path) -> pd.DataFrame:
    """读取 A 股交易日历维度表。"""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM dim_trade_calendar WHERE is_open = 1 ORDER BY trade_date",
            conn,
        )
