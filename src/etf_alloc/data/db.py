"""SQLite 数据库连接、建表初始化与批量写入工具。"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """获取启用外键约束与 WAL 模式的 SQLite 连接。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path, schema_path: Path) -> None:
    """执行 schema.sql 初始化所有数据表与索引。"""
    sql_text = schema_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(sql_text)


def upsert_dataframe(
    conn: sqlite3.Connection,
    table_name: str,
    df: pd.DataFrame,
    replace_where: str | None = None,
    replace_params: tuple[Any, ...] | None = None,
) -> int:
    """按给定条件清理旧记录后写入 DataFrame（幂等落库）。"""
    if df.empty:
        return 0

    if replace_where:
        conn.execute(f"DELETE FROM {table_name} WHERE {replace_where}", replace_params or ())
    else:
        conn.execute(f"DELETE FROM {table_name}")

    cols = list(df.columns)
    placeholders = ", ".join(["?"] * len(cols))
    col_names = ", ".join(cols)
    sql = f"INSERT OR REPLACE INTO {table_name} ({col_names}) VALUES ({placeholders})"

    records = [
        tuple(None if pd.isna(val) else val for val in row)
        for row in df.itertuples(index=False, name=None)
    ]
    conn.executemany(sql, records)
    return len(records)


def export_sample_db(source_db: Path, target_db: Path, schema_path: Path) -> dict[str, int]:
    """从完整投研库导出仅含 5 张市场与宏观核心表的轻量离线快照（供 GitHub 离线复现）。"""
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{target_db}{suffix}")
        if p.exists():
            p.unlink()

    init_db(target_db, schema_path)
    core_tables = [
        "dim_asset",
        "dim_trade_calendar",
        "fact_etf_daily",
        "fact_index_daily",
        "fact_macro_indicator",
    ]
    counts: dict[str, int] = {}

    with sqlite3.connect(str(source_db)) as src_conn:
        with sqlite3.connect(str(target_db)) as dst_conn:
            dst_conn.execute("PRAGMA foreign_keys = OFF;")
            for tbl in core_tables:
                df = pd.read_sql_query(f"SELECT * FROM {tbl}", src_conn)
                if not df.empty:
                    df.to_sql(tbl, dst_conn, if_exists="append", index=False)
                counts[tbl] = len(df)
            dst_conn.commit()
            dst_conn.execute("PRAGMA journal_mode = DELETE;")
            dst_conn.execute("VACUUM;")
    return counts
