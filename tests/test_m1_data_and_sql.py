"""Milestone 1 数据底座、防前视偏差与 SQL 窗口函数单元测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from etf_alloc.config import load_config
from etf_alloc.data.db import get_connection
from etf_alloc.data.loader import run_sql_file


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/default.yaml")


def test_core_assets_and_etf_rows_exist(cfg):
    with get_connection(cfg.db_path) as conn:
        assets = conn.execute("SELECT etf_code FROM dim_asset WHERE is_core = 1").fetchall()
        codes = {r["etf_code"] for r in assets}
        assert codes == {"510300", "510500", "510880", "159920", "513100", "511260", "518880", "511880"}

        counts = conn.execute(
            "SELECT etf_code, COUNT(*) AS n, MIN(adj_close) AS min_adj FROM fact_etf_daily GROUP BY etf_code"
        ).fetchall()
        assert len(counts) == 8
        for row in counts:
            assert row["n"] > 2000, f"{row['etf_code']} 样本量不足"
            assert row["min_adj"] > 0, f"{row['etf_code']} 存在非正复权价格"


def test_aligned_returns_no_missing_after_first_day(cfg):
    df = run_sql_file(cfg.db_path, cfg.queries_dir / "01_aligned_returns.sql")
    assert not df.empty
    assert df["adj_close"].isna().sum() == 0

    first_date = df["trade_date"].min()
    sub = df[df["trade_date"] > first_date]
    assert sub["simple_ret"].isna().sum() == 0
    assert sub["log_ret"].isna().sum() == 0

    # 检验单日涨跌幅处于合理区间（排除未复权拆份跳空错误）
    assert sub["simple_ret"].abs().max() < 0.25


def test_rolling_stats_sanity(cfg):
    df = run_sql_file(cfg.db_path, cfg.queries_dir / "02_rolling_stats.sql")
    assert not df.empty
    assert (df["drawdown"] <= 1e-12).all()
    assert (df["drawdown"] >= -0.95).all()
    vol252 = df["ann_vol_252d"].dropna()
    assert not vol252.empty
    assert (vol252 >= 0).all()

    # 货币 ETF 511880 的年化波动率应显著低于权益 ETF 510300
    mmf_vol = df[df["etf_code"] == "511880"]["ann_vol_252d"].dropna().mean()
    eq_vol = df[df["etf_code"] == "510300"]["ann_vol_252d"].dropna().mean()
    assert mmf_vol < 0.01
    assert eq_vol > 0.10


def test_macro_pit_no_lookahead_bias(cfg):
    with get_connection(cfg.db_path) as conn:
        bad = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM fact_macro_indicator
            WHERE effective_date <= release_date
               OR release_date < period_date
            """
        ).fetchone()
        assert bad["cnt"] == 0, "存在违反 PIT 生效日先后约束的宏观记录"

    pit_df = run_sql_file(cfg.db_path, cfg.queries_dir / "03_macro_pit_join.sql")
    assert not pit_df.empty
    # 月度 PMI 在月末调仓日的使用滞后天数必须严格大于 0（至少隔月公布）
    pmi_lags = pit_df["pmi_lag_days"].dropna()
    assert not pmi_lags.empty
    assert (pmi_lags > 0).all()
    assert (pit_df["pmi_effective_date"].dropna() <= pit_df.loc[pit_df["pmi_effective_date"].notna(), "trade_date"]).all()


def test_etf_tracking_qa_summary(cfg):
    qa = run_sql_file(cfg.db_path, cfg.queries_dir / "04_etf_tracking_qa.sql")
    assert len(qa) == 8
    # 非货币核心 ETF 应有跟踪误差统计
    non_cash = qa[qa["asset_class"] != "Cash"]
    assert non_cash["ann_te_pct"].notna().all()
    assert (non_cash["ann_te_pct"] > 0).all()
