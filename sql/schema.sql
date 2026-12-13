-- ============================================================================
-- 中国大类资产与 ETF 多策略配置及绩效归因系统 - SQLite 投研库 Schema
-- ============================================================================

PRAGMA foreign_keys = ON;

-- 1. 维度表：资产元数据表
CREATE TABLE IF NOT EXISTS dim_asset (
    etf_code             TEXT PRIMARY KEY,
    etf_name             TEXT NOT NULL,
    asset_class          TEXT NOT NULL,     -- Equity / Bond / Commodity / Cash / CrossBorder
    sub_class            TEXT NOT NULL,
    benchmark_index_code TEXT,
    benchmark_index_name TEXT,
    inception_date       TEXT NOT NULL,     -- YYYY-MM-DD
    mgmt_fee_bps         REAL NOT NULL DEFAULT 0.0,
    custody_fee_bps      REAL NOT NULL DEFAULT 0.0,
    is_core              INTEGER NOT NULL DEFAULT 1
);

-- 2. 维度表：A股交易日历表
CREATE TABLE IF NOT EXISTS dim_trade_calendar (
    trade_date      TEXT PRIMARY KEY,       -- YYYY-MM-DD
    is_open         INTEGER NOT NULL DEFAULT 1,
    is_week_end     INTEGER NOT NULL DEFAULT 0,
    is_month_end    INTEGER NOT NULL DEFAULT 0,
    is_quarter_end  INTEGER NOT NULL DEFAULT 0,
    prev_trade_date TEXT,
    next_trade_date TEXT
);

-- 3. 事实表：ETF 日频量价与净值表
-- close 为不复权收盘价（用于计算二级市场折溢价率）
-- adj_close 为后复权收盘价（历史数值不随后续分红发生漂移，用于计算全收益）
CREATE TABLE IF NOT EXISTS fact_etf_daily (
    trade_date   TEXT NOT NULL,
    etf_code     TEXT NOT NULL,
    open         REAL,
    high         REAL,
    low          REAL,
    close        REAL,
    adj_close    REAL,
    unit_nav     REAL,
    acc_nav      REAL,
    volume       REAL,
    amount       REAL,
    premium_rate REAL,
    PRIMARY KEY (trade_date, etf_code),
    FOREIGN KEY (etf_code) REFERENCES dim_asset(etf_code)
);

CREATE INDEX IF NOT EXISTS idx_fact_etf_code_date
    ON fact_etf_daily (etf_code, trade_date);

-- 4. 事实表：跟踪基准指数日频表
CREATE TABLE IF NOT EXISTS fact_index_daily (
    trade_date TEXT NOT NULL,
    index_code TEXT NOT NULL,
    close      REAL NOT NULL,
    pct_chg    REAL,
    PRIMARY KEY (trade_date, index_code)
);

CREATE INDEX IF NOT EXISTS idx_fact_index_code_date
    ON fact_index_daily (index_code, trade_date);

-- 5. 事实表：中国宏观与利率指标表（Point-in-Time 防前视偏差三日期架构）
-- period_date:    指标统计归属期（如 2024-03-31）
-- release_date:   官方公布日（如 2024-04-15）
-- effective_date: 策略最早允许读取该指标的交易日（release_date 后的下一交易日）
CREATE TABLE IF NOT EXISTS fact_macro_indicator (
    indicator_code TEXT NOT NULL,
    period_date    TEXT NOT NULL,
    indicator_name TEXT NOT NULL,
    release_date   TEXT NOT NULL,
    effective_date TEXT NOT NULL,
    value          REAL NOT NULL,
    unit           TEXT,
    frequency      TEXT NOT NULL,           -- D / M
    PRIMARY KEY (indicator_code, period_date)
);

CREATE INDEX IF NOT EXISTS idx_fact_macro_effective
    ON fact_macro_indicator (indicator_code, effective_date);

-- 6. 回测实验元信息表
CREATE TABLE IF NOT EXISTS bt_run_meta (
    run_id         TEXT PRIMARY KEY,
    strategy_name  TEXT NOT NULL,
    config_hash    TEXT NOT NULL,
    start_date     TEXT NOT NULL,
    end_date       TEXT NOT NULL,
    rebalance_freq TEXT NOT NULL,
    fee_bps        REAL NOT NULL,
    created_at     TEXT NOT NULL
);

-- 7. 组合每日净值与权重快照表
CREATE TABLE IF NOT EXISTS bt_portfolio_daily (
    run_id       TEXT NOT NULL,
    trade_date   TEXT NOT NULL,
    nav          REAL NOT NULL,
    daily_return REAL,
    drawdown     REAL,
    turnover     REAL,
    tx_cost      REAL,
    regime_label TEXT,
    weights_json TEXT,
    PRIMARY KEY (run_id, trade_date),
    FOREIGN KEY (run_id) REFERENCES bt_run_meta(run_id)
);
