-- ============================================================================
-- 01_aligned_returns.sql
-- 功能：基于 A 股交易日历对齐全部核心 ETF，执行无前视偏差的前向填充（LOCF），
--       并计算日频简单收益率（Simple Return）与对数收益率（Log Return）。
-- 核心 SQL 技巧：
--   1. CROSS JOIN 构建 (交易日 × 核心资产) 完整面板骨架
--   2. COUNT() OVER (...) 分组编号 + MAX() OVER (...) 实现 SQLite 原生前向填充
--   3. LAG() OVER (...) 计算相邻交易日复权价之比
-- ============================================================================

WITH sample_bounds AS (
    -- 取所有核心 ETF 共同起始日（默认 2017-08-24，即 511260 上市日）至库内最新交易日
    SELECT
        COALESCE(MAX(a.inception_date), '2017-08-24') AS common_start_date,
        (SELECT MAX(trade_date) FROM fact_etf_daily) AS common_end_date
    FROM dim_asset a
    WHERE a.is_core = 1
),
calendar_grid AS (
    -- 步骤 1：构造 交易日 × 核心资产 笛卡尔积网格，避免个别标的停牌导致日期缺失
    SELECT
        c.trade_date,
        c.is_week_end,
        c.is_month_end,
        c.is_quarter_end,
        a.etf_code,
        a.etf_name,
        a.asset_class
    FROM dim_trade_calendar c
    CROSS JOIN dim_asset a
    CROSS JOIN sample_bounds b
    WHERE a.is_core = 1
      AND c.is_open = 1
      AND c.trade_date >= b.common_start_date
      AND c.trade_date <= b.common_end_date
),
raw_joined AS (
    -- 步骤 2：左连接日频事实表，并利用窗口累计非空计数生成“前向填充组号”
    -- 金融逻辑：仅向右延续最近一个已发生交易日的收盘价，严禁使用未来价格回填
    SELECT
        g.trade_date,
        g.is_week_end,
        g.is_month_end,
        g.is_quarter_end,
        g.etf_code,
        g.etf_name,
        g.asset_class,
        f.close,
        f.adj_close,
        f.unit_nav,
        f.amount,
        f.premium_rate,
        CASE WHEN f.adj_close IS NULL THEN 1 ELSE 0 END AS is_missing_raw,
        COUNT(f.adj_close) OVER (
            PARTITION BY g.etf_code
            ORDER BY g.trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS fill_grp
    FROM calendar_grid g
    LEFT JOIN fact_etf_daily f
        ON g.trade_date = f.trade_date
       AND g.etf_code = f.etf_code
),
forward_filled AS (
    -- 步骤 3：在每个 (etf_code, fill_grp) 内取该组唯一非空的 adj_close（即上一个有效交易日价格）
    SELECT
        trade_date,
        is_week_end,
        is_month_end,
        is_quarter_end,
        etf_code,
        etf_name,
        asset_class,
        close,
        MAX(adj_close) OVER (
            PARTITION BY etf_code, fill_grp
        ) AS filled_adj_close,
        MAX(unit_nav) OVER (
            PARTITION BY etf_code, fill_grp
        ) AS filled_unit_nav,
        COALESCE(amount, 0.0) AS amount,
        premium_rate,
        is_missing_raw
    FROM raw_joined
    WHERE fill_grp > 0
),
with_prev_price AS (
    -- 步骤 4：使用 LAG 取前一交易日后复权价格
    SELECT
        *,
        LAG(filled_adj_close, 1) OVER (
            PARTITION BY etf_code
            ORDER BY trade_date
        ) AS prev_adj_close
    FROM forward_filled
)
SELECT
    trade_date,
    is_week_end,
    is_month_end,
    is_quarter_end,
    etf_code,
    etf_name,
    asset_class,
    close,
    filled_adj_close AS adj_close,
    filled_unit_nav AS unit_nav,
    amount,
    premium_rate,
    is_missing_raw,
    -- 简单收益率：组合横截面加权唯一正确的口径
    CASE
        WHEN prev_adj_close > 0 THEN (filled_adj_close / prev_adj_close) - 1.0
        ELSE NULL
    END AS simple_ret,
    -- 对数收益率：满足时间序列直接相加，用于连续复利与分布统计
    CASE
        WHEN prev_adj_close > 0 AND filled_adj_close > 0
        THEN LN(filled_adj_close / prev_adj_close)
        ELSE NULL
    END AS log_ret
FROM with_prev_price
ORDER BY trade_date, etf_code;
