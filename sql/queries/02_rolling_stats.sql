-- ============================================================================
-- 02_rolling_stats.sql
-- 功能：基于对齐后的日频收益率，使用 SQL 窗口帧计算各 ETF 的滚动 60 日与
--       252 日收益、年化波动率、夏普雏形以及历史累计最高净值与动态回撤。
-- 核心 SQL 技巧：
--   1. ROWS BETWEEN 59 PRECEDING AND CURRENT ROW（精确交易日个数窗口）
--   2. ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW 计算动态历史峰值
--   3. 方差恒等式 E[X^2] - (E[X])^2 结合样本修正因子 N/(N-1)
-- ============================================================================

WITH sample_bounds AS (
    SELECT
        COALESCE(MAX(a.inception_date), '2017-08-24') AS common_start_date,
        (SELECT MAX(trade_date) FROM fact_etf_daily) AS common_end_date
    FROM dim_asset a
    WHERE a.is_core = 1
),
calendar_grid AS (
    SELECT
        c.trade_date,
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
    SELECT
        g.trade_date,
        g.etf_code,
        g.etf_name,
        g.asset_class,
        f.adj_close,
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
filled AS (
    SELECT
        trade_date,
        etf_code,
        etf_name,
        asset_class,
        MAX(adj_close) OVER (PARTITION BY etf_code, fill_grp) AS adj_close
    FROM raw_joined
    WHERE fill_grp > 0
),
daily_ret AS (
    SELECT
        trade_date,
        etf_code,
        etf_name,
        asset_class,
        adj_close,
        (adj_close / LAG(adj_close, 1) OVER (
            PARTITION BY etf_code ORDER BY trade_date
        )) - 1.0 AS ret,
        -- 历史截至当日最高复权收盘价（用于实时计算水下回撤）
        MAX(adj_close) OVER (
            PARTITION BY etf_code
            ORDER BY trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS running_peak
    FROM filled
),
rolling_moments AS (
    SELECT
        trade_date,
        etf_code,
        etf_name,
        asset_class,
        adj_close,
        ret,
        (adj_close / running_peak) - 1.0 AS drawdown,
        -- 60 个交易日（约一季度）滚动窗口统计
        COUNT(ret) OVER w60 AS cnt_60d,
        AVG(ret) OVER w60 AS mean_60d,
        AVG(ret * ret) OVER w60 AS mean_sq_60d,
        (adj_close / LAG(adj_close, 60) OVER (
            PARTITION BY etf_code ORDER BY trade_date
        )) - 1.0 AS cum_ret_60d,
        -- 252 个交易日（约一年）滚动窗口统计
        COUNT(ret) OVER w252 AS cnt_252d,
        AVG(ret) OVER w252 AS mean_252d,
        AVG(ret * ret) OVER w252 AS mean_sq_252d,
        (adj_close / LAG(adj_close, 252) OVER (
            PARTITION BY etf_code ORDER BY trade_date
        )) - 1.0 AS cum_ret_252d
    FROM daily_ret
    WINDOW
        w60  AS (PARTITION BY etf_code ORDER BY trade_date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW),
        w252 AS (PARTITION BY etf_code ORDER BY trade_date ROWS BETWEEN 251 PRECEDING AND CURRENT ROW)
)
SELECT
    trade_date,
    etf_code,
    etf_name,
    asset_class,
    ROUND(adj_close, 4) AS adj_close,
    ROUND(ret, 6) AS daily_ret,
    ROUND(drawdown, 6) AS drawdown,
    ROUND(cum_ret_60d, 6) AS cum_ret_60d,
    CASE
        WHEN cnt_60d >= 60 THEN
            ROUND(
                SQRT(MAX(0.0, (mean_sq_60d - mean_60d * mean_60d) * (cnt_60d * 1.0 / (cnt_60d - 1))))
                * SQRT(252.0),
                6
            )
        ELSE NULL
    END AS ann_vol_60d,
    ROUND(cum_ret_252d, 6) AS cum_ret_252d,
    CASE
        WHEN cnt_252d >= 252 THEN
            ROUND(
                SQRT(MAX(0.0, (mean_sq_252d - mean_252d * mean_252d) * (cnt_252d * 1.0 / (cnt_252d - 1))))
                * SQRT(252.0),
                6
            )
        ELSE NULL
    END AS ann_vol_252d
FROM rolling_moments
ORDER BY trade_date, etf_code;
