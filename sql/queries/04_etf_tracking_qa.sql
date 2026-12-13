-- ============================================================================
-- 04_etf_tracking_qa.sql
-- 功能：ETF 产品微观质量诊断（面向指数研发与 ETF 产品开发岗核心指标）
-- 输出指标：
--   1. 日均成交额（流动性画像）
--   2. 二级市场折溢价率均值与极端分位（基于不复权收盘价 vs 单位净值）
--   3. 相对跟踪基准指数的日度跟踪偏离度（TD）与年化跟踪误差（TE）
-- ============================================================================

WITH etf_with_ret AS (
    SELECT
        f.trade_date,
        f.etf_code,
        a.etf_name,
        a.asset_class,
        a.benchmark_index_code,
        a.benchmark_index_name,
        f.amount,
        f.premium_rate,
        -- 使用不复权单位净值与累计净值/后复权价计算日度收益
        (f.adj_close / LAG(f.adj_close, 1) OVER (
            PARTITION BY f.etf_code ORDER BY f.trade_date
        )) - 1.0 AS etf_price_ret,
        CASE
            WHEN f.acc_nav > 0 AND LAG(f.acc_nav, 1) OVER (
                PARTITION BY f.etf_code ORDER BY f.trade_date
            ) > 0
            THEN (f.acc_nav / LAG(f.acc_nav, 1) OVER (
                PARTITION BY f.etf_code ORDER BY f.trade_date
            )) - 1.0
            ELSE NULL
        END AS etf_nav_ret
    FROM fact_etf_daily f
    INNER JOIN dim_asset a
        ON f.etf_code = a.etf_code
    WHERE a.is_core = 1
      AND f.trade_date >= '2017-08-24'
),
idx_with_ret AS (
    SELECT
        trade_date,
        index_code,
        (close / LAG(close, 1) OVER (
            PARTITION BY index_code ORDER BY trade_date
        )) - 1.0 AS idx_ret
    FROM fact_index_daily
),
joined_td AS (
    SELECT
        e.*,
        i.idx_ret,
        -- 使用复权收盘价全收益率与基准指数收益率之差衡量可交易跟踪偏离度（TD）
        e.etf_price_ret - i.idx_ret AS daily_td,
        e.etf_nav_ret - i.idx_ret AS nav_daily_td
    FROM etf_with_ret e
    LEFT JOIN idx_with_ret i
        ON e.trade_date = i.trade_date
       AND e.benchmark_index_code = i.index_code
)
SELECT
    etf_code,
    etf_name,
    asset_class,
    benchmark_index_code,
    benchmark_index_name,
    COUNT(*) AS obs_days,
    ROUND(AVG(amount) / 1e8, 3) AS avg_daily_amount_yi,
    COUNT(premium_rate) AS nav_obs_days,
    ROUND(AVG(premium_rate) * 100.0, 4) AS mean_premium_pct,
    ROUND(MAX(premium_rate) * 100.0, 4) AS max_premium_pct,
    ROUND(MIN(premium_rate) * 100.0, 4) AS min_premium_pct,
    COUNT(daily_td) AS td_obs_days,
    -- 年化跟踪偏离度（bps，若基准为价格指数则会包含成分股股息正偏离）
    ROUND(AVG(daily_td) * 252.0 * 10000.0, 2) AS ann_td_bps,
    -- 年化跟踪误差 TE = STD(daily_td) * sqrt(252)（%）
    CASE
        WHEN COUNT(daily_td) >= 30 THEN
            ROUND(
                SQRT(MAX(0.0,
                    (AVG(daily_td * daily_td) - AVG(daily_td) * AVG(daily_td))
                    * (COUNT(daily_td) * 1.0 / (COUNT(daily_td) - 1))
                )) * SQRT(252.0) * 100.0,
                4
            )
        ELSE NULL
    END AS ann_te_pct
FROM joined_td
GROUP BY etf_code, etf_name, asset_class, benchmark_index_code, benchmark_index_name
ORDER BY asset_class, etf_code;
