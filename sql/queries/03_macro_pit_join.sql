-- ============================================================================
-- 03_macro_pit_join.sql
-- 功能：实现严格的 Point-in-Time（PIT）宏观数据 AS-OF JOIN，用于月末调仓决策。
-- 防前视偏差核心机制：
--   在任一调仓日 t，只允许检索满足 m.effective_date <= t 的最新宏观记录，
--   严禁直接按统计归属期 period_date 等值拼接，彻底杜绝未来函数。
-- ============================================================================

WITH rebalance_dates AS (
    -- 选取样本期内所有月末交易日作为潜在调仓时点
    SELECT trade_date
    FROM dim_trade_calendar
    WHERE is_open = 1
      AND is_month_end = 1
      AND trade_date >= '2017-08-24'
      AND trade_date <= (SELECT MAX(trade_date) FROM fact_etf_daily)
),
pit_ranked AS (
    -- 核心 AS-OF JOIN：对每个调仓日和每个宏观指标，按生效日降序编号
    SELECT
        r.trade_date,
        m.indicator_code,
        m.period_date,
        m.release_date,
        m.effective_date,
        m.value,
        CAST(julianday(r.trade_date) - julianday(m.period_date) AS INTEGER) AS info_lag_days,
        ROW_NUMBER() OVER (
            PARTITION BY r.trade_date, m.indicator_code
            ORDER BY m.effective_date DESC, m.period_date DESC
        ) AS rn
    FROM rebalance_dates r
    INNER JOIN fact_macro_indicator m
        ON m.effective_date <= r.trade_date
),
pit_latest AS (
    SELECT *
    FROM pit_ranked
    WHERE rn = 1
)
SELECT
    trade_date,
    MAX(CASE WHEN indicator_code = 'CN_10Y_YIELD'     THEN value END) AS cn_10y_yield,
    MAX(CASE WHEN indicator_code = 'CN_2Y_YIELD'      THEN value END) AS cn_2y_yield,
    MAX(CASE WHEN indicator_code = 'CN_10Y_2Y_SPREAD' THEN value END) AS term_spread_10y_2y,
    MAX(CASE WHEN indicator_code = 'US_10Y_YIELD'     THEN value END) AS us_10y_yield,
    MAX(CASE WHEN indicator_code = 'CN_PMI_MFG'      THEN value END) AS pmi_mfg,
    MAX(CASE WHEN indicator_code = 'CN_CPI_YOY'      THEN value END) AS cpi_yoy,
    MAX(CASE WHEN indicator_code = 'CN_M2_YOY'        THEN value END) AS m2_yoy,
    MAX(CASE WHEN indicator_code = 'CN_M1_YOY'        THEN value END) AS m1_yoy,
    MAX(CASE WHEN indicator_code = 'CN_M1_M2_SCISSOR' THEN value END) AS m1_m2_scissor,
    -- 审计列：检验调仓日与所使用月度 PMI 统计期之间的真实物理滞后天数（应始终 > 0）
    MAX(CASE WHEN indicator_code = 'CN_PMI_MFG'      THEN period_date END) AS pmi_period_date,
    MAX(CASE WHEN indicator_code = 'CN_PMI_MFG'      THEN effective_date END) AS pmi_effective_date,
    MAX(CASE WHEN indicator_code = 'CN_PMI_MFG'      THEN info_lag_days END) AS pmi_lag_days
FROM pit_latest
GROUP BY trade_date
ORDER BY trade_date;
