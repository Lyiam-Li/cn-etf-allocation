"""交互式 Streamlit 策略研究与归因看板（可选界面，运行前需安装 streamlit）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import streamlit as st
except ImportError as exc:
    raise SystemExit(
        "未检测到 streamlit。可通过 `pip install -e .[app]` 安装，或直接打开 outputs/m5_report/dashboard.html 离线查看。"
    ) from exc

import pandas as pd

from etf_alloc.analytics.attribution import (
    compute_capital_vs_risk_summary,
    compute_carino_return_attribution,
)
from etf_alloc.analytics.etf_quality import compute_etf_micro_quality
from etf_alloc.analytics.performance import format_metrics_table
from etf_alloc.backtest.engine import BacktestParams, run_backtest
from etf_alloc.config import load_config
from etf_alloc.data.loader import load_aligned_returns_wide, load_trade_calendar, run_sql_file
from etf_alloc.models.benchmarks import build_default_benchmarks
from etf_alloc.models.hrp import HRPAllocator
from etf_alloc.models.macro_bl import (
    BlackLittermanAllocator,
    MacroFIPlusConstrainedAllocator,
    MacroTiltedRPAllocator,
)
from etf_alloc.models.macro_signals import build_macro_signal_panel, load_premium_panel
from etf_alloc.models.mvo import MVOAllocator
from etf_alloc.models.risk_parity import RiskParityAllocator


st.set_page_config(page_title="中国大类资产与 ETF 多策略配置系统", layout="wide")
st.title("中国大类资产与 ETF 多策略配置及绩效归因系统")

with st.sidebar:
    st.header("回测参数设置")
    cfg_choice = st.selectbox(
        "配置文件",
        options=["configs/demo_offline.yaml", "configs/default.yaml"],
        index=0,
    )
    rebal_freq = st.selectbox("再平衡频率", options=["M", "Q", "NONE"], index=0)
    fee_bps = st.slider("单边交易成本 (bps)", min_value=0.0, max_value=20.0, value=5.0, step=1.0)
    band_pct = st.slider("缓冲带阈值 (%)", min_value=0.0, max_value=5.0, value=0.0, step=0.5)
    target_vol_pct = st.slider("固收+目标波动率 (%)", min_value=2.0, max_value=8.0, value=4.0, step=0.5)


@st.cache_data(show_spinner=False)
def _load_inputs(cfg_path: str):
    cfg = load_config(ROOT / cfg_path)
    ret_wide = load_aligned_returns_wide(cfg.db_path, cfg.queries_dir / "01_aligned_returns.sql")
    cal_df = load_trade_calendar(cfg.db_path)
    macro_pit = run_sql_file(cfg.db_path, cfg.queries_dir / "03_macro_pit_join.sql")
    prem_df = load_premium_panel(cfg.db_path)
    sig_panel = build_macro_signal_panel(macro_pit, premium_df=prem_df)
    etf_qa, _ = compute_etf_micro_quality(cfg.db_path, start_date=cfg.core_sample_start)
    return cfg, ret_wide, cal_df, sig_panel, etf_qa


cfg, ret_wide, cal_df, sig_panel, etf_qa = _load_inputs(cfg_choice)

params = BacktestParams(
    rebalance_freq=rebal_freq,
    fee_bps_one_way=fee_bps,
    no_trade_band=band_pct / 100.0,
    rf_annual=cfg.backtest.rf_annual,
)

strategies = [
    *build_default_benchmarks(cfg),
    MVOAllocator("MVO_MaxSharpe_LW_Reg", objective="max_sharpe", cov_method="ledoit_wolf", max_weight=0.35, turnover_penalty=0.5),
    RiskParityAllocator("RiskParity_ERC"),
    HRPAllocator("HRP_Ward"),
    MacroTiltedRPAllocator("Macro_Domain_RP"),
    BlackLittermanAllocator("Macro_Domain_BL"),
    MacroFIPlusConstrainedAllocator("Macro_FIPlus_Constrained", target_vol=target_vol_pct / 100.0),
]

results = [
    run_backtest(s, ret_wide, calendar_df=cal_df, params=params, start_date=cfg.backtest.oos_start_date, macro_panel=sig_panel)
    for s in strategies
]

perf_df = format_metrics_table(results)
nav_df = pd.DataFrame({
    r.strategy_name: r.daily_df.set_index("trade_date")["nav"]
    for r in results
})

tab1, tab2, tab3 = st.tabs(["净值与绩效对比", "收益与欧拉风险归因", "ETF 产品微观质量"])

with tab1:
    st.subheader("样本外核心绩效指标")
    st.dataframe(perf_df, use_container_width=True)
    st.subheader("累计净值曲线")
    st.line_chart(nav_df)

with tab2:
    attr_rows = []
    for r in results:
        s = compute_carino_return_attribution(r, ret_wide)
        attr_rows.append({"strategy": r.strategy_name, **(s * 100.0).round(2).to_dict()})
    st.subheader("Carino 多期收益归因（%）")
    st.dataframe(pd.DataFrame(attr_rows), use_container_width=True)

    asset_cls = {a.etf_code: a.asset_class for a in cfg.assets}
    _, cap_risk = compute_capital_vs_risk_summary(results, ret_wide, asset_cls)
    st.subheader("大类资金占比 vs 欧拉风险贡献 PRC（%）")
    st.dataframe(cap_risk, use_container_width=True)

with tab3:
    st.subheader("核心 ETF 流动性、折溢价与日/周频跟踪误差")
    st.dataframe(etf_qa, use_container_width=True)
