"""零外部依赖的本地交互式 HTML 投研看板生成器（可直接浏览器离线打开）。"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd


def _df_to_html_table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, classes="data-table", na_rep="-")


def build_html_dashboard(
    report_dir: Path,
    sample_start: str,
    sample_end: str,
    n_oos: int,
    gen_date: str,
    perf_df: pd.DataFrame,
    annual_df: pd.DataFrame,
    ret_attr_pct_df: pd.DataFrame,
    cap_risk_df: pd.DataFrame,
    ic_df: pd.DataFrame,
    etf_qa_df: pd.DataFrame,
) -> Path:
    """生成带选项卡导航、关键指标卡片、图表与数据表的离线单文件 HTML 看板。"""
    hrp_row = perf_df[perf_df["strategy"] == "HRP_Ward"].iloc[0]
    fi_row = perf_df[perf_df["strategy"] == "Macro_FIPlus_Constrained"].iloc[0]
    bl_row = perf_df[perf_df["strategy"] == "Macro_Domain_BL"].iloc[0]
    bm6040 = perf_df[perf_df["strategy"] == "Classic_60_40"].iloc[0]

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>中国大类资产与 ETF 多策略配置投研看板</title>
<style>
  :root {{
    --bg: #f4f6f9;
    --card: #ffffff;
    --ink: #1e293b;
    --muted: #64748b;
    --accent: #1d4ed8;
    --border: #e2e8f0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
  }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #fff;
    padding: 24px 32px;
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header p {{ margin: 0; font-size: 13px; color: #cbd5e1; }}
  .container {{ max-width: 1280px; margin: 20px auto; padding: 0 20px 40px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; color: var(--accent); }}
  .kpi .sub {{ font-size: 12px; color: #475569; margin-top: 4px; }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
  }}
  .tab-btn {{
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--ink);
    padding: 9px 16px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
  }}
  .tab-btn.active {{
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }}
  .panel {{
    display: none;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 22px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
  }}
  .panel.active {{ display: block; }}
  h2 {{ margin: 0 0 14px 0; font-size: 18px; border-left: 4px solid var(--accent); padding-left: 10px; }}
  h3 {{ margin: 22px 0 10px 0; font-size: 15px; color: #334155; }}
  .table-wrap {{ overflow-x: auto; margin-bottom: 18px; }}
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    white-space: nowrap;
  }}
  .data-table th, .data-table td {{
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }}
  .data-table th {{
    background: #f8fafc;
    color: #334155;
    font-weight: 600;
    position: sticky;
    top: 0;
  }}
  .data-table td:first-child, .data-table th:first-child {{ text-align: left; font-weight: 600; }}
  .data-table tr:hover {{ background: #f1f5f9; }}
  .fig-box {{ margin: 14px 0 22px; text-align: center; }}
  .fig-box img {{ max-width: 100%; border-radius: 8px; border: 1px solid var(--border); }}
  .note {{ font-size: 13px; color: var(--muted); margin-bottom: 12px; }}
</style>
</head>
<body>
<header>
  <h1>中国大类资产与 ETF 多策略配置及绩效归因看板</h1>
  <p>作者：{html.escape("李尧")} ｜ 生成日期：{html.escape(gen_date)} ｜ 样本外区间：{html.escape(sample_start)} 至 {html.escape(sample_end)}（{n_oos} 个交易日，月度再平衡，单边 5 bps）</p>
</header>

<div class="container">
  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">层次风险平价 (HRP_Ward)</div>
      <div class="val">Sharpe {hrp_row['sharpe']:.3f}</div>
      <div class="sub">年化 {hrp_row['cagr_pct']:.2f}% ｜ 波动 {hrp_row['ann_vol_pct']:.2f}% ｜ 回撤 {hrp_row['max_dd_pct']:.2f}%</div>
    </div>
    <div class="kpi">
      <div class="label">机构约束固收+ (TAA)</div>
      <div class="val">Sharpe {fi_row['sharpe']:.3f}</div>
      <div class="sub">年化 {fi_row['cagr_pct']:.2f}% ｜ 波动 {fi_row['ann_vol_pct']:.2f}% ｜ 月胜率 {fi_row['m_win_pct']:.0f}%</div>
    </div>
    <div class="kpi">
      <div class="label">分域 Black-Litterman</div>
      <div class="val">年化 {bl_row['cagr_pct']:.2f}%</div>
      <div class="sub">Sharpe {bl_row['sharpe']:.3f} ｜ 回撤 {bl_row['max_dd_pct']:.2f}% ｜ 换手 {bl_row['ann_to_1w_pct']:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="label">传统境内 60/40 对照</div>
      <div class="val">Sharpe {bm6040['sharpe']:.3f}</div>
      <div class="sub">年化 {bm6040['cagr_pct']:.2f}% ｜ 波动 {bm6040['ann_vol_pct']:.2f}% ｜ 回撤 {bm6040['max_dd_pct']:.2f}%</div>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="openTab('tab1', this)">1. 净值表现与年度热力图</button>
    <button class="tab-btn" onclick="openTab('tab2', this)">2. 收益归因与欧拉风险分解</button>
    <button class="tab-btn" onclick="openTab('tab3', this)">3. 分域宏观 Rank IC 体检</button>
    <button class="tab-btn" onclick="openTab('tab4', this)">4. ETF 产品微观质量诊断</button>
  </div>

  <section id="tab1" class="panel active">
    <h2>全策略样本外核心绩效对比</h2>
    <div class="table-wrap">{_df_to_html_table(perf_df)}</div>
    <div class="fig-box"><img src="figures/01_nav_and_drawdown.png" alt="净值与回撤"></div>
    <h3>分自然年度收益率矩阵（%）</h3>
    <div class="table-wrap">{_df_to_html_table(annual_df)}</div>
    <div class="fig-box"><img src="figures/02_annual_returns_heatmap.png" alt="分年度热力图"></div>
  </section>

  <section id="tab2" class="panel">
    <h2>Carino 链接收益归因与欧拉风险贡献分解</h2>
    <p class="note">注：Carino 链接法将各资产日度贡献按复利缩放，所有资产加总与交易成本拖累严格等于样本外总收益。</p>
    <h3>Carino 累计收益贡献拆解（%）</h3>
    <div class="table-wrap">{_df_to_html_table(ret_attr_pct_df)}</div>
    <div class="fig-box"><img src="figures/05_return_attribution.png" alt="收益归因图"></div>
    <h3>大类资金占比 vs 欧拉百分比风险贡献 PRC（%）</h3>
    <div class="table-wrap">{_df_to_html_table(cap_risk_df)}</div>
    <div class="fig-box"><img src="figures/03_capital_vs_risk_contribution.png" alt="资金占比与风险贡献"></div>
    <h3>动态持仓权重演变</h3>
    <div class="fig-box"><img src="figures/04_dynamic_weights_evolution.png" alt="动态持仓演变"></div>
  </section>

  <section id="tab3" class="panel">
    <h2>分域 Point-in-Time 宏观信号有效性检验</h2>
    <p class="note">注：全部宏观指标均严格遵循官方发布日滞后映射（effective_date &lt;= 调仓日），绝无前视偏差。</p>
    <div class="table-wrap">{_df_to_html_table(ic_df)}</div>
  </section>

  <section id="tab4" class="panel">
    <h2>ETF 产品微观质量诊断（流动性、折溢价与日/周频跟踪误差）</h2>
    <p class="note">注：Amihud 非流动性采用中位数口径以消除上市初期微成交额极端干扰；周频口径可有效抹平跨境 QDII 跨夜时差。</p>
    <div class="table-wrap">{_df_to_html_table(etf_qa_df)}</div>
    <div class="fig-box"><img src="figures/06_etf_micro_quality.png" alt="ETF 微观质量"></div>
  </section>
</div>

<script>
function openTab(tabId, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""
    out_path = report_dir / "dashboard.html"
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
