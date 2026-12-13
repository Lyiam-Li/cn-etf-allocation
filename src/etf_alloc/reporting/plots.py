"""统一机构风格可视化图表封装（累计净值、热力图、风险分解、仓位演变、收益归因与 ETF 画像）。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if TYPE_CHECKING:
    from etf_alloc.backtest.engine import BacktestResult


def _configure_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#FAFAFA"
    plt.rcParams["axes.edgecolor"] = "#CCCCCC"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.35
    plt.rcParams["grid.linestyle"] = "--"


_STRAT_LABELS = {
    "EW_8Assets": "8资产等权 (EW)",
    "Classic_60_40": "境内经典 60/40",
    "Plain_FIPlus_80_20": "朴素固收+ 80/20",
    "FixedIncomePlus_80_20": "红利黄金固收+ 80/20",
    "MVO_MaxSharpe_LW_Reg": "正则化 MVO",
    "RiskParity_ERC": "7资产风险平价 (RP)",
    "HRP_Ward": "层次风险平价 (HRP)",
    "Macro_Domain_RP": "分域宏观风险预算",
    "Macro_Domain_BL": "分域 Black-Litterman",
    "Macro_FIPlus_Constrained": "机构约束固收+ (TAA)",
}

_PALETTE = {
    "Classic_60_40": "#95A5A6",
    "Plain_FIPlus_80_20": "#7F8C8D",
    "EW_8Assets": "#3498DB",
    "MVO_MaxSharpe_LW_Reg": "#E67E22",
    "RiskParity_ERC": "#2ECC71",
    "HRP_Ward": "#16A085",
    "Macro_Domain_RP": "#2980B9",
    "Macro_Domain_BL": "#8E44AD",
    "Macro_FIPlus_Constrained": "#C0392B",
}


def plot_nav_and_drawdown(
    results: list[BacktestResult],
    out_path: Path,
    highlight_names: tuple[str, ...] = (
        "Classic_60_40",
        "Plain_FIPlus_80_20",
        "EW_8Assets",
        "RiskParity_ERC",
        "HRP_Ward",
        "Macro_Domain_BL",
        "Macro_FIPlus_Constrained",
    ),
) -> Path:
    """绘制累计净值与水下动态回撤双联图，并标注重要市场冲击窗口。"""
    _configure_style()
    selected = [r for r in results if r.strategy_name in highlight_names]
    if not selected:
        selected = results

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    stress_windows = [
        ("2020-01-20", "2020-03-31", "2020 疫情冲击"),
        ("2022-01-04", "2022-10-31", "2022 全球紧缩"),
        ("2024-09-23", "2024-10-15", "2024.924 反转"),
    ]

    for r in selected:
        dt_idx = pd.to_datetime(r.daily_df["trade_date"])
        color = _PALETTE.get(r.strategy_name, None)
        lw = 2.3 if r.strategy_name in {"Macro_FIPlus_Constrained", "RiskParity_ERC", "HRP_Ward", "Macro_Domain_BL"} else 1.5
        ls = "--" if r.strategy_name in {"Classic_60_40", "Plain_FIPlus_80_20"} else "-"
        label = _STRAT_LABELS.get(r.strategy_name, r.strategy_name)
        ax1.plot(dt_idx, r.daily_df["nav"], label=label, color=color, linewidth=lw, linestyle=ls)
        ax2.plot(dt_idx, r.daily_df["drawdown"] * 100.0, label=label, color=color, linewidth=lw * 0.85, linestyle=ls)

    for d0, d1, txt in stress_windows:
        t0, t1 = pd.Timestamp(d0), pd.Timestamp(d1)
        ax1.axvspan(t0, t1, color="#E74C3C", alpha=0.07)
        ax2.axvspan(t0, t1, color="#E74C3C", alpha=0.07)
        ax1.text(t0, ax1.get_ylim()[1] * 0.96, txt, fontsize=8.5, color="#922B21", va="top")

    ax1.set_title("中国大类资产 ETF 多策略样本外累计净值与动态回撤（2018-08-31 至 2026-12-09）", fontsize=13, fontweight="bold", pad=10)
    ax1.set_ylabel("组合净值（初始 = 1.00）", fontsize=10.5)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.8, frameon=True, facecolor="white")

    ax2.set_ylabel("动态回撤 (%)", fontsize=10.5)
    ax2.set_xlabel("交易日期", fontsize=10.5)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_annual_returns_heatmap(annual_df: pd.DataFrame, out_path: Path) -> Path:
    """绘制各策略分自然年度收益率热力图。"""
    _configure_style()
    df = annual_df.copy()
    df["label"] = df["strategy"].map(lambda s: _STRAT_LABELS.get(s, s))
    mat = df.set_index("label").drop(columns=["strategy"])

    fig, ax = plt.subplots(figsize=(11, max(4.8, len(mat) * 0.55)))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".2f",
        center=0.0,
        cmap="RdYlGn",
        linewidths=0.6,
        cbar_kws={"label": "年度收益率 (%)"},
        ax=ax,
    )
    ax.set_title("各策略分自然年度收益率矩阵（%，2018 年起至 2026-12-09）", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("年份", fontsize=10.5)
    ax.set_ylabel("")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_capital_vs_risk_contribution(cap_risk_df: pd.DataFrame, out_path: Path) -> Path:
    """并排对比核心策略的“大类资金权重占比”与“欧拉风险贡献占比 (PRC)”。"""
    _configure_style()
    order = ["Classic_60_40", "EW_8Assets", "RiskParity_ERC", "HRP_Ward", "Macro_FIPlus_Constrained"]
    sub = cap_risk_df[cap_risk_df["strategy"].isin(order)].copy()
    sub["ord"] = sub["strategy"].map({s: i for i, s in enumerate(order)})
    sub = sub.sort_values("ord").reset_index(drop=True)

    labels = [_STRAT_LABELS.get(s, s) for s in sub["strategy"]]
    x = np.arange(len(sub))
    width = 0.36

    buckets = [
        ("Equity", "权益 (A股+跨境)", "#E74C3C"),
        ("Bond", "十年国债", "#2980B9"),
        ("Commodity", "黄金", "#F1C40F"),
        ("Cash", "货币现金", "#95A5A6"),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    bottom_cap = np.zeros(len(sub))
    bottom_risk = np.zeros(len(sub))

    for key, cn_name, color in buckets:
        cap_vals = sub[f"{key}_Cap%"].to_numpy(dtype=float)
        risk_vals = sub[f"{key}_Risk%"].to_numpy(dtype=float)
        ax.bar(x - width / 2 - 0.02, cap_vals, width, bottom=bottom_cap, color=color, alpha=0.88, label=cn_name)
        ax.bar(x + width / 2 + 0.02, risk_vals, width, bottom=bottom_risk, color=color, alpha=0.52, hatch="//", edgecolor="#333333", linewidth=0.4)
        bottom_cap += cap_vals
        bottom_risk += risk_vals

    for i in range(len(sub)):
        ax.text(x[i] - width / 2 - 0.02, 101.5, "资金占比", ha="center", va="bottom", fontsize=8.2, color="#333333")
        ax.text(x[i] + width / 2 + 0.02, 101.5, "风险占比", ha="center", va="bottom", fontsize=8.2, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("占比 (%)", fontsize=10.5)
    ax.set_title("欧拉风险分解：大类资金权重占比（左实心）vs 风险贡献 PRC 占比（右斜线）", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="upper right", ncol=4, fontsize=9, frameon=True, facecolor="white")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_dynamic_weights_evolution(
    res_fi_plus: BacktestResult,
    res_bl: BacktestResult,
    asset_name_map: dict[str, str],
    out_path: Path,
) -> Path:
    """绘制 M4 机构约束固收+与 Black-Litterman 的月度持仓权重演变堆叠图。"""
    _configure_style()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True)
    order_codes = ["511260", "511880", "518880", "510880", "510300", "510500", "159920", "513100"]
    colors = ["#2471A3", "#85929E", "#F4D03F", "#E67E22", "#E74C3C", "#EC7063", "#AF7AC5", "#7D3C98"]

    panels = [
        (axes[0], res_fi_plus, "机构约束固收+ (Macro_FIPlus_Constrained)：合同底仓与波动率现金刹车动态演进"),
        (axes[1], res_bl, "分域 Black-Litterman (Macro_Domain_BL)：先验风险平价锚与宏观观点动态偏离"),
    ]

    for ax, res, title in panels:
        w_m = res.weights_df.resample("ME").last() * 100.0
        cols = [c for c in order_codes if c in w_m.columns]
        y_stack = [w_m[c].to_numpy(dtype=float) for c in cols]
        lbls = [f"{c} {asset_name_map.get(c, c)[:6]}" for c in cols]
        ax.stackplot(w_m.index, y_stack, labels=lbls, colors=colors[: len(cols)], alpha=0.88)
        ax.set_ylim(0, 100)
        ax.set_ylabel("权重 (%)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        if ax is axes[0]:
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.2, frameon=True)

    axes[1].set_xlabel("调仓月份", fontsize=10.5)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_return_attribution(ret_attr_df: pd.DataFrame, out_path: Path) -> Path:
    """绘制各策略 Carino 多期累计收益贡献横向堆叠对比图。"""
    _configure_style()
    df = ret_attr_df.copy()
    df["label"] = df["strategy"].map(lambda s: _STRAT_LABELS.get(s, s))

    asset_cols = [c for c in df.columns if c not in {"strategy", "label", "tx_cost_drag", "oos_total_return"}]
    colors = ["#7D3C98", "#E74C3C", "#EC7063", "#E67E22", "#2471A3", "#85929E", "#5B2C6F", "#F4D03F"]

    fig, ax = plt.subplots(figsize=(11.5, max(5.0, len(df) * 0.55)))
    y = np.arange(len(df))
    pos_left = np.zeros(len(df))
    neg_left = np.zeros(len(df))

    for idx, col in enumerate(asset_cols):
        vals = df[col].to_numpy(dtype=float) * 100.0
        pos_vals = np.maximum(vals, 0.0)
        neg_vals = np.minimum(vals, 0.0)
        c = colors[idx % len(colors)]
        ax.barh(y, pos_vals, left=pos_left, color=c, alpha=0.88, label=col)
        ax.barh(y, neg_vals, left=neg_left, color=c, alpha=0.88)
        pos_left += pos_vals
        neg_left += neg_vals

    tot_vals = df["oos_total_return"].to_numpy(dtype=float) * 100.0
    ax.scatter(tot_vals, y, color="#111111", zorder=5, s=36, label="实际总收益 (%)")
    for i, tv in enumerate(tot_vals):
        ax.text(max(pos_left[i], tv) + 1.2, y[i], f"{tv:.1f}%", va="center", fontsize=8.8, fontweight="bold")

    ax.axvline(0.0, color="#444444", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Carino 链接累计收益贡献 (%)", fontsize=10.5)
    ax.set_title("各策略 Carino 多期收益归因拆解（各资产贡献 + 费率拖累 = 样本外总收益）", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlim(min(neg_left.min() - 4, -5), max(pos_left.max(), tot_vals.max()) + 12)
    ax.legend(loc="lower right", ncol=3, fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_etf_micro_quality(
    etf_qa_df: pd.DataFrame,
    prem_long_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """绘制 ETF 产品微观质量双联图（左：折溢价分布箱线图；右：日均成交额 vs 周频跟踪误差）。"""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))

    codes = etf_qa_df["etf_code"].tolist()
    box_data = [
        prem_long_df.loc[prem_long_df["etf_code"] == c, "premium_pct"].to_numpy(dtype=float)
        for c in codes
    ]
    bp = ax1.boxplot(
        box_data,
        tick_labels=codes,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#C0392B", "linewidth": 1.8},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#AED6F1")
        patch.set_alpha(0.85)
    ax1.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9)
    ax1.axhline(5.0, color="#E74C3C", linestyle=":", linewidth=1.0, label="+5% 高溢价刹车线")
    ax1.set_title("场内 ETF 二级市场折溢价率分布（去极值箱线）", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("折溢价率 (%)", fontsize=10)
    ax1.tick_params(axis="x", rotation=30)
    ax1.legend(loc="upper left", fontsize=8.8)

    sub = etf_qa_df.dropna(subset=["weekly_te_pct"]).copy()
    x_amt = sub["avg_amount_yi"].to_numpy(dtype=float)
    y_te = sub["weekly_te_pct"].to_numpy(dtype=float)
    sizes = np.clip(sub["amihud_bps_per_yi"].fillna(5.0).to_numpy(dtype=float) * 12.0, 60, 460)

    ax2.scatter(x_amt, y_te, s=sizes, color="#2E86C1", alpha=0.75, edgecolors="#1B4F72", linewidth=1.2)
    for _, r in sub.iterrows():
        ax2.annotate(
            f"{r['etf_code']} {str(r['etf_name'])[:4]}",
            (float(r["avg_amount_yi"]), float(r["weekly_te_pct"])),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax2.set_xscale("log")
    ax2.set_xlabel("日均成交额（亿元，对数刻度）", fontsize=10)
    ax2.set_ylabel("周频年化跟踪误差 (%)", fontsize=10)
    ax2.set_title("ETF 流动性 vs 周频跟踪误差（气泡大小 = Amihud 非流动性）", fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
