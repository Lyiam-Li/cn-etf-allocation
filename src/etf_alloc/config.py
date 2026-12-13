"""YAML 配置加载与路径解析模块。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AssetConfig:
    etf_code: str
    etf_name: str
    asset_class: str
    sub_class: str
    benchmark_index_code: str
    benchmark_index_name: str
    inception_date: str
    mgmt_fee_bps: float = 0.0
    custody_fee_bps: float = 0.0
    is_core: int = 1


@dataclass(frozen=True)
class BacktestSettings:
    warmup_days: int = 252
    oos_start_date: str = "2018-08-31"
    rebalance_freq: str = "M"
    fee_bps_one_way: float = 5.0
    no_trade_band: float = 0.0
    execution_lag: int = 0
    rf_annual: float = 0.02
    output_dir: Path = Path("outputs")
    benchmarks: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelSettings:
    lookback_days: int = 252
    exclude_cash: tuple[str, ...] = ("511880",)
    mvo_max_weight: float = 0.40
    mvo_reg_max_weight: float = 0.35
    mvo_turnover_penalty: float = 0.5
    hrp_linkage: str = "ward"


@dataclass(frozen=True)
class MacroTAASettings:
    zscore_window_months: int = 36
    min_zscore_months: int = 12
    deadzone: float = 0.35
    rp_max_tilt: float = 0.20
    bl_delta: float = 2.5
    bl_tau: float = 0.05
    bl_view_scale: float = 0.015
    bl_confidence: float = 0.50
    premium_threshold: float = 0.05
    premium_max_haircut: float = 0.50
    fi_plus_target_vol: float = 0.04


@dataclass(frozen=True)
class ProjectConfig:
    root_dir: Path
    name: str
    db_path: Path
    raw_dir: Path
    schema_path: Path
    queries_dir: Path
    start_date: str
    core_sample_start: str
    end_date: str | None
    assets: list[AssetConfig] = field(default_factory=list)
    macro_lag_rules: dict[str, dict[str, Any]] = field(default_factory=dict)
    backtest: BacktestSettings = field(default_factory=BacktestSettings)
    models: ModelSettings = field(default_factory=ModelSettings)
    macro_taa: MacroTAASettings = field(default_factory=MacroTAASettings)


def _resolve_path(root_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (root_dir / p).resolve()


def find_project_root(start: Path | None = None) -> Path:
    """从给定路径向上查找包含 pyproject.toml 的项目根目录。"""
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    return cur


def load_config(config_path: str | Path = "configs/default.yaml") -> ProjectConfig:
    """读取并解析 YAML 配置文件。"""
    cfg_file = Path(config_path)
    if not cfg_file.is_absolute():
        root = find_project_root()
        cfg_file = (root / cfg_file).resolve()
    else:
        root = find_project_root(cfg_file.parent)

    with cfg_file.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    proj = raw["project"]
    assets = [AssetConfig(**item) for item in raw.get("assets", [])]
    bt_raw = raw.get("backtest", {})
    bt_settings = BacktestSettings(
        warmup_days=int(bt_raw.get("warmup_days", 252)),
        oos_start_date=str(bt_raw.get("oos_start_date", "2018-08-31")),
        rebalance_freq=str(bt_raw.get("rebalance_freq", "M")),
        fee_bps_one_way=float(bt_raw.get("fee_bps_one_way", 5.0)),
        no_trade_band=float(bt_raw.get("no_trade_band", 0.0)),
        execution_lag=int(bt_raw.get("execution_lag", 0)),
        rf_annual=float(bt_raw.get("rf_annual", 0.02)),
        output_dir=_resolve_path(root, str(bt_raw.get("output_dir", "outputs"))),
        benchmarks={
            str(k): {str(code): float(w) for code, w in v.items()}
            for k, v in bt_raw.get("benchmarks", {}).items()
        },
    )
    m_raw = raw.get("models", {})
    m_settings = ModelSettings(
        lookback_days=int(m_raw.get("lookback_days", 252)),
        exclude_cash=tuple(str(x) for x in m_raw.get("exclude_cash", ["511880"])),
        mvo_max_weight=float(m_raw.get("mvo_max_weight", 0.40)),
        mvo_reg_max_weight=float(m_raw.get("mvo_reg_max_weight", 0.35)),
        mvo_turnover_penalty=float(m_raw.get("mvo_turnover_penalty", 0.5)),
        hrp_linkage=str(m_raw.get("hrp_linkage", "ward")),
    )
    t_raw = raw.get("macro_taa", {})
    t_settings = MacroTAASettings(
        zscore_window_months=int(t_raw.get("zscore_window_months", 36)),
        min_zscore_months=int(t_raw.get("min_zscore_months", 12)),
        deadzone=float(t_raw.get("deadzone", 0.35)),
        rp_max_tilt=float(t_raw.get("rp_max_tilt", 0.20)),
        bl_delta=float(t_raw.get("bl_delta", 2.5)),
        bl_tau=float(t_raw.get("bl_tau", 0.05)),
        bl_view_scale=float(t_raw.get("bl_view_scale", 0.015)),
        bl_confidence=float(t_raw.get("bl_confidence", 0.50)),
        premium_threshold=float(t_raw.get("premium_threshold", 0.05)),
        premium_max_haircut=float(t_raw.get("premium_max_haircut", 0.50)),
        fi_plus_target_vol=float(t_raw.get("fi_plus_target_vol", 0.04)),
    )

    return ProjectConfig(
        root_dir=root,
        name=proj["name"],
        db_path=_resolve_path(root, proj["db_path"]),
        raw_dir=_resolve_path(root, proj["raw_dir"]),
        schema_path=_resolve_path(root, proj["schema_path"]),
        queries_dir=_resolve_path(root, proj["queries_dir"]),
        start_date=str(proj["start_date"]),
        core_sample_start=str(proj["core_sample_start"]),
        end_date=proj.get("end_date"),
        assets=assets,
        macro_lag_rules=raw.get("macro_lag_rules", {}),
        backtest=bt_settings,
        models=m_settings,
        macro_taa=t_settings,
    )
