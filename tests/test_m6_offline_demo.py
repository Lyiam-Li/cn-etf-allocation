"""Milestone 6 离线演示库、一键演示管线、应用看板语法与开源发布物单元测试。"""

from __future__ import annotations

import py_compile
import sqlite3
from pathlib import Path

from etf_alloc.config import find_project_root, load_config
from etf_alloc.reporting.report_builder import generate_full_report


def test_offline_sample_db_exists_and_complete():
    root = find_project_root()
    sample_db = root / "data" / "sample" / "etf_sample.db"
    assert sample_db.exists(), "缺少离线演示数据库 data/sample/etf_sample.db"

    size_mb = sample_db.stat().st_size / (1024 * 1024)
    assert size_mb < 10.0, f"离线样本库体积过大: {size_mb:.2f} MB"

    with sqlite3.connect(str(sample_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM dim_asset WHERE is_core = 1").fetchone()[0] == 8
        assert conn.execute("SELECT COUNT(*) FROM fact_etf_daily").fetchone()[0] > 18000
        assert conn.execute("SELECT COUNT(*) FROM fact_macro_indicator").fetchone()[0] > 10000
        assert conn.execute(
            "SELECT COUNT(*) FROM fact_macro_indicator WHERE indicator_code = 'US_10Y_YIELD'"
        ).fetchone()[0] > 2000
        assert conn.execute("SELECT COUNT(*) FROM bt_portfolio_daily").fetchone()[0] == 0


def test_offline_demo_pipeline_runs_end_to_end(tmp_path: Path):
    root = find_project_root()
    cfg = load_config(root / "configs" / "demo_offline.yaml")
    paths = generate_full_report(cfg, output_dir=tmp_path / "demo_report", persist_to_db=False)

    assert paths["research_report_md"].exists()
    assert paths["dashboard_html"].exists()
    html_text = paths["dashboard_html"].read_text(encoding="utf-8")
    assert "HRP_Ward" in html_text
    assert "Macro_FIPlus_Constrained" in html_text
    assert paths["fig_nav_drawdown"].stat().st_size > 10_000
    assert paths["fig_etf_quality"].stat().st_size > 10_000


def test_streamlit_app_syntax_valid():
    root = find_project_root()
    app_path = root / "app" / "dashboard.py"
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)


def test_showcase_docs_and_assets_exist():
    root = find_project_root()
    for rel in [
        "README.md",
        "LICENSE",
        "requirements.txt",
        "configs/demo_offline.yaml",
        "docs/assets/01_nav_and_drawdown.png",
        "docs/assets/03_capital_vs_risk_contribution.png",
        "docs/assets/04_dynamic_weights_evolution.png",
        "docs/assets/06_etf_micro_quality.png",
    ]:
        p = root / rel
        assert p.exists(), f"缺少发布文件: {rel}"
        assert p.stat().st_size > 0
