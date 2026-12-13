# 中国大类资产与 ETF 多策略配置及绩效归因系统 (`cn-etf-allocation`)

面向中国公募 FOF、银行理财子多资产/固收+及指数/ETF 产品投研场景构建的开源大类资产配置与归因研究系统。项目以真实可交易的 8 只场内头部 ETF 为底层标的，打通 **SQLite + SQL 窗口函数投研数据底座 → 含真实交易摩擦的再平衡回测引擎 → 手写经典与分域宏观优化求解器 → Carino/Euler 归因与 ETF 微观质量画像 → 离线 HTML 交互看板与图文研报导出** 全链路。

## 核心亮点

- **防前视偏差的 SQLite 数据中台**：内置交易日历对齐、两步窗口函数前向填充、拆份/分红/货币 ETF 收益重建，以及三日期架构（统计期 / 公布日 / 生效交易日）的 Point-in-Time AS-OF JOIN。
- **手写核心量化模型（无黑箱）**：从零实现均值-方差（Ledoit-Wolf 收缩 + 换手惩罚）、凸优化等风险贡献（相关性空间预处理消解数量级病态）、层次风险平价（HRP）、分域 Black-Litterman 贝叶斯观点融合及「固收+」合同硬约束投影。
- **买方批判性实验设计**：专设 `Plain_FIPlus_80_20`（朴素固收+对照）剥离 8 年单边债牛与事后选品顺风；对 PIT 宏观信号先做 Rank IC 体检再温和倾斜；对跨境 QDII 内置 5% 高溢价风控刹车与 4% 目标波动率现金缓冲。
- **零门槛离线复现**：仓库自带压缩后的离线样本库 [`data/sample/etf_sample.db`](data/sample/etf_sample.db)，克隆项目后**无需联网**即可 10 秒跑完全策略、归因图表与离线 HTML 看板。

## 系统架构

```mermaid
flowchart LR
    A["AKShare 公开行情/净值/宏观"] --> B["SQLite 7表投研库 + CSV缓存"]
    B --> C["SQL 窗口函数: 日历对齐 / 滚动波动 / PIT AS-OF JOIN"]
    C --> D["组合优化层: MVO / Risk Parity / HRP / 分域BL / 固收+约束"]
    D --> E["再平衡回测引擎: 仓位漂移 / 单边5bps / 缓冲带 / 执行滞后"]
    E --> F["绩效与归因: Carino链接 / Euler风险分解 / ETF日周频TE与Amihud"]
    F --> G["输出: Markdown研报 / 6张图表 / 离线HTML看板 / Streamlit应用"]
```

## 10 秒快速体验（零联网离线模式）

```bash
# 1. 克隆仓库并安装依赖
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 2. 一键运行离线完整演示（SQL 校验 + 10 策略回测 + 归因 + 6 张图表 + HTML 看板）
etf-alloc demo --config configs/demo_offline.yaml
# 若未全局安装 CLI，也可直接执行：
# PYTHONPATH=src python -m etf_alloc.cli demo --config configs/demo_offline.yaml
```

运行完成后，直接用浏览器打开 `outputs/demo/m5_report/dashboard.html` 或阅读 `outputs/demo/m5_report/research_report.md`。

### 完整实盘数据更新与进阶命令

```bash
# 更新实时 AKShare 数据到本地库（支持 --use-cache 复用本地原始 CSV）
etf-alloc fetch --config configs/default.yaml

# 分别运行各阶段实验与 SQL 核验
etf-alloc check-sql --config configs/default.yaml
etf-alloc backtest-benchmarks --config configs/default.yaml
etf-alloc backtest-models --config configs/default.yaml
etf-alloc backtest-macro --config configs/default.yaml
etf-alloc report --config configs/default.yaml

# 启动可选交互式 Streamlit 看板（需 pip install -e .[app]）
streamlit run app/dashboard.py
```

## 核心资产池（8 只长周期高流动性 ETF）

| 大类资产 | 细分定位 | ETF 代码 | ETF 名称 | 上市日期 | 跟踪基准 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A 股权益 | 大盘核心 | `510300` | 华泰柏瑞沪深300ETF | 2012-05-28 | 沪深300 (`000300`) |
| A 股权益 | 中小盘成长 | `510500` | 南方中证500ETF | 2013-03-15 | 中证500 (`000905`) |
| A 股权益 | 红利低波 | `510880` | 华泰柏瑞上证红利ETF | 2007-01-18 | 上证红利 (`000015`) |
| 跨境权益 | 港股宽基 | `159920` | 华夏恒生ETF | 2012-10-22 | 恒生指数 (`HSI`) |
| 跨境权益 | 美股科技 | `513100` | 国泰纳斯达克100ETF | 2013-05-15 | 纳斯达克100 (`NDX`) |
| 利率债 | 长久期压舱石 | `511260` | 国泰上证10年期国债ETF | 2017-08-24 | 上证国债指数 (`000012`) |
| 商品 | 避险抗通胀 | `518880` | 华安黄金ETF | 2013-07-29 | 上海金 Au99.99 (`AU9999`) |
| 货币现金 | 场内流动性 | `511880` | 银华日利货币ETF | 2013-04-01 | 货币基准 (`CASH`) |

## 核心实证结果（样本外 `2018-08-31` → `2026-12-09`，月度再平衡，单边 5 bps）

| 策略 | 累计收益 (%) | 年化 CAGR (%) | 年化波动 (%) | Sharpe | 最大回撤 (%) | Calmar | 年化单边换手 (%) | 月胜率 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Classic_60_40`（境内 60/40） | 54.84 | 5.65 | 10.51 | 0.386 | -14.24 | 0.397 | 15.16 | 55.0 |
| `EW_8Assets`（8 资产等权） | 80.85 | 7.74 | 10.57 | 0.569 | -14.27 | 0.542 | 19.11 | 56.0 |
| `Plain_FIPlus_80_20`（朴素固收+） | 39.52 | 4.28 | 3.84 | 0.590 | -4.54 | 0.942 | 8.60 | 62.0 |
| `MVO_MaxSharpe_LW_Reg`（正则 MVO） | 90.63 | 8.45 | 10.30 | 0.646 | -17.12 | 0.494 | 114.51 | 69.0 |
| `RiskParity_ERC`（7 资产风险平价） | 90.69 | 8.46 | 6.23 | 1.015 | -6.61 | 1.279 | 29.19 | 65.0 |
| `HRP_Ward`（层次风险平价） | 72.99 | 7.13 | 3.49 | 1.422 | -3.67 | 1.942 | 33.92 | 76.0 |
| `Macro_Domain_RP`（分域宏观风险预算） | 93.45 | 8.65 | 6.22 | 1.045 | -6.42 | 1.347 | 35.16 | 66.0 |
| `Macro_Domain_BL`（分域 Black-Litterman） | 96.32 | 8.85 | 6.96 | 0.968 | -8.36 | 1.060 | 18.49 | 63.0 |
| `Macro_FIPlus_Constrained`（机构约束固收+） | 56.65 | 5.81 | 3.29 | 1.127 | -3.98 | 1.457 | 36.15 | 74.0 |

### 关键图表预览

![累计净值与动态回撤](docs/assets/01_nav_and_drawdown.png)

![大类资金占比与欧拉风险贡献对比](docs/assets/03_capital_vs_risk_contribution.png)

![动态持仓演变](docs/assets/04_dynamic_weights_evolution.png)

![ETF 产品微观质量](docs/assets/06_etf_micro_quality.png)

## 项目路线图

- [x] **M1**：工程底座、SQLite 7 表投研库、AKShare 数据采集缓存与 4 份核心 SQL 窗口函数脚本
- [x] **M2**：含双边费率/滑点/仓位漂移/缓冲带与执行滞后的再平衡回测引擎与机构基准对比
- [x] **M3**：手写 MVO（Ledoit-Wolf 收缩）、Risk Parity（ERC）与 HRP 层次风险平价及敏感性对比
- [x] **M4**：分域 Point-in-Time 宏观信号 + Black-Litterman / 动态风险预算与机构固收+约束
- [x] **M5**：Carino 收益归因、Euler 风险贡献分解（MRC/CRC/PRC）、ETF 微观画像与自动化研报导出
- [x] **M6**：轻量离线演示库、零依赖 HTML 交互看板、Streamlit 可选界面与完整单元测试体系

## 开源协议

本项目基于 [MIT License](LICENSE) 开源，作者：李尧。
