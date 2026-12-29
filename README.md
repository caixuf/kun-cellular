# KunCellular: 软件定义硅基细胞演化计算框架

[![CI](https://github.com/caixuf/kun-cellular/actions/workflows/ci.yml/badge.svg)](https://github.com/caixuf/kun-cellular/actions)
![C++20](https://img.shields.io/badge/C++-20-blue.svg)
![C11](https://img.shields.io/badge/C-11-555555.svg)
![Zero-GC](https://img.shields.io/badge/Memory-Zero--GC-emerald.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

> 基于冯·诺依曼自复制自动机理论、28 种算存一体原子动力学原语与 Kahn 拓扑排序编译器的**软件定义硅基细胞计算框架（Software-Defined Silicon Cellular Computer, SDSCC）**。
>
> 核心价值：include/kun/cellular 实测 20,432 行 C/C++ 底座（2026-12-29 wc -l），零动态堆分配（Zero-GC），确定性实时推演，支持在小规模控制任务上通过演化算法得到可运行智能体。

---

## ⚠️ 诚实声明（Honest Disclosure）

本仓库经过系统性自查审计（2026-09）。下方"能力矩阵"仅列出有真实检查点、真实基准数据支撑的结果。以下内容已从本 README 删除：

- **10 个"业务生命体"**（`runs/ten_business_organisms_catalog.json`）：量子密码卫士、德州扑克、蛋白质折叠、聚变控制等——所有 10 个检查点文件均不存在，系纯目录条目。
- **空壳大模型**：`runs/real_billion_champion.pt`（1.6 KB）/ `runs/cellular_language_model_1b.pt`（1.5 KB）解包验证仅含元数据，非真实参数；真正的十亿参数模型需 ≥4 GB。
- **斗地主"OOD 胜率 82.5%"**：训练/测试环境为简化合成仿真（无叫分、无合法牌型判定、对手为随机数发生器），该数字对真实三人斗地主无参考价值。
- **量化收益宣称**：合成回测环境，无实盘验证，已全部移除。
- **ADAS 基准择优引用**：完整 16 场景数据为 **7 胜 / 9 负**（指标为 CTE，越小越好），原 README 仅列赢的场景；该表 ✅/❌ 曾因比较方向写反导致 16/16 行倒置，已按 `runs/adas_champion_vs_stanley_seeds1-10.json` 重算（见下方勘误）。
- **"19.06 ns / 52.47 M-Inf/s" 硬实时基准**：其源码 `include/kun/cellular/sdsc_apex_cortex.h` 与基准目标 `test_c11_apex_maneuver` 已随 `b555cb7`（2026-09-03 清理）移除，均不在版本库中，仓库内无可复现来源，暂不可引用。
- **音乐皮层**：权重 = 随机初始化 + 高斯变异若干代，属声光玩具演示，不构成音乐生成能力宣称。
- **100M "训练完成" 宣称**（2026-11-23 清理）：`runs/hundred_million_champion.pt`（2.5 GB）与 `runs/hundred_million_summary.json` 声称 `TRAINED_ON_CUDA`，实际仅 2 代/69 秒、无任务、无评测，参数分布接近初始化。已删除，不得作为“上亿训练”证据。
- **1B "对话超级大脑"**（2026-11-23 清理）：`runs/laokexia_billion_summary.json` 训练耗时 9.25e-05 秒、fitness 9999，已删除；`runs/deprecated_hollow_artifacts/` 一并移除。
- **`*_1m / *_10m / *_100m.bin` 命名膨胀**（2026-11-23 清理）：实际 header 仅 320~1536 细胞。已按真实细胞数重命名为 `*_320c / *_640c / *_624c / *_1280c / *_1536c`；禁止按文件名判断规模。
- **ADAS 尺度"能力"指标**（2026-11-23 清理）：`bench_adas_scales` 的“波前保真度”在数据接近零时硬编码 0.88，“预测地平线”只看网络自身输出幅值、不与真值对账。两处已删除/改名；`docs/ADAS_SCALE_BENCHMARK_REPORT.md` 降级为硬件吞吐报告，不再声称 ADAS 能力。

> 2026-11-23 清理明细（删除/重命名/隔离/代码修复/复现结果）：[`docs/handoff/2026-11-23-fake-artifact-cleanup.md`](docs/handoff/2026-11-23-fake-artifact-cleanup.md)

---

## Flagship 现状快照（2026-10-25）

精简状态包（不扩写胜率、不洗绿）：[`docs/handoff/2026-10-25-flagship-status.md`](docs/handoff/2026-10-25-flagship-status.md)

演示页与天梯数字均非产品能力宣称，详见上方「诚实声明」。

---

## 接手实测（2026-12-29，家里 WSL 真跑）

- 构建：Release 全量构建 PASS（16 核）；本机无 sqlite3 头文件时 test_the_chain 编译失败（第二批已修：缺 SQLite3/OpenSSL 时知识层 target 自动跳过，核心构建不拖垮，OFF 与默认 ON 两种配置均实测 configure+构建通过）。
- CTest：111/111 PASS（串行复核延迟假红）。
- 修复：`train_from_teacher`/`bench_block_bptt` 原误置 CUDA 条件块内，无 CUDA 机器编不出，已移出（纯 CPU 工具）。
- 蒸馏小尺度（10 blocks×100k=1M，topk=1，active 10%，100 held-out ep，JSON 在 `runs/takeover-20261229/`）：cruise teacher 1.00→agent 1.00 PASS；thermal 1.00→0.95 PASS（旧 200M/1% 为 0.35 FAIL，active 比例是关键变量）；rocket 线性 combiner 0.84→0.48 FAIL；第二批 MLP 非线性头（`--combiner mlp`，hidden 32）0.84→0.84 PASS，200 held-out ep 复核 agent 0.835 vs champion 0.845 PASS；thermal MLP 0.95 PASS 不回归。
- S2-c BPTT 小尺度：100k cells block，active 1000（1%），tape 4.8MB，inactive grad 掩码后 0，PASS（`runs/takeover-20261229/s2c_bptt_100k.json`）；不宣称 1B。
- ADAS 三档（仓内 JSON 重算，CTE 越小越好，16 场景）：原始 7W/9L、复现 5W/11L、tuned 9W/7L；≥12W/4L 未达，引用须注明档位。

## 机制战役结果（2026-11-23）

总报告：[`docs/handoff/2026-11-23-mechanism-campaign-report.md`](docs/handoff/2026-11-23-mechanism-campaign-report.md)

| 实验 | 结果 | 一句话 |
|---|---|---|
| E-A 推理时松弛 | 机械 PASS / 能力 FAIL | 多想几步只补收敛 |
| E-B 串行 scratchpad | **PASS** | 外部草稿纸因果必要（D=16 55%→100%） |
| E-C v1 组合（2-way） | FAIL | 阈值天花板（差 0.6pp） |
| E-C v2 组合（4-way） | **PASS** | full 100% vs best single 62.9% |
| E-D Best-of-N | FAIL | 1 步 oracle 只 +2pp |
| S1 1M 主干 | BLOCKED | 1M/8k 不是训练主干；ADAS 仅 maglev −4pp |
| **S1 三任务（100ep）** | ✅ PASS（2026-12-29 家里 WSL 真复跑） | 100 blocks×2M cells/6M syns=200M 共享储层，top-1 1% active，combiner-topk=1 线性头；maze agent 0.98 vs champion 0.97、cartpole 1.00/1.00、maglev 1.00/0.98，JSON 在 `runs/takeover-20261229/distill_*_200m_c1.json`。注：旧 handoff 命令 `--cells 200000` 是笔误口径（靠预存 2M block 文件），真复跑用 `--cells 2000000 --syns 6000000` 全新生成 block |
| **S1-A0** 1M/10M 储层 agent | **PASS（Maze）** | 1M/10M 细胞 + 138 参数读出，Maze 95% = 冠军；随机 100M 不稳定 |
| **S2** 条件计算 MoE | **PASS** | 10M 总参数，top-1 1% active，Maze 95% = 全量 |
| **S2-c** conditional BPTT | ⚠️ 机制冒烟 PASS | 梯度掩码 + 有界 tape；1B 全尺度未做 |
| **S3** 100M 条件探针 | **PASS** | 500×200k，top-5 1M active（1%），Maze 95% |

- **规模线**：1M/10M agent PASS；S2 10M/1% PASS；S3 100M/1% PASS；S4 1B/1% 流式 PASS；
- **机制线**：E-B v2 延迟泛化 PASS；E-C v2 组合 PASS；E-D FAIL（短视 verifier）；
- CTest：**111/111 PASS**（2026-12-29 家里 WSL Release 全量真跑；并行负载下 test_flow_seed_ablation 延迟断言曾假红，串行复跑 PASS。旧 113/114 口径作废）。

---

## 一、真实工程资产

### 1. C/C++ 核心底座（include/kun/cellular 实测 20,432 行，可复现）

| 模块 | 文件 | 说明 |
| :--- | :--- | :--- |
| **28 原语动力学库** | `include/kun/cellular/cellular_genome.hpp` | 28 种算存一体细胞原语（OSCILLATOR、EMA、INTEGRATE、GATE_HYSTERESIS 等）、李雅普诺夫 BIBO 稳定性判定器 |
| **CSR 稀疏运行时** | `include/kun/cellular/sdsc_binary_runtime.h` | 纯 C11 SDSC-BIN v2 零拷贝 mmap 二进制运行时 |
| **基础皮层** | `include/kun/cellular/sdsc_cortex.h` | 纯 C11 零 GC 基础控制皮层单头文件 |
| **演化引擎** | `include/kun/cellular/island_evolution_grid.hpp` | 8 岛屿拓扑网格迁移演化 |
| **生态圈** | `include/kun/cellular/ecosystem_biosphere.hpp` | 多相生态圈与食物网 |

### 2. 硬实时微架构基准 — 已撤回

历史宣称 `19.06 ns/step · 52.47 M-Inf/s · 0 malloc / 0 free`。其源码 `sdsc_apex_cortex.h` 与基准目标 `test_c11_apex_maneuver` 已随 `b555cb7`（2026-09-03 清理）移除，源码与测试均不在版本库中，当前**不可复现**，故不在此列出。详见上方"诚实声明"。

---

## 二、真实演化实证矩阵（有检查点 + 有基准数据）

以下所有条目均有对应 `.bin` 检查点文件和可复现的测试/基准数据。

| 任务 | 规模（细胞 / 突触） | 检查点 | 实测结果 |
| :--- | :--- | :--- | :--- |
| **CartPole 平衡** | 13 细胞 / 49 突触（W1b 候选 13/64） | `checkpoints/cartpole_balance_champion.bin`（另：`cartpole_tripartite_champion.bin`；W1b 候选 `cartpole_balance_champion_w1b_20261023.bin`，待 promote） | 冷评 ID/OOD **20/20**（MAX_STEPS=300；三权版 500 步亦满额）；**W1b Prefer A** vs Gate-6 named PD pack S **28/40 > 26/40**（T4 floors 20/20+20/20；handoff `docs/handoff/2026-10-23-w1b-cartpole-pd.md`；锁档 bin 未覆盖） |
| **空间迷宫自主脱困** | 11 细胞 / 15 突触 | `checkpoints/maze_navigation_champion.bin` | 测地势场方位观测下 100 未见种子 **96%** @250 步 / **100%** @400 步（L3；欧氏方位对照约 86%） |
| **流体阻尼控制** | 40 细胞 / 86 突触 | `checkpoints/fluid_damper_champion.bin` (5.0 KB) | Aero / Hydro / Vacuum 三态 3000 步极限扰动 100% 收敛（`test_multiphase_fluid_stress`） |
| **ADAS 循迹皮层（L3 锁档）** | 210 细胞 / ~659 突触 | `checkpoints/adas_cortex_champion.bin` | 16 场景多种子 **9 胜 / 7 负**（见下表；2026-09-11） |
| **ADAS 体育场学生档（观测台默认）** | 210 细胞 | `checkpoints/adas_cortex_champion_stadium.bin` | 体育场公路学生 p95 CTE **0.145 m**；叙事 **10 胜 / 6 负**（不覆盖 L3） |
| **12 任务控制动物园** | 9~35 细胞 / 9~89 突触 | `checkpoints/zoo_*.bin` | 冻结 JSON **12/12** 是训练当场评（泄漏）。`o_[]` 卫生后隔离冷评 **10/12**；G6 抖动 8/12 FAIL。不得把 JSON 写成隔离可复现。 |
| **多足步态 (organism 真前向)** | 11 细胞 / 13 突触 | `checkpoints/locomotion_gait_champion.bin` | Train/ID/OOD **100%**（前进 ≥80px，固定表型冷评；`locomotion_gait_report.json`） |
| **三体引力弹射导航** | 17 细胞 / 39 突触 | `checkpoints/slingshot_nav_champion.bin` | Train 100% / ID 80% / OOD 50%（门禁达标；OOD 为温和 G 扰动 1.5→1.6；`slingshot_nav_report.json`） |

> **动物园勘误史**：2026-09-09 曾因报告与 bin 漂移回落为 **9/12**。2026-09-10 Task 层修复后 JSON 对齐为 **12/12**。2026-09-15 隔离冷评锁定 **10/12**（cartpole ID/OOD 0.1，ballbeam OOD 0.3）。不得引用过期 9/12，也不得把 JSON 12/12 写成隔离可复现。

### ADAS vs Stanley 完整基准（16 场景，10-seed 平均）

> **L3 锁档口径（2026-09-11）**：`checkpoints/adas_cortex_champion.bin`。数据：`runs/adas_champion_vs_stanley_seeds1-10_tuned_20260911.json`。指标 CTE（m），**越小越好**。战绩 **9 胜 / 7 负**。

> **W1 Prefer A (P0) 2026-10-23**：registered sep-CMA budget exhausted (`iters=200 pop=24 seed=20261023` + retry `20261024`). Best still **9W/7L**. Hard ≥12W/4L **not met** — A6 ceiling dossier `docs/handoff/2026-10-23-w1-adas-win.md`. Lock bin unchanged. No P1.
>
> **观测台默认不是这张表。** `vehicle.html` 默认加载 `adas_cortex_champion_stadium.bin`（体育场学生档，10W/6L 叙事，p95 CTE 0.145 m）。两把锁档不要混报。
>
> 历史快照：`runs/adas_champion_vs_stanley_seeds1-10.json`（7W/9L）；未调参复现：`…_repro_20260911.json`（5W/11L）。预注册：`docs/superpowers/plans/2026-09-11-adas-l3-retune.md`。

| 场景 | 数据集 | Champion 均值 | Stanley 均值 | 结果 |
| :--- | :---: | :---: | :---: | :---: |
| straight_cruise | train | 0.0312 | 0.0286 | ❌ 负 |
| gentle_s | train | 0.0617 | 0.0640 | ✅ 胜 |
| s_curve | train | 0.1417 | 0.1394 | ❌ 负 |
| s_curve_mid | train | 0.2676 | 0.2173 | ❌ 负 |
| s_curve_hard | train | 0.2436 | 0.2148 | ❌ 负 |
| curve_easy | train | 0.1739 | 0.2209 | ✅ 胜 |
| tight_curve | train | 0.1117 | 0.1661 | ✅ 胜 |
| tight_curve_max | train | 0.1304 | 0.1559 | ✅ 胜 |
| stop_go | train | 0.0705 | 0.0519 | ❌ 负 |
| follow | train | 0.1019 | 0.1061 | ✅ 胜 |
| highway | train | 0.1350 | 0.1409 | ✅ 胜 |
| ramp_merge | train | 0.1023 | 0.1672 | ✅ 胜 |
| **val_s_curve** | **val** | **0.3134** | **0.2585** | ❌ **负** |
| **val_curve** | **val** | **0.1644** | **0.2030** | ✅ **胜** |
| **val_highway** | **val** | **0.1715** | **0.2076** | ✅ **胜** |
| **val_stop_go** | **val** | **0.0744** | **0.0568** | ❌ **负** |
| **汇总** | | | | **9 胜 / 7 负（16 场景）** |

> 说明：L3 重调显著回收直道（3.1 cm）与 `val_highway`（17 cm，且胜 Stanley）；弯道组合与历史 7W9L 快照不完全同构（例如 `s_curve` 现为微负）。仍为部分场景领先 Stanley 的可交付控制皮层。

---

## 三、理论体系：28 原语动力学演化框架

系统通过 **Kahn 拓扑排序编译器**将有向图展平为无循环计算序列，并使用以下四个演化机制驱动拓扑搜索：

| 演化机制 | 实现 | 数学保证 |
| :--- | :--- | :--- |
| **超细胞共生微柱** | `SymbioticMacroCell` | 接口绝缘，消除高维搜索爆炸 |
| **器官冷冻库** | `OrganFrozenBank` | 跨任务借用已验证微柱，加速冷启动 |
| **李雅普诺夫 BIBO 稳定性** | Tarjan 环检测 + 谱半径约束 `ρ < 1.0` | 杜绝数值发散与自激振荡 |
| **大灭绝算子** | 连续停滞后抹杀前 80% 头部拓扑 | 激发边缘变异，防止早熟收敛 |

---

## 四、前端交互沙盒

平台提供浏览器可访问的实时仿真沙盒（监听端口 `8833`）：

- **斗地主对战 (`frontend/doudizhu.html`)**：标准三人斗地主规则界面，支持人机对战与 AI 全自动观战。挂载 82 细胞候选打分生命体（C++ 真前向）；天梯 57.0% 为简化合成环境对教师配对结果（McNemar p=0.13 统计持平），不构成真实斗地主 AI 能力宣称。
- **3D 细胞观测台 (`frontend/cellular.html`)**：WebGL 实时渲染细胞微柱网络，LOD 动态调度。

  ![观测台真截图 2026-12-29](docs/assets/observatory-cellular-20261229.png)

- **自动驾驶仿真 (`frontend/vehicle.html`)**：默认体育场公路 + 学生档 `adas_cortex_champion_stadium.bin`（真前向；叙事 10W/6L，p95 CTE 0.145 m）。L3 锁档 9W/7L 是另一份 bin，不在本页默认加载。
- **迷宫脱困 (`frontend/maze.html`)**：11 细胞 `maze_navigation_champion` 真前向避障演示（测地方位冷评 96/100）。
- **硅基天籁钢琴 (`frontend/music.html`)**：WebAudio 物理建模钢琴音色 + SDSC-BIN v2 权重浏览器内推演（**玩具级声光演示**；权重 = 随机初始化 + 高斯变异，不构成"音乐智能"宣称）。
- **生物圈生态 (`frontend/ecosystem.html`)**：复用底座 C 生态圈 `EcoBiosphere`（代谢/捕食/气候/香农多样性）。真实信号为生态位种群与捕食事件；`prey/predator` 的位移为显示层合成（底座 `EcoAgent` 坐标为静态）。
- **免疫猎杀 (`frontend/immune.html`)**：复用底座 C 模型 `PathogenCoEvolutionWorld`（宿主-病原体协同演化、抗原漂移、抗体记忆）。病原体/巨噬细胞粒子为感染/免疫遥测的显示层合成。
- **百足虫步态 (`frontend/locomotion.html`)**：新建 `LocomotionGaitTask` + 演化冠军，肌肉目标长度由 `CellularOrganism` 真前向驱动（`checkpoints/locomotion_gait_champion.bin`，Train/ID/OOD 100%）。
- **引力弹射 (`frontend/slingshot.html`)**：新建 `SlingshotNavTask`（混沌三体引力 + 探测器推力）+ 演化冠军（`checkpoints/slingshot_nav_champion.bin`，Train 100%/ID 80%/OOD 50%）。
- 上述四页可通过各自导航栏互达；`index.html` 目前仅直链斗地主/智驾/迷宫/音乐。

---

## 五、仓库架构

```
kun-cellular/
├── include/kun/cellular/          # C/C++ 核心底座（实测 20,432 行）
│   ├── cellular_genome.hpp        # 28 原语 + BIBO 稳定性判定器
│   ├── sdsc_binary_runtime.h      # SDSC-BIN v2 零拷贝 mmap 运行时
│   ├── sdsc_cortex.h              # 基础自动驾驶皮层（Zero-GC）
│   ├── island_evolution_grid.hpp  # 8 岛屿拓扑演化
│   └── ecosystem_biosphere.hpp    # 多相生态圈
├── frontend/                      # 浏览器交互沙盒
├── checkpoints/                   # 真实演化产物（SDSC-BIN v2 二进制检查点）
│   ├── adas_cortex_champion.bin           # L3 锁档 9W/7L
│   ├── adas_cortex_champion_stadium.bin   # 观测台默认学生档 10W/6L
│   └── domain_zoo_report.json             # 12 任务控制动物园报告
├── tools/                         # 演化工具链与后端网关
├── tests/                         # 当前注册 111 个 CTest（2026-12-29 实测）（以 `ctest -N` 为准；GPU 用例缺依赖时返回 77 SKIP）
└── runs/                          # 基准数据（含完整 ADAS 10-seed 结果）
    └── adas_champion_vs_stanley_seeds1-10_tuned_20260911.json  # L3 当前 9W/7L
```

---

## 六、构建与复现

```bash
# 编译与测试
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure

# 一键观测台（编译演示 .so + 监听 8833）
bash tools/run_observatory.sh
# http://localhost:8833/vehicle.html
```

---

## 七、项目定位

**KunCellular 是什么：**
- include/kun/cellular 实测 20,432 行 C/C++ 演化计算底座，28 种动力学原语构成的通用算存一体框架
- 在玩具级控制任务（CartPole、迷宫、流体阻尼、定速巡航）上，演化算法可在数秒内得到小规模（8~40 细胞）的可用控制器
- ADAS L3 锁档在 16 场景中对 Stanley **9 胜 / 7 负**；观测台体育场学生档是另一把锁（10W/6L 叙事），部分弯道具备竞争力
- 适合研究"极小神经元数量下非冯·诺依曼动力学"的教学/实验平台

**KunCellular 不是什么：**
- 不是经过验证的百万/十亿参数世界模型（相关 `.pt` 文件为空壳）
- 不是可量化交易的金融系统（合成回测，无实盘验证）
- 不是真实斗地主 AI（训练环境为简化合成仿真，非完整三人牌局）
- 不是量子密码/蛋白质折叠/聚变控制等"业务生命体"（检查点全部不存在）

---

## 八、许可证

本项目采用 MIT 许可证。
