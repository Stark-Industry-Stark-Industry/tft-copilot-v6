# AGENTS.md — 《云顶之弈 PC 端》神经符号 AI 军师（V6.0）工程执行总纲

> **最高指令**：本项目的唯一架构与功能真相源是同级目录下的 `TFT_Neuro_Symbolic_Copilot_Master_Plan.md`。任何情况下不得私自修改项目定位、简化系统架构或擅自新增/删除阶段目标。

---

> **2026-12-06 本轮 Goal Mode**：按用户授权，当前 `codex/tft-v6` 工作树连续执行 Step 2–6，单步停机与逐步确认条款在本轮暂停，连续工作上限 30 分钟。通过本轮本地验收后结束目标并保留 Gemini 复核交接。

## 一、 五大防失控铁律（违反任何一条即判定任务失败）

1. **严禁篡改产品定位**：
   - 本项目是面向 **《云顶之弈》PC 端（1920×1080 无边框窗口）** 的 **纯外部只读快慢双系统实时辅助军师（System 1 `<20ms` + System 2 `<200ms` / LLM `<3s`）**。
   - **严禁**将其降级为“离线录像复盘报告”或“命令行打印工具”。
2. **严禁造假图与无意义防御性自测（解决算力等待期痛点）**：
   - 当前阶段尚未接入 GPU 算力卡，**严禁在 CPU 上生成“合成假图”死磕视觉自测循环**。
   - 无卡期的核心任务是：**100% 跑通所有纯 CPU 核心模块（静态数据同步、隐信息 Belief 层、Expectimax/状压 DP 数学大脑、沙盒对抗、三进程护栏 HUD 骨架）+ 写好支持 `--device cuda/cpu` 自动切换的训练与炼油管线脚手架**。
3. **绝对安全合规红线**：
   - **严禁**读取/扫描游戏进程内存、DLL 注入、DirectX/OpenGL Hook。
   - **严禁**集成任何自动键鼠点击、模拟输入或自动排队代码（严禁出现 `pyautogui`、`SendInput`、`pynput` 模拟点击、LCU 自动排队）。
4. **单步强制停机门禁（Anti-Spinning Gate — 核心防空转机制）**：
   - **严禁无人值守连续跨步运行！**
   - 你必须严格按 `Step 0 → Step 1 → Step 2 → Step 3 → Step 4 → Step 5 → Step 6` 的顺序推进。
   - **每完成当前 Step 的编码与 `pytest` 验证后，必须立刻停止执行**，按固定格式输出《阶段验收报告》，等待人类用户明确回复“确认进入 Step X”后，才允许开始下一步。单次连续工作严禁超过 15 分钟。
5. **借壳开源与严格接口隔离**：
   - 仅复用 `MielPopsssssss/TFT_GOAT` 的 8 人 PettingZoo 沙盒、Tick-by-Tick 六边形引擎与 `CombatNet`（**必须剔除其纯 PPO 训练主循环**）；
   - 仅复用 `jfd02/TFT-OCR-BOT` 的 `1920×1080` ROI 坐标基准（**必须剔除其点击、排队、Tesseract 与写死阵容**）；
   - 仅复用 `carsonhu/tftsimulator` 的单卡边际 DPS 纯数学公式（**必须剔除 Web/Pyodide 前端**）；
   - 所有外部依赖必须隔离在 `adapters/` 下，`core/` 核心引擎只能依赖 Pydantic v2 标准 Schema。

---

## 二、 强制工程目录结构

所有代码必须严格落入以下目录树，禁止在根目录散落临时脚本：

```text
tft_copilot/
├── pyproject.toml                # 依赖管理 (pydantic>=2, torch, onnxruntime, numpy, scipy, PyQt6, windows-capture, rapidocr-onnxruntime, pettingzoo, riotwatcher, pytest)
├── core/                         # 平台无关核心引擎（零第三方仓库直接耦合）
│   ├── schema/                   # GameState / BeliefState / StrategyDirective / ActionPlan / RenderCmd
│   ├── dsl/                      # 赛季规则钩子、卡池/装备袋配置、符号海克斯估值器、收菜覆写钩子、边际DPS公式
│   ├── belief/                   # 双剑匹配池(含淘汰重置)、来源隔离装备袋、解析超几何 + 同行启动风险
│   ├── combat/                   # CombatEvaluator三后端接口、残差校准头、4×7威胁场剪枝器
│   ├── planner/                  # 宏动作Expectimax(4态吸收马尔可夫链)、状压DP装备/选秀、2-opt/Minimax、2PC、Mini-RAG LLM
│   └── interface/                # 3进程IPC调度、state_epoch守卫、迟滞滤波、PyQt6防自捕获护栏HUD、遥测落盘
├── adapters/
│   ├── tft_pc/
│   │   ├── cdragon_sync.py       # CommunityDragon 双语静态包、Tooltip变量解析与PNG标准化清洗
│   │   ├── riot_etl.py           # Riot API 大师/王者终局SQLite采集与抗时长偏差配对器
│   │   ├── goat_bridge.py        # TFT_GOAT PettingZoo沙盒 & CombatNet/Tick引擎适配层
│   │   ├── roi_1080p.json        # 1920×1080 无边框比例ROI + 4点Homography标定配置
│   │   └── vision_pipeline.py    # FrameSource(WGC/采集卡/MP4) + 8态FSM + 2D/3D ONNX + Shop-Delta + MAP对账
│   └── jcc_mobile/               # 预留扩展占位（仅保留 __init__.py 与 README.md）
├── pipelines/                    # 离线数据提炼、GPU训练与三层量化评测管线
│   ├── video_refinery.py         # 王者录播洗盘 → 3D自监督切片库 / 物理校验掉血集 / L1评测集
│   ├── train_3d_proto.py         # 自举3D原型分类器微调与ONNX导出 (--device cuda/cpu)
│   ├── train_combat_cal.py       # Bradley-Terry独立底座 & CombatNet残差校准头训练 (--device cuda/cpu)
│   └── eval_benchmark.py         # L1王者关键帧一致率 + L2万局无头对抗 + L3实盘残差报告
└── tests/                        # 分步单元测试与经典残局决策回归集

```

---

## 三、 项目任务策划明细（Stage A & B：无卡期全量搭建清单）

> **执行原则**：在拿到显卡前，依次完成 **Step 0 至 Step 6**，确保拿到显卡当天即可直接灌入录像和 API 数据开训。

### Step 0：现场清理与工程骨架初始化

* **具体任务**：
1. 审计当前工作区文件：删除之前偏离主线生成的《TFT_项目任务策划书.md》以及所有“合成假图视觉测试”“离线复盘报告”冗余文件。
2. 按照第二节目录树创建全部文件夹、`__init__.py` 与 `pyproject.toml`。


* **验收门禁（完成即停机汇报）**：
* 展示清理后的目录树结构，确认无冗余脚本残留，等待用户确认进入 Step 1。



---

### Step 1：核心数据契约（Schema）与 CommunityDragon 双语静态底座

* **具体任务**：
1. 在 `core/schema/` 中用 Pydantic v2 定义全链路数据契约（内部全链路统一流通拳头标准 `apiName`）：
* `GameState`：必须包含 `state_epoch`、`timestamp_ms`、`fsm_state`、`stage_round`、`prep_seconds_left`、`hp`、`gold`、`level`、`xp`、`streak`、`shop[5]`、`bench[9]`、`board[HexCoord -> UnitSnapshot]`、`item_bench[]`（每件装备携带枚举 `ItemSource`: `PVE_ORB | CAROUSEL | AUGMENT | ANVIL | UNKNOWN`）、`consumables`（`duplicator`, `lesser_duplicator`, `magnetic_remover`, `reforger`, `component_anvil`, `completed_anvil`）、`augments[3]`、`active_traits{}`、`eligible_opponents[]`、`opponent_cache{}`。
* `BeliefState`、`StrategyDirective`、`ActionPlan`、`RenderCmd`。


2. 编写并运行 `adapters/tft_pc/cdragon_sync.py`：
* 并发拉取 CommunityDragon 最新 `zh_cn.json` 与 `en_us.json`，以 `apiName` 为主键对齐；
* 过滤野怪、召唤物、假人（`cost not in {1,2,3,4,5,6}` 或无羁绊非商店单位）；
* 分类道具（`COMPONENT` 等 7 类）并自动生成 8×8 基础散件合成矩阵；
* 实现 Tooltip 变量占位符求值器（解析 `@ModifiedDamage@`、`@HealAmount*100@` 等表达式为精确中文数值）；
* 下载官方 PNG 图标执行 Alpha 通道紧致裁剪与统一边距填充保存到本地缓存。


3. 实现 `core/dsl/`：卡池张数与刷新概率表、基础阶段伤害表 `[0, 2, 6, 7, 10, 12, 17, 150]`、连败收菜目标覆写钩子（`LossStreakCashout`）、**符号化海克斯折现估值器**，以及移植 `carsonhu/tftsimulator` 的单卡边际 DPS 纯函数模块。


* **验收门禁（完成即停机汇报）**：
* 成功运行 `cdragon_sync.py`，汇报拉取到的当前赛季活跃英雄数、羁绊数、装备数、海克斯数；
* 运行 `pytest tests/test_step1_schema_dsl.py` 全部通过（覆盖 Tooltip 展开、8×8 合成查询、海克斯符号打分、单卡 DPS 计算），然后**立刻停机汇报**。



---

### Step 2：集成 `TFT_GOAT` 沙盒、三后端 `CombatEvaluator` 与 Riot 王者 ETL

* **具体任务**：
1. 编写 `adapters/tft_pc/goat_bridge.py`：封装 `MielPopsssssss/TFT_GOAT` 的 PettingZoo 8 人宏观沙盒、Tick-by-Tick 六边形战斗引擎与 `CombatNet`，完成 `zh_cn <-> apiName <-> TFT_GOAT` 双向映射（严禁引入其 PPO 训练循环）。
2. 实现 `core/combat/` 统一 `CombatEvaluator` 接口，接通 **Backend A（Batched ONNX `CombatNet`）**、**Backend B（Tick-by-Tick 六边形引擎）** 与 **Backend C（独立 Bradley-Terry + `carsonhu` DPS 排序底座，供冷启动与残差校准使用）**。
3. 编写 `adapters/tft_pc/riot_etl.py`：
* 接入 `riotwatcher` 拉取大师以上段位 `TFT-MATCH-V1` 对局，SQLite 主键去重，内置令牌桶限流（`20 req/1s`, `100 req/2min`）与 HTTP 429 `Retry-After` 退避；
* 硬过滤 `queue_id == 1100` 与当前活跃 `game_version`；
* 实现**抗生存时长偏差配对构造器**：仅对满足 `|last_round_i - last_round_j| <= 3` 的终局对局生成胜负对比样本 `(i, j)` 并附带 `level` 特征。




* **验收门禁（完成即停机汇报）**：
* 运行 `pytest tests/test_step2_combat_etl.py` 全部通过（验证沙盒单局完整运行、`CombatEvaluator` 批处理耗时 `< 0.5ms`、ETL 限流与抗时长偏差配对逻辑正确），然后**立刻停机汇报**。



---

### Step 3：实现 `belief` 隐信息层与核心数学决策大脑（`planner`）

* **具体任务**：
1. 实现 `core/belief/`：
* **匹配池追踪器**：支持双剑图标直读与排除法推演，**严格实现“任意玩家淘汰即清空全员豁免记忆”规则**；
* **来源隔离装备袋**：仅统计 `ItemSource.PVE_ORB` 掉落的散件，绝不误扣 `CAROUSEL / AUGMENT / ANVIL` 来源；
* **解析超几何 + 同行启动风险**：闭式计算卡池剩余概率分布及同行在 `(gold, level, stage)` 下的抽干风险评分。


2. 实现 `core/planner/` 数学内核（纯 CPU `< 200ms`）：
* **状压 DP 装备与选秀期权求解器**：一般图两两配对 DP，联合即时战力增量、装备袋后验神装期望、血量非线性紧迫度 $\lambda(\text{hp}, \text{stage})$ 与拆解器折价 $\gamma(r)$，同步输出选秀优先级排序；
* **宏动作 Expectimax + 4 态吸收马尔可夫链**：离散动作 `{HOLD_ECON, LEVEL_PUSH, SLOW_ROLL(50), ROLL_FLOOR(g), ALL_IN}`，用 4×4 转移矩阵快速幂 $\mathbf{M}^R$ 在 `< 0.05ms` 内解析求解搜卡升星概率（含妮蔻复制器等效减免）；
* **满格三合一丢弃优先队列**与 **2PC 转型防悬崖门控**（`PREPARE` vs `COMMIT_PIVOT` + 备战剩余 `< 12s` 锁大变阵、`< 5s` 锁板提醒）。


3. 编写基准评估脚本，让神经符号 Agent 在 `TFT_GOAT` 8 人沙盒中与内置随机 Bot、规则脚本 Bot 批量对抗。


* **验收门禁（完成即停机汇报）**：
* 单回合决策耗时 `< 200ms`；
* 通过 30 个经典残局（卡利息卖牌、残血合装止损、D 牌停手线、妮蔻锁血、收菜控血、2PC 转型防悬崖）单元测试；
* 在 200 局（或 1,000 局）CPU 沙盒对抗中前四率与 AVP 显著击败基线，汇报跑分数据后**立刻停机汇报**。



---

### Step 4：实现 `FrameSource`、8 态 FSM 防火墙与 2D 识别接口

* **具体任务**：
1. 在 `adapters/tft_pc/roi_1080p.json` 中固化 `1920×1080` 无边框基准相对比例 ROI 坐标（商店 5 卡、金币、血量、等级/经验、阶段倒计时、备战席 9 格、散件栏、左侧羁绊、右侧头像与双剑区、海克斯三选一区）。
2. 在 `adapters/tft_pc/vision_pipeline.py` 中实现：
* 统一 `FrameSource` 抽象接口（`WGCWindowSource` 锁定 `League of Legends.exe` 句柄、`CaptureCardSource`、`VideoFileSource`）；
* **8 态屏幕状态机（FSM）**：`LOBBY | LOADING | PREP_HOME | PREP_SCOUTING | COMBAT_HOME | CAROUSEL | AUGMENT_PICK | GAME_OVER`，硬隔离 `PREP_SCOUTING` 切屏状态（切屏时锁定我方状态，数据仅写入 `opponent_cache`）；
* `Shop-Delta` 隐式购买状态追踪器；
* 2D 图标 ONNX 推理包装器、发光数字 10 分类 CNN 推理包装器、RapidOCR 中文回退包装器（无权重时支持加载合成测试权重或基准图标模板匹配）。




* **验收门禁（完成即停机汇报）**：
* 运行 `pytest tests/test_step4_vision_fsm.py` 全部通过（验证 8 态 FSM 切屏零污染、ROI 比例换算正确、`Shop-Delta` 记账无误），然后**立刻停机汇报**。



---

### Step 5：搭建三进程无阻塞骨架与 PyQt6 防自捕获护栏 HUD

* **具体任务**：
1. 在 `core/interface/` 中实现三进程拓扑（`Proc-Vision`、`Proc-Brain`、`Proc-Overlay`）与 **`state_epoch` 乐观并发丢弃守卫**（System 2 返回过期结果时自动丢弃，绝不弹出过时提示）。
2. 构建 PyQt6 无边框透明鼠标穿透悬浮窗：
* 绑定 Win32 API `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` 防止自捕获死锁；
* 实现迟滞滤波（Hysteresis）防止提示高频闪烁；
* 实现双阶段视图：**备战期**（顶部单条最高优先级原子指令 + `[F]/[D]/[E]/[1]` 快捷键提示 + 商店两级高亮框 + 五大防呆护栏）与 **战斗期**（2 句大白话复盘解释 + 下回合站位对比草图 + 2PC 留牌清单）；
* 实现异步结构化遥测日志落盘（SQLite / JSONL）。




* **验收门禁（完成即停机汇报）**：
* 运行 `pytest tests/test_step5_interface_ipc.py`（验证 `state_epoch` 过期拦截、五大护栏触发条件、遥测落盘完整率 100%）及 HUD 模拟推流冒烟测试通过，然后**立刻停机汇报**。



---

### Step 6：离线王者录像炼油厂与 GPU 训练/校准脚本（GPU 就绪即开训）

* **具体任务**：
1. 编写 `pipelines/video_refinery.py`：
* 前置洗盘门禁（检测遮挡关键 UI 的摄像头/弹幕及倍速跳帧片段并剔除）；
* **自监督 3D 切片提炼器**：严格 `400ms` 窗口 1 对 1 双射规则（商店单卡消失 + 金币精确扣减 + 备战席单格新增血条）自动切割 `(Champion, Star)` 3D 图像；
* **物理边界校验掉血集提炼器**：结合 `BaseStageDamage + N_surviving` 公式过滤异常掉血帧，导出 `(Board_A, Board_B, Actual_Win, Actual_HP_Loss)`；
* **L1 王者关键帧提炼器**：自动抓取海克斯三选一、散件合装、D 牌止损线与 5 阶段后大后期站位样本。


2. 编写 `pipelines/train_3d_proto.py`（3D 原型分类器微调 + ONNX 导出）与 `pipelines/train_combat_cal.py`（Backend A/C 残差校准头训练 + ONNX 导出），所有训练脚本强制支持 `--device auto/cuda/cpu`、断点续训与独立验证集评估。
3. 编写 `pipelines/eval_benchmark.py`（一键输出 L1 关键帧一致率、L2 万局无头沙盒 AVP/前四率、L3 实盘遥测残差报告）。


* **验收门禁（完成即停机汇报）**：
* 在纯 CPU 上用极小虚拟张量（Dummy Data）跑通 `train_3d_proto.py`、`train_combat_cal.py` 和 `eval_benchmark.py` 的 1-epoch 冒烟测试并成功导出 `.onnx` 文件，确认无任何报错后**立刻停机汇报**。



---

## 四、 Stage C：显卡（GPU）到位后的解锁执行清单（当前请勿执行）

* **Step 7（GPU）**：灌入 1080p60 王者第一视角录播运行 `video_refinery.py` → 运行 `train_3d_proto.py` 训练 3D 分类器 → 补全 `vision_pipeline.py` 中的 4 点 Homography 标定、2D 血条下投影与 MAP 因子图对账。
* **Step 8（CPU/GPU）**：在 `core/combat/` 与 `core/planner/` 中启用两阶段 4×7 站位求解器（`<5ms` Axial 威胁场 2-opt 剪枝 + `<150ms` `TFT_GOAT` Tick 引擎精核 + 决赛圈 1v1 Maximin 博弈矩阵）与 `[1]` 快捷键侦察闭环。
* **Step 9（API）**：在 `core/planner/` 中接入零参数记忆 Mini-RAG 战略 LLM（Structured Outputs + `apiName` 白名单校验 + 3s 硬超时自动降级）。
* **Step 10–12（GPU & 验收）**：运行 `train_combat_cal.py` 拟合实盘/录播掉血残差 → 运行 `eval_benchmark.py` 验收 L1/L2/L3 指标达标 → 固化跨赛季迁移 SOP。

---

## 五、 每次停机汇报的固定输出模板

每完成一个 Step 停机时，严格按以下 4 行格式汇报：

1. **已完成 Step**：Step X（名称）
2. **新增/修改文件清单**：列出具体文件路径
3. **测试与量化结果**：粘贴 `pytest` 通过数及关键指标（如耗时、数据条数、沙盒胜率）
4. **下一步请求**：`Step X 已验收通过，请确认是否进入 Step X+1。`

每轮工作交付时，另附一份供用户转交 Gemini 的验收文件，并在回复中提供文件链接。文件注明本轮范围、对应提交、可复现命令、实测证据和待核对事项。需要审查代码时，附上可独立阅读的源码或差异。阶段切换沿用上面的人工确认门禁。
