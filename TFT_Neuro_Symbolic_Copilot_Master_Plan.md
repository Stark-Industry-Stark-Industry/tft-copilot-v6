# 《云顶之弈 PC 端》快慢双系统神经符号 AI 军师（TFT Neuro-Symbolic Copilot）— V6.0 全量工程计划书

> **核心定位**：面向 **《云顶之弈》PC 端（1920×1080 无边框窗口）** 的纯外部只读实时辅助军师（Copilot Overlay）。系统采用 **System 1（备战快反射 `< 20ms`）+ System 2（异步数学求解 `< 200ms` / 战略 LLM `< 3s`）** 双系统神经符号架构，底层保持 `core/` 核心引擎与 `adapters/` 平台适配器彻底解耦，零依赖开发者个人段位，支持跨赛季低成本迁移与未来平滑扩展至《金铲铲之战》。

---

## 一、 顶层设计原则与安全合规红线

### 1.1 四大核心设计铁律

1. **神经符号优先于纯端到端 RL**：行业实践（拳头 GDC 代理模型方案、开源 `TFT_GOAT` 中纯 PPO 智能体难敌规则脚本的前车之鉴，以及商业助手 `DataTFT` 的实盘验证）表明，在 8 人不完全信息、高随机性、单回合约 250 种合法动作的自走棋中，纯 RL 难以仅靠自我对弈收敛至人类高分段水准。本项目直接采用 **精确数学求解（吸收态马尔可夫链 + 宏动作 Expectimax + 状压 DP + 局部博弈）+ 神经战斗代理 + 零参数记忆 LLM** 跳过冷启动泥潭。
2. **借壳开源基建与严格接口隔离**：直接复用社区已验证的宏观沙盒、战斗代理与 1080p ROI 坐标基准，但在 `core/` 边界实施严格抽象接口（如 `CombatEvaluator`、`FrameSource`），确保任何单一第三方仓库停更都不会导致整个系统报废。
3. **零高分段技能依赖（外部数据自动供血）**：开发者自身游戏段位不构成 AI 上限。大后期阵容拓扑与排名先验由 Riot 官方 API 批量拉取；3D 视觉训练集、真实回合掉血物理真值、以及 L1 王者评测基准，全部由**王者第一视角录播离线炼油厂（Video Refinery）**全自动提炼。开发者个人实盘对局仅用于验证视觉鲁棒性、交互防过载与客观物理掉血校准，绝不作为策略正样本。
4. **技能自适应防过载体验（Skill-Adaptive UX）**：针对中低分段玩家优化信息密度——备战期收敛为“单条最高优先级原子指令 + PC 快捷键提示 + 五大防呆护栏”，战斗期展开“2 句大白话复盘解释 + 下回合站位/转型预演”。

### 1.2 安全与合规分级边界

* **绝对禁区**：严禁读取或扫描游戏进程内存、严禁 DLL 注入与 DirectX/OpenGL 渲染 Hook、严禁集成任何自动键鼠点击、模拟输入或自动排队模块（如 `PyAutoGUI` / `Win32 SendInput` / ADB / LCU 自动化）。
* **Tier 0（物理级绝对零风险，外服 Riot Vanguard 与排位主号推荐）**：主游戏 PC 通过 HDMI 环出接入 USB 视频采集卡，由副机/笔记本运行整套 Copilot 并在独立屏幕或副机叠加显示 HUD，游戏主机端零外部进程、零抓屏 API 调用。
* **Tier 1（单机纯只读模式，国服 PC 无边框 `1920×1080` 推荐）**：通过 Windows 系统级只读接口 **`windows-capture`（WGC，Rust 底层，精准锁定 `League of Legends.exe` 窗口句柄 `HWND`）** 获取画面，配合独立无边框鼠标穿透 PyQt6 悬浮窗与 Win32 API `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` 防止自捕获。

---

## 二、 开源脚手架复用与隔离矩阵

| 外部开源资产 | 直接复用部分 | 改造与封装方式 | 明确剔除部分 |
| --- | --- | --- | --- |
| **`MielPopsssssss/TFT_GOAT`**（MIT 协议） | 8 人 PettingZoo 宏观沙盒、Tick-by-Tick 六边形战斗引擎、`CombatNet` 神经战斗代理（约 88% 准确率）、内置随机/脚本/PPO 对手池 | 抽离为 `CombatEvaluator` 接口的 Backend A/B；新增 Batched ONNX 推理加速、实盘掉血残差校准头与 `zh_cn <-> apiName` 本地化映射 | 剔除其纯 PPO 训练主循环，替换为本项目 V6.0 神经符号 `planner` |
| **`jfd02/TFT-OCR-BOT`** | `screen_coords.py` 中经实测验证的 `1920×1080` 无边框 PC 基准 ROI 坐标体系 | 转换为相对比例 `roi_1080p.json`；抓帧换 `windows-capture` WGC，识别换 ONNX 2D 原型 + 10 分类数字 CNN + RapidOCR（中文），补齐 8 态 FSM 与 4 点 Homography | 彻底删除 `PyAutoGUI` 自动点击、LCU 自动排队、英文 Tesseract 与静态写死阵容表 |
| **`carsonhu/tftsimulator`** | 攻速、护甲、魔抗、暴击、法力值循环的精确单卡边际 DPS 数学公式 | 封装为无状态纯函数模块，供状压 DP 装备期权定价与冷启动降级评估 `< 0.1ms` 调用 | 剔除前端 Web 与 Pyodide 界面 |
| **`CommunityDragon` + `riotwatcher`** | `zh_cn.json` / `en_us.json`、官方 PNG 图标；Riot `TFT-LEAGUE-V1` 与 `TFT-MATCH-V1` 大师/王者终局接口 | 封装一键双语同步与 Tooltip 变量解析器；搭建带 SQLite 去重缓存与 HTTP 429 指数退避的增量 ETL | 不依赖已停供的海克斯原始 AVP（Riot 自 Patch 14.23 起永久移除），改由**符号折现估值器 + 定性先验**替代 |

---

## 三、 完整系统架构（V6.0）

### 3.1 三进程无阻塞并发拓扑与 `state_epoch` 守卫

为彻底隔离 Python GIL 竞争、保障视觉采集不卡顿与 PyQt6 锁死 60 FPS，系统按三进程拓扑运行，并通过单调递增的全局状态版本号 **`state_epoch`** 实现乐观并发控制（System 2 异步求解返回时若发现已跨回合或棋盘发生突变，立即丢弃过期结果，杜绝弹出“马后炮”指令）：

```mermaid
flowchart LR
    subgraph P1["Proc-Vision (独立采集与感知进程)"]
        FS["FrameSource\n(WGC HWND / 采集卡 / MP4)"] --> FSM["8态屏幕状态机\n(切屏污染防火墙)"]
        FSM --> V2D["2D极速感知\n(商店/数字CNN/装备/双剑/海克斯)"]
        FSM --> V3D["2D锚点 + 自举3D原型\n(4点Homography + 3帧投票)"]
        V2D --> RECON["Shop-Delta + MAP因子图对账"]
        V3D --> RECON
    end

    subgraph P2["Proc-Brain (独立决策大脑进程)"]
        RECON -->|"GameState + state_epoch"| BEL["Belief 隐信息建模层"]
        BEL --> S1["System 1 快反射 (<20ms)\n(商店高亮/五大护栏/丢弃队列/2PC锁)"]
        BEL --> S2["System 2 异步求解 (<200ms / LLM<3s)\n(Expectimax/状压DP/2-opt站位/LLM)"]
        S2 -->|"校验 state_epoch 防过期"| MERGE["指令收敛与合并器"]
        S1 --> MERGE
    end

    subgraph P3["Proc-Overlay (独立渲染与遥测进程)"]
        MERGE -->|"轻量 RenderCmd JSON"| HUD["迟滞滤波 + 技能自适应HUD\n(PyQt6 60FPS + WDA防自捕获)"]
        RECON --> TELE["结构化遥测落盘\n(SQLite / JSONL)"]
    end
```

### 3.2 核心标准数据契约（Schema）

所有模块严格面向 Pydantic v2 Schema 编程，内部全链路只流通拳头标准 `apiName`：

* **`GameState`**：`state_epoch`、`timestamp_ms`、`fsm_state`、`stage_round`、`prep_seconds_left`、`hp`、`gold`、`level`、`xp`、`streak`、`shop[5]`、`bench[9]`、`board[HexCoord -> UnitSnapshot]`、`item_bench[]`（每件装备携带枚举 `ItemSource`: `PVE_ORB | CAROUSEL | AUGMENT | ANVIL | UNKNOWN`）、`consumables`（`duplicator`, `lesser_duplicator`, `magnetic_remover`, `reforger`, `component_anvil`, `completed_anvil`）、`augments[3]`、`active_traits{}`、`eligible_opponents[]`、`opponent_cache{player_id -> OpponentSnapshot}`。
* **`BeliefState`**：`next_opponent_probs`（$\mathcal{O}_{\text{next}}$ 概率分布）、`item_bag_posterior`（剩余 8 种基础散件概率向量）、`pool_remaining_dist`（关键弈子剩余张数估计）、`contested_hazard`（同行启动风险评分）、`cashout_mode`（是否处于连败收菜周期）。
* **`StrategyDirective`**：`primary_comp`、`pivot_comp`、`unit_priorities`、`item_intents`、`tempo_mode`、`rationale_zh`（2 句大白话战略解释）、`source_epoch`。
* **`ActionPlan` / `RenderCmd`**：`atomic_next_action`（备战期单条最高优先级指令 + 快捷键提示）、`guardrail_alerts[]`、`shop_highlights[5]`（`NONE | BUY | PAIR_HOLD`）、`roll_floor_gold`、`item_slams[]`、`carousel_ranking[]`、`target_board_layout`、`pivot_2pc_stage`、`state_epoch`。

### 3.3 六大核心子系统规格总览

| 子系统 | 核心职责 | 关键算法与工程选型 | 延迟红线与降级策略 |
| --- | --- | --- | --- |
| **1. `data_dsl`** | 静态真相源同步、Tooltip 变量解析、赛季规则钩子与符号海克斯估值 | CommunityDragon `zh_cn + en_us` 对齐；卡池/装备袋/升级概率配置；`LossStreakCashout` 目标覆写钩子；海克斯经济/装备/转职边际现值公式 | 静态加载；新补丁运行同步脚本，核心代码零改动 |
| **2. `vision`** | 无自捕获抓帧、切屏隔离、2D/3D 混合感知、绝对重同步状态对账 | `FrameSource` 抽象（WGC/采集卡/MP4）；8 态 FSM；2D ONNX 原型 + 数字 CNN + RapidOCR；`Shop-Delta` + 4 点 Homography + 2D 血条下投影 + MAP 因子图自愈 | 单帧 `< 12ms`；单卡低置信回退 RapidOCR；冲突时优先保经济/商店/装备准确 |
| **3. `belief`** | 将局部与机会式侦察转化为精确全局隐变量后验 | UI 双剑图标直读 + 淘汰清空校验；来源隔离装备袋；解析超几何分布 + 同行启动窗口风险模型；快捷键切屏缓存 | `< 2ms`；无切屏观测时退化为标准超几何先验 |
| **4. `combat`** | 解耦宏观阵容战力评估与微观 4×7 空间站位博弈 | 三后端 `CombatEvaluator`（A: `TFT_GOAT CombatNet` + 残差校准头；B: Tick 引擎；C: `Bradley-Terry` + `carsonhu` DPS）；4×7 微观威胁场剪枝 | 宏观批量 `< 0.5ms`；微观精核 `< 150ms`；无校准数据时退化为纯底座权重 |
| **5. `planner`** | 协同求解战略、经济、合装、选秀、站位与转型事务 | 零参数记忆 Mini-RAG LLM；宏动作 + 吸收态马尔可夫链 Expectimax；状压 DP 装备/选秀期权；2-opt / Minimax 站位；满格三合一丢弃队列 + 2PC 双时间锁 | 数学求解 `< 200ms`，LLM `< 3s`；LLM 超时回退符号估值 Top-1 |
| **6. `interface`** | 极简防过载渲染、迟滞防抖与遥测闭环 | PyQt6 透明穿透窗口 + `WDA_EXCLUDEFROMCAPTURE`；迟滞滤波；备战单指令+五大护栏 / 战斗白话复盘+站位草图；结构化日志落盘 | 渲染锁死 `60 FPS`；与决策核心完全异步解耦 |

---

## 四、 核心工程难点深挖 1：四路数据提炼与蒸馏流水线（Data Extraction & Distillation）

解决“没有高分段训练/校准/评测数据”的根本方法，是将外部静态库、官方 API、王者录播视频与无头沙盒转化为高纯度结构化数据集。

### 4.1 流水线一：CommunityDragon 静态数据与高清图标蒸馏（`cdragon_sync.py`）

1. **双语原子对齐**：并发拉取 `https://raw.communitydragon.org/latest/cdragon/tft/zh_cn.json` 与 `en_us.json`，以 `apiName`（如 `TFT17_...`）作为主键建立无歧义映射，确保国服中文识别与 `TFT_GOAT` 英文内核无缝互通。
2. **噪声实体过滤**：
   * 仅提取当前活跃 `set_number` 数据节点；
   * 剔除野怪、召唤物、训练假人、PVE 单位（过滤条件：`cost not in {1,2,3,4,5,6}` 或 `len(traits) == 0` 且无商店属性）。
   * 严格将道具划分为 `{COMPONENT, CRAFTABLE, EMBLEM, ARTIFACT, RADIANT, SUPPORT, CONSUMABLE}` 七类，自动构建 8×8 基础散件合成矩阵。
3. **Tooltip 数值占位符动态求值**：CDragon 原始中文技能与海克斯描述中包含大量 `@ModifiedDamage@`、`@HealAmount*100@` 等变量占位符。解析器提取对应节点的 `effects` / `variables` 字典，在同步阶段直接完成公式替换与文本展开，保证后续 LLM Mini-RAG 读到的是精确数值而非未解析模板变量。
4. **2D 图标标准化清洗**：将 JSON 中的内部路径（如 `.tex`/`.dds`）全部转为小写并替换扩展名为 `.png`，从 `https://raw.communitydragon.org/latest/game/<lowercased_path>` 拉取原图，执行 Alpha 通道紧致裁剪与统一边距填充，为合成训练图做好准备。

### 4.2 流水线二：Riot `TFT-MATCH-V1` 王者终局 ETL 与抗时长偏差配对（`riot_etl.py`）

1. **增量采集与流控治理**：通过 `TFT-LEAGUE-V1` 抓取韩服/美服/欧服 Challenger、Grandmaster、Master 段位 PUUID，调用 `TFT-MATCH-V1` 拉取对局详情并存入本地 SQLite（以 `match_id` 主键去重）。令牌桶严格控频在 `20 req/1s` 与 `100 req/2min` 之内，支持 HTTP 429 `Retry-After` 退避与断点续传，兼容官方开发 Key 的定期过期轮换。
2. **严格数据清洗门禁**：
   * 硬过滤 `info.queue_id == 1100`（仅保留标准排位赛，剔除狂暴模式 `1130`、双人模式 `1160` 与匹配乱斗）；
   * 硬过滤当前活跃 `game_version` 主补丁前缀，杜绝跨补丁削弱/加强污染样本；
   * 提取高频阵容聚类特征（共现羁绊 + 核心高费卡）、单卡带不同装备的条件排名增益 $\Delta \text{Placement} = \mathbb{E}[\text{Place} \mid u, i] - \mathbb{E}[\text{Place} \mid u]$。
3. **消除生存时长偏差的 Bradley-Terry 配对构造（关键细节）**：
   * 直接拿第 1 名与第 8 名构造终局胜负对 `(Board_1 > Board_8)` 会导致严重偏差——第 8 名往往在 4 阶段 7 人口被抬走，而第 1 名在 6 阶段 9 人口吃鸡，模型会偷懒学成“人口多/回合晚就赢”，而非学到真正的阵容协同强度。
   * **解法**：构造训练样本对 `(i, j)`（$\text{placement}_i < \text{placement}_j$）时，强制施加生存进度对齐约束 **`|last_round_i - last_round_j| <= 3`** 且记录双方 `level` 差值，或将 `level` 作为显式条件特征喂给排序网络，迫使模型学到同节奏、同人口下的真实阵容博弈强度。

### 4.3 流水线三：王者第一视角录像炼油厂（`video_refinery.py`）

将 B站 / YouTube / Twitch 下载的一镜到底 `1920×1080` 王者录播喂入离线 `VideoFileSource`，通过以下四道精炼工序全自动产出 3 类黄金数据集：

1. **前置视频质量洗盘门禁（Pre-Flight Gate）**：
   * 抽样检测固定 UI 锚点（商店边框、阶段数字区、金币图标）相关性，自动拒绝非 16:9 裁剪视频、以及**主播摄像头/弹幕遮挡装备栏、左侧羁绊或金币区**的录像；
   * 检测左上角阶段倒计时单调性与帧间 SSIM 突变，自动标记并跳过倍速剪辑、回放快进或切屏广告片段。
2. **黄金数据集 A — 自监督 3D 棋子切片库（零人工标注）**：
   * **严格 1 对 1 双射触发规则**：在 `PREP_HOME` 状态下滑动 `400ms` 窗口，当且仅当 **同时满足** ① 商店恰好有且仅有 1 个槽位 $k$ 从 `Champion(X)` 变为空、② 金币同步减少 $\text{cost}(X)$、③ 备战席恰好有且仅有 1 个空槽位 $j$ 出现新 2D 血条（且未触发升星金/银闪烁特效）时，截取槽位 $j$ 的多帧 3D 图像并打上高纯度标签 `(X, 1★)`；
   * 若捕获到某槽位 $m$ 触发升星特效且之前对应 2 张同卡消失，则将其标注为 `(X, 2★)` 或 `(X, 3★)`；
   * **丢弃一切快速连买/D 牌爆手速窗口（`400ms` 内多次购买）**，以少量召回率换取 `> 99.5%` 的绝对标签纯度。
3. **黄金数据集 B — 经过物理边界校验的真实回合掉血集**：
   * 在每回合 `combat_start - 0.5s` 抓拍静止开战帧：同时提取下半区我方 4×7（`Board_A`）与上半区敌方镜像 4×7（`Board_B`，云顶 PC 端开战敌方固定处于上方）；
   * 在 `combat_end + 1.8s`（待小小英雄飞弹伤害完全落地扣血后）读取血量差 `Actual_HP_Loss`；
   * **物理公式硬校验防火墙**：利用云顶精确扣血公式：
     $$\text{TotalDamage} = \text{BaseStageDamage}(\text{Stage}) + N_{\text{surviving}}$$
     其中各阶段基础伤害 $\text{BaseStageDamage}$ 为 Stage 1~8+ 对应 `[0, 2, 6, 7, 10, 12, 17, 150]`。任何负掉血样本、或掉血满足 $\text{Actual\_HP\_Loss} - \text{BaseStageDamage}(\text{Stage}) > N_{\text{enemy\_initial}}$、或胜利回合掉血非零的异常采样（如截图时机刚好被残局切屏干扰），一律自动剔除。
4. **黄金数据集 C — L1 王者关键帧评测基准**：
   * **海克斯关键帧**：进入 `AUGMENT_PICK` 记录 3 张候选卡，切出后识别左侧海克斯柱新增图标，自动产出 `(GameState, offered[3], chosen_aug)`；
   * **合装关键帧**：监测 `item_bench` 在 1 秒内减少两件散件 $(c_1, c_2)$ 且棋盘某弈子同步新增对应成装 $\text{recipe}(c_1, c_2)$，产出 `(GameState, SLAM(c1, c2, unit))`；
   * **经济/D牌止损关键帧**：跟踪连续 `ROLL` 事件（5 格商店全变 + 金币 `-2`），记录启动前 `gold_start` 与停手 `gold_end`，产出 `(GameState, ROLL_TO(gold_end))`；
   * **大后期站位关键帧**：提取 5 阶段及之后每次开战前 `0.5s` 双方 4×7 布局，产出 `(Board_A, Board_B, ExpertHexLayout)`。

---

## 五、 核心工程难点深挖 2：视觉、状态自愈、建模与求解攻坚

### 5.1 视觉感知五大硬骨头与解法

1. **悬浮窗自捕获死锁（Self-Capture Feedback）**：
   * *痛点*：传统桌面抓屏会把 PyQt6 画出的绿框、红叉一并抓回，破坏商店 ROI 特征导致高亮高频闪烁。
   * *解法*：`windows-capture`（WGC）按目标进程窗口句柄 `HWND` 底层抓图，天然绕过桌面叠加层；叠加 Win32 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` 做双保险（注意在 PyQt6 窗口 `showEvent` 拿到有效 `HWND` 后调用，避免与部分透明属性冲突）。
2. **3D 棋盘视差与血条垂直漂移（Parallax Offset）**：
   * *痛点*：3D 弈子的血条悬浮在模型头顶上方 `60~90px`，且前排（第 4 行）与后排（第 1 行）的透视缩放与仰角偏移量截然不同，直接按格子框裁图经常“削头”或抓到下一格的血条。
   * *解法*：**先检 2D 血条锚点，再下投影反算格子**。全局扫出所有 2D 血条锚点 $(x_{\text{hp}}, y_{\text{hp}})$ → 施加行相关标定下偏移 $y_{\text{foot}} = y_{\text{hp}} + \Delta y(\text{row})$ 找回脚底接触点 → 通过 **4 角点透视单应矩阵（Homography $H$）** 精确映射到 `(row, col)` 六边形网格坐标；同时以血条为基准固定偏移裁剪 3D 模型躯干送入分类器。
3. **16×16 极小成装图标识别**：
   * *痛点*：挂在棋盘单位血条左侧的成装图标仅有约 `16×16` 像素，且存在半透明背景干扰。
   * *解法*：在 2D 血条锚点左侧固定偏移截取最多 3 个装备槽，做 3 帧时序均值降噪后，与 CDragon 官方图标执行 **Alpha 掩膜加权余弦相似度匹配**，并结合 **装备库存守恒约束**（棋盘新增成装必须在近几帧内对应备战席/铁砧散件消耗）做二次消歧。
4. **发光动态数字字体识别（金币/血量/等级/倒计时）**：
   * *痛点*：通用 OCR（如 Tesseract）对金铲铲/云顶带发光描边、粒子飘过的数字极易把 `8` 认成 `3`、`5` 认成 `6`，且耗时高。
   * *解法*：HSV/Lab 亮度与饱和度通道分离提取字体硬核掩膜，训练一个极简 **10 分类单字符 CNN（`< 0.5ms`，准确率 `> 99.8%`）**。
5. **动态遮挡（小小英雄走动 / 野怪法球 / 技能光效）**：
   * *解法*：在备战静止帧窗口启用 **3~5 帧滑窗多数投票（Temporal Majority Voting）**，滤除瞬时遮挡噪点。

### 5.2 防切屏污染与状态漂移自愈（8 态 FSM + MAP 因子图对账）

* **8 态屏幕状态机（FSM 切屏污染防火墙）**：
  显式定义 `LOBBY | LOADING | PREP_HOME | PREP_SCOUTING | COMBAT_HOME | CAROUSEL | AUGMENT_PICK | GAME_OVER`。**硬性读写隔离**：仅在确认右侧本人头像高亮且底部无“返回自己棋盘”控件（`PREP_HOME`）时允许修改我方状态；一旦进入 `PREP_SCOUTING`，立即加锁我方状态，并将识别到的棋盘与羁绊安全路由至 `OpponentScoutCache[target_id]`。
* **绝对重同步 MAP 因子图对账（防增量漂移）**：
  纯增量 `Shop-Delta` 在遇到掉帧、野怪法球直接爆英雄、选秀带卡回来时必然漂移。系统在每回合两个绝对静止点（`prep_start + 2s` 与 `combat_start - 0.5s`）执行全盘绝对重同步——在所有已检出的 2D 血条锚点上求解小规模最大后验（MAP / 整数线性规划）分配：
  * 最大化：3D 原型分类器 Top-K 对数似然 + 时间连续性先验（上一帧该格已高置信锁定某卡的保持奖励）；
  * 受限于硬/软约束：总人口 $\le \text{level} + \text{TacticianCrown}$、2D 星级与装备槽强匹配、以及**有效羁绊线性守恒方程**：
    $$\sum_{u \in \text{Board}} \mathbf{T}[u, t] \cdot x_u = \text{obs\_trait}[t] - \text{emblem\_trait}[t], \quad \forall t$$
  一旦 `Shop-Delta` 记账与全盘 MAP 重同步发生轻微冲突，以**“经济 + 商店 + 2D 装备栏 + 有效羁绊”**为最高置信基准自动自愈纠偏。

### 5.3 不完全信息层（`belief`）精确机制陷阱

* **匹配池规则与“淘汰重置”隐藏机制**：以视觉直读右侧玩家头像下方的**交叉双剑图标**为第一真相源，结合精确排除法则（8 人存活排除最近 4 家、7 人排 3、5~6 人排 2、4 人及以下进入轮转）校验；**必须实现“淘汰清空重置”规则**——每当场上任意一名玩家出局，所有人的匹配豁免记忆立即清空重算。
* **来源隔离的精确装备袋**：8 种基础散件初始各 1 个（故 1 阶段野怪绝不掉重复散件），后续每个野怪阶段各 `+1`。严格依据 `ItemSource` 过滤掉选秀（`CAROUSEL`）、海克斯（`AUGMENT`）与铁砧（`ANVIL`）获取的散件，绝不误扣个人装备袋。
* **解析超几何 + 同行启动风险模型**：放弃在低频切屏下易发散的粒子滤波，改用闭式超几何分布扣除已知持牌，并按疑似同行的 `(gold, level, stage)` 计算其未来 $k$ 回合内抽干目标卡的期望与方差（`< 0.5ms`）。

### 5.4 数学求解内核（`planner`）的稳定性与防爆炸设计

1. **Expectimax 防分支爆炸：宏动作抽象 + 吸收态马尔可夫链**
   * 不在搜索树中逐次模拟单次 D 牌随机分支（否则深度 3 即爆炸至 $10^4+$ 节点）。
   * 动作空间抽象为离散宏策略：`{HOLD_ECON, LEVEL_PUSH, SLOW_ROLL(50), ROLL_FLOOR(g), ALL_IN}`；
   * **解析搜卡概率折叠**：对于指定搜卡预算 $R = \lfloor G / 2 \rfloor$ 次刷新，构造关于目标英雄已持有数量 $k \in \{0, 1, 2, 3\}$（含已有妮蔻等效减免）的 4 态吸收马尔可夫转移矩阵 $\mathbf{M}$（单次 5 槽商店基于当前超几何概率生成），通过矩阵快速幂 $\mathbf{M}^R$ 在 **`< 0.05ms`** 内解析求出“升 2 星 / 凑齐关键羁绊”的精确概率分布，使 3 层 Expectimax 树控制在 300 节点内（**`< 50ms`** 求解完毕）。
2. **状压 DP 装备与选秀期权定价（取代二分图匈牙利算法）**
   * 基础散件是同质集合内部任意两两配对，正确数学模型是**一般图最大权匹配 / 状态压缩 DP**（散件数 $n \le 8$，可达状态 `< 500`，**`< 1ms`**）。
   * 价值函数联合纳入：**① 即时战力增量**（调用 `carsonhu` 边际 DPS 公式与 `CombatEvaluator`）；**② 装备袋后验期望神装期权价值** $\mathbb{E}_{c \sim P_{\text{bag}}}[\text{BIS}(s \cup \{c\})]$；**③ 血量非线性紧迫度权重** $\lambda(\text{hp}, \text{stage})$（高血量鼓励留散件贪神装，残血强制立即合成打工战力）；**④ 装备拆解器折价** $\gamma(r)$（持有拆解器时，将过渡成装先给打工卡的沉没成本大幅折减）。
   * 对每种散件计算边际期权增益 $\Delta V_{\text{opt}}(c)$，直接同步驱动 **CAROUSEL 选秀优先级条**。
3. **两阶段 4×7 空间站位与决赛圈 Maximin 博弈**
   * **第一阶段（`< 5ms` 粗筛）**：确定性 Axial 六边形微开局模拟（`t=0` 寻路第一仇恨分配、直线/扇形 AOE/刺客切后排威胁热力图、相邻光环收益），用 2-opt 局部搜索从全部合法站位中剪枝出 Top-5 候选阵型。
   * **第二阶段（`< 150ms` 精核）**：并发调用 `TFT_GOAT` Tick-by-Tick 六边形引擎对 Top-5 站位在 $\mathcal{O}_{\text{next}}$ 对手上各模拟数次，选定胜率最高阵型。
   * **决赛圈 1v1 升级**：针对对手可能的“最后几秒左右镜像换位”，构造 $K \times M$（$K \le 6, M \le 4$）支付矩阵，求解 **Maximin 混合防御最优站位**，并在战斗前提示防被抓对位的安全换位方向。
4. **2PC 转型防悬崖协议与人类时间锁**
   * `PREPARE` 阶段只允许在备战席和无损格位攒目标体系牌，严禁提前拆散当前有效羁绊；
   * 仅当同时满足 `P(Win | Pivot_Board) >= P(Win | Current_Board) - margin(hp)` 且备战剩余时间 $\ge 15\text{s}$ 时，才触发 `COMMIT_PIVOT`；
   * 备战剩余 **`< 12s`** 强制封锁大变阵建议（仅提示单卡补强与上人口），剩余 **`< 5s`** 强制切换锁板防超时丢战力提醒。
5. **LLM 零参数记忆与反幻觉机制**
   * 仅在 `2-1 / 3-2 / 4-2` 海克斯选择或触发大变阵阈值时异步调用（单局调用严格控制在 3~5 次）；
   * 每次调用由 Mini-RAG 注入经过 Tooltip 变量解析的**本局涉事英雄精确数值 + 3 个候选海克斯原文 + 符号估值打分 + 同行热力图**，严禁模型依赖预训练过时记忆；
   * 输出后经过 **确定性 `apiName` 白名单校验器**（拦截任何幻觉生成的无效英雄/海克斯/装备 ID），3s 硬超时自动无缝降级为符号估值第一名。

### 5.5 新手防过载交互（Skill-Adaptive HUD）

* **备战期（极致减法）**：
  * 顶部单条原子行动卡（如 `[E] 卖备战席左1吃30息` → 完成后自动切 `[D] D至30块找2星主C`）；
  * 商店严格仅亮 **绿框（必买核心）/ 黄框（可留对子）**，拒绝信息轰炸；
  * **五大硬核防呆护栏**：① 差 1~3 金币吃整十利息且备战席有非核心牌 → 红灯提示具体卖哪张；② 场上人口未上满 → 强红灯警报“漏上人口”；③ 散件堆积 $\ge 4$ 且血量偏低 → 强提醒立刻合装止血；④ 备战席满 9 格但商店已有听牌可直接三合一 → 提示直接购买免卖牌；⑤ 2-1/2-5/3-2/4-1/4-2 节奏节点播报标准运营口令。
* **战斗期（王者教练模式）**：展开 2 句大白话策略解释（含原因与预期收益）+ 下回合 4×7 推荐站位对比图 + `[1]` 快捷键点看下家提示 + 2PC 转型需留卡清单。

---

## 六、 工程目录结构

```text
tft_copilot/
├── core/                         # 平台无关核心引擎（未来可零核心改动复用到金铲铲）
│   ├── schema/                   # GameState / BeliefState / StrategyDirective / ActionPlan / RenderCmd
│   ├── dsl/                      # 赛季钩子基类、卡池/装备袋规则、符号海克斯估值器、收菜羁绊钩子
│   ├── belief/                   # 双剑匹配池(含淘汰重置)、来源隔离装备袋、解析超几何+同行风险
│   ├── combat/                   # CombatEvaluator三后端接口、残差校准头、4×7威胁场剪枝器
│   ├── planner/                  # 宏动作Expectimax(含马尔可夫链)、状压DP装备/选秀、2-opt/Minimax、2PC、Mini-RAG LLM
│   └── interface/                # 3进程IPC调度、state_epoch守卫、迟滞滤波、PyQt6护栏HUD、遥测落盘
├── adapters/
│   ├── tft_pc/                   # 【当前主力】
│   │   ├── cdragon_sync.py       # CommunityDragon 双语静态包、Tooltip变量解析与PNG标准化清洗
│   │   ├── riot_etl.py           # Riot API 大师/王者终局SQLite采集与抗时长偏差配对器
│   │   ├── goat_bridge.py        # TFT_GOAT PettingZoo沙盒 & CombatNet/Tick引擎适配层
│   │   ├── roi_1080p.json        # 1920×1080 无边框比例ROI + 4点Homography标定配置
│   │   └── vision_pipeline.py    # FrameSource(WGC/采集卡/MP4) + 8态FSM + 2D/3D ONNX + Shop-Delta + MAP对账
│   └── jcc_mobile/               # 【预留扩展】未来接入金铲铲之战适配器
├── pipelines/                    # 离线数据提炼、训练与评测工具链
│   ├── video_refinery.py         # 王者录播自动洗盘 → 3D自监督切片库 / 物理校验掉血集 / L1评测集
│   ├── train_3d_proto.py         # 自举3D原型分类器微调与ONNX导出
│   ├── train_combat_cal.py       # Bradley-Terry独立底座训练 & CombatNet残差校准头训练
│   └── eval_benchmark.py         # L1王者关键帧一致率 + L2万局无头对抗 + L3实盘残差报告
└── tests/                        # 单元测试与经典残局决策回归集
```

---

## 七、 严格依赖顺序执行总路线（Step 1 → Step 12）

> 严格按依赖关系推进：**先借离线沙盒证明神经符号大脑战力 → 再离线录像打通视觉与数据炼油 → 最快上线护栏 MVP 爽玩 → 再叠满 3D 站位博弈与战略 LLM → 最后固化残差校准与跨赛季迁移**。

---

### 阶段 A：底座融合与大脑先行验证（离线零风险验证决策实力）

#### Step 1：初始化工程骨架、核心 Schema 与双语静态数据底座
* **前置依赖**：无。
* **本步做什么**：
  1. 创建 `tft_copilot/` 目录骨架与 Python 工程环境（Pydantic v2、PyTorch、ONNX Runtime、NumPy/SciPy、PyQt6、`windows-capture`、RapidOCR、PettingZoo、`riotwatcher`）。
  2. 锁定 `core/schema/` 全部数据结构（严格包含 `ItemSource` 枚举、`Consumables` 字段与 `state_epoch` 版本号）。
  3. 编写 `adapters/tft_pc/cdragon_sync.py`：拉取并对齐 `zh_cn.json` 与 `en_us.json`，完成噪声单位过滤、8×8 合成表构建、Tooltip `@Variable@` 公式展开、以及高清 2D PNG 图标裁剪清洗。
  4. 实现 `core/dsl/` 赛季规则配置、连败收菜目标覆写钩子、**符号化海克斯折现估值器**，并移植 `carsonhu/tftsimulator` 单卡边际 DPS 纯函数模块。
* **完成门禁**：`cdragon_sync.py` 成功导出当前赛季 100% 活跃英雄/羁绊/装备/海克斯及标准化图标；Schema、Tooltip 展开与符号海克斯估值单元测试全部通过。
* **做完后直接进入**：Step 2。

#### Step 2：集成 `TFT_GOAT` 沙盒、三后端 `CombatEvaluator` 与 Riot 王者 ETL
* **前置依赖**：Step 1。
* **本步做什么**：
  1. 引入并审计 `MielPopsssssss/TFT_GOAT`（MIT），编写 `adapters/tft_pc/goat_bridge.py` 将其 PettingZoo 8 人宏观环境、Tick-by-Tick 六边形引擎与 `CombatNet` 映射至本项目 `apiName` 与 `GameState`。
  2. 实现 `core/combat/` 统一 `CombatEvaluator` 接口，接通 **Backend A（Batched ONNX `CombatNet`）** 与 **Backend B（Tick 引擎）**。
  3. 编写 `adapters/tft_pc/riot_etl.py`（SQLite 去重 + 令牌桶限流 + HTTP 429 退避），拉取韩/美/欧服大师以上 `queue_id == 1100` 终局对局，按**生存回合接近度约束**构造 Bradley-Terry 配对，训练完全脱离第三方仓库的独立 **Backend C 排序打分底座**。
* **完成门禁**：在 `TFT_GOAT` 8 人沙盒跑通完整对局；`CombatEvaluator` 批处理单次估值 `< 0.5ms`；Backend C 在保留排位终局测试集上的排序 AUC `> 0.78`。
* **做完后直接进入**：Step 3。

#### Step 3：实现 `belief` 与核心数学决策大脑，并在 8 人沙盒击败内置基线
* **前置依赖**：Step 2。
* **本步做什么**：
  1. 实现 `core/belief/`：来源隔离精确装备袋、带淘汰清空重置的匹配池追踪器、解析超几何 + 同行启动窗口风险估计器。
  2. 实现 `core/planner/` 数学内核：
     * **状压 DP 装备与选秀期权求解器**（联合血量紧迫度与拆解器折价）；
     * **宏动作抽象 + 4 态吸收马尔可夫链折叠搜卡概率的 3 层 Expectimax**（含妮蔻复制器与收菜钩子）；
     * **满格三合一丢弃优先队列**与 **2PC 转型门控**。
  3. 将该神经符号 Agent 接入 `TFT_GOAT` 8 人沙盒，与内置随机 Bot、规则脚本 Bot 及 `TFT_GOAT` 原生 PPO Bot 批量对抗压测。
* **完成门禁**：单回合全套数学决策耗时 `< 200ms`；通过 30 个手工构造的经典残局（保息/合装/D 牌止损/妮蔻锁血/收菜控血）单元测试；在 1,000 局 8 人离线对抗中稳定击败规则脚本与 PPO（前四吃分率 `> 65%`，AVP `< 3.5`）。
* **做完后直接进入**：Step 4。

---

### 阶段 B：纯 2D 视觉管线与离线王者录像炼油厂（零局实盘调通感知）

#### Step 4：实现 `FrameSource`、8 态 FSM 防火墙与纯 2D 极速识别
* **前置依赖**：Step 1。
* **本步做什么**：
  1. 实现统一 `FrameSource` 接口，支持 `VideoFileSource`（本地 MP4）、`WGCWindowSource`（`windows-capture` 锁定 `League of Legends.exe`）与 `CaptureCardSource`。
  2. 参考 `TFT-OCR-BOT` 基准标定生成 `adapters/tft_pc/roi_1080p.json`（含相对比例换算）。
  3. 基于 Step 1 官方 2D PNG 程序化合成带边框/亮度/缩放噪声的数据集，训练导出 ONNX 轻量 2D 原型分类器（商店 5 卡、散件/成装栏、左侧羁绊、右侧双剑图标）；训练发光数字 10 分类 CNN；海克斯三选一与低置信单卡接 RapidOCR（中文）。
  4. 实现 **8 态屏幕状态机（FSM）** 与 **`Shop-Delta` 隐式购买追踪器**。
* **完成门禁**：在纯净 1080p60 王者录播视频上离线回放评测——单帧总耗时 `< 12ms`，商店 5 卡与经济/血量/等级/阶段识别准确率 `> 99.5%`，切屏导致我方状态误污染率为 `0%`。
* **做完后直接进入**：Step 5。

#### Step 5：跑通离线王者录像炼油厂（`video_refinery.py`）
* **前置依赖**：Step 4。
* **本步做什么**：
  1. 编写 `pipelines/video_refinery.py`，落实现场前置视频质量洗盘门禁（剔除遮挡关键 UI 的摄像头或倍速跳帧片段）。
  2. 批量离线解析一批纯净 1080p 王者一镜到底录像，全自动提炼三大黄金离线数据集：
     * **自监督 3D 切片库**：严格 1 对 1 双射筛选出的 1/2/3 星棋子 3D 图像；
     * **物理边界校验回合掉血集**：开战前 0.5s 双方 4×7 布局与扣血落地后 HP 差值（经精确阶段扣血公式过滤异常帧）；
     * **L1 王者关键帧评测基准**：海克斯三选一、合装时机、D 牌止损线与大后期站位专家样本。
* **完成门禁**：成功自动提炼覆盖当前赛季主流活跃弈子的高纯度 3D 切片库、通过物理边界检验的大规模回合掉血数据集、以及不少于 200 帧带真实王者决策标签的 L1 评测集。
* **做完后直接进入**：Step 6。

---

### 阶段 C：三进程骨架与新手护栏 Copilot MVP 上线实盘

#### Step 6：落地三进程架构与双阶段护栏悬浮窗（MVP 上桌可用）
* **前置依赖**：Step 3、Step 4。
* **本步做什么**：
  1. 搭建 `Proc-Vision` / `Proc-Brain` / `Proc-Overlay` 三进程通信与 **`state_epoch` 乐观并发丢弃守卫**。
  2. 构建 PyQt6 无边框透明鼠标穿透悬浮窗（绑定 WGC 防自捕获 + `WDA_EXCLUDEFROMCAPTURE` + 迟滞滤波防闪烁）。
  3. 接入 Step 3 数学大脑与 System 1 快反射，上线护栏 MVP 视图：
     * 备战期：顶部单条最高优先级原子指令 + PC 快捷键提示（`[F]/[D]/[E]/[1]`）+ 商店两级高亮 + **五大防呆护栏**；
     * 选秀期：顶部散件边际期权价值排序条；
     * 后台：静默落盘每回合结构化遥测 JSONL/SQLite。
* **完成门禁**：在国服 PC 端 `1920×1080` 无边框实盘对局中稳定运行，渲染锁死 60 FPS，零自捕获闪烁、零主线程卡顿，结构化遥测日志完整落盘率 100%。
* **做完后直接进入**：Step 7。

---

### 阶段 D：3D 棋盘精准感知、4×7 空间站位博弈与战略 LLM 合体

#### Step 7：上线 4 点 Homography、2D 锚点下投影、自举 3D 原型与 MAP 自愈对账
* **前置依赖**：Step 5、Step 6。
* **本步做什么**：
  1. 实现一次性 4 角点透视 Homography 标定工具与行相关血条垂直下投影模型，精准反算 28 格棋盘中心与 9 格备战席坐标。
  2. 上线全局 2D 血条/星级徽章与 `16×16` 装备槽（Alpha 掩膜匹配 + 库存守恒校验）锚点检测器。
  3. 运行 `pipelines/train_3d_proto.py`，利用 Step 5 自动提炼的 3D 切片库微调并导出轻量 3D 原型 ONNX 分类器。
  4. 上线 3~5 帧滑窗时序投票与 **MAP 因子图状态对账器**，在每回合两个静止窗口执行绝对重同步自愈，精确还原我方及切屏缓存对手的完整 4×7 棋盘。
* **完成门禁**：在独立保留的王者录像测试集上，静止帧全棋盘/备战席状态对账准确率 `> 96%`（核心弈子、星级与装备归属准确率 `> 99%`）。
* **做完后直接进入**：Step 8。

#### Step 8：上线两阶段 4×7 站位求解器、决赛圈 Maximin 与快捷键侦察闭环
* **前置依赖**：Step 2、Step 7。
* **本步做什么**：
  1. 实现 `core/combat/` 的 **4×7 Axial 六边形微开局与威胁场模拟器**（首轮仇恨、AOE/直线/切后排威胁热力图、光环增益），用于 `< 5ms` 剪枝出 Top-5 候选站位。
  2. 接通第二阶段精核：并发调用 `TFT_GOAT` Tick 引擎在 `< 150ms` 内验证 Top-5 候选站位；并在决赛圈 1v1 场景启用 $K \times M$ **Maximin 混合防御博弈矩阵**。
  3. 打通 **`[1]` 快捷键机会式侦察闭环**：战斗期/关键回合前轻提示刷新下家缓存，自动重算并渲染最优 4×7 站位缩略对比图。
* **完成门禁**：两阶段站位求解总耗时 `< 150ms`；在 20 个典型对抗残局（避吹风/避刺客/主坦吃集火/对角躲技能/决赛圈博弈）中推荐站位 100% 符合高分段逻辑。
* **做完后直接进入**：Step 9。

#### Step 9：接入零参数记忆 Mini-RAG 战略 LLM 与战斗期白话教练复盘
* **前置依赖**：Step 1、Step 3、Step 6。
* **本步做什么**：
  1. 构建确定性 Mini-RAG 上下文拼装器：仅在海克斯三选一与大变阵警报时触发，注入经 Tooltip 解析的涉事英雄精确数值、海克斯原文、符号估值分与同行热力图。
  2. 集成异步 Structured Outputs 调用、**`apiName` 白名单防幻觉校验器**、3s 硬超时自动回退符号估值 Top-1 与 `state_epoch` 过期丢弃。
  3. 在战斗期 HUD 展开 LLM 生成的 **2 句大白话决策解释** 与 **下回合 2PC 转型预演清单**，并在备战期落实 `12s / 5s` 人类双时间锁。
* **完成门禁**：输出 JSON Schema 与 `apiName` 合法率 100%，单局平均调用 `≤ 5` 次，模拟断网/超时场景下系统零卡顿且平稳降级。
* **做完后直接进入**：Step 10。

---

### 阶段 E：残差校准、三层量化评测与跨赛季固化

#### Step 10：训练战斗代理残差校准头（弥合 Sim-to-Real 鸿沟）
* **前置依赖**：Step 5、Step 7。
* **本步做什么**：
  1. 合并 Step 5 王者录像提炼的物理校验回合掉血真值与 Step 6 以来实盘遥测落盘的真实战斗日志，构建高质量监督数据集 `(Board_A, Board_B, Actual_Win, Actual_HP_Loss)`。
  2. 运行 `pipelines/train_combat_cal.py`，为 `CombatNet`（Backend A）与独立排序底座（Backend C）加装轻量线性/MLP 残差校准头，在不增加推理延迟的前提下修正补丁数值偏差。
* **完成门禁**：在保留真实回合验证集上，胜负预测 AUC 相对未校准基线显著提升，平均掉血 MAE 明显收敛。
* **做完后直接进入**：Step 11。

#### Step 11：跑通 L1 / L2 / L3 三层自动化量化评测基准（`eval_benchmark.py`）
* **前置依赖**：Step 8、Step 9、Step 10。
* **本步做什么**：编写并运行 `pipelines/eval_benchmark.py`，一键生成以下三层量化评估报告：
  * **L1 离线王者关键帧基准**：在扩充后的 300+ 王者关键决策帧上评测海克斯、合装、D 牌止损与站位的 Top-1 / Top-3 策略一致率；
  * **L2 8 人无头竞技场万局对抗**：在 `TFT_GOAT` 沙盒中对比规则基线、PPO 及历史版本，验证 AVP、前四率、吃鸡率及统计学显著性（$p < 0.01$）；
  * **L3 实盘影子遥测监控**：统计五大护栏触发分布、玩家采纳率与在线残差漂移告警。
* **完成门禁**：L1 关键决策 Top-3 一致率 `> 80%`；L2 相对前序基线 AVP 取得统计学显著提升；全套自动化评测报告一键输出。
* **做完后直接进入**：Step 12。

#### Step 12：固化新赛季/热补丁标准迁移 SOP 与双端扩展回归验证
* **前置依赖**：Step 11。
* **本步做什么**：
  1. 固化新补丁/新赛季自动化迁移标准作业流程（SOP）：① 运行 `cdragon_sync.py` 刷新双语数据与图标 → ② 核查/补写新赛季专属机制钩子（如新收菜羁绊/赛季机制）→ ③ 用新版本王者录播跑通 `video_refinery.py` 与 `train_3d_proto.py` 重建 3D 原型与 L1 基准 → ④ 运行 `riot_etl.py` 与 `train_combat_cal.py` 刷新战斗代理与残差头 → ⑤ 运行 `eval_benchmark.py` 全绿验收发版。
  2. 验证 `core/` 核心引擎在零代码改动下通过跨配置回归测试；确认 `adapters/jcc_mobile/` 仅需补齐静态映射与 ROI 配置即可复用全套核心大脑。
* **完成门禁**：整套迁移 SOP 脚本化跑通，核心模块 `core/` 零侵入修改，全量测试套件通过。

---

## 八、 三层量化验证与跨赛季迁移动态清单

| 验证层级 | 验证对象 | 数据来源 | 核心验收指标 |
| --- | --- | --- | --- |
| **L1 离线关键帧** | 海克斯 / 合装 / D牌止损 / 站位决策 | `video_refinery.py` 提取的王者第一视角关键帧（300+） | 与王者真实选择的 Top-1 / Top-3 一致率（目标 Top-3 `> 80%`） |
| **L2 无头万局沙盒** | 经济搜索 / 装备期权 / 2PC 转型完整策略 | `TFT_GOAT` 8 人 PettingZoo 沙盒对抗（10,000 局） | AVP、前四吃分率、吃鸡率显著优于 PPO 与规则脚本（$p < 0.01$） |
| **L3 实盘影子遥测** | 视觉准确率 / HUD 延迟 / 战斗残差漂移 | 实盘只读运行落盘的结构化遥测日志 | 渲染稳锁 `60 FPS`、单帧识别 `< 12ms`、实际掉血 MAE 收敛 |
