# TFT Copilot V6.0

阶段编号、执行顺序、停机规则和验收要求采用 [AGENTS.md](AGENTS.md)。架构与功能设计见 [V6.0 主策划书](TFT_Neuro_Symbolic_Copilot_Master_Plan.md)。

本工作树使用 `codex/tft-v6` 分支。先前的离线复盘工程保存在同级 `tft_copilot` 目录的 `main` 分支，基线提交为 `545fd02`。该目录内的原始录像和验收产物供后续按阶段核对。

## Step 0 验证

在项目根目录执行以下命令，可验证目录、构建配置和包导入。视觉、沙盒、数据、训练和界面依赖按功能分组，随对应阶段验证。

```powershell
py -3.13 -m venv .venv
& ./.venv/Scripts/python.exe -m pip install ".[dev]"
& ./.venv/Scripts/python.exe -m pytest -q
```

2026 年 12 月 2 日，在 Windows 上用 Python 3.13.5 安装构建产物后，12 项 pytest 检查全部通过，`pip check` 通过。项目目录外的独立解释器检查确认 11 个包均可从安装环境导入。

## Step 1 数据同步与验证

从项目根目录执行。重复同步时为 `--output` 指定新目录，避免混入旧缓存。

```powershell
& ./.venv/Scripts/python.exe -m pip install ".[data,dev]"
& ./.venv/Scripts/python.exe -m adapters.tft_pc.cdragon_sync --output runs/step1-set19 --legacy-patch 16.23 --legacy-set 18 --official-export 16.23.1 --active-set 19
& ./.venv/Scripts/python.exe -m pytest -q tests/test_step1_schema_dsl.py
```

同步产物 `catalog.json` 是当前 Set 19 双语目录，`manifest.json` 记录源文件、图标数量和 SHA-256。官方地址路径为 `16.23.1`，程序通过两种语言的 `Standard19` 记录及同一批英雄键确认赛季。四个售价 7 金的传奇英雄使用官方五费层级。CommunityDragon 双语提取及规则源为 Set 18，留存于同一批缓存。 [当前赛季官方英雄 JSON](https://ddragon.leagueoflegends.com/cdn/16.23.1/data/en_US/tft-champion.json) · [官方赛季与传奇费用说明](https://teamfighttactics.leagueoflegends.com/en-gb/news/game-updates/teamfight-tactics-patch-19-1/) · [CommunityDragon 16.23 双语源](https://raw.communitydragon.org/16.23/cdragon/tft/)

本批的合成矩阵有 64 个单元格与 36 组无序配方，装备和散件均与 Set 19 活跃 ID 对齐。配方组成来自 CommunityDragon Set 18。当前官方导出提供强化描述，英雄、装备和羁绊条目缺少技能变量或描述。解析器会在保留原文的同时记录无法求值的变量。已从公开游戏导出提取并验证的商店概率和共享卡池配置位于 `core/dsl/rules/set18-16.23.json`，加载其他赛季时使用独立配置。 [Set 18 游戏数据](https://raw.communitydragon.org/16.23/game/data/maps/shipping/map22/map22.bin.json)

单卡边际 DPS 使用可复现的攻速、抗性、暴击与周期回蓝公式，按稳态估值。上游角色专属技能事件由后续战斗后端处理。 [攻速与属性公式](https://github.com/carsonhu/tftsimulator/blob/071a90a7b4097bcdf78f4e2133f2555a5c16dc49/stats.py) · [伤害与回蓝公式](https://github.com/carsonhu/tftsimulator/blob/071a90a7b4097bcdf78f4e2133f2555a5c16dc49/champion.py)

## Step 2 战斗沙盒与对局采集

在项目根目录准备 Step 1 缓存后执行以下命令。TFT_GOAT 仅下载固定提交的沙盒、战斗引擎、模型定义及其依赖源码，每个文件都校验 Git blob 哈希。

```powershell
& ./.venv/Scripts/python.exe -m pip install ".[sandbox,combat,data,dev]"
& ./.venv/Scripts/python.exe -m adapters.tft_pc.goat_source
& ./.venv/Scripts/python.exe -m pytest -q -s tests/test_step2_combat_etl.py
```

应用代码使用沙盒前，将 `runs/step2-goat-source/src` 加入当前进程的 `PYTHONPATH`。实例化 `GoatBridge` 时传入 Set 18 规则、双语参考目录和原始英文 JSON。桥接使用实际目录成员资格校验 ID，Set 18 数据里也存在 `DA_` 前缀。购买价格与共享池层级独立，沙盒按层级加载卡池与商店概率。上游 Set 17 专属神祇轮次已停用。八人环境仍沿用上游宏观回合和升级机制，Set 18 专属技能与机制的完整性有待专项验收。 [固定的 TFT_GOAT 上游提交](https://github.com/MielPopsssssss/TFT_GOAT/tree/d5358e9402569f745bea81b61c5aed0500c57d66)

后端 A 的无权重路径导出结构一致的初始 ONNX，输出仅用于验证推理链路。后端 B 执行六边形 Tick 模拟。后端 C 使用独立的 Bradley–Terry 评分和单卡边际 DPS。当前 Set 19 官方静态目录仅提供名册、层级和资产，实盘评分需要补齐同赛季战斗数值并取得留出对局。

在当前终端注入 `RIOT_API_KEY` 后执行下面的命令。将补丁示例改为当前 `info.game_version` 的主补丁前缀。默认采集韩服、美服与西欧服，共用一组限流器。可用 `--platform kr --routing asia` 采集单服。

```powershell
& ./.venv/Scripts/python.exe -m adapters.tft_pc.riot_etl --database runs/step2/riot.sqlite --game-version 16.23
```

SQLite 留存对局快照、每名玩家的名次、最后生存回合与等级。配对只使用同局且最后生存回合相差至多三轮的终局样本。名次标签表示同局终局排序。

## Step 3–6 本地运行与验收

保留当前工作树和已有 Step 1 缓存。Windows Python 3.13 环境依赖和检查命令如下。

```powershell
$py = "./.venv/Scripts/python.exe"
& $py -m pip install -e ".[sandbox,combat,data,vision,overlay,train,dev]"
& $py -m pip check
& $py -m pytest -q
& $py -m pipelines.sandbox_benchmark --games 200 --seed-start 2048 --workers 5 --output runs/step3/arena.json
```

独立验证集应来自不同场录像或不同对局。原型 NPZ 使用 `x`（归一化 RGB、NCHW）和 `y`（类索引）。训练与验证必须采用相同标签表。校准 NPZ 的 `x` 前两列依次为基础胜负 logit 和掉血估值，可以附加已对齐的局面数值特征。其 `y` 两列为实际胜负和实测掉血。带基线特征的炼油结果会导出校准 NPZ。

在显卡机器上安装与驱动匹配的 CUDA 版 PyTorch，再从项目根目录执行以下命令。命令中的路径是输入约定。训练和验证档案按不同录像或对局制作。使用 `--resume runs/proto/proto3d.pt` 等路径可续训，并将 `--epochs` 设置为大于检查点轮数的目标值。 [PyTorch 安装入口](https://pytorch.org/get-started/locally/)

```powershell
& $py -m pipelines.video_refinery --video inputs/master.mp4 --vision inputs/vision.json --anchors inputs/anchors.json --catalog runs/step1-set19/catalog.json --output runs/refinery
& $py -m pipelines.train_3d_proto --train inputs/proto-train.npz --val inputs/proto-val.npz --labels inputs/proto-labels.json --device cuda --output runs/proto
& $py -m pipelines.train_combat_cal --train inputs/combat-train.npz --val inputs/combat-val.npz --device cuda --output runs/combat
& $py -m adapters.tft_pc.hud --vision inputs/vision.json --catalog runs/step1-set19/catalog.json --telemetry runs/hud
```

`vision.json` 至少提供 `phase`，其模型规格包含 `weights`（相对于配置的 ONNX 路径）和 `labels`（模型输出顺序，对应八个 `FsmState` 值）。可选 `threshold`、`size`，以及其他独立模型规格 `shop`、`home_badge`、`return_home`、`opponents`、`swords`、`bench`、`board`、`rival_board`、`items`、`augments`、`augment_pillar`、`star_flash`、`combat_result`。数字模型使用 `digits` 指定相对 ONNX 路径。可用 `regions` 指向实录重新标定的 ROI JSON。单位标签采用 `apiName@星级` 或 `EMPTY`，装备在来源有独立证据时可采用 `apiName@PVE_ORB` 等标签。备用的中文 OCR 使用真实静态目录查找名称。

`anchors.json` 将 ROI 名称映射到实录参考图像的相对路径，例如 `{"gold":"anchors/gold.png","stage":"anchors/stage.png"}`。如已有带时标的独立识别结果，可通过 `--observations` 提供 JSONL。每行含 `state` 和 `quality`，可附 `rival_board`、`combat_won`、`star_flash`、`offered` 和 `baseline_features`。真实排位验证还需 Riot 密钥及同赛季战斗数据。Set 18 的沙盒规则和当前 Set 19 的目录分开使用。未配真实模型时，CPU 冒烟可使用以下入口。

```powershell
& $py -m pipelines.train_3d_proto --dummy --epochs 1 --device cpu --output runs/step6/proto
& $py -m pipelines.train_combat_cal --dummy --epochs 1 --device cpu --output runs/step6/combat
& $py -m pipelines.eval_benchmark --dummy --output runs/step6/metrics.json
```

## Step 7 棋盘标定与留出录像评测

用实际录播帧标定当前棋盘皮肤和界面位置。从玩家视角，由下往上编号棋盘四行，每行从左往右编号七列。交互工具依次采集四个角格的脚底、九个备战席格中心和各行的血条垂直偏移。

```powershell
& $py -m adapters.tft_pc.board_geometry --image inputs/calibration-frame.png --output inputs/board-geometry.json --inspect runs/step7/anchors.json
& $py -m pipelines.eval_board_capture --video inputs/holdout.mp4 --vision inputs/vision.json --catalog runs/step1-set19/catalog.json --labels inputs/board-holdout.jsonl --output runs/step7/accuracy.json
```

在已有 `vision.json` 中添加 `board3d`。其 `geometry` 指向标定 JSON，`prototype` 使用原有模型规格并支持将 `labels` 指向 3D 训练脚本的标签文件。实录上测量 HSV 筛选上下界以及血条宽、高的相对范围，分别存入 `hsv_bounds`（两组 HSV 值）及 `health_bar_size`（最小宽、最大宽、最小高、最大高）。可覆盖 `vote_frames`（3–5）和 `min_confidence`。可选 `item_slots` 接受最多三个基于血条中心的相对矩形。其识别模板来自目录中的官方 PNG。可选 `trait_counts` 接受一个独立模型，其分类标签采用 `apiName@人数|apiName@人数`，仅在知道羁绊准确人数时提供给对账器。

留出标注每行为一个 JSON 对象，含 `timestamp_ms`、`board`，自家样本另含九槽 `bench`，对手样本提供 `player`。报告同时计算全格、整帧和已占用格并集的准确率，以便区分分类表现和空格占比。适配器可在已有 2D 识别链运行。当前公开 Set 13 样本只用于视觉定位探针。Set 19 模型训练和保留录像验收使用同赛季真实数据。

## Step 8 站位与侦察

HUD 会在缺少有效对手快照时显示 `[1]` 侦察提示，玩家自行切屏。视觉层依据 `opponents` 识别到的目标刷新缓存，异步决策收到变化后重新计算，回到己方后显示当前和建议站位。倒计时低于 12 秒时只保留单枚换位，低于 5 秒清除换位建议。可在 `vision.json` 配置 `alive_opponents` 来读取确切的存活对手列表，标签用 `|` 分隔。确认只剩一名对手后，求解最多 6×4 的 Maximin 混合防守，每轮固定一次抽样。

粗筛用轴坐标开局威胁和有限换位搜索。Set 18 可使用相同赛季的真实 Tick 引擎进行并发排序，命令需同时提供 `--goat-source runs/step2-goat-source/src`、`--goat-raw runs/step1-set19/sources/communitydragon/en_us.json`、Set 18 规则和双语参考目录。Set 19 与 Tick 超时时使用具有位置信息的开局战斗代理。可用 `--position-profiles` 注入本赛季角色和能力类型。JSON 顶层包含 `set_number` 和 `units`。后者按 `apiName` 索引，支持 `role`、`power`、`reach`、`pattern`（`line` 或 `cone`）、`jumps`、`zephyr` 和 `aura`。当前 Set 19 静态目录的未知能力依靠战斗角色默认估计。

真实阶段 7 对账可在 `board3d.emblem_traits` 提供已确认的纹章关联。独立的 `equipment_inventory` 视觉分类标签采用 `装备ID@全队库存上限|装备ID@全队库存上限`。只有观察到全队或局面库存上限时才使用此信息，装备栏内的散件数量不可直接当作全队库存。

## Step 9–12 封板与迁移

策略服务默认使用符号估值。可传 `--llm-endpoint` 和 `--llm-model` 连接支持 Chat Completions JSON Schema 的 HTTPS 供应商，密钥从当前进程的 `TFT_LLM_API_KEY` 读取。策略证据只来自当前对局和同赛季目录，3 秒截止，最多 5 次每局。可用 `--strategy-data` 提供同赛季 `augment_payoffs`，每个强化的值为 `AugmentPayoff` 条目数组。未配置或模型失败时使用符号结果。真实遥测可用 HUD 的 `--match-id` 与同一录像标注共用标识，以便跨来源按局去重并隔离训练集。

### 五步迁移 SOP

1. **同步静态包**　为新补丁创建独立输出目录。使用 `cdragon_sync` 下载当前赛季双语目录、图标和源文件清单。标记原始 CommunityDragon 与官方导出分别对应的赛季。
2. **校验赛季规则**　提供同赛季 `SeasonRules`。迁移脚本核验目录赛季和 1–5 共享卡池层级。商店售价、玩法层级和 Set 18 沙盒配置分别维护。可用 `--dry-run` 离线检查步骤和输入隔离。
3. **炼油与原型训练**　使用真实同赛季录像、标定帧、视觉配置和锚点，按对局划分训练/独立留出集。对多个录像的原型标签重新索引后训练并导出 ONNX。带独立识别记录的录像可附 `observations`，用结构化结果完成上游未提供的识别。
4. **排位与残差校准**　在启动终端配置 `RIOT_API_KEY`，拉取指定主补丁并 SQLite 去重。校准从物理验证后的训练录像与训练遥测提取，A、C 分开训练，按对局留出内部验证。若记录已经附带 `baselines.A` 和 `baselines.C`，可直接使用；否则需要同赛季合格基线模型。仓内默认 CombatNet 词表目前只适配 Set 18。Set 19 校准需提供其训练模型生成的 A 特征，并提供 C 特征或可用的同赛季战斗属性目录。初始 ONNX 和模拟头仅用于冒烟测试。
5. **评测与发布判断**　运行独立 Set 18 八人沙盒与同赛季 L1、L3 评测。同时输出 JSON 与 Markdown，核对 L1 覆盖、L2 同局显著性与 L3 遥测后验。空缺指标保持空值。真实局未验证时保留部署验证项。

```powershell
& $py -m pipelines.migrate_season --config inputs/set19-migration.json --output runs/set19-release --dry-run
& $py -m pipelines.migrate_season --config inputs/set19-migration.json --output runs/set19-release
& $py -m adapters.tft_pc.hud --vision inputs/vision.json --catalog runs/set19-release/static/catalog.json --rules inputs/set19-rules.json --telemetry runs/set19-live
```

配置顶层包含 `set_number`、`rules`、`communitydragon_patch`、`riot_patch`、`vision`、`anchors`、`train_recordings`、`validation_recordings`、`sandbox_set18` 和 `sandbox_source`。各录像条目用 `match_id`、`video` 及可选 `observations`。可配置 `official_export`、`communitydragon_set`、`device`、`sandbox_games`、`training_telemetry` 和独立的 `telemetry`。需要同一赛季的已训练 GOAT 模型时，可额外设置 `combatnet`、`goat_source`、`goat_raw`。路径相对配置文件，密钥由环境进程提供。

L2 单独复跑可用以下命令。L1 和 L3 接收重复的 `--l1`、`--l3`，后者也支持 SQLite。带对应真实校准头时可传 `--calibration-a`、`--calibration-c` 以核算掉血残差漂移。

```powershell
& $py -m pipelines.sandbox_benchmark --games 200 --seed-start 4096 --workers 5 --output runs/step11/arena.json
& $py -m pipelines.eval_benchmark --l2 runs/step11/arena.json --output runs/step11/benchmark_report.json
```
