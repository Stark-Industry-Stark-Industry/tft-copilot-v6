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
