# TFT Copilot V6.0

当前停在 Step 0 的验收节点。阶段编号、执行顺序、停机规则和验收要求采用 [AGENTS.md](AGENTS.md)。架构与功能设计见 [V6.0 主策划书](TFT_Neuro_Symbolic_Copilot_Master_Plan.md)。

本工作树使用 `codex/tft-v6` 分支。先前的离线复盘工程保存在同级 `tft_copilot` 目录的 `main` 分支，基线提交为 `545fd02`。该目录内的原始录像和验收产物供后续按阶段核对。

## Step 0 验证

在项目根目录执行以下命令，可验证目录、构建配置和包导入。视觉、沙盒、数据、训练和界面依赖按功能分组，随对应阶段验证。

```powershell
py -3.13 -m venv .venv
& ./.venv/Scripts/python.exe -m pip install ".[dev]"
& ./.venv/Scripts/python.exe -m pytest -q
```

2026 年 12 月 2 日，在 Windows 上用 Python 3.13.5 安装构建产物后，12 项 pytest 检查全部通过，`pip check` 通过。项目目录外的独立解释器检查确认 11 个包均可从安装环境导入。

## 实盘范围

Riot 的 TFT 开发者政策将根据局内状态生成实时动态建议、指示玩家行动和追踪对手列为不获批准的用途。涉及实盘的设计会进入单独的范围核对。公共规则、静态数据、沙盒和录像验证可在前置阶段进行。 [Riot TFT 开发者政策](https://developer.riotgames.com/docs/tft#game-policy)
