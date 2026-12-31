# 杀戮尖塔 2 — JEV（Slay the Spire 2）

**我们在单张 RTX 4090 上对本地大语言模型 Qwen3.5-9B 进行后训练，让它操控铁甲战士打通了《杀戮尖塔 2》进阶 10（A10）。** 这次首通发生在开发种子 [D33](evaluation/run.json)。模型执行了 780 个动作，击败 4 个 Boss，包括第三幕连续两场 Boss 战。陌生种子上的胜率仍待验证。

实验从本地 Qwen3.5-2B 冷启动开始。七轮配方实验在同一组 20 个开发种子上累计运行 140 局，均未通关。随后将选定的 24,000 条基础训练数据迁移到 9B，独立初始化 LoRA 和打分头，并针对 9B 自身轨迹进行两轮纠偏。

[JEV 决策程序](HARNESS.zh-CN.md)把玩家可见的游戏状态和合法动作组织成候选输入。本地模型对候选动作联合打分，程序执行允许范围内得分最高的动作。

**没有 [YuuLuo 的 SpireNet](https://github.com/YuuLuo/spirenet)，就没有这次通关。** SpireNet 提供无界面宿主、公开状态与合法动作接口，以及负责训练监督的 S49 铁甲战士策略。感谢 YuuLuo 和所有上游贡献者。

[观看一分钟决策回放](https://oceanrama.github.io/SlayTheSpire2-JEV/zh.html) · [决策 Harness](HARNESS.zh-CN.md) · [从 2B 到 9B](SCALING.md) · [训练数据](DATASET_CARD.md) · [历代成绩](BENCHMARKS.md) · [English](README.md)

[![剩余 15 点生命时，JEV 先出欺凌，再出重锤+。右侧显示候选动作概率和 S49 建议。点击观看一分钟回放。](demo/D33-decisions-zh.webp)](https://oceanrama.github.io/SlayTheSpire2-JEV/zh.html)

**15 点生命，最后两次出牌。** [第 774 步](evaluation/decisions.jsonl#L775)，S49 建议打出重锤+，JEV 选择了欺凌（28.94%），造成 33 点伤害。首领剩余 69 点生命。[第 775 步](evaluation/decisions.jsonl#L776)，重锤+（27.40%）略高于大奖+（26.36%），成为最后一击。

绿色标出实际执行的动作，百分比表示 JEV 分配给各动作类的概率。S49 只记录建议。[一分钟剪辑](https://oceanrama.github.io/SlayTheSpire2-JEV/zh.html)保留了两场战斗 96 次决策中的 32 次。[无图表原版录像](demo/D33-60s.mp4)

## 快速验证

在 Python 3.11 或更新版本中运行以下命令。决策回放只使用标准库，无需游戏和 GPU。

```sh
git clone https://github.com/OceanRama/SlayTheSpire2-JEV.git
cd SlayTheSpire2-JEV
python -m harness --step 774
python -m harness --step 775
python -m harness --step 89
python -m harness
python verify.py
python benchmarks.py
```

第 775 步展示无规则干预时的动作排序。第 89 步展示奖励菜单的防循环规则如何改变执行动作。完整回放从归档概率和投影记录重算分组、屏蔽和选择，逐步核对实际执行动作。[决策流程与接口](HARNESS.zh-CN.md)

公开版包含训练核心、决策适配器、压缩特征、教师标签、样本权重及评测记录。原始游戏文本、模型参数和完整游戏运行环境未随仓库发布，因而无法单独重训通关模型或在游戏内复现整局。安装 NumPy 后可运行 `python ranker.py pilot` 训练压缩特征基线，安装 PyTorch 后可运行 `python test_core.py` 核对梯度。

## 开发集结果

| 开发集 | v9d 胜 / 死亡 / 未决 | pilot 胜 / 死亡 / 未决 |
| --- | ---: | ---: |
| [Dev20](evaluation/dev20.csv) | 0 / 18 / 2 | 0 / 16 / 4 |
| [D21–50](evaluation/pairs.csv) | 0 / 23 / 7 | **1 / 27 / 2** |

两组均无缺失。D33 的基线在第 24 层触发房间限步，胜负未知。双方都有确定终局的 23 对全部双败。**可以确认一次完整通关，尚不能证明续训提高了胜率。**

- D33 击败了 7 个精英和 4 个 Boss。S49 只记录独立建议，没有替换学生动作。奖励菜单防循环规则改变了 17 步首选。
- 胜局在 v0.114.0 无界面引擎中完成。录像在 v0.115.0 客户端分别载入两场战斗回放，逐步比对 55 + 41 个动作。第 711 步钢笔尖计数显示有 10 与 0 的差异，实际动作一致。短片经剪辑、无声。

## 从 2B 到 9B

2B 使用初版数据训练一轮和两轮后，分别有 3/20 和 4/20 局通过第一幕。调整场景覆盖、地图决策权重及选牌上下文后，v4b 从新适配器开始训练一轮，通过第一幕的局数为 6/20。

v6 在初始训练中混入 5,000 条学生轨迹样本，通过第一幕 3 局。v7 从 v4b 继续训练，在第二阶段的 20,000 条中加入 2,000 条纠偏样本，通过第一幕 7 局。v8 再训练 10,000 条后回落到 6 局。多项实验条件同时变化，这些结果用于选择后续训练方案，不能单独证明某一配比最优。

**冷启动指在各自预训练好的底座上新建任务适配器和打分头。** 9B 没有加载 2B 权重。两次基础训练的有序数据索引 SHA-256 一致，9B 首次运行的已读样本数为 0。[七轮逐局记录](evaluation/recipe_search.csv) · [训练回执摘要](evaluation/lineage.json)

## 训练方法

1. **教师采样。** 使用 SpireNet S49 采集三幕公开局面、全部合法动作、教师概率和实际执行行。模型输入排除未揭示信息、未来结果与教师答案。
2. **候选动作排序。** 沿用 [Open-Jev](https://github.com/Zefan-Cai/Open-Jev) 的候选打分方法，合并等价动作并累加概率。例如两行等价动作分别占 30% 和 25%，合并后该类的目标概率为 55%，另一类为 45%。候选共享菜单，模型从最后一个有效 token 的隐藏状态计算标量分数。
3. **单卡训练。** 冻结 BF16 主干，训练 rank 8 的 LoRA 和标量打分头。损失为软标签交叉熵加 0.1 倍 Brier 平方误差和。每四个决策执行一次 AdamW 更新。共享前缀、分块打分、全菜单归一化并逐块重算梯度，以适应 24 GB 显存。
4. **学生轨迹纠偏。** 使用学生实际动作推进游戏和历史，请 S49 对学生访问的局面标注完整分布。第一次纠偏选出的 600 条里有 385 条学生实际执行行与教师首选行不同。第二次优先选取动作类别不一致或 KL 至少 0.30 的局面。

| 阶段 | 教师轨迹 T | 学生轨迹 A | 更新次数 | 样本权重 |
| --- | ---: | ---: | ---: | --- |
| 三幕基础训练 | 24,000 | 0 | 6,000 | 按局面加权，均值 1 |
| 第一次纠偏 v9d | 2,600 | 600 | 800 | T 为 1，A 为 1.35，再归一化 |
| 第二次纠偏 pilot | 1,280 | 320 | 400 | 每个决策等权 |

三阶段共 28,800 次训练曝光、24,920 个不同局面和 7,200 次参数更新。D33 仅用于开发评测。[训练细节](METHOD.md) · [模型卡](MODEL_CARD.md) · [数据字典](data/README.md)

## 项目进展与后续研究

| 日期（太平洋时间） | 里程碑 |
| --- | --- |
| 2026-12-30 | 第一次打通 A10 双 Boss，发布 [v0.1.0](https://github.com/OceanRama/SlayTheSpire2-JEV/releases/tag/v0.1.0)，分享训练核心、数据和实机回放。 |
| 2026-12-29 | 完成 24,000 条基础训练的验收和第一轮 3,200 条纠偏。两个版本在 Dev20 都没通关。 |
| 2026-12-27 | 最初的 7,600 条版本，在 Dev20 里有 1 局过了第一幕。 |
| 2026-12-23 至 26 | 用 2B 比较三幕数据配方，比较重复训练、重新配比和分阶段纠偏。 |

Pilot 在 Dev20 比 v9d 多通过第一幕 1 局，在 D21–50 少通过 1 局。后一个面板中，Pilot 进入第二幕 Boss 战 5 次，获胜 1 次。下一步将分别评估到达 Boss 和击败 Boss 的能力，再通过独立种子检验通关率。[研究计划](ROADMAP.md) · [评测限制与版本差异](BENCHMARKS.md)

欢迎[反馈复现问题或提出实验建议](https://github.com/OceanRama/SlayTheSpire2-JEV/issues/new/choose)。[贡献说明](CONTRIBUTING.md) · [模型卡](MODEL_CARD.md) · [数据卡](DATASET_CARD.md) · [如何引用](CITATION.cff) · [版本记录](CHANGELOG.md)

[《杀戮尖塔 2》Steam 页面](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/) · [致谢与上游项目](CREDITS.md) · [许可](LICENSE)

原创代码和数据供非商业研究与分享。**商用须事先获得 OceanRama 书面许可**，可通过 [GitHub Issues](https://github.com/OceanRama/SlayTheSpire2-JEV/issues) 联系。上游项目与游戏素材保留各自权利。
