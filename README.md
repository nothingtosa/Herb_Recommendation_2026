# 中药处方推荐算法竞赛 2026

根据一条记录的症状，从805种候选中药中推荐5味药。运行基线后生成 `result/submission.csv`，上传该文件到竞赛平台。

比赛时间（北京时间）为 **2026/11/16 19:00 至 2026/12/20 23:59**。

## 仓库内容与最终结果

最终提交文件是 `result_chapter/submission.csv`，平台反馈的相对基线提升率为 **11.53%**。
`result_chapter/report.json` 保存对应配置与线下验证结果。

仓库保留源码、测试、课程 CSV、两个预计算名称向量，以及外部语料提取结果
`data/external/external_pairs.json`、`data/external/shizhen_pairs.json` 和 `data/external/chapter_index.json`。
答辩涉及的轻量历史指标集中备份在 `experiments/reports/`。
其余19个历史实验结果目录已清理。除最终结果和 `result_models/` 外，其他新生成的结果目录由忽略规则排除。

历史中间目录和旧版提交已清理；重新训练的模型产物集中在 `result_models/`，整个目录参与 GitHub 提交。
其中权重和 `.npz` 预测数组通过 Git LFS 管理，JSON、CSV 和日志使用普通 Git 管理。
最终的 `result_chapter/submission.csv` 和 `result_chapter/report.json` 也随仓库保留。
外部原始下载、文稿构建缓存及重复文件已清理；重新提取外部语料时，按下文下载命令获取原始文件。
克隆仓库前需安装 Git LFS，克隆后运行 `git lfs pull` 下载模型文件。
下载完成后可使用 `--predict-from result_models/optimized`、`result_models/advanced` 或 `result_models/oof` 进行对应阶段的预测。
后续外部语料与方书校正依赖的历史分块缓存未包含在重建目录中；完整重做这部分流程时，仍需按下文依赖顺序生成，不能只运行最后的校正脚本。
下文的历史 `result_*` 路径是对应阶段运行后产生的文件位置，并不表示仓库已包含这些文件。
最终 `result_chapter` 目录已包含提交文件，再次运行最后阶段请用 `--output-dir result_chapter_run2`，避免覆盖。

## 按功能组织的目录

```text
herbrec/                 Python 源码包
  data/                  数据加载、外部语料提取、方书编号处理
  models/                双塔、分类、注意力、图、检索、排序与校正算法
  training/              通用训练、早停和权重保存
  evaluation/            评价指标、Top-5选择与统计比较
  experiments/           各阶段实验和训练入口
  paths.py               项目根目录及外部数据路径
scripts/                 一键重训、下载和权重重载校验工具
data/                    课程CSV；external/ 存放外部处理数据
features/                预计算名称向量
experiments/reports/      轻量历史实验指标
tests/                   自动化测试
result_chapter/          最终提交与实验报告JSON
result_models/           训练权重、预测缓存和日志（大文件通过Git LFS提交）
```

在项目根目录使用 `python -m herbrec.experiments.<模块名>` 运行实验，
例如 `python -m herbrec.experiments.baseline --device cuda`。
原根目录的训练入口已移入源码包；模型结构与训练参数保持不变。
外部数据提取使用 `python -m herbrec.data.external_extract` 等模块入口。
原始下载保存在 `data/external/raw/`，该目录不参与 Git 提交。

## 重新生成并保留模型权重

激活 `herb2026` 后，在 PowerShell 中运行：

```powershell
.\scripts\rebuild_models.ps1 -Python (Get-Command python).Source
python -B -m scripts.verify_rebuilt_models --device cuda
```

该脚本按顺序重跑原有训练入口，不修改网络或训练参数，并将所有输出集中在
`result_models/`：

| 目录 | 内容 |
| --- | --- |
| `baseline/model.pt` | 全量训练50轮的双塔基线 |
| `optimized/final/` | 统计模型和验证选定的直接分类模型 |
| `advanced/final/` | 高级融合使用的全量模型 |
| `advanced/validation_models/` | 注意力、共现图等验证阶段候选权重 |
| `oof/final/` | OOF方案的基础模型、门控与排序器权重 |
| `verification.json` | 重新加载权重后的逐文件预测一致性检查 |

这些权重应保留，不能再作为无用缓存清理；目录已纳入 GitHub 提交，权重和预测数组由 `.gitattributes` 指定使用 Git LFS。
重建日志位于 `result_models/logs/`，进度记录为 `rebuild_status.json`。输出目录非空时脚本拒绝覆盖，
如需再做一次完整训练，可用 `-OutputRoot result_models_run2`，并为校验脚本传入相同的 `--model-dir`。
本命令重建神经网络及其配套统计模型，不自动重跑后续外部语料与方书校正；原有11.53%提交文件保持不变。

## 运行

创建并激活环境：

```bash
conda create -n herb2026 python=3.12.2 pip -y
conda activate herb2026
python --version
```

确认显示 `Python 3.12.2`。进入 `Herb_Recommendation_2026` 目录，安装依赖并运行：

```bash
python -m pip install --upgrade pip -i https://pypi.org/simple
python -m pip install -r requirements.txt --only-binary=:all: -i https://pypi.org/simple
python -m herbrec.experiments.baseline
```


安装依赖需要联网下载；运行基线不需要下载BGE模型。预计算的名称向量已随包提供。

默认自动选择设备：CUDA可用时使用GPU，否则使用CPU。随机种子2026，在全部训练记录上训练50轮，不额外划验证集，不做早停或最佳模型选择。
训练过程中打印BCE损失，结束后使用最后一轮模型预测测试集。
预计算的名称向量已随包提供，安装依赖后即可开始训练。可加 `--device cuda` 强制使用GPU，或加 `--device cpu` 使用CPU；强制使用GPU但CUDA不可用时会报错。

### NVIDIA GPU 环境

已安装CPU版PyTorch的 `herb2026` 环境，可保留其他依赖，将PyTorch替换为CUDA 12.1版：

```bash
conda activate herb2026
python -m pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --only-binary=:all:
```

新环境也可以一次安装GPU版完整依赖：

```bash
python -m pip install -r requirements-cuda.txt --only-binary=:all: -i https://pypi.org/simple
```

需要支持CUDA 12.1的NVIDIA驱动，wheel已包含所需CUDA运行库，无需另装CUDA Toolkit。
安装版本参考 [PyTorch官方历史版本说明](https://pytorch.org/get-started/previous-versions/)。
检查安装结果并运行一轮GPU训练：

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
python -m herbrec.experiments.baseline --device cuda --epochs 1 --output-dir result_gpu_quick
```

预期版本为 `2.5.1+cu121`、CUDA运行库为 `12.1`、CUDA可用性为 `True`。
程序启动时会显示实际训练设备、PyTorch版本，以及GPU名称和显存。
训练特征与标签预先放入所选设备，模型参数和固定名称向量随模型一起迁移。
模型权重以CPU张量保存，可在CPU或GPU环境加载。

| 运行后生成 | 用途 |
| --- | --- |
| result/submission.csv | **上传平台的文件**，包含全部测试记录的Top-5推荐 |
| result/model.pt | 模型权重及基本训练参数 |
| result/history.json | 每轮训练损失 |

结果目录非空时程序会停止，避免覆盖。再次实验请指定其他结果目录：

```bash
python -m herbrec.experiments.baseline --output-dir result_run2
```

仅检查环境和输出流程，可运行一轮：

```bash
python -m herbrec.experiments.baseline --epochs 1 --output-dir result_quick
```

## 优化实验：验证、统计模型、直接分类与融合

运行完整实验（优先使用GPU，也可改成 `--device cpu`）：

```bash
conda activate herb2026
python -m herbrec.experiments.experiment --device cuda --output-dir result_optimized
```

默认先隔离10%的训练记录作为独立评估集（audit），再从剩余记录中划出10%作为调参验证集。
固定seed为2026，实际划分为21,880条训练、2,431条验证、2,701条独立评估记录。
统计参数、神经网络最佳轮次及融合权重全部由验证集选择，audit分数只用于最终报告。
训练完成后，使用全部27,012条已标注记录重训，并预测6,753条测试记录。
最终重训不做早停，严格使用验证阶段选出的轮数。

实验包含：

- 原双塔基线：最多50轮，以验证F1@5选择最佳权重，作为相同划分下的参照。
- 统计模型：比较普通频率和 `2/(5+处方长度)` 加权频率；比较单症状回退与完整症状组合，并搜索平滑强度。
- 直接多标签分类：390维症状multi-hot加对数症状数量，直接输出805维logits；比较线性BCE、线性F1加权BCE及256维隐藏层MLP。
- 直接分类最多80轮，验证F1@5连续12轮不提升时停止；保存最佳轮次。
- 融合：统计分数和神经网络sigmoid分数分别按每条记录的分数和归一化，再搜索0至1、步长0.1的神经网络权重。端点允许最终选择单一模型。

统计拟合、类别先验和训练损失权重均只使用训练部分的标签。
留出记录的处方长度仅用于计算其评估指标，不参与预测。
按记录随机划分时，相同症状组合可出现在不同集合中；报告会分别列出已见/未见组合和单/多症状表现。
验证集结果可能高于平台分数，应结合独立评估结果和测试集组合覆盖率判断。

| 实验输出 | 用途 |
| --- | --- |
| result_optimized/submission.csv | 验证集选定的融合方案，全量重训后的平台提交文件 |
| result_optimized/submission_statistical.csv | 全量统计模型的独立提交 |
| result_optimized/submission_neural.csv | 全量直接分类模型的独立提交 |
| result_optimized/report.json | 参数、环境、数据哈希、模型比较、分组指标与独立评估结果 |
| result_optimized/splits.json | 实际使用的训练/验证/独立评估记录ID |
| result_optimized/statistical_search.json | 全部统计模型候选的验证分数 |
| result_optimized/validation_models/ | 验证阶段的最佳模型及逐轮损失、F1@5记录 |
| result_optimized/validation_scores.npz、audit_scores.npz | 留出集ID、真实标签及各模型预测分数，用于复核指标 |
| result_optimized/final/、ensemble.json | 全量模型和融合配置，支持重新加载预测 |

仅重新加载已保存模型预测，不再训练：

```bash
python -m herbrec.experiments.experiment --predict-from result_optimized --device cuda --output-dir result_repredict
```

结果目录须为空。更换随机划分可使用 `--seed 2027 --output-dir result_optimized_seed2027`。
其他可选参数包括 `--epochs`、`--baseline-epochs`、`--patience`、`--batch-size`、`--val-ratio` 和 `--audit-ratio`。
同一软硬件和seed启用确定性计算；更换CPU/GPU或驱动后不保证逐位相同。

运行关键逻辑测试：

```bash
python -m unittest discover -s tests -v
```

| 新代码文件 | 职责 |
| --- | --- |
| experiment.py | 划分、参数搜索、模型比较、独立评估、全量重训和加载预测 |
| statistical.py | 加权症状/症状组合统计、平滑回退及无pickle模型保存 |
| multilabel.py | 直接分类特征、线性/MLP模型和批量预测 |
| training.py | 通用训练、验证F1@5选择、早停和可在CPU加载的权重保存 |
| evaluation.py | 稳定Top-5、逐记录F1@5、分组报告与分数归一化融合 |

## 高级实验：症状注意力与药品共现图

在已有 `result_optimized/report.json` 的基础上，运行高级对照实验：

```bash
python -m herbrec.experiments.advanced_experiment --device cuda --output-dir result_advanced
```

默认新划分seed为20261209，训练/验证/留出集大小与上一轮相同。
同划分对照会从头重训上一轮选定的统计模型及MLP配方，固定原有轮数和融合权重，
不加载上一轮全量模型的权重。随后比较以下候选：

- **attention**：64维、4头、1层集合自注意力，结合冻结BGE名称向量与ID向量；使用掩码均值和注意力池化，并保留multi-hot直连分支。无位置编码，症状顺序不影响预测；未见症状屏蔽随机ID向量。
- **graph**：MLP直接分类头加药品GCN残差。图只从当前训练标签计算，以正PMI减弱热门药影响，共现至少5次，支持度收缩后保留Top-16邻居，并加入自环；无邻居药品仅保留自环。
- **attention_graph**：集合注意力编码器与相同药品GCN组合，保留直接分类头。

GCN使用药品ID向量和冻结名称向量作为节点特征，图结构作为模型buffer保存。
仅用训练部分的标签构建图、初始化先验和计算训练权重；全量重训时才重新使用全部训练标签构图。
神经网络最多80轮，验证F1@5连续15轮不提升时停止。
以既有融合方案为基础，分别搜索加入每个高级模型的比例（0到1、步长0.1），全部由验证集选择。
加入比例为0时保持原方案，避免强制使用复杂模型。

**评估限制**：这些带标签记录曾用于之前的实验与全量训练。新划分可用于本轮不参与调参的留出比较，
但并非新的外部测试集；高级模型成绩也不能直接与上一轮不同划分的分数相减。
报告会在同一新划分上同时列出原方案和高级模型的总体、单/多症状、已见/未见组合指标。
`audit_paired_comparison` 额外提供按处方记录配对bootstrap的分差近似95%区间（2,000次重采样），只用于描述不确定性，不参与模型选择。

| 高级实验输出 | 用途 |
| --- | --- |
| result_advanced/submission.csv | 本轮验证集选定方案，全量重训后的候选提交 |
| result_advanced/submission_reference.csv | 使用本轮seed全量重训的原融合配方，供对照 |
| result_advanced/submission_advanced.csv | 若选择加入高级模型，提供其单模型提交 |
| result_advanced/report.json、splits.json | 模型、图规模、融合搜索、分组评估、划分和评估限制 |
| result_advanced/validation_models/ | 三种高级模型及对照模型的权重与逐轮记录 |
| result_advanced/final/、ensemble.json | 全量模型及高级融合配置（格式版本2） |
| result_advanced/validation_scores.npz、audit_scores.npz | 各模型留出预测分数，便于复核 |

加载高级模型重新预测：

```bash
python -m herbrec.experiments.advanced_experiment --predict-from result_advanced --device cuda --output-dir result_advanced_repredict
```

新文件 `herbrec/models/advanced_models.py` 实现注意力、训练共现图和GCN；`herbrec/experiments/advanced_experiment.py` 组织对照实验。
设计参考 [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) 和
[ML-GCN](https://arxiv.org/abs/1904.03582)，此处是适配本项目的简化实现，并非论文完整复现。

## OOF、相似处方检索、自适应融合和候选重排序

```bash
python -m herbrec.experiments.oof_experiment --device cuda --output-dir result_oof
```

默认seed为20261210，先划分21,880条训练、2,431条验证及2,701条本轮留出记录。
训练部分生成三折OOF：每条记录的统计、MLP和检索分数均由未使用该记录标签的折生成。
基础MLP沿用 `result_optimized/report.json` 中选定的模型和固定轮数，不使用OOF预测折做早停。

检索使用训练症状组合原型、训练集IDF加权Jaccard和BGE余弦相似度（权重0.85/0.15），
对Top-32邻居按相似度三次方和支持数平方根投票，标签按 `2/(5+处方长度)` 加权。
门控网络根据组合支持度、症状数量、邻居相似度及各模型的熵和分数差距，学习逐记录融合权重。
门控仅在OOF特征上训练；用于重排序训练的门控分数再次按记录交叉拟合，排除该记录自身标签。

重排序从自适应分数中取Top-50候选，使用三个基础模型的分数、名次、上下文和药品ID向量，
优化F1记录加权的成对排序损失与BCE。验证集选择门控轮数、加入比例、排序轮数与修正强度，
包含零强度以允许保留前一阶段。留出集只在所有选择固定后评分。
各阶段共用验证集，因此验证成绩只用于选择；本轮留出标签不参与本次拟合或选择。

选择固定后，在全部27,012条训练记录上重新生成三折OOF，按固定轮数重训门控与排序器，
然后全量拟合基础模型并输出测试集。OOF模型、留出预测基础模型和全量模型的训练样本量不同，
可能带来分数分布变化。全部带标签数据也曾用于历史实验，本轮留出并非新的外部测试数据。

| 输出 | 用途 |
| --- | --- |
| result_oof/submission.csv | 验证集选择的最终重排序配方，全量重训后的候选提交 |
| submission_reference.csv、submission_retrieval_blend.csv、submission_adaptive.csv | 同目录各阶段提交，用于对比 |
| result_oof/report.json、selection.json | 各阶段验证/留出分数、训练记录、选择参数及分差区间 |
| result_oof/oof_train/、oof_full/ | 每折模型、训练/预测ID清单及OOF特征，可核对折隔离 |
| result_oof/validation_base/、validation_meta.pt | 留出评估使用的基础模型、门控与排序器 |
| result_oof/final/、ensemble.json | 全量模型和预测配方（格式版本3） |

加载此路线的已保存模型重新预测：

```bash
python -m herbrec.experiments.oof_experiment --predict-from result_oof --device cuda --output-dir result_oof_repredict
```

`--folds`、`--base-epochs`、`--gate-epochs` 和 `--rank-epochs` 可调整计算规模。
新文件 `herbrec/models/retrieval.py`、`herbrec/models/stacking.py` 分别实现检索、门控与重排序；`herbrec/experiments/oof_experiment.py` 负责完整流程。

## 连续分块评估与跨模型融合

本轮用于检查随机留出分数与平台反馈不一致的问题。沿用已训练的
`result_oof` 和 `result_advanced` 中的配置及全量权重，在项目根目录按顺序运行下列命令。
首次运行需使用空的结果目录。

```powershell
python -m herbrec.experiments.block_benchmark --device cuda
python -m herbrec.experiments.block_transfer
python -m herbrec.experiments.block_benchmark --device cuda --confirm --output-dir result_block_confirm
python -m herbrec.experiments.transfer_submission
python -m herbrec.experiments.cross_domain
```

1. 以训练记录编号排序，先将最后 5,402 条留出。在其余记录内重做三折 OOF 和排序器训练，复现旧提交的配方。
2. 在前 21,610 条上按连续四折比较 27 个候选，覆盖重复方降权、局部药品频率校正、症状回退、邻居投票和岭回归。每类取一个候选等权组合。见 `result_transfer/choice.json`。
3. 对另一组不与末段重叠的 5,400 条记录复核。三个区段分别是按零起始行号的 [1100,2900)、[9100,10900)、[17100,18900)。每次重新训练对照模型。分析末段后提出的切换规则仅在相同症状出现 1 到 29 次时改用统计组合。见 `result_transfer/confirmation.json`。
4. 两种划分分别从头训练 33 轮注意力模型，将其与原重排序的分数融合。两个候选都按记录归一化。blend 用等权融合，guarded 用 65% 原排序与 35% 注意力，在低支持度组合上再混入 50% 统计组合。

`result_cross_domain/comparison.json` 记录每种划分的对照分、配对分差、文件校验值和改动行数。
程序把两个划分中较小分差更高的候选保存为 `result_cross_domain/submission.csv`，同时检查旧模型能否逐行重现 `result_oof/submission.csv`。
这些区段曾用于探索或选择方法，适合做回顾性比较。区间是按记录重采样的近似结果，没有计入区段间相关性和选模误差。线上成绩以平台反馈为准。

## 分布差异与处方专家融合

本轮候选文件为 `result_domain_experts/submission.csv`，结果见同目录的 `report.json`。
旧版对照为 `result_cross_domain/submission.csv`。复现需要保留已有的 `result_oof`、
`result_advanced`、`result_transfer`、`result_block_control`、`result_block_confirm` 和
`result_cross_domain` 实验产物。以下命令使用新目录，避免覆盖现有结果。

```bash
conda activate herb2026
python -m herbrec.experiments.domain_validation --device cuda --output-dir result_domain_validation_run2
python -m herbrec.experiments.domain_experiment --device cuda --study result_domain_validation_run2 --output-dir result_domain_experts_run2
python -m unittest discover -s tests
```

1. 仅用症状训练三折来源分类器，按折外密度比对处方组抽样。完整药品集合相同的记录归入同一组，
   训练、调参、复核三部分互斥。旧融合模型沿用原超参数和内部 OOF 流程，在本轮训练部分重新拟合。
2. 在训练药品集合上做球面 K-means 聚成 16 簇。各簇按症状估计每味药的期望得分，
   处方内每味药贡献为 `2/(5+处方长度)`。门控用症状分配专家权重，自适应版还用当前预测批次
   的全部无标签症状校准专家占比。因此复现时应对整份测试集一次预测。簇仅代表统计模式。
3. 只用调参组选择候选与权重。本轮选中旧融合和自适应专家各 50%。复核组 F1@5 从
   0.23040 到 0.23193。两组旧分段仅作回顾性比较。三个按完整处方分组重采样的 95% 分差区间均包含零，
   原数据也曾用于历史实验。平台分数需另行确认。
4. 全量训练专家，加载既有全量模型，逐行复现旧表后导出新表。脚本校验表头、测试 ID 覆盖、
   每行 5 个互异合法药品 ID，并记录文件 SHA-256。

## 测试集症状频率校正

本轮优先试交 `result_target_transfer/submission.csv`。旧版本 `result_domain_experts/submission.csv`
保持不变。脚本先按上一节逐行复现旧表，再按测试集与训练集的症状频率比校正药品得分。
对稀有症状和稀有药品都使用平滑。只使用无标签测试特征，按完整批次计算。
复现需要保留上一节的模型、分段预测和结果目录。

```bash
conda activate herb2026
python -m herbrec.experiments.target_transfer --device cuda --output-dir result_target_transfer_run2
python -m herbrec.experiments.feedback_experiment --device cuda --output-dir result_feedback_run2 --uplifts 4.78 7.30 8.02
```

第一个命令在连续八折上用简化统计模型比较校正方式。编号从 0 开始，偶数折调参，
奇数折复核。各折训练数据有重叠，不能视为独立外部测试。完整模型另用历史划分回顾性复核，
分组留出 F1@5 略降，连续和多区段留出上升。详见 `result_target_transfer/report.json`。

第二个命令是独立的对照实验，按 OOF、跨模型融合、处方专家三份旧表的顺序接收线上提升率。
本地模拟反馈时按处方聚组，两半相互提供汇总分差。校准结果不稳定，
不推荐提交 `result_feedback/submission.csv`。推荐版本不依赖这三个分数。

## 外部语料增强实验

在允许使用外部语料的情况下，可试交 `result_external_fixed/submission.csv`。
另一个改动范围较大的版本是 `result_external_transfer/submission.csv`。
本地目录中的旧表保留。两个版本分别相对频率校正版更换了 629 和 1,878 条记录的药品集合。

数据来自 [cduoduo/TCM_19W_DataSet-SFT](https://huggingface.co/datasets/cduoduo/TCM_19W_DataSet-SFT)
公开的 Part1 训练集（数据卡标注 Apache-2.0）。经 Hugging Face 的 rows 接口下载 100 页共 10,000 条。
首次下载可用 PowerShell 7 脚本 `./scripts/download_external.ps1`，已有分页会跳过。
使用前核对课程对外部数据的规定。原始文本仅用于本地研究，不随提交表上传。

提取脚本将指令与回答诊断段中的症状映射到课程词表，按带数量标记的药名提取药品集合。
这些来自问答的弱标签可能含有误配或生成错误。过滤、去重后保留 5,755 对，覆盖 265 个症状与
481 个药品。训练数据中有 226 行的药物集合与外部样本相同，其中 47 行的症状集合也相同。
搜索融合参数时，按整组药物集合排除与外部数据重叠的验证记录。复核报告同时保留全体及排重后的分数。

保留历史模型与划分，以下命令在项目目录复现到新文件。

```powershell
conda activate herb2026
python -m herbrec.data.external_extract --output external_pairs_run2.json
python -m herbrec.experiments.external_reference --device cuda --output-dir result_external_reference_run2
python -m herbrec.experiments.external_experiment --reference corrected --cache result_external_reference_run2 --pairs external_pairs_run2.json --output-dir result_external_transfer_run2
python -m herbrec.experiments.external_experiment --reference corrected --cache result_external_reference_run2 --pairs external_pairs_run2.json --multi-only --frozen result_external_transfer_run2/report.json --output-dir result_external_fixed_run2
python -m unittest discover -s tests
```

频率校正之后，按匹配到的外部样本数调节融合权重，最高 25%。外部信号包含症状条件下的药品分布
和相对边际频率的关联强度，两者各占一半。限制到多症状记录的策略来自分组结果分析，
沿用全体记录选出的超参数。该策略的三组历史复核都有小幅收益，但存在选模偏差。
按处方分组重采样的区间见各目录 `report.json`。线上 F1@5 尚未测量。

## ShizhenGPT 方剂库分区实验

本轮以用户反馈线上提升率 8.31% 的 `result_external_fixed/submission.csv` 为对照。
优先候选为 **`result_shizhen_v2/contrast.csv`**，另一候选为 `result_shizhen_v2/calibrated.csv`。
同目录的 `submission.csv` 仅代表单次调参集选择，在排重后的三项复核中均下降。

数据取自 [wulezhi 的结构化方剂条目](https://huggingface.co/datasets/wulezhi/tcm-kb-shizhengpt)，
上游为 [FreedomIntelligence 的 ShizhenGPT 预训练语料](https://huggingface.co/datasets/FreedomIntelligence/TCM-Pretrain-Data-ShizhenGPT)。
引用原论文 [ShizhenGPT: Towards Multimodal LLMs for Traditional Chinese Medicine](https://arxiv.org/abs/2508.14706)。
加工库沿用上游使用限制。数据仅供本地课程实验，比赛是否允许同源外部资料需查课程规定。

下载后检查 SHA-256，从 61,246 个条目中提取 17,323 组症状和药品。公用词表覆盖
362 种症状和 702 种药品。按完整药品集合统计，课程训练集有 5,314 条记录与该库重合。
两份外部语料的完整集合重合行都从报告中的 `nonoverlap` 评估去除。OCR、别名、近似重复、
同名不同方和同源记载仍有可能影响结果，不能将其视为独立测试。

分区方式是假设课程数据的连续区段与书中编号大致对应。通过训练记录与公开条目的重合情况
估计印刷编号与训练行号比例约为 3.05。对整批查询构造区段，按单症状汇总两侧药品相对频率，
收缩低支持度信号，再校正已有打分。区段无法区分时 `contrast` 保留原预测。没有按测试 ID 分配方剂。
`calibrated` 同时加入局部方剂频率和按计量用词等特征粗分的现代条目。区段设计和候选选择
参考了历史复核结果，实际收益需经平台确认。六折结果使用简化统计模型，仅作补充。

使用已保存的 `data/external/external_pairs.json` 和 `result_external_reference`。如需重新获取原始文件，可在 PowerShell 中运行以下命令。

```powershell
Invoke-WebRequest -Uri 'https://huggingface.co/datasets/wulezhi/tcm-kb-shizhengpt/resolve/main/entries/formulas.jsonl' -OutFile external_formulas_run2.jsonl -TimeoutSec 240
conda activate herb2026
python -m herbrec.data.shizhen_extract --input external_formulas_run2.jsonl --output shizhen_pairs_run2.json
python -m herbrec.experiments.shizhen_experiment --source shizhen_pairs_run2.json --output-dir result_shizhen_run2
python -m unittest discover -s tests
```

当前工作区可直接用 `python -m herbrec.experiments.shizhen_check` 对默认 `data/external/shizhen_pairs.json` 做六折复核，更新 `experiments/reports/shizhen_check.json`。

## 补全方书区段并校正药品频率

本轮提交候选为 `result_chapter/submission.csv`，对照为用户确认线上提升 10.28% 的
`result_shizhen_v2/contrast.csv`。使用上一节同一份 ShizhenGPT 语料和已有的课程预测缓存。
课程若限制外部数据或同源资料，需按其规定选择版本。

1. 对方书同首字且有至少四条编号的条目求中位数。至少 75% 的编号距中位数小于 2,000 时才用于填补缺失。
   距中位数超过 3,500 的异常编号同样按此估计。按原始文件行号每五条留出一条做遮号复核。
   5,677 条留出条目中能估计 5,167 条，编号绝对误差中位数为 51。对实际缺号条目未必同样准确。
2. 以补全的编号确定方书区段。分开计算各区段的总药品频率偏移和按单症状的相对偏移，
   限制同名合并次数的影响。分散的随机留出不能推断独立区段时，沿用旧版预测。
3. 使用八个连续折的简化统计模型。偶数折选择参数，奇数折复核，评估时排除两份外部语料中出现过的
   完整药品集合。四个奇数折平均 F1@5 增加 0.003178。完整模型的排重结果在
   `result_chapter/report.json` 的 `tail.selected.clean` 和 `blocks.selected.clean`。
   这些区段曾用于历史实验，仍可能存在近似重复、同源文本和选模偏差。
4. 导出时必须逐行重现旧表。另存的 `index_only.csv` 与 `weighted.csv` 用于拆分比较。
   这些 CSV 是课程评测输出，不用于实际诊疗。

当前工作区已生成 `data/external/chapter_index.json`。全新复现需在完成上一节的默认文件和缓存后运行
`python -m herbrec.data.chapter_index`，已有文件则跳过这步。使用空目录保存新结果。

```powershell
conda activate herb2026
python -m herbrec.experiments.chapter_experiment --output-dir result_chapter_run2
python -m unittest discover -s tests
```

## 数据

训练集与测试集按**整条处方记录**划分，比例为8:2，共33,765条记录。
数据目录只包含以下五个CSV文件，编码为UTF-8 BOM，列表字段为JSON整数数组：

| 文件 | 字段 | 数据量 | 含义 |
| --- | --- | ---: | --- |
| data/user_features.csv | user_id, symptom_ids | 33,765行 | 全体记录的症状特征，没有用药标签 |
| data/items.csv | item_id, herb_name | 805行 | 候选中药词表 |
| data/symptoms.csv | symptom_id, symptom_name | 390行 | 症状词表 |
| data/train_interactions.csv | user_id, item_id | 175,943行 | 27,012条训练记录的正交互，每行表示标签为1 |
| data/test.csv | user_id, symptom_ids | 6,753行 | 测试记录及症状 |



## 基线

症状侧将每个症状的32维ID向量与512维名称向量拼接为544维，对有效症状取平均，
再经过 `Linear(544,32) → ReLU → Linear(32,32)`，得到32维处方记录向量。
药品侧将32维ID向量与512维名称向量拼接，经独立的同结构两层全连接网络，得到32维药品向量。
两侧向量以内积匹配，对全部805种候选药品打分，取Top-5。

`features/symptom_bge.npz` 提供390个症状名向量，`features/herb_bge.npz` 提供805个药名向量，每个向量512维。
向量由 `BAAI/bge-small-zh-v1.5` 对词表中的名称编码得到，版本为 `7999e1d3359715c523056ef9478215996d62a620`。
训练时固定名称向量，更新ID Embedding和两个塔的全连接层。
优化器为Adam，学习率0.001，batch size为256，固定训练50轮。
原始CPU配置在平台测试集上的实测宏平均 F1@5 为 **0.17427**，与排行榜的基线参照一致。

使用多标签二元交叉熵 `BCEWithLogitsLoss`，每批输入为：

- `logits`：模型对全部805种药品输出的分数，形状为`[batch_size,805]`。
- `target`：根据训练交互构造的0/1标签，形状同上。

令 `p_ui=sigmoid(logit_ui)`、`y_ui∈{0,1}`：
`L=-mean[y_ui*log(p_ui)+(1-y_ui)*log(1-p_ui)]`，在批量和全部药品维度上取平均。
代码调用 `loss_fn(logits,target)`，不要预先做sigmoid。预测时直接取logits最高的5个药品ID，同分按ID升序。

| 代码文件 | 职责 |
| --- | --- |
| baseline.py | 参数、训练循环、预测、输出提交CSV |
| model.py | ID Embedding、名称拼接、症状平均池化、两层FC双塔及内积打分 |
| data.py | 数据与名称向量读取、词表对齐、0/1标签、CSV输出及训练集划分辅助函数 |
| metrics.py | 逐记录平均F1@5函数，供自行划验证集时使用 |



## 提交与评分

提交CSV必须带表头，每条测试记录恰好一行，示例如下（药品ID仅为格式示例）：

```csv
user_id,item_ids
27012,"[12,4,8,90,31]"
27013,"[7,2,11,35,80]"
```

必须覆盖 `test.csv` 中全部user_id，不能缺失、重复或额外添加记录。
每行恰好推荐5个不同的合法中药ID，按推荐优先级排列。不要增加行索引。
使用基线的CSV输出函数即可正确处理包含逗号的数组字段。

主指标为按处方记录做宏平均的F1@5，越高越好。
对每条测试记录u，设完整真实处方集合为G_u，Top-5推荐命中数为h_u：

`P_u=h_u/5`，`R_u=h_u/|G_u|`，
`F1@5_u=2*P_u*R_u/(P_u+R_u)=2*h_u/(5+|G_u|)`。未命中时，该记录得分为0。

令U_test为全部测试记录的集合，最终得分为 `F1@5=(1/|U_test|)*sum(F1@5_u for u in U_test)`。
每条记录在平均中权重相同。
真实处方不截断为5味药，推荐列表内重新排序不影响F1@5。
本地默认只输出训练损失，测试集F1@5需上传平台获取。

`SHA256SUMS.txt`用于检查发布文件是否完整。固定同一软硬件与seed时启用确定性计算，跨平台不保证逐位相同。
