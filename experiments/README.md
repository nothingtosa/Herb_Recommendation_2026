# 实验记录

这里仅保留课程报告中用到的历史指标快照，方便核对结果。完整最终指标与变体比较见
[`../result_chapter/report.json`](../result_chapter/report.json)。

| 文件 | 对应内容 |
| --- | --- |
| `reports/optimized.json` | 统计、直接分类与融合实验 |
| `reports/advanced.json` | 注意力和药品共现图比较 |
| `reports/oof.json` | OOF、检索与候选重排序 |
| `reports/cross_domain.json` | 跨模型融合的历史分段比较 |
| `reports/domain_experts.json` | 处方专家融合 |
| `reports/distribution_shift.json` | 症状分布差异与加权结果 |
| `reports/external_fixed.json` | 外部语料多症状增强 |
| `reports/shizhen_v2.json` | 方书来源对比校正 |
| `reports/transfer_choice.json` | 分块统计候选的选择配置 |

这些 JSON 是历史运行记录，不是可直接加载的模型。记录中的 `result_*` 路径指当时的输出位置。
此处的指标备份不包含中间权重、预测缓存和旧版 CSV；需要重做实验时，按项目 README 的阶段依赖生成。
各次平台提升率来自提交反馈，不能把累计版本的差值直接当作单模块的独立贡献。
