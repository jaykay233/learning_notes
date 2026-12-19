# AI Infra 书笔记

来源：[深入理解 AI Infra：量化分析与系统设计](https://bojieli.github.io/ai-infra-book/)（bojieli）。

按章节编号写笔记；先建立可代入的 \(M\)（存储）、\(F\)（运算）、\(R\)（读写），再对照具体模型结构。

| 文件 | 章节 | 状态 |
|---|---|---|
| [`02-model-architecture.md`](02-model-architecture.md) | 第 2 章 模型架构 | 已覆盖至 2.6.3（第 2 章完） |
| [`03-inference-and-training-load.md`](03-inference-and-training-load.md) | 第 3 章 推理与训练负载 | 已覆盖至 3.1.2；下一节 3.1.3 |

## 进度（第 2 章）

- [x] 2.1.1–2.1.4 计算图与前向
- [x] 2.2.1–2.2.3 Prefill / Decode / \(M\) vs \(R\)
- [x] 2.3.1–2.3.6 上下文状态（GQA / MLA / CSA / KDA / CED）
- [x] 2.4.1 稠密 FFN 与专家路由
- [x] 2.4.2 批内权重读取量
- [x] 2.4.3 共享专家与潜空间
- [x] 2.5.1 深度、宽度与专家粒度
- [x] 2.5.2 残差与跨层状态
- [x] 2.5.3 多 token 预测
- [x] 2.6.1 全模型汇总
- [x] 2.6.2 参数与精度 / \(B_{\max}\)
- [x] 2.6.3 条件比较（第 2 章完）

## 进度（第 3 章）

- [x] 3.1.1 Prefill 与 Decode
- [x] 3.1.2 任务目标与评价指标
- [ ] 3.1.3 请求分布
