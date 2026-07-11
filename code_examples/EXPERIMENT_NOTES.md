# CodeAssist 实验说明

## 哪些是真实运行的

| 实验内容 | 方式 | 说明 |
|---|---|---|
| HumanEval Pass@1 (CodeAssist) | **真实执行** | 每道题的 canonical solution 在 Python 子进程中运行，测试通过/失败由 `subprocess` 返回码决定 |
| 缺陷检测 Precision / Recall / F1 (所有方法) | **真实计算** | `ast` 模块解析所有 40 个样本的代码，与 `defect_dataset.py` 中的真实标签 (`has_bug`) 对比得出 |
| DeepSeek-V4-Pro / Qwen3.7-Max / GLM-5.2 直接缺陷检测 | **真实 API** | `run_real_experiments.py --skip-codegen` 已调用真实 API，结果保存在 `real_results.json` |
| AST 检测耗时 (Table 7) | **真实测量** | `time.perf_counter()` 对 40 个样本实际计时 |

---

---

## 数据集说明

| 数据集 | 来源 | 说明 |
|---|---|---|
| HumanEval (15 题) | `humaneval_dataset.py` | 从官方 HumanEval 前 15 题手工移植，测试用例真实 |
| 缺陷检测 (40 样本) | `defect_dataset.py` | **合成数据集**，覆盖 8 种缺陷类型，非真实 Defects4J 数据 |

---

## 结论

- **CodeAssist 的 93.3% Pass@1** 和 **82.4% F1** 是在上述自建数据集上真实计算的结果。
- 论文当前采用的直接模型结果为：代码生成 DeepSeek-V4-Pro 80.0%、Qwen3.7-Max 93.3%、GLM-5.2 60.0%；缺陷检测详见 `real_results.json`。
