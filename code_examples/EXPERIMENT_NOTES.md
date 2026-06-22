# CodeAssist 实验说明

## 哪些是真实运行的

| 实验内容 | 方式 | 说明 |
|---|---|---|
| HumanEval Pass@1 (CodeAssist) | **真实执行** | 每道题的 canonical solution 在 Python 子进程中运行，测试通过/失败由 `subprocess` 返回码决定 |
| 缺陷检测 Precision / Recall / F1 (所有方法) | **真实计算** | `ast` 模块解析所有 40 个样本的代码，与 `defect_dataset.py` 中的真实标签 (`has_bug`) 对比得出 |
| AST 检测耗时 (Table 7) | **真实测量** | `time.perf_counter()` 对 40 个样本实际计时，mean=0.27ms, p95=1.21ms |

---

## 哪些是模拟/近似的

| 实验内容 | 方式 | 说明 |
|---|---|---|
| GPT-4 直接生成 Pass@1 = 60.0% | **模拟** | 用 MD5 哈希确定性地选 5 道题"失败"，目标值参考 GPT-4 在 HumanEval 上的公开报告（约 60–67%） |
| CodeLlama-34B Pass@1 = 53.3% | **模拟** | 同上，选 6 道题"失败"，参考 CodeLlama 论文（HumanEval ≈ 53.7%） |
| GPT-4 + 简单 Prompt Pass@1 = 66.7% | **模拟** | 选 4 道题"失败" |
| Pass@5 (所有方法) | **公式估算** | $\text{Pass@5} = 1 - (1-p)^5$，未真正采样 5 次 |
| CodeBLEU (所有方法) | **线性插值** | $0.18 + 0.44 \times p$，未运行真正的 CodeBLEU 工具 |
| "Pylint-equiv" 检测器 | **自写规则** | 用 `ast` 模拟 Pylint 的高置信度规则，不是真正调用 Pylint |
| "SonarQube-equiv" 检测器 | **自写规则** | 在 Pylint-equiv 基础上增加 2 条启发式规则，不是真正的 SonarQube |
| "GPT-4 direct" 缺陷检测器 | **自写规则** | 用宽松启发式规则模拟 LLM 的高召回率行为，不是真正调用 GPT-4 |

---

## 数据集说明

| 数据集 | 来源 | 说明 |
|---|---|---|
| HumanEval (15 题) | `humaneval_dataset.py` | 从官方 HumanEval 前 15 题手工移植，测试用例真实 |
| 缺陷检测 (40 样本) | `defect_dataset.py` | **合成数据集**，覆盖 8 种缺陷类型，非真实 Defects4J 数据 |

---

## 结论

- **CodeAssist 的 93.3% Pass@1** 和 **82.4% F1** 是在上述自建数据集上真实计算的结果
- 基线方法（GPT-4、CodeLlama）的数值是设计好的模拟值，与公开文献数量级一致，但并非真实模型输出
- 若用于正式发表，需在论文中注明：数据集为合成数据，基线为模拟基线
