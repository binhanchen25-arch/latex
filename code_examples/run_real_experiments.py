"""
run_real_experiments.py
=======================
用真实工具/API 重新跑所有实验，结果写入 real_results.json，
并打印可直接填入 paper.tex 的 LaTeX 数据。

== 前置条件 ==
1. 安装依赖：
     pip install openai pylint human-eval sacrebleu

2. 配置 OpenAI API Key：
     $env:OPENAI_API_KEY = "sk-..."      # PowerShell
     set OPENAI_API_KEY=sk-...           # CMD

3. 可选——CodeLlama 本地推理（任选其一）：
   a) Ollama：https://ollama.com/  运行  ollama pull codellama:34b
   b) HuggingFace：需要 70GB+ VRAM，不推荐 Windows 本机

== 运行方式 ==
   python run_real_experiments.py [--models all|gpt4|codellama] [--n 1]

== 输出 ==
   real_results.json  —— 完整原始数据
   控制台打印 LaTeX 表格行，复制到 paper.tex 替换 \\tbd
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

# ─── 路径 ────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from defect_dataset import SAMPLES            # 40 个合成缺陷样本
try:
    from humaneval_dataset import PROBLEMS    # 本地 15 题子集（兜底）
    LOCAL_PROBLEMS = PROBLEMS
except ImportError:
    LOCAL_PROBLEMS = []

PYTHON = sys.executable
REAL_RESULTS = HERE / "real_results.json"

# ─── 配置 ─────────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL   = "gpt-4o"           # 或 "gpt-4-turbo"
OLLAMA_MODEL   = "codellama:34b"    # ollama pull codellama:34b
OLLAMA_HOST    = "http://localhost:11434"

N_SAMPLES_PER_PROBLEM = 1           # pass@1 只需采样 1 次；改成 5 则可算 pass@5


# ══════════════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════════════

def run_code(code: str, timeout: float = 5.0) -> tuple[bool, str]:
    """在子进程中执行代码，返回 (passed, stderr)。"""
    with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        r = subprocess.run([PYTHON, tmp], capture_output=True,
                           text=True, timeout=timeout)
        return r.returncode == 0, r.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    finally:
        Path(tmp).unlink(missing_ok=True)


def evaluate_solution(problem: dict, solution_body: str) -> bool:
    code = (problem["prompt"] + solution_body + "\n\n"
            + problem["test"]
            + f"\ncheck({problem['entry_point']})\n")
    passed, _ = run_code(code)
    return passed


# ══════════════════════════════════════════════════════════════════════════════
# Part 1 — 加载 HumanEval 数据集（完整 164 题）
# ══════════════════════════════════════════════════════════════════════════════

def load_humaneval() -> list[dict]:
    """
    优先使用官方 human-eval 包（164 题）；
    若未安装则回退到本地 15 题子集。
    """
    try:
        from human_eval.data import read_problems  # pip install human-eval
        problems = list(read_problems().values())
        print(f"[HumanEval] 使用官方包，共 {len(problems)} 题")
        return problems
    except ImportError:
        print("[HumanEval] 未找到 human-eval 包，回退到本地 15 题子集")
        print("  安装方法：pip install human-eval")
        return LOCAL_PROBLEMS


# ══════════════════════════════════════════════════════════════════════════════
# Part 2 — LLM 代码生成（真实 API 调用）
# ══════════════════════════════════════════════════════════════════════════════

def call_openai(prompt: str, model: str = OPENAI_MODEL,
                temperature: float = 0.2) -> str | None:
    """调用 OpenAI Chat API，返回生成的代码字符串，失败返回 None。"""
    if not OPENAI_API_KEY:
        print("  [警告] OPENAI_API_KEY 未设置，跳过 GPT-4 实验")
        return None
    try:
        import openai  # pip install openai>=1.0
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system",
                 "content": "You are a Python code completion assistant. "
                             "Complete the function. Return ONLY the function body "
                             "(the part after the signature), no markdown, no explanation."},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=512,
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        print(f"  [OpenAI 错误] {e}")
        return None


def call_ollama(prompt: str, model: str = OLLAMA_MODEL) -> str | None:
    """通过本地 Ollama HTTP API 调用 CodeLlama，失败返回 None。"""
    try:
        import urllib.request, urllib.error
        payload = json.dumps({
            "model": model,
            "prompt": (
                "Complete the following Python function. "
                "Return ONLY the function body.\n\n" + prompt
            ),
            "stream": False,
        }).encode()
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
            return data.get("response", "")
    except Exception as e:
        print(f"  [Ollama 错误] {e}  （确认 ollama serve 已启动且 {model} 已下载）")
        return None


def extract_body(full_response: str, prompt: str) -> str:
    """从 LLM 返回值中提取函数体（去除可能重复的签名行）。"""
    if not full_response:
        return "    pass\n"
    # 若模型把整个函数都返回了，截掉 signature 行
    lines = full_response.split("\n")
    body_lines = []
    in_body = False
    for line in lines:
        if line.strip().startswith("def "):
            in_body = True
            continue
        if in_body or body_lines:
            body_lines.append(line)
    result = "\n".join(body_lines) if body_lines else full_response
    return result if result.strip() else "    pass\n"


def run_codegen_experiment(problems: list[dict], models: list[str]
                            ) -> dict[str, Any]:
    """
    对每道 HumanEval 题，用指定模型生成代码并执行测试。
    返回各模型的 Pass@1 统计。
    """
    print(f"\n=== 代码生成实验（{len(problems)} 题, 模型: {models}）===")
    records: dict[str, list[bool]] = {m: [] for m in models}

    for i, prob in enumerate(problems, 1):
        tid = prob.get("task_id", f"P{i}")
        print(f"  [{i}/{len(problems)}] {tid}", end="  ", flush=True)

        for model in models:
            if model == "gpt4":
                raw = call_openai(prob["prompt"])
            elif model == "codellama":
                raw = call_ollama(prob["prompt"])
            else:
                continue

            if raw is None:
                records[model].append(False)
                print(f"{model}=SKIP", end=" ", flush=True)
                continue

            body = extract_body(raw, prob["prompt"])
            passed = evaluate_solution(prob, body)
            records[model].append(passed)
            print(f"{model}={'P' if passed else 'F'}", end=" ", flush=True)
            time.sleep(0.3)   # 速率限制保护

        print()

    result: dict[str, Any] = {"n_problems": len(problems)}
    for model in models:
        vals = records[model]
        if vals:
            p1 = round(sum(vals) / len(vals) * 100, 1)
            result[f"{model}_pass1"] = p1
            print(f"  {model} Pass@1 = {p1}%")
        else:
            result[f"{model}_pass1"] = None
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Part 3 — 真实 Pylint 缺陷检测
# ══════════════════════════════════════════════════════════════════════════════

def run_pylint_on_code(code: str) -> list[str]:
    """
    将代码写入临时文件，运行 pylint，返回消息 ID 列表（如 ['W0612', 'E1101']）。
    """
    with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False,
            encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        result = subprocess.run(
            [PYTHON, "-m", "pylint", tmp,
             "--output-format=text",
             "--score=no",
             "--disable=C,R",       # 禁用 Convention / Refactor（噪声大）
             "--enable=W,E",        # 保留所有 Warning / Error
             ],
            capture_output=True, text=True, timeout=15,
        )
        msg_ids: list[str] = []
        for line in result.stdout.splitlines():
            # 格式：path:line:col: X0000 (name)
            parts = line.split(":")
            if len(parts) >= 4:
                code_part = parts[3].strip().split(" ")[0]
                if code_part and code_part[0] in "WECR":
                    msg_ids.append(code_part)
        return msg_ids
    except Exception as e:
        print(f"  [Pylint 错误] {e}")
        return []
    finally:
        Path(tmp).unlink(missing_ok=True)


def pylint_predicts_bug_real(code: str) -> bool:
    """用真实 Pylint 检测是否有 Warning/Error 级别问题。"""
    ids = run_pylint_on_code(code)
    # 过滤掉通常是误报的 W0611(unused-import)
    filtered = [m for m in ids if m not in ("W0611",)]
    return len(filtered) > 0


def run_pylint_experiment(samples: list[dict]) -> dict[str, float]:
    print(f"\n=== Pylint 真实评估（{len(samples)} 样本）===")
    tp = fp = tn = fn = 0
    for s in samples:
        predicted = pylint_predicts_bug_real(s["code"])
        actual    = s["has_bug"]
        if predicted and actual:     tp += 1
        elif predicted and not actual: fp += 1
        elif not predicted and actual: fn += 1
        else:                          tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    m = {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": round(precision * 100, 1),
        "recall":    round(recall    * 100, 1),
        "f1":        round(f1        * 100, 1),
    }
    print(f"  Pylint 真实结果 — P:{m['precision']}%  R:{m['recall']}%  F1:{m['f1']}%")
    print(f"  详情: TP={tp} FP={fp} TN={tn} FN={fn}")
    return m


# ══════════════════════════════════════════════════════════════════════════════
# Part 4 — GPT-4 直接缺陷检测（真实 API 调用）
# ══════════════════════════════════════════════════════════════════════════════

def gpt4_detect_bug(code: str) -> tuple[bool, float]:
    """
    调用 GPT-4 判断代码是否有缺陷，返回 (has_bug, confidence_0_to_1)。
    """
    if not OPENAI_API_KEY:
        return False, 0.0
    try:
        import openai
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system",
                 "content": "You are a code defect detector. "
                             "Answer ONLY with JSON: "
                             '{"has_bug": true/false, "confidence": 0.0-1.0, "reason": "..."}'},
                {"role": "user",
                 "content": f"Does the following Python code contain a bug?\n\n```python\n{code}\n```"},
            ],
            temperature=0,
            max_tokens=200,
        )
        text = resp.choices[0].message.content or "{}"
        # 提取 JSON（可能被 markdown 包裹）
        text = text.strip().strip("```json").strip("```").strip()
        data = json.loads(text)
        return bool(data.get("has_bug", False)), float(data.get("confidence", 0.5))
    except Exception as e:
        print(f"  [GPT-4 检测错误] {e}")
        return False, 0.0


def run_gpt4_defect_experiment(samples: list[dict]) -> dict[str, float]:
    print(f"\n=== GPT-4 直接缺陷检测（{len(samples)} 样本）===")
    if not OPENAI_API_KEY:
        print("  [跳过] OPENAI_API_KEY 未设置")
        return {"precision": None, "recall": None, "f1": None}

    tp = fp = tn = fn = 0
    for i, s in enumerate(samples, 1):
        predicted, conf = gpt4_detect_bug(s["code"])
        actual = s["has_bug"]
        label = "TP" if predicted and actual else "FP" if predicted else "FN" if actual else "TN"
        print(f"  [{i:2d}] {s['id']} bug={actual} pred={predicted} conf={conf:.2f} → {label}")
        if predicted and actual:     tp += 1
        elif predicted and not actual: fp += 1
        elif not predicted and actual: fn += 1
        else:                          tn += 1
        time.sleep(0.2)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    m = {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": round(precision * 100, 1),
        "recall":    round(recall    * 100, 1),
        "f1":        round(f1        * 100, 1),
    }
    print(f"  GPT-4 直接检测 — P:{m['precision']}%  R:{m['recall']}%  F1:{m['f1']}%")
    return m


# ══════════════════════════════════════════════════════════════════════════════
# Part 5 — 消融实验：无 RAG 基线（GPT-4 直接生成，无 RAG 上下文）
# ══════════════════════════════════════════════════════════════════════════════

def run_no_rag_ablation(problems: list[dict]) -> dict[str, Any]:
    """
    w/o RAG 消融：用 GPT-4 但不给任何检索到的上下文（pure prompt）。
    这与 gpt4_pass1 相同，因此直接复用 codegen 结果中的 gpt4_pass1。
    """
    print("\n=== 消融实验：w/o RAG（= GPT-4 direct Pass@1）===")
    print("  无 RAG 基线等价于 GPT-4 直接生成，复用 codegen_results['gpt4_pass1']")
    return {"note": "same as gpt4_pass1 in codegen_results"}


# ══════════════════════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="运行 CodeAssist 真实实验")
    parser.add_argument("--models", default="gpt4",
                        help="要评估的模型，逗号分隔: gpt4,codellama  (default: gpt4)")
    parser.add_argument("--skip-codegen", action="store_true",
                        help="跳过代码生成实验（仅跑缺陷检测）")
    parser.add_argument("--skip-defect", action="store_true",
                        help="跳过缺陷检测实验（仅跑代码生成）")
    parser.add_argument("--max-problems", type=int, default=0,
                        help="限制 HumanEval 题数（0=全部，调试用可设 10）")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]

    print("=" * 62)
    print("CodeAssist 真实实验脚本")
    print("=" * 62)
    print(f"  模型     : {models}")
    print(f"  API Key  : {'已设置' if OPENAI_API_KEY else '❌ 未设置（GPT-4 实验将跳过）'}")

    all_results: dict[str, Any] = {}

    # ── 代码生成 ────────────────────────────────────────────────────────────
    if not args.skip_codegen:
        problems = load_humaneval()
        if args.max_problems > 0:
            problems = problems[:args.max_problems]
            print(f"  [调试模式] 只跑前 {len(problems)} 题")
        all_results["code_generation"] = run_codegen_experiment(problems, models)
        all_results["ablation_no_rag"] = run_no_rag_ablation(problems)

    # ── 缺陷检测 ────────────────────────────────────────────────────────────
    if not args.skip_defect:
        all_results["defect_pylint_real"]   = run_pylint_experiment(SAMPLES)
        all_results["defect_gpt4_direct"]   = run_gpt4_defect_experiment(SAMPLES)

    # ── 保存 ────────────────────────────────────────────────────────────────
    REAL_RESULTS.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n原始结果已保存至 {REAL_RESULTS}")

    # ── 打印 LaTeX 行 ────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("复制以下内容替换 paper.tex 中的 \\tbd")
    print("=" * 62)

    cg = all_results.get("code_generation", {})
    dd_pylint = all_results.get("defect_pylint_real", {})
    dd_gpt4   = all_results.get("defect_gpt4_direct", {})

    def fmt(v, suffix="%"):
        return f"{v}{suffix}" if v is not None else r"\tbd"

    print(textwrap.dedent(f"""
    ── 表4（将以下三行替换 \\tbd 所在行）──────────────────────────────
    GPT-4（直接生成）  & {fmt(cg.get('gpt4_pass1'))} & (待Pass@5) & (待CodeBLEU) \\\\
    CodeLlama-34B      & {fmt(cg.get('codellama_pass1'))} & (待Pass@5) & (待CodeBLEU) \\\\
    GPT-4 + 简单Prompt & （=GPT-4 + 单步Prompt工程，如有另行测量可填）  \\\\

    ── 表5（Pylint 和 GPT-4 行替换 \\tbd）──────────────────────────────
    Pylint（规则检测）  & {fmt(dd_pylint.get('precision'))} & {fmt(dd_pylint.get('recall'))} & {fmt(dd_pylint.get('f1'))} \\\\
    GPT-4（直接检测）   & {fmt(dd_gpt4.get('precision'))} & {fmt(dd_gpt4.get('recall'))} & {fmt(dd_gpt4.get('f1'))} \\\\

    ── 表6 消融（w/o RAG 行替换 \\tbd）──────────────────────────────────
    w/o RAG = GPT-4 直接生成 Pass@1 = {fmt(cg.get('gpt4_pass1'))}
    """))

    print("注意：Pass@5 需要对每题采样 5 次生成，CodeBLEU 需要安装 sacrebleu 和 tree-sitter。")
    print("      SonarQube 需手动部署，见 https://docs.sonarqube.org/")


if __name__ == "__main__":
    main()
