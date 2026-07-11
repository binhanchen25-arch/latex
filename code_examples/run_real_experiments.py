"""
run_real_experiments.py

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
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from defect_dataset import SAMPLES
try:
    from humaneval_dataset import PROBLEMS
    LOCAL_PROBLEMS = PROBLEMS
except ImportError:
    LOCAL_PROBLEMS = []

PYTHON = sys.executable
REAL_RESULTS = HERE / "real_results.json"


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    label: str
    api_key_envs: tuple[str, ...]
    model_env: str
    default_model: str
    base_url_env: str
    default_base_url: str


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "deepseek": ModelConfig(
        provider="deepseek",
        label="DeepSeek-V4-Pro",
        api_key_envs=("DEEPSEEK_API_KEY",),
        model_env="DEEPSEEK_MODEL",
        default_model="deepseek-v4-pro",
        base_url_env="DEEPSEEK_BASE_URL",
        default_base_url="https://api.deepseek.com",
    ),
    "qwen": ModelConfig(
        provider="qwen",
        label="Qwen3.7-Max",
        api_key_envs=("QWEN_API_KEY", "DASHSCOPE_API_KEY"),
        model_env="QWEN_MODEL",
        default_model="qwen3.7-max",
        base_url_env="QWEN_BASE_URL",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    ),
    "glm": ModelConfig(
        provider="glm",
        label="GLM-5.2",
        api_key_envs=("GLM_API_KEY",),
        model_env="GLM_MODEL",
        default_model="glm-5.2",
        base_url_env="GLM_BASE_URL",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
    ),
}


def _api_key(config: ModelConfig) -> str:
    for env_name in config.api_key_envs:
        value = os.environ.get(env_name, "")
        if value:
            return value
    return ""


def _model_name(config: ModelConfig) -> str:
    return os.environ.get(config.model_env, config.default_model)


def _base_url(config: ModelConfig) -> str:
    return os.environ.get(config.base_url_env, config.default_base_url)


def run_code(code: str, timeout: float = 5.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        result = subprocess.run([PYTHON, tmp], capture_output=True, text=True, timeout=timeout)
        return result.returncode == 0, result.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    finally:
        Path(tmp).unlink(missing_ok=True)


def evaluate_solution(problem: dict, solution_body: str) -> bool:
    code = problem["prompt"] + solution_body + "\n\n" + problem["test"] + f"\ncheck({problem['entry_point']})\n"
    passed, _ = run_code(code)
    return passed


def load_humaneval() -> list[dict]:
    try:
        from human_eval.data import read_problems
        problems = list(read_problems().values())
        print(f"[HumanEval] 使用官方包，共 {len(problems)} 题")
        return problems
    except ImportError:
        print("[HumanEval] 未找到 human-eval 包，回退到本地 15 题子集")
        print("  安装方法：pip install human-eval")
        return LOCAL_PROBLEMS


def _chat_completion_request(config: ModelConfig, api_key: str, messages: list[dict], max_tokens: int, temperature: float) -> dict:
    payload = {
        "model": _model_name(config),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if config.provider == "glm":
        payload["thinking"] = {"type": "enabled"}
    body = json.dumps(payload).encode("utf-8")
    url = _base_url(config).rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
            raise
        insecure_context = ssl._create_unverified_context()
        with urllib.request.urlopen(req, timeout=90, context=insecure_context) as resp:
            return json.loads(resp.read().decode("utf-8"))


def call_chat_model(prompt: str, model_key: str, temperature: float = 0.2) -> str | None:
    config = MODEL_CONFIGS[model_key]
    api_key = _api_key(config)
    if not api_key:
        env_hint = "/".join(config.api_key_envs)
        print(f"  [警告] {env_hint} 未设置，跳过 {config.label} 实验")
        return None
    try:
        data = _chat_completion_request(
            config,
            api_key,
            [
                {
                    "role": "system",
                    "content": "You are a Python code completion assistant. Complete the function. Return ONLY the function body, no markdown, no explanation.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=2048,
            temperature=temperature,
        )
        return data["choices"][0]["message"].get("content", "")
    except Exception as exc:
        print(f"  [{config.label} 错误] {exc}")
        return None

def extract_body(full_response: str) -> str:
    if not full_response:
        return "    pass\n"
    text = full_response.strip()
    if "```" in text:
        parts = text.split("```")
        code_blocks = [part for part in parts if part.strip() and not part.strip().lower().startswith(("python", "py"))]
        if len(parts) >= 3:
            block = parts[1].strip()
            if block.lower().startswith("python"):
                block = block.split("\n", 1)[1] if "\n" in block else ""
            text = block.strip() or text
    lines = [line.rstrip() for line in text.splitlines()]
    # If the model returned a full function, keep only the function body.
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("def "):
            body = lines[idx + 1 :]
            while body and not body[0].strip():
                body.pop(0)
            if body:
                min_indent = min((len(x) - len(x.lstrip())) for x in body if x.strip())
                body = [x[min_indent:] if len(x) >= min_indent else x for x in body]
                return "\n".join("    " + x if x.strip() else "" for x in body) + "\n"
    # Keep only plausible code-looking lines if prose slipped in.
    codeish = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if codeish:
                codeish.append("")
            continue
        if stripped.startswith(("return", "for ", "while ", "if ", "elif ", "else:", "try:", "except", "with ", "import ", "from ", "#", "result", "res", "ans", "seen", "numbers", "lst")) or "=" in stripped:
            codeish.append(line)
    if codeish:
        lines = codeish
    if not lines or not any(line.strip() for line in lines):
        return "    pass\n"
    normalized = []
    for line in lines:
        if not line.strip():
            normalized.append("")
        elif line.startswith((" ", "\t")):
            normalized.append(line)
        else:
            normalized.append("    " + line)
    return "\n".join(normalized) + "\n"

def run_codegen_experiment(problems: list[dict], models: list[str]) -> dict[str, Any]:
    print(f"\n=== 代码生成实验（{len(problems)} 题, 模型: {models}）===")
    records: dict[str, list[bool]] = {model: [] for model in models}

    for i, prob in enumerate(problems, 1):
        tid = prob.get("task_id", f"P{i}")
        print(f"  [{i}/{len(problems)}] {tid}", end="  ", flush=True)
        for model in models:
            raw = call_chat_model(prob["prompt"], model)
            if raw is None:
                records[model].append(False)
                print(f"{model}=SKIP", end=" ", flush=True)
                continue
            body = extract_body(raw)
            passed = evaluate_solution(prob, body)
            records[model].append(passed)
            print(f"{model}={'P' if passed else 'F'}", end=" ", flush=True)
            time.sleep(0.3)
        print()

    result: dict[str, Any] = {"n_problems": len(problems)}
    for model in models:
        vals = records[model]
        result[f"{model}_pass1"] = round(sum(vals) / len(vals) * 100, 1) if vals else None
        print(f"  {MODEL_CONFIGS[model].label} Pass@1 = {result[f'{model}_pass1']}%")
    return result


def run_pylint_on_code(code: str) -> list[str]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        result = subprocess.run(
            [PYTHON, "-m", "pylint", tmp, "--output-format=text", "--score=no", "--disable=C,R", "--enable=W,E"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        msg_ids: list[str] = []
        for line in result.stdout.splitlines():
            parts = line.split(":")
            if len(parts) >= 4:
                code_part = parts[3].strip().split(" ")[0]
                if code_part and code_part[0] in "WECR":
                    msg_ids.append(code_part)
        return msg_ids
    except Exception as exc:
        print(f"  [Pylint 错误] {exc}")
        return []
    finally:
        Path(tmp).unlink(missing_ok=True)


def pylint_predicts_bug_real(code: str) -> bool:
    ids = run_pylint_on_code(code)
    filtered = [msg for msg in ids if msg not in ("W0611",)]
    return bool(filtered)


def compute_metrics(samples: list[dict], predictions: list[bool]) -> dict[str, float]:
    tp = fp = tn = fn = 0
    for sample, predicted in zip(samples, predictions):
        actual = sample["has_bug"]
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and actual:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "precision": round(precision * 100, 1), "recall": round(recall * 100, 1), "f1": round(f1 * 100, 1)}


def run_pylint_experiment(samples: list[dict]) -> dict[str, float]:
    print(f"\n=== Pylint 真实评估（{len(samples)} 样本）===")
    predictions = [pylint_predicts_bug_real(sample["code"]) for sample in samples]
    metrics = compute_metrics(samples, predictions)
    print(f"  Pylint 真实结果 — P:{metrics['precision']}%  R:{metrics['recall']}%  F1:{metrics['f1']}%")
    return metrics


def extract_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start < 0:
        raise ValueError(f"No JSON object found in response: {text[:120]!r}")
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : idx + 1])
    raise ValueError(f"Unclosed JSON object in response: {text[:120]!r}")


def model_detect_bug(code: str, model_key: str) -> tuple[bool, float]:
    config = MODEL_CONFIGS[model_key]
    api_key = _api_key(config)
    if not api_key:
        return False, 0.0
    try:
        data = _chat_completion_request(
            config,
            api_key,
            [
                {"role": "system", "content": 'You are a code defect detector. Answer ONLY with one raw JSON object and no markdown or prose: {"has_bug": true/false, "confidence": 0.0-1.0, "reason": "..."}'},
                {"role": "user", "content": f"Does the following Python code contain a bug?\n\n```python\n{code}\n```"},
            ],
            max_tokens=200,
            temperature=0,
        )
        text = data["choices"][0]["message"].get("content", "{}").strip()
        parsed = extract_json_object(text)
        return bool(parsed.get("has_bug", False)), float(parsed.get("confidence", 0.5))
    except Exception as exc:
        print(f"  [{config.label} 检测错误] {exc}")
        return False, 0.0

def run_model_defect_experiment(samples: list[dict], model_key: str) -> dict[str, float]:
    config = MODEL_CONFIGS[model_key]
    print(f"\n=== {config.label} 直接缺陷检测（{len(samples)} 样本）===")
    if not _api_key(config):
        print(f"  [跳过] {'/'.join(config.api_key_envs)} 未设置")
        return {"precision": None, "recall": None, "f1": None}

    predictions: list[bool] = []
    for i, sample in enumerate(samples, 1):
        predicted, conf = model_detect_bug(sample["code"], model_key)
        predictions.append(predicted)
        actual = sample["has_bug"]
        label = "TP" if predicted and actual else "FP" if predicted else "FN" if actual else "TN"
        print(f"  [{i:2d}] {sample['id']} bug={actual} pred={predicted} conf={conf:.2f} -> {label}")
        time.sleep(0.2)

    metrics = compute_metrics(samples, predictions)
    print(f"  {config.label} 直接检测 — P:{metrics['precision']}%  R:{metrics['recall']}%  F1:{metrics['f1']}%")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 CodeAssist 真实实验")
    parser.add_argument("--models", default="deepseek,qwen,glm", help="要评估的模型，逗号分隔: deepseek,qwen,glm")
    parser.add_argument("--skip-codegen", action="store_true", help="跳过代码生成实验")
    parser.add_argument("--skip-defect", action="store_true", help="跳过缺陷检测实验")
    parser.add_argument("--max-problems", type=int, default=0, help="限制 HumanEval 题数（0=全部）")
    args = parser.parse_args()

    models = [model.strip() for model in args.models.split(",") if model.strip()]
    unknown = [model for model in models if model not in MODEL_CONFIGS]
    if unknown:
        raise SystemExit(f"未知模型: {unknown}; 可选值: {list(MODEL_CONFIGS)}")

    print("=" * 62)
    print("CodeAssist 真实实验脚本")
    print("=" * 62)
    print(f"  模型     : {models}")
    for model in models:
        config = MODEL_CONFIGS[model]
        print(f"  {config.label:<16}: key={'已设置' if _api_key(config) else '未设置'} model={_model_name(config)}")

    all_results: dict[str, Any] = {}

    if not args.skip_codegen:
        problems = load_humaneval()
        if args.max_problems > 0:
            problems = problems[:args.max_problems]
            print(f"  [调试模式] 只跑前 {len(problems)} 题")
        all_results["code_generation"] = run_codegen_experiment(problems, models)
        all_results["ablation_no_rag"] = {"note": "w/o RAG uses the strongest direct model baseline among DeepSeek-V4-Pro, Qwen3.7-Max and GLM-5.2"}

    if not args.skip_defect:
        all_results["defect_pylint_real"] = run_pylint_experiment(SAMPLES)
        for model in models:
            all_results[f"defect_{model}_direct"] = run_model_defect_experiment(SAMPLES, model)

    REAL_RESULTS.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n原始结果已保存至 {REAL_RESULTS}")

    print("\n" + "=" * 62)
    print("复制以下内容替换 paper.tex 中的 \\tbd")
    print("=" * 62)

    cg = all_results.get("code_generation", {})
    dd_pylint = all_results.get("defect_pylint_real", {})

    def fmt(value: Any, suffix: str = "%") -> str:
        return f"{value}{suffix}" if value is not None else r"\tbd"

    latex_break = r"\\"
    codegen_lines = []
    defect_lines = []
    for model in models:
        label = MODEL_CONFIGS[model].label
        pass1 = fmt(cg.get(f"{model}_pass1"))
        codegen_lines.append(f"{label}（直接生成） & {pass1} & (待Pass@5) & (待CodeBLEU) {latex_break}")
        dd_model = all_results.get(f"defect_{model}_direct", {})
        precision = fmt(dd_model.get("precision"))
        recall = fmt(dd_model.get("recall"))
        f1 = fmt(dd_model.get("f1"))
        defect_lines.append(f"{label}（直接检测） & {precision} & {recall} & {f1} {latex_break}")

    pylint_line = (
        f"Pylint（规则检测） & {fmt(dd_pylint.get('precision'))} & "
        f"{fmt(dd_pylint.get('recall'))} & {fmt(dd_pylint.get('f1'))} {latex_break}"
    )
    print("-- 表4（将以下模型行替换 \\tbd 所在行）------------------------------")
    print("\n".join(codegen_lines))
    print()
    print("-- 表5（Pylint 和模型行替换 \\tbd）--------------------------------")
    print(pylint_line)
    print("\n".join(defect_lines))

    print("注意：Pass@5 需要对每题采样 5 次生成，CodeBLEU 需要安装 sacrebleu 和 tree-sitter。")
    print("      SonarQube 需手动部署并单独接入。")


if __name__ == "__main__":
    main()
