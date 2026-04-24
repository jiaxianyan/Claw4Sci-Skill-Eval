#!/usr/bin/env python3
"""Evaluate one skill against a 13-item rubric.

This script scores a skill package with:
1. Five hard checks that are deterministic and CI-friendly.
2. Eight soft checks judged by an LLM through the OpenRouter API.

The core assumption behind the rubric is that a good skill should be concise
and standardized.

Examples
--------

Run only hard checks:

    python scripts/evaluate_skill_rubric.py path/to/skill --skip-llm --skip-links

Run hard checks plus OpenRouter judgment:

    set OPENROUTER_API_KEY=...
    python scripts/evaluate_skill_rubric.py path/to/skill --model openai/gpt-4.1-mini
"""

from __future__ import annotations

import argparse
import ast
import json
import http.client
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml
except ImportError:  # pragma: no cover - handled at runtime
    yaml = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "google/gemini-3.1-flash-lite-preview"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_REPORT_DIR = ROOT / "docs" / "skill-rubric-reports"
BAD_BUCKET_NAMES = {
    "utils",
    "util",
    "tools",
    "tool",
    "helpers",
    "helper",
    "common",
    "misc",
    "tmp",
    "test",
}
REQUIRED_FRONTMATTER_FIELDS = {"name", "description"}
SUPPORTED_FENCE_LANGS = {"python", "py", "json", "yaml", "yml", "bash", "sh"}
HARD_CHECK_COUNT = 5
SOFT_CHECKS: dict[str, dict[str, str]] = {
    "S1": {
        "title": "Triggers",
        "pass_standard": (
            "Pass if the skill explicitly states when to use it with concrete trigger scenarios."
        ),
        "fail_standard": (
            "Fail if it only describes capability in generic terms and does not say when to activate the skill."
        ),
        "focus": (
            "Look for explicit usage triggers such as 'Use this skill when...' or scenario-based routing rules."
        ),
    },
    "S2": {
        "title": "Perspective",
        "pass_standard": (
            "Pass if the skill is written in an objective third-person capability/instruction style."
        ),
        "fail_standard": (
            "Fail if first-person or second-person phrasing creates role confusion, such as 'I can' or 'You should'."
        ),
        "focus": (
            "Judge narrative voice consistency across the document, not just one sentence."
        ),
    },
    "S3": {
        "title": "Coherence",
        "pass_standard": (
            "Pass if the skill encapsulates one coherent unit of work that can be "
            "activated precisely and composes well with other skills. It may include "
            "multiple tightly connected steps when they naturally belong to one workflow."
        ),
        "fail_standard": (
            "Fail if the skill is scoped too broadly by combining unrelated "
            "responsibilities, or scoped too narrowly so a normal single task would "
            "require loading several separate skills."
        ),
        "focus": (
            "Judge whether the skill covers a complete but focused unit of work: not "
            "a grab bag of unrelated jobs, and not an over-fragmented slice that "
            "cannot accomplish a useful task on its own."
        ),
    },
    "S4": {
        "title": "Signal-to-Noise",
        "pass_standard": (
            "Pass if most content is domain-specific, project-specific, or operationally high-signal."
        ),
        "fail_standard": (
            "Fail if it contains filler, textbook knowledge, or obvious background the base model already knows."
        ),
        "focus": (
            "Assess density of actionable, non-generic information."
        ),
    },
    "S5": {
        "title": "Procedural",
        "pass_standard": (
            "Pass if the core content is structured as ordered steps, workflow, or a checklist."
        ),
        "fail_standard": (
            "Fail if it is mostly loose prose, slogans, or isolated examples without a process."
        ),
        "focus": (
            "Judge whether the skill tells the agent how to execute the task step by step."
        ),
    },
    "S6": {
        "title": "Defaults",
        "pass_standard": (
            "Pass if the skill provides a default path and fallback path for non-trivial choices."
        ),
        "fail_standard": (
            "Fail if it presents several peer options without convergence guidance."
        ),
        "focus": (
            "Look for explicit priority rules such as prefer A, otherwise use B."
        ),
    },
    "S7": {
        "title": "Examples",
        "pass_standard": (
            "Pass if the skill provides explicit input-output examples, few-shot samples, or a concrete output template."
        ),
        "fail_standard": (
            "Fail if output requirements are described only abstractly in plain language with no example/template."
        ),
        "focus": (
            "Look for concrete demonstrations of expected inputs, outputs, or exact output structure."
        ),
    },
    "S8": {
        "title": "Validation",
        "pass_standard": (
            "Pass if the skill explicitly requires verification after execution, such as checking logs, checking outputs, or retrying on failure."
        ),
        "fail_standard": (
            "Fail if it performs actions in a one-way manner and stops without checking success."
        ),
        "focus": (
            "Look for an explicit validation loop, not just a vague statement about quality."
        ),
    },
}


@dataclass
class CheckResult:
    id: str
    title: str
    passed: int
    reason: str
    evidence: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one skill directory or SKILL.md against a 13-item rubric."
    )
    parser.add_argument(
        "skill",
        type=Path,
        help="Path to a skill directory or directly to SKILL.md",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Optional root directory for default report outputs",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenRouter model for soft checks (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENROUTER_API_KEY",
        help="Environment variable that stores the OpenRouter API key",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip the eight soft checks and only run hard checks",
    )
    parser.add_argument(
        "--skip-links",
        action="store_true",
        help="Skip H4 dead-link probing",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP timeout in seconds for link checks and OpenRouter requests",
    )
    parser.add_argument(
        "--max-body-chars",
        type=int,
        default=24000,
        help="Max SKILL.md body characters sent to the LLM",
    )
    parser.add_argument(
        "--dump-prompts",
        action="store_true",
        help="Print the OpenRouter system/user prompts to stdout",
    )
    parser.add_argument(
        "--skip-existing-complete",
        action="store_true",
        help=(
            "Skip evaluation when the target report already exists and is complete for "
            "the current mode"
        ),
    )
    return parser.parse_args()


def ensure_yaml_available() -> None:
    if yaml is None:
        raise SystemExit("PyYAML is required. Install it with: pip install pyyaml")


def resolve_skill_paths(path: Path) -> tuple[Path, Path]:
    path = path.resolve()
    if path.is_file():
        if path.name != "SKILL.md":
            raise SystemExit(f"Expected a skill directory or SKILL.md, got file: {path}")
        return path.parent, path
    skill_md = path / "SKILL.md"
    if not skill_md.is_file():
        raise SystemExit(f"SKILL.md not found under: {path}")
    return path, skill_md


def default_output_path(
    skill_dir: Path,
    frontmatter_norm: dict[str, Any],
    base_dir: Path | None = None,
) -> Path:
    name = frontmatter_norm.get("name")
    if isinstance(name, str) and name.strip():
        stem = slugify_name(name)
    else:
        stem = slugify_name(skill_dir.name) or "skill"
    report_dir = base_dir.resolve() if base_dir is not None else DEFAULT_REPORT_DIR
    try:
        rel_parts = skill_dir.resolve().relative_to(ROOT).parts
    except ValueError:
        rel_parts = ()
    if len(rel_parts) >= 3 and rel_parts[0] == "skill-survey-repos":
        report_dir = report_dir / rel_parts[1] / rel_parts[2]
    return report_dir / f"{stem}.json"


def prompt_output_path(report_path: Path) -> Path:
    return report_path.with_name(f"{report_path.stem}.prompts.json")


def strip_leading_html_comment(text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith("<!--"):
        end = stripped.find("-->")
        if end != -1:
            stripped = stripped[end + 3 :].lstrip()
    return stripped


def extract_frontmatter(text: str) -> tuple[dict[str, Any] | None, str, str]:
    stripped = strip_leading_html_comment(text)
    if not stripped.startswith("---"):
        return None, "", "missing_yaml_frontmatter"
    rest = stripped[3:]
    if rest.startswith("\r\n"):
        rest = rest[2:]
    elif rest.startswith("\n"):
        rest = rest[1:]
    end = re.search(r"^---\s*$", rest, flags=re.MULTILINE)
    if not end:
        return None, "", "unclosed_yaml_frontmatter"
    frontmatter_raw = rest[: end.start()]
    body = rest[end.end() :].lstrip("\r\n")
    try:
        data = yaml.safe_load(frontmatter_raw) or {}
    except Exception as exc:
        return None, body, f"yaml_parse_error: {exc}"
    if not isinstance(data, dict):
        return None, body, "yaml_root_not_mapping"
    return data, body, "yaml_ok"


def normalize_frontmatter_keys(frontmatter: dict[str, Any]) -> dict[str, Any]:
    return {str(key).lower(): value for key, value in frontmatter.items()}


def slugify_name(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "-", name)
    return re.sub(r"-{2,}", "-", name).strip("-")


def collect_http_links(markdown_text: str) -> list[str]:
    return sorted(set(re.findall(r"https?://[^\s)<>\]]+", markdown_text)))


def find_fenced_code_blocks(markdown_text: str) -> list[tuple[str, str]]:
    pattern = re.compile(r"```([^\n`]*)\n(.*?)```", flags=re.DOTALL)
    blocks: list[tuple[str, str]] = []
    for lang, code in pattern.findall(markdown_text):
        lang_norm = lang.strip().lower().split()[0] if lang.strip() else ""
        blocks.append((lang_norm, code))
    return blocks


def compact_evidence(items: Iterable[str], limit: int = 4) -> list[str]:
    return list(items)[:limit]


def h1_naming(skill_dir: Path, frontmatter_norm: dict[str, Any], yaml_status: str) -> CheckResult:
    folder_name = skill_dir.name
    reasons: list[str] = []
    evidence = [f"folder={folder_name}"]

    if len(folder_name) > 64:
        reasons.append("folder name exceeds 64 characters")
    folder_ok = bool(re.fullmatch(r"[a-z0-9-]+", folder_name))
    if not folder_ok:
        reasons.append("folder name must contain only lowercase letters, numbers, and hyphens")
    if re.search(r"<[^>]+>", folder_name):
        reasons.append("folder name contains XML-like tags")
    if "--" in folder_name or folder_name.startswith("-") or folder_name.endswith("-"):
        reasons.append("folder name is not normalized kebab-case")
    if folder_name in BAD_BUCKET_NAMES:
        reasons.append("folder name is a generic bucket name")

    yaml_name = frontmatter_norm.get("name") if yaml_status == "yaml_ok" else None
    if not isinstance(yaml_name, str) or not yaml_name.strip():
        reasons.append("frontmatter name missing")
    else:
        if len(yaml_name) > 64:
            reasons.append("frontmatter name exceeds 64 characters")
        if re.search(r"<[^>]+>", yaml_name):
            reasons.append("frontmatter name contains XML-like tags")
        if not re.fullmatch(r"[a-z0-9-]+", yaml_name):
            reasons.append(
                "frontmatter name must contain only lowercase letters, numbers, and hyphens"
            )
        name_slug = slugify_name(yaml_name)
        evidence.append(f"frontmatter.name={yaml_name}")
        evidence.append(f"slugified_name={name_slug}")
        if name_slug != folder_name:
            evidence.append("frontmatter_name_differs_from_folder=true")

    return CheckResult(
        id="H1",
        title="Naming",
        passed=0 if reasons else 1,
        reason="; ".join(reasons) if reasons else "folder and frontmatter names are standardized",
        evidence=evidence,
    )


def h2_yaml_schema(frontmatter: dict[str, Any] | None, yaml_status: str) -> CheckResult:
    evidence = [f"yaml_status={yaml_status}"]
    if frontmatter is None:
        return CheckResult(
            id="H2",
            title="YAML Schema",
            passed=0,
            reason="missing or invalid YAML frontmatter",
            evidence=evidence,
        )

    norm = normalize_frontmatter_keys(frontmatter)
    missing = [field for field in sorted(REQUIRED_FRONTMATTER_FIELDS) if not norm.get(field)]
    if missing:
        evidence.extend([f"missing={field}" for field in missing])
        return CheckResult(
            id="H2",
            title="YAML Schema",
            passed=0,
            reason=f"required frontmatter fields missing: {', '.join(missing)}",
            evidence=evidence,
        )

    evidence.extend([f"keys={','.join(sorted(norm.keys()))}"])
    return CheckResult(
        id="H2",
        title="YAML Schema",
        passed=1,
        reason="YAML frontmatter parsed and required fields are present",
        evidence=evidence,
    )


def h3_limits(skill_text: str, body: str, frontmatter_norm: dict[str, Any]) -> CheckResult:
    effective_body = body if body.strip() else skill_text
    total_lines = len(effective_body.splitlines())
    description = frontmatter_norm.get("description")
    description_len = len(description) if isinstance(description, str) else -1
    passed = int(total_lines < 500 and 0 <= description_len < 1024)
    reason = "line count and description length are within limits"
    if not passed:
        reason = f"line_count={total_lines}, description_len={description_len}"
    return CheckResult(
        id="H3",
        title="Limits",
        passed=passed,
        reason=reason,
        evidence=[
            f"total_lines={total_lines}",
            f"body_lines={len(effective_body.splitlines())}",
            f"description_len={description_len}",
        ],
    )


def probe_url(url: str, timeout: float) -> tuple[bool, str]:
    headers = {"User-Agent": "skill-rubric-evaluator/1.0"}
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            final_url = response.geturl()
            ok = status == 200
            return ok, f"status={status} final_url={final_url}"
    except urllib.error.HTTPError as exc:
        return False, f"http_error={exc.code}"
    except urllib.error.URLError as exc:
        return False, f"url_error={exc.reason}"
    except (TimeoutError, socket.timeout):
        return False, "timeout"
    except http.client.InvalidURL as exc:
        return False, f"invalid_url={exc}"
    except http.client.RemoteDisconnected:
        return False, "remote_disconnected"
    except UnicodeError as exc:
        return False, f"invalid_url={exc}"
    except OSError as exc:
        return False, f"probe_error={exc}"


def h4_dead_links(body: str, timeout: float, skip_links: bool) -> CheckResult:
    links = collect_http_links(body)
    if skip_links:
        return CheckResult(
            id="H4",
            title="Dead Links",
            passed=0,
            reason="link probing skipped by flag",
            evidence=[f"detected_links={len(links)}"],
        )

    if not links:
        return CheckResult(
            id="H4",
            title="Dead Links",
            passed=1,
            reason="no external links found",
            evidence=["detected_links=0"],
        )

    failures: list[str] = []
    evidence: list[str] = [f"detected_links={len(links)}"]
    for url in links:
        ok, detail = probe_url(url, timeout=timeout)
        evidence.append(f"{url} -> {detail}")
        if not ok:
            failures.append(f"{url} -> {detail}")

    return CheckResult(
        id="H4",
        title="Dead Links",
        passed=0 if failures else 1,
        reason="all external links returned HTTP 200" if not failures else "one or more external links failed probing",
        evidence=compact_evidence(evidence, limit=10) + compact_evidence(failures, limit=4),
    )


def parse_python(code: str) -> str | None:
    try:
        ast.parse(code)
        return None
    except SyntaxError as exc:
        return f"{exc.msg} at line {exc.lineno}"


def parse_json(code: str) -> str | None:
    try:
        json.loads(code)
        return None
    except json.JSONDecodeError as exc:
        return f"{exc.msg} at line {exc.lineno}"


def parse_yaml(code: str) -> str | None:
    try:
        yaml.safe_load(code)
        return None
    except Exception as exc:
        return str(exc)


def parse_shell(code: str) -> str | None:
    try:
        logical_lines: list[str] = []
        current = ""
        for raw_line in code.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if current:
                current = f"{current} {stripped}"
            else:
                current = stripped
            if current.endswith("\\"):
                current = current[:-1].rstrip()
                continue
            logical_lines.append(current)
            current = ""
        if current:
            logical_lines.append(current)

        for line in logical_lines:
            shlex.split(line, posix=True)
        return None
    except ValueError as exc:
        return str(exc)


def run_js_syntax_check(file_path: Path) -> str | None:
    node = shutil.which("node")
    if not node:
        return "node not available for JavaScript syntax validation"
    try:
        result = subprocess.run(
            [node, "--check", str(file_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return f"node --check could not run: {exc}"
    if result.returncode == 0:
        return None
    return (result.stderr or result.stdout).strip() or "node --check failed"


def check_file_syntax(file_path: Path) -> str | None:
    suffix = file_path.suffix.lower()
    text = file_path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".py":
        return parse_python(text)
    if suffix in {".json"}:
        return parse_json(text)
    if suffix in {".yaml", ".yml"}:
        return parse_yaml(text)
    if suffix in {".sh", ".bash"}:
        return parse_shell(text)
    if suffix in {".js", ".mjs", ".cjs"}:
        return run_js_syntax_check(file_path)
    return None


def check_fence_syntax(lang: str, code: str) -> str | None:
    if lang in {"python", "py"}:
        return parse_python(code)
    if lang == "json":
        return parse_json(code)
    if lang in {"yaml", "yml"}:
        return parse_yaml(code)
    if lang in {"bash", "sh"}:
        return parse_shell(code)
    return None


def h5_ast_check(skill_dir: Path, skill_text: str) -> CheckResult:
    errors: list[str] = []
    evidence: list[str] = []

    code_files = [
        path
        for path in skill_dir.rglob("*")
        if path.is_file() and not any(part.startswith(".") for part in path.parts) and path.suffix.lower() in {
            ".py",
            ".json",
            ".yaml",
            ".yml",
            ".sh",
            ".bash",
            ".js",
            ".mjs",
            ".cjs",
        }
    ]
    for path in code_files:
        error = check_file_syntax(path)
        rel = path.relative_to(skill_dir).as_posix()
        if error:
            errors.append(f"{rel}: {error}")
        else:
            evidence.append(f"file_ok={rel}")

    for index, (lang, code) in enumerate(find_fenced_code_blocks(skill_text), start=1):
        if lang not in SUPPORTED_FENCE_LANGS:
            continue
        error = check_fence_syntax(lang, code)
        if error:
            errors.append(f"markdown_fence_{index}[{lang}]: {error}")
        else:
            evidence.append(f"fence_ok={index}:{lang}")

    return CheckResult(
        id="H5",
        title="AST Check",
        passed=0 if errors else 1,
        reason="all supported script files and code fences passed syntax checks"
        if not errors
        else "syntax issues found in script files or markdown code fences",
        evidence=compact_evidence(evidence, limit=8) + compact_evidence(errors, limit=8),
    )


def build_openrouter_system_prompt() -> str:
    return textwrap.dedent(
        """
        You are a strict evaluator for agent skills. Judge whether one skill is concise, standardized, and operationally clear.

        Output JSON only. Do not include markdown fences. Do not add commentary outside JSON.

        Return exactly this schema:
        {
          "score": 0 or 1,
          "reason": "...",
          "evidence": ["...", "..."]
        }

        Scoring rules:
        - Use binary scoring only: 1 = pass, 0 = fail.
        - Be conservative. If evidence is weak or ambiguous, score 0.
        - Keep each reason under 40 words.
        - Evidence must quote or closely cite concrete phrases from the skill.
        - Evaluate only the single metric named by the user. Do not score other metrics.
        """
    ).strip()


def build_openrouter_user_prompt(
    skill_dir: Path,
    frontmatter: dict[str, Any] | None,
    body: str,
    max_body_chars: int,
    metric_id: str,
) -> str:
    description = ""
    if isinstance(frontmatter, dict):
        raw_description = frontmatter.get("description", "")
        if isinstance(raw_description, str):
            description = raw_description

    tree_lines: list[str] = []
    for path in sorted(skill_dir.rglob("*")):
        if any(part.startswith(".") for part in path.parts):
            continue
        rel = path.relative_to(skill_dir).as_posix()
        depth = rel.count("/")
        if depth > 2:
            continue
        suffix = "/" if path.is_dir() else ""
        tree_lines.append(f"{'  ' * depth}{rel}{suffix}")
        if len(tree_lines) >= 80:
            tree_lines.append("... (truncated)")
            break

    metric = SOFT_CHECKS[metric_id]
    rubric = textwrap.dedent(
        f"""
        Evaluate only one soft metric: {metric_id} {metric['title']}

        Pass standard:
        {metric['pass_standard']}

        Fail standard:
        {metric['fail_standard']}

        Evaluation focus:
        {metric['focus']}
        """
    ).strip()

    if metric_id in {"S1", "S2"}:
        return textwrap.dedent(
            f"""
            Rubric:
            {rubric}

            Input text:
            {description}
            """
        ).strip()

    effective_body = body if body.strip() else (skill_dir / "SKILL.md").read_text(
        encoding="utf-8", errors="replace"
    )
    trimmed_body = effective_body[:max_body_chars]
    body_note = ""
    if len(effective_body) > max_body_chars:
        body_note = (
            f"\n[Note] The SKILL.md body was truncated from {len(effective_body)} "
            f"to {max_body_chars} characters.\n"
        )

    return textwrap.dedent(
        f"""
        Skill path: {skill_dir}

        Rubric:
        {rubric}

        Frontmatter JSON:
        {json.dumps(frontmatter or {}, ensure_ascii=False, indent=2)}

        Skill tree snapshot:
        {os.linesep.join(tree_lines) if tree_lines else "(no visible files beyond SKILL.md)"}
        {body_note}
        SKILL.md body:
        {trimmed_body}
        """
    ).strip()


def strip_json_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", text)
        text = re.sub(r"\n```$", "", text)
    return text.strip()


def parse_json_content(text: str) -> dict[str, Any]:
    cleaned = strip_json_fences(text)
    return json.loads(cleaned)


def build_json_repair_system_prompt() -> str:
    return textwrap.dedent(
        """
        You repair malformed model outputs into valid JSON.

        Output JSON only. Do not include markdown fences. Do not add commentary.
        Preserve the original meaning, but rewrite string values if needed to make the JSON valid.

        Return exactly this schema:
        {
          "score": 0 or 1,
          "reason": "...",
          "evidence": ["...", "..."]
        }
        """
    ).strip()


def request_openrouter_text(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
) -> str:
    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://local.skill.rubric",
            "X-Title": "skill-rubric-evaluator",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenRouter connection error: {exc.reason}") from exc

    parsed = json.loads(raw)
    try:
        content = parsed["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected OpenRouter response: {raw}") from exc
    if not isinstance(content, str):
        raise RuntimeError(f"Expected string content from OpenRouter, got: {type(content)!r}")
    return content


def repair_json_via_openrouter(
    api_key: str,
    model: str,
    malformed_content: str,
    timeout: float,
) -> dict[str, Any]:
    repair_user_prompt = textwrap.dedent(
        f"""
        Repair the following malformed JSON-like output into valid JSON.

        Malformed content:
        {malformed_content}
        """
    ).strip()
    repaired_content = request_openrouter_text(
        api_key=api_key,
        model=model,
        system_prompt=build_json_repair_system_prompt(),
        user_prompt=repair_user_prompt,
        timeout=timeout,
    )
    return parse_json_content(repaired_content)


def call_openrouter(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
) -> dict[str, Any]:
    content = request_openrouter_text(
        api_key=api_key,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        timeout=timeout,
    )
    try:
        return parse_json_content(content)
    except json.JSONDecodeError as exc:
        try:
            repaired = repair_json_via_openrouter(
                api_key=api_key,
                model=model,
                malformed_content=content,
                timeout=timeout,
            )
        except Exception as repair_exc:
            preview = strip_json_fences(content)[:500]
            raise RuntimeError(
                "OpenRouter returned malformed JSON and automatic repair failed. "
                f"Initial parse error: {exc}. Raw content preview: {preview}. "
                f"Repair error: {repair_exc}"
            ) from repair_exc
        return repaired


def normalize_soft_result(metric_id: str, raw: dict[str, Any]) -> CheckResult:
    title = SOFT_CHECKS[metric_id]["title"]
    score = raw.get("score", 0)
    reason = str(raw.get("reason", "missing reason"))
    evidence = raw.get("evidence", [])
    if not isinstance(evidence, list):
        evidence = [str(evidence)]
    return CheckResult(
        id=metric_id,
        title=title,
        passed=1 if score == 1 else 0,
        reason=reason,
        evidence=[str(x) for x in evidence[:4]],
    )


def summarize_results(results: list[CheckResult]) -> dict[str, Any]:
    hard = [item for item in results if item.id.startswith("H")]
    soft = [item for item in results if item.id.startswith("S")]
    return {
        "hard_score": sum(item.passed for item in hard),
        "hard_max": len(hard),
        "soft_score": sum(item.passed for item in soft),
        "soft_max": len(soft),
        "total_score": sum(item.passed for item in results),
        "total_max": len(results),
    }


def existing_report_is_complete(output_path: Path, skip_llm: bool) -> bool:
    if not output_path.is_file():
        return False
    try:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    meta = payload.get("meta")
    summary = payload.get("summary")
    results = payload.get("results")
    if not isinstance(meta, dict) or not isinstance(summary, dict) or not isinstance(results, list):
        return False
    hard_max = summary.get("hard_max")
    soft_max = summary.get("soft_max")
    total_max = summary.get("total_max")
    if hard_max != HARD_CHECK_COUNT:
        return False
    expected_soft = 0 if skip_llm else len(SOFT_CHECKS)
    expected_total = HARD_CHECK_COUNT + expected_soft
    if soft_max != expected_soft or total_max != expected_total:
        return False
    stored_skip_llm = meta.get("skip_llm")
    return stored_skip_llm is skip_llm


def print_report(results: list[CheckResult], meta: dict[str, Any]) -> None:
    print(f"skill: {meta['skill_dir']}")
    print(f"skill_md: {meta['skill_md']}")
    print(f"evaluated_at_epoch: {meta['evaluated_at_epoch']}")
    print(f"output_path: {meta['output_path']}")
    print(f"prompt_output_path: {meta['prompt_output_path']}")
    print("")

    for prefix in ("H", "S"):
        section = [item for item in results if item.id.startswith(prefix)]
        if not section:
            continue
        label = "Hard Checks" if prefix == "H" else "Soft Checks"
        print(label)
        for item in section:
            mark = "PASS" if item.passed else "FAIL"
            print(f"  [{mark}] {item.id} {item.title}: {item.reason}")
            for ev in item.evidence[:3]:
                print(f"      - {ev}")
        print("")

    summary = summarize_results(results)
    print(
        "Summary: "
        f"hard {summary['hard_score']}/{summary['hard_max']}, "
        f"soft {summary['soft_score']}/{summary['soft_max']}, "
        f"total {summary['total_score']}/{summary['total_max']}"
    )


def main() -> None:
    ensure_yaml_available()
    args = parse_args()
    skill_dir, skill_md = resolve_skill_paths(args.skill)

    skill_text = skill_md.read_text(encoding="utf-8", errors="replace")
    frontmatter, body, yaml_status = extract_frontmatter(skill_text)
    frontmatter_norm = normalize_frontmatter_keys(frontmatter or {})
    output_path = args.output.resolve() if args.output else default_output_path(
        skill_dir, frontmatter_norm, base_dir=args.output_root
    )
    prompts_path = prompt_output_path(output_path)

    if args.skip_existing_complete and existing_report_is_complete(
        output_path, skip_llm=args.skip_llm
    ):
        print(f"Skipping existing complete report: {output_path}")
        return

    hard_results = [
        h1_naming(skill_dir, frontmatter_norm, yaml_status),
        h2_yaml_schema(frontmatter, yaml_status),
        h3_limits(skill_text, body, frontmatter_norm),
        h4_dead_links(body, timeout=args.timeout, skip_links=args.skip_links),
        h5_ast_check(skill_dir, skill_text),
    ]

    soft_results: list[CheckResult] = []
    llm_raw: dict[str, Any] | None = None
    system_prompt: str | None = None
    user_prompts: dict[str, str] = {}

    should_prepare_prompts = True
    if should_prepare_prompts:
        system_prompt = build_openrouter_system_prompt()
        if args.dump_prompts:
            print("=== OPENROUTER SYSTEM PROMPT ===")
            print(system_prompt)
            print("")
        for metric_id in SOFT_CHECKS:
            user_prompts[metric_id] = build_openrouter_user_prompt(
                skill_dir=skill_dir,
                frontmatter=frontmatter,
                body=body,
                max_body_chars=args.max_body_chars,
                metric_id=metric_id,
            )
            if args.dump_prompts:
                print(f"=== OPENROUTER USER PROMPT {metric_id} ===")
                print(user_prompts[metric_id])
                print("")

    if not args.skip_llm:
        api_key = os.environ.get(args.api_key_env, "").strip()
        if not api_key:
            raise SystemExit(
                f"Missing OpenRouter API key. Set {args.api_key_env} or use --skip-llm."
            )
        llm_raw = {}
        for metric_id in SOFT_CHECKS:
            raw = call_openrouter(
                api_key=api_key,
                model=args.model,
                system_prompt=system_prompt,
                user_prompt=user_prompts[metric_id],
                timeout=args.timeout,
            )
            llm_raw[metric_id] = raw
            soft_results.append(normalize_soft_result(metric_id, raw))

    results = hard_results + soft_results
    meta = {
        "skill_dir": str(skill_dir),
        "skill_md": str(skill_md),
        "evaluated_at_epoch": int(time.time()),
        "model": None if args.skip_llm else args.model,
        "skip_llm": args.skip_llm,
        "skip_links": args.skip_links,
        "yaml_status": yaml_status,
    }
    report = {
        "meta": meta,
        "summary": summarize_results(results),
        "results": [asdict(item) for item in results],
        "llm_raw": llm_raw,
        "openrouter_prompts": {
            "system": system_prompt,
            "users": user_prompts,
        }
        if (args.dump_prompts or not args.skip_llm)
        else None,
    }

    meta["output_path"] = str(output_path)
    meta["prompt_output_path"] = str(prompts_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    prompts_payload = {
        "meta": {
            "skill_dir": str(skill_dir),
            "skill_md": str(skill_md),
            "model": None if args.skip_llm else args.model,
        },
        "system": system_prompt,
        "users": user_prompts,
    }
    prompts_path.write_text(
        json.dumps(prompts_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print_report(results, meta)


if __name__ == "__main__":
    main()
