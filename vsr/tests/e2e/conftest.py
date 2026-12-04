"""Shared fixtures, fail-closed guards, baseline fingerprints, and anti-leakage scanners for E2E tests.

Design rules:
1. Strict by default: missing deliverables FAIL unless `--allow-pending` (or `VSR_E2E_ALLOW_PENDING=1`) is set.
2. `--allow-pending` skips ONLY when the target file/module/artifact does not exist on disk yet.
   Once a deliverable exists, all schema, math, and anti-leakage checks run at full strictness.
3. F12 / R1 integrity and baseline checks NEVER skip.
4. Never writes __pycache__ or temp files into `midterm_baseline/` or `18794project/`.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Iterable

import numpy as np
import pytest
from PIL import Image

# ---------------------------------------------------------------------------
# Canonical Paths & Sys.Path Setup
# ---------------------------------------------------------------------------

E2E_DIR = Path(__file__).resolve().parent
TESTS_DIR = E2E_DIR.parent
VSR_ROOT = TESTS_DIR.parent
PROJ_18794_ROOT = VSR_ROOT.parent.parent
REPO_ROOT = PROJ_18794_ROOT.parent

MIDTERM_BASELINE_DIR = PROJ_18794_ROOT / "projects" / "midterm_baseline"
LEGACY_18794PROJECT_DIR = PROJ_18794_ROOT / "18794project"
MIDTERM_OVERLEAF_STYLE = PROJ_18794_ROOT / "projects" / "midterm_report_overleaf" / "style.sty"
PROPOSAL_STYLE = PROJ_18794_ROOT / "projects" / "ProjectProposal" / "style.sty"

if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))


# ---------------------------------------------------------------------------
# Pinned Reference Fingerprints & Ground-Truth Constants
# ---------------------------------------------------------------------------

MIDTERM_BASELINE_FILE_COUNT = 69
MIDTERM_BASELINE_TREE_SHA256 = "8f3acb30dc657bcafd03578c4781b076ac7f49d03b7319903433c76e0359f050"

LEGACY_18794PROJECT_HEAD = "4662afdeddf695408e7ba050346fa5641704d4a9"
LEGACY_18794PROJECT_FILE_COUNT = 122
# Computed by identical sorted relpath:size:sha256 algorithm on unmodified HEAD 4662afde
# (Explorer 1 reported f8f7615048397e943d55b34ad01d04e64b8a4fb14117d2fdcda3231d6bd80dc3 using a different serialization;
# we pin both the clean git HEAD/status check and the deterministic tree_sha256 of the clean 122-file tree).
LEGACY_18794PROJECT_TREE_SHA256 = "015dc118e6733f3d102ba6b7a90ce949b038cbac3c37a987bcb1bb15ffd2545e"

STYLE_STY_BYTES = 10920
STYLE_STY_SHA256 = "75cd5b144f383caca6805e71e22225195ac12738524b73a2afb3904dcb62258b"
PROPOSAL_STYLE_SHA256 = "8d89783416c5b89867edbc432e089fc584463825501ce2ea77c64cea99f79c55"

FOLD_0_COUNTS: dict[str, int] = {
    "vivado_windows": 80,
    "blender_windows": 71,
    "unreal_engine_windows": 35,
    "illustrator_windows": 31,
    "android_studio_macos": 80,
    "windows_common_windows": 81,
    "word_macos": 84,
    "matlab_macos": 93,
}

FOLD_1_COUNTS: dict[str, int] = {
    "solidworks_windows": 77,
    "fruitloops_windows": 57,
    "davinci_macos": 44,
    "pycharm_macos": 78,
    "vmware_macos": 41,
    "macos_common_macos": 65,
    "powerpoint_windows": 82,
    "origin_windows": 62,
}

# Strictly for leakage/rejection verification — NEVER evaluated or tuned in Phase 1
FOLD_2_COUNTS: dict[str, int] = {
    "inventor_windows": 70,
    "autocad_windows": 34,
    "premiere_windows": 52,
    "photoshop_windows": 51,
    "vscode_macos": 55,
    "quartus_windows": 45,
    "linux_common_linux": 50,
    "excel_macos": 64,
    "eviews_windows": 50,
    "stata_windows": 49,
}

FOLD_0_GROUPS = frozenset(FOLD_0_COUNTS.keys())
FOLD_1_GROUPS = frozenset(FOLD_1_COUNTS.keys())
FOLD_2_GROUPS = frozenset(FOLD_2_COUNTS.keys())
DEV_GROUPS = FOLD_0_GROUPS | FOLD_1_GROUPS
ALL_GROUPS = DEV_GROUPS | FOLD_2_GROUPS

FULL_EXPECTED_DENOMINATORS: dict[str, int] = {
    "total": 1581,
    "fold_0": 555,
    "fold_1": 506,
    "fold_2": 520,
    "dev": 1061,
    "full_ok": 864,
    "final_ok": 1025,
    "any_ok": 1114,
    "both_correct": 821,
    "rescued_by_mvp": 204,
    "broken_by_mvp": 43,
    "selection_miss": 46,
    "both_wrong": 467,
    "type_c_covered": 256,
    "type_c_missed": 211,
}

DEV_EXPECTED_DENOMINATORS: dict[str, int] = {
    "total": 1061,
    "fold_0": 555,
    "fold_1": 506,
    "full_ok": 608,
    "final_ok": 707,
    "any_ok": 761,
    "both_correct": 583,
    "rescued_by_mvp": 124,
    "broken_by_mvp": 25,
    "selection_miss": 29,
    "both_wrong": 300,
    "type_c_covered": 160,
    "type_c_missed": 140,
}

VALID_ERROR_TYPES = frozenset(
    {"both_correct", "rescued_by_mvp", "broken_by_mvp", "selection_miss", "both_wrong"}
)

REQUIRED_MANIFEST_FIELDS = (
    "sample_id",
    "app_group",
    "application",
    "platform",
    "category_group",
    "ui_type",
    "fold",
    "split_role",
    "img_filename",
    "img_size",
    "instruction",
    "instruction_cn",
    "target_bbox",
    "target_area_ratio",
    "candidates_raw",
    "mvp_centroid_candidate",
    "mvp_final_prediction",
    "full_ok",
    "final_ok",
    "any_ok",
    "error_type",
    "type_c_covered",
)


# ---------------------------------------------------------------------------
# Pytest CLI Options & Markers
# ---------------------------------------------------------------------------

def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--allow-pending",
        action="store_true",
        default=False,
        help="Skip tests whose target future milestone artifacts do not exist yet; strict FAIL by default.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "tier1: Tier 1 happy-path functional E2E test")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary/negative/corner E2E test")
    config.addinivalue_line("markers", "tier3: Tier 3 cross-feature pairwise E2E test")
    config.addinivalue_line("markers", "tier4: Tier 4 real-world E2E acceptance scenario")
    config.addinivalue_line("markers", "always_on: R1 integrity/anti-leakage invariant that never skips")


def is_allow_pending(request: pytest.FixtureRequest) -> bool:
    return bool(
        request.config.getoption("--allow-pending")
        or os.environ.get("VSR_E2E_ALLOW_PENDING", "").strip() == "1"
    )


def require_artifact(request: pytest.FixtureRequest, path: Path, milestone: str, desc: str = "") -> Path:
    if path.exists():
        return path
    msg = f"[{milestone}] Missing deliverable: {path}" + (f" ({desc})" if desc else "")
    if is_allow_pending(request):
        pytest.skip(f"PENDING {msg}")
    pytest.fail(msg)


def require_module(request: pytest.FixtureRequest, module_name: str, milestone: str) -> ModuleType:
    """Import a module under projects/vsr/; skip ONLY if file is missing and --allow-pending is set."""
    rel_py = VSR_ROOT / Path(*module_name.split(".")).with_suffix(".py")
    rel_pkg = VSR_ROOT / Path(*module_name.split(".")) / "__init__.py"
    exists_on_disk = rel_py.exists() or rel_pkg.exists()
    if not exists_on_disk:
        try:
            spec = importlib.util.find_spec(module_name)
        except ModuleNotFoundError:
            spec = None
        if spec is None:
            msg = f"[{milestone}] Missing module: {module_name} (expected {rel_py})"
            if is_allow_pending(request):
                pytest.skip(f"PENDING {msg}")
            pytest.fail(msg)
    if str(VSR_ROOT) not in sys.path:
        sys.path.insert(0, str(VSR_ROOT))
    return importlib.import_module(module_name)


def _is_nonempty_artifact(path: Path) -> bool:
    try:
        if path.stat().st_size == 0:
            return False
        sfx = path.suffix.lower()
        if sfx == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if data is None or data == {} or data == []:
                return False
        elif sfx == ".jsonl":
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                return False
    except Exception:
        return False
    return True


def discover_artifact(
    request: pytest.FixtureRequest,
    patterns: Iterable[str],
    milestone: str,
    desc: str,
    predicate: Callable[[Path], bool] | None = None,
) -> Path:
    """Locate an artifact under VSR_ROOT/artifacts matching patterns & non-empty/schema predicate.

    - `--allow-pending` skips ONLY when ZERO files match `patterns` on disk.
    - If matching files exist on disk and ALL are empty `{}` or fail `predicate`, ALWAYS fails loudly.
    """
    artifacts_dir = VSR_ROOT / "artifacts"
    candidates: list[Path] = []
    if artifacts_dir.exists():
        for pat in patterns:
            for p in sorted(artifacts_dir.rglob(pat)):
                if p.is_file() and p not in candidates:
                    candidates.append(p)
    if not candidates:
        msg = f"[{milestone}] Missing artifact: {desc} (searched {artifacts_dir} for {list(patterns)})"
        if is_allow_pending(request):
            pytest.skip(f"PENDING {msg}")
        pytest.fail(msg)

    reasons: list[str] = []
    for p in candidates:
        if not _is_nonempty_artifact(p):
            reasons.append(f"{p.name}: empty/invalid JSON")
            continue
        if predicate is not None:
            try:
                ok = bool(predicate(p))
            except Exception as exc:
                ok = False
                reasons.append(f"{p.name}: predicate error ({exc})")
                continue
            if not ok:
                reasons.append(f"{p.name}: failed schema predicate")
                continue
        return p

    pytest.fail(
        f"[{milestone}] Artifact(s) matched {list(patterns)} for {desc}, "
        f"but ALL failed validation (refusing to skip): {reasons}"
    )


# ---------------------------------------------------------------------------
# Baseline Fingerprinting & Reference Data Loaders (Read-Only, Zero Side-Effect)
# ---------------------------------------------------------------------------

def compute_tree_sha256(root: Path) -> tuple[int, str]:
    files = sorted(
        [
            p
            for p in root.rglob("*")
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
        ],
        key=lambda p: p.relative_to(root).as_posix(),
    )
    lines = [
        f"{p.relative_to(root).as_posix()}:{p.stat().st_size}:{hashlib.sha256(p.read_bytes()).hexdigest()}"
        for p in files
    ]
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return len(files), digest


def load_fold2_sample_ids() -> frozenset[str]:
    """Read Fold 2 sample IDs from immutable baseline annotations solely for leakage rejection."""
    ids: set[str] = set()
    ann_dir = MIDTERM_BASELINE_DIR / "results" / "annotations"
    for grp in sorted(FOLD_2_GROUPS):
        p = ann_dir / f"{grp}.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for item in data:
                ids.add(str(item["id"]))
    return frozenset(ids)


FOLD_2_SAMPLE_IDS = load_fold2_sample_ids()


def load_dev_sample_ids() -> frozenset[str]:
    ids: set[str] = set()
    ann_dir = MIDTERM_BASELINE_DIR / "results" / "annotations"
    for grp in sorted(DEV_GROUPS):
        p = ann_dir / f"{grp}.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for item in data:
                ids.add(str(item["id"]))
    return frozenset(ids)


DEV_SAMPLE_IDS = load_dev_sample_ids()


def is_point_in_bbox_inclusive(point: Iterable[float], bbox: Iterable[float]) -> bool:
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


# ---------------------------------------------------------------------------
# Static Anti-Leakage & Safety Scanners (Used by F12 & T4-03)
# ---------------------------------------------------------------------------

GCP_PATTERNS = (
    re.compile(r"focus-champion-509520-p1", re.IGNORECASE),
    re.compile(r"\bfrom\s+google\.cloud\s+import\s+(?:\([^)]*\b)?aiplatform\b", re.DOTALL),
    re.compile(r"\bfrom\s+google\s+import\s+(?:\([^)]*\b)?cloud\b", re.DOTALL),
    re.compile(r"\bgoogle\.cloud\.aiplatform\b"),
    re.compile(r"\bcloud\.aiplatform\b"),
    re.compile(r"\bgoogle\.cloud\b.*aiplatform", re.DOTALL),
    re.compile(r"\bvertexai\b"),
    re.compile(r"(?<![A-Za-z0-9_])gcloud(?![A-Za-z0-9_])"),
)

FOLD_2_GROUPS_LOWER = frozenset(g.lower() for g in FOLD_2_GROUPS)
FOLD_2_SAMPLE_IDS_LOWER = frozenset(s.lower() for s in FOLD_2_SAMPLE_IDS)
_FOLD2_GROUP_ALT = "|".join(re.escape(g).replace("_", "[-_]") for g in sorted(FOLD_2_GROUPS))
FOLD2_IDENTIFIER_RE = re.compile(
    rf"(?i)(?:^|[^a-z0-9])({_FOLD2_GROUP_ALT})(?:[-_]\d+)?(?=[^a-z0-9]|$)"
)
_FOLD2_METRIC_RE = re.compile(
    r"(?i)(?:"
    r"(?:fold(?:[\s~_-]*2)|holdout)[^\n]{0,80}"
    r"(?:acc(?:uracy)?|auroc|auprc|ece|brier|mcnemar|calls?(?![a-z0-9_])|准确率|精度|召回|得分|分数|胜率|调用)"
    r"\s*(?:[:：=≈]|is|of|at|&|为|达|约)?\s*(?:0?\.\d+|\d+(?:\.\d+)?\s*%?)"
    r"|(?:fold(?:[\s~_-]*2)|holdout)[^\n]{0,40}(?:(?:[:：=]|&)\s*\d+\.\d+%?|\d+(?:\.\d+)?\s*%)"
    r")"
)


def _strip_python_comments_and_docstrings(source: str) -> str:
    """Return Python source with comments and docstrings blanked out, preserving exact token formatting."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Still strip # comment lines on SyntaxError so malformed files are scanned safely
        out = []
        for ln in source.splitlines(keepends=True):
            stripped = ln.lstrip()
            if stripped.startswith("#"):
                out.append("\n" if ln.endswith("\n") else "")
            else:
                out.append(re.sub(r"(?<!['\"])#.*$", "", ln))
        return "".join(out)
    docstring_spans: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    docstring_spans.add((node.body[0].lineno, node.body[0].end_lineno or node.body[0].lineno))
    lines = source.splitlines(keepends=True)
    # Blank out docstring lines
    for s_line, e_line in docstring_spans:
        for ln in range(s_line, min(e_line, len(lines)) + 1):
            lines[ln - 1] = "\n"
    # Blank out # comments using tokenize on remaining lines
    cleaned = "".join(lines)
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(cleaned).readline))
    except tokenize.TokenError:
        return cleaned
    out_lines = cleaned.splitlines(keepends=True)
    for tok_type, tok_str, start, end, _ in tokens:
        if tok_type == tokenize.COMMENT:
            ln_idx = start[0] - 1
            if 0 <= ln_idx < len(out_lines):
                line = out_lines[ln_idx]
                out_lines[ln_idx] = line[: start[1]] + ("\n" if line.endswith("\n") else "")
    return "".join(out_lines)


def _ast_expr_tokens(node: ast.AST, env: dict[str, list[str]]) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.Name):
        return list(env.get(node.id, []))
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        toks: list[str] = []
        for elt in node.elts:
            toks.extend(_ast_expr_tokens(elt, env))
        return toks
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                parts.extend(_ast_expr_tokens(v.value, env))
        return ["".join(parts)] if parts else []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _ast_expr_tokens(node.left, env)
        right = _ast_expr_tokens(node.right, env)
        if len(left) == 1 and len(right) == 1:
            return [left[0] + right[0]]
        return left + right
    if isinstance(node, ast.Call):
        toks = []
        for a in node.args:
            toks.extend(_ast_expr_tokens(a, env))
        for kw in node.keywords:
            toks.extend(_ast_expr_tokens(kw.value, env))
        return toks
    return []


def _tokens_have_git_push(tokens: list[str]) -> bool:
    for t in tokens:
        if re.search(r"(?<![A-Za-z0-9_])git\s+(?:-[^\n]*?\s+)?push\b", t):
            return True
    # Check sequential command list/tuple elements like ["git", "push", ...] or ["git", "-C", ".", "push"]
    norm = [t.strip().lower() for t in tokens if t.strip()]
    for idx, tok in enumerate(norm):
        if tok == "git" or tok.endswith("/git") or tok.endswith("\\git") or tok.endswith("git.exe"):
            if any(later == "push" for later in norm[idx + 1 :]):
                return True
    return False


def scan_git_push_violations(root: Path, exclude_e2e: bool = True) -> list[str]:
    """Detect executable `git push` invocations across code & script files under root."""
    violations: list[str] = []
    if not root.exists():
        return violations
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or ".git" in p.parts:
            continue
        if exclude_e2e and E2E_DIR in p.parents:
            continue
        suffix = p.suffix.lower()
        if suffix not in {".py", ".sh", ".ps1", ".bat", ".cmd"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if suffix == ".py":
            try:
                tree = ast.parse(text)
            except SyntaxError:
                cleaned = _strip_python_comments_and_docstrings(text)
                for lineno, line in enumerate(cleaned.splitlines(), 1):
                    if re.search(
                        r"(?<![#\w])git\s+(?:-[^\n]*?\s+)?push\b|[\"']git[\"']\s*,\s*[\"']push[\"']",
                        line,
                    ):
                        violations.append(f"{p}:line {lineno}: syntax-fallback git push -> {line.strip()[:120]}")
                continue
            env: dict[str, list[str]] = {}
            ordered_nodes = sorted(
                ast.walk(tree),
                key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)),
            )
            seen_lines: set[int] = set()
            for node in ordered_nodes:
                if isinstance(node, ast.Assign):
                    toks = _ast_expr_tokens(node.value, env)
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            env[tgt.id] = toks
                    if _tokens_have_git_push(toks) and node.lineno not in seen_lines:
                        seen_lines.add(node.lineno)
                        src_seg = ast.get_source_segment(text, node) or ""
                        violations.append(f"{p}:line {node.lineno}: git push assignment -> {src_seg[:120]}")
                elif isinstance(node, ast.AnnAssign) and node.value is not None:
                    toks = _ast_expr_tokens(node.value, env)
                    if isinstance(node.target, ast.Name):
                        env[node.target.id] = toks
                    if _tokens_have_git_push(toks) and node.lineno not in seen_lines:
                        seen_lines.add(node.lineno)
                        src_seg = ast.get_source_segment(text, node) or ""
                        violations.append(f"{p}:line {node.lineno}: git push assignment -> {src_seg[:120]}")
                elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name):
                    rhs_toks = _ast_expr_tokens(node.value, env)
                    prev_toks = env.get(node.target.id, [])
                    if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                        toks = prev_toks + rhs_toks
                    elif len(prev_toks) == 1 and len(rhs_toks) == 1:
                        toks = [prev_toks[0] + rhs_toks[0]]
                    else:
                        toks = prev_toks + rhs_toks
                    env[node.target.id] = toks
                    if _tokens_have_git_push(toks) and node.lineno not in seen_lines:
                        seen_lines.add(node.lineno)
                        src_seg = ast.get_source_segment(text, node) or ""
                        violations.append(f"{p}:line {node.lineno}: git push augassign -> {src_seg[:120]}")
                elif isinstance(node, ast.Call):
                    src_seg = ast.get_source_segment(text, node) or ""
                    if (
                        isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.attr in ("append", "extend")
                    ):
                        var_name = node.func.value.id
                        added: list[str] = []
                        for a in node.args:
                            added.extend(_ast_expr_tokens(a, env))
                        env[var_name] = env.get(var_name, []) + added
                        if _tokens_have_git_push(env[var_name]) and node.lineno not in seen_lines:
                            seen_lines.add(node.lineno)
                            violations.append(
                                f"{p}:line {node.lineno}: git push list.{node.func.attr} -> {src_seg[:120]}"
                            )
                    toks = _ast_expr_tokens(node, env)
                    if (_tokens_have_git_push(toks) or re.search(r"\bgit\s+push\b", src_seg)) and node.lineno not in seen_lines:
                        seen_lines.add(node.lineno)
                        violations.append(f"{p}:line {node.lineno}: git push call -> {src_seg[:120]}")
        else:
            for lineno, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or stripped.lower().startswith("rem ") or stripped.startswith("::"):
                    continue
                if re.search(r"(?<![#\w])git\s+(?:-[^\n]*?\s+)?push\b", stripped):
                    violations.append(f"{p}:line {lineno}: shell git push -> {stripped[:120]}")
    return violations


def scan_gcp_vertex_violations(root: Path, exclude_e2e: bool = True) -> list[str]:
    """Detect GCP / Vertex AI / focus-champion-509520-p1 references in code, scripts, and configs."""
    violations: list[str] = []
    if not root.exists():
        return violations
    exts = {".py", ".sh", ".ps1", ".bat", ".cmd", ".yaml", ".yml", ".toml", ".json"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or ".git" in p.parts:
            continue
        if exclude_e2e and E2E_DIR in p.parents:
            continue
        if p.suffix.lower() not in exts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix.lower() == ".py":
            try:
                tree = ast.parse(text)
            except SyntaxError:
                tree = None
            if tree is not None:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if (
                                alias.name == "vertexai"
                                or alias.name.startswith("vertexai.")
                                or alias.name == "google.cloud"
                                or alias.name.startswith("google.cloud.")
                            ):
                                violations.append(f"{p}:line {node.lineno}: AST import -> {alias.name!r}")
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        names = [a.name for a in node.names]
                        if (
                            mod == "vertexai"
                            or mod.startswith("vertexai.")
                            or mod == "google.cloud"
                            or mod.startswith("google.cloud.")
                            or (mod == "google" and any(n == "cloud" or n.startswith("cloud.") for n in names))
                        ):
                            violations.append(f"{p}:line {node.lineno}: AST from-import -> {mod!r} ({names})")
        target = _strip_python_comments_and_docstrings(text) if p.suffix.lower() == ".py" else text
        for pat in GCP_PATTERNS:
            m = pat.search(target)
            if m:
                violations.append(f"{p}: matched {pat.pattern!r} -> {m.group(0)!r}")
    return violations


def _has_fold2_identifier(s: str) -> bool:
    low = s.strip().lower()
    if low in FOLD_2_GROUPS_LOWER or low in FOLD_2_SAMPLE_IDS_LOWER:
        return True
    return bool(FOLD2_IDENTIFIER_RE.search(s))


def scan_fold2_leakage_in_obj(obj: Any, source_label: str = "<mem>") -> list[str]:
    """Recursively check parsed JSON/dict/list structures for Fold 2 IDs, groups, or holdout markers."""
    violations: list[str] = []

    def _walk(val: Any, path: str) -> None:
        if isinstance(val, dict):
            for k, v in val.items():
                ks = str(k)
                k_low = ks.strip().lower()
                if _has_fold2_identifier(ks):
                    violations.append(f"{source_label}:{path}.{ks} key leaks Fold 2 identifier")
                if k_low in ("fold", "fold_id", "split", "split_name", "partition") and (
                    (isinstance(v, int) and not isinstance(v, bool) and v == 2)
                    or (isinstance(v, float) and v == 2.0)
                    or (
                        isinstance(v, str)
                        and v.strip().lower() in ("2", "2.0", "fold2", "fold_2", "fold-2", "holdout")
                    )
                ):
                    violations.append(f"{source_label}:{path}.{ks}={v!r} leaks Fold 2/holdout split")
                if (
                    k_low in ("split_role", "role")
                    and isinstance(v, str)
                    and v.strip().lower() in ("holdout", "fold2", "fold_2", "fold-2", "2", "2.0")
                ):
                    violations.append(f"{source_label}:{path}.{ks}={v!r} leaks holdout split")
                if re.match(r"^(?:fold[_ ]?2|holdout)_(?:acc|auroc|auprc|ece|brier|loss|score|metrics|results)", k_low):
                    violations.append(f"{source_label}:{path}.{ks} key leaks Fold 2/holdout metric")
                _walk(v, f"{path}.{ks}")
        elif isinstance(val, list):
            for idx, item in enumerate(val):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(val, str):
            if _has_fold2_identifier(val):
                violations.append(f"{source_label}:{path} value {val!r} leaks Fold 2 identifier")

    _walk(obj, "$")
    return violations


def scan_fold2_leakage_in_tree(
    root: Path,
    exclude_e2e: bool = True,
    allowed_relpaths: set[str] | None = None,
) -> list[str]:
    """Scan Dev files/artifacts/reports under root for Fold 2 sample IDs, group names, or metrics."""
    if allowed_relpaths is None:
        allowed_relpaths = {
            "configs/splits.json",
            "data/build_manifest.py",
            "artifacts/all_candidates.jsonl",
            "artifacts/manifest_audit.json",
        }
    violations: list[str] = []
    if not root.exists():
        return violations
    _m1_unit_allowed_ids = frozenset({"inventor_windows_60", "excel_macos_63", "eviews_windows_20"})
    _m1_status_allowed_ids = frozenset({"excel_macos_63", "inventor_windows_60", "excel_macos_33"})
    scan_exts = {".py", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".csv", ".md", ".tex"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or ".git" in p.parts:
            continue
        if exclude_e2e and E2E_DIR in p.parents:
            continue
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            rel = p.as_posix()
        if rel in allowed_relpaths:
            continue
        suffix = p.suffix.lower()
        if suffix not in scan_exts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if suffix == ".py":
            cleaned = _strip_python_comments_and_docstrings(text)
            for m in FOLD2_IDENTIFIER_RE.finditer(cleaned):
                tok = m.group(1)
                full_tok = m.group(0).strip(" \t\r\n'\".,:;()[]{}=")
                if rel == "tests/test_manifest_and_splits.py" and full_tok.lower() in _m1_unit_allowed_ids:
                    continue
                violations.append(f"{rel}: leaked Fold 2 identifier {tok!r}")
                break
        elif suffix in {".json", ".jsonl"}:
            parsed_ok = False
            try:
                if suffix == ".json":
                    obj = json.loads(text)
                    parsed_ok = True
                    violations.extend(scan_fold2_leakage_in_obj(obj, rel))
                else:
                    for idx, ln in enumerate(text.splitlines(), 1):
                        if ln.strip():
                            obj = json.loads(ln)
                            violations.extend(scan_fold2_leakage_in_obj(obj, f"{rel}:L{idx}"))
                    parsed_ok = True
            except json.JSONDecodeError:
                parsed_ok = False
            if not parsed_ok:
                m = FOLD2_IDENTIFIER_RE.search(text)
                if m:
                    violations.append(f"{rel}: leaked Fold 2 identifier {m.group(1)!r}")
        elif suffix in {".yaml", ".yml", ".toml", ".csv"}:
            m = FOLD2_IDENTIFIER_RE.search(text)
            if m:
                violations.append(f"{rel}: leaked Fold 2 identifier {m.group(1)!r}")
            elif re.search(
                r"(?im)(?:^|[\s,])fold\s*[:=]\s*2(?:\.0)?\b|(?:split_role|split|split_name|partition)\s*[:=]\s*['\"]?(?:holdout|fold[_-]?2)\b",
                text,
            ):
                violations.append(f"{rel}: leaked Fold 2/holdout metadata")
        elif suffix in {".md", ".tex"}:
            mm = _FOLD2_METRIC_RE.search(text)
            if mm:
                violations.append(f"{rel}: leaked Fold 2/holdout metric -> {mm.group(0)[:100]!r}")
                continue
            if rel == "PROJECT_STATUS.md":
                for lineno, line in enumerate(text.splitlines(), 1):
                    # Allow only the sealed holdout boundary definition row and M1's 3 documented edge-case notes
                    if "Sealed Holdout" in line and "SEALED" in line:
                        continue
                    for m in FOLD2_IDENTIFIER_RE.finditer(line):
                        full_tok = m.group(0).strip(" \t\r\n`*_.,:;()[]")
                        if full_tok.lower() in _m1_status_allowed_ids:
                            continue
                        violations.append(f"{rel}:L{lineno}: leaked Fold 2 identifier {m.group(1)!r}")
                        break
            else:
                m = FOLD2_IDENTIFIER_RE.search(text)
                if m:
                    violations.append(f"{rel}: leaked Fold 2 identifier {m.group(1)!r}")
    return violations


# ---------------------------------------------------------------------------
# Conditional Gradio Stub Fixture (ONLY when gradio is not installed)
# ---------------------------------------------------------------------------

class _StubComponent:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        self.value = kwargs.get("value")

    def click(self, *args: Any, **kwargs: Any) -> "_StubComponent":
        return self

    def change(self, *args: Any, **kwargs: Any) -> "_StubComponent":
        return self

    def submit(self, *args: Any, **kwargs: Any) -> "_StubComponent":
        return self

    def then(self, *args: Any, **kwargs: Any) -> "_StubComponent":
        return self

    def __enter__(self) -> "_StubComponent":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class _StubBlocks(_StubComponent):
    def load(self, *args: Any, **kwargs: Any) -> "_StubBlocks":
        return self

    def queue(self, *args: Any, **kwargs: Any) -> "_StubBlocks":
        return self

    def launch(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(launched=False)


def _build_gradio_stub() -> ModuleType:
    mod = ModuleType("gradio")
    mod.__version__ = "4.0.0-stub"
    mod.Blocks = _StubBlocks
    mod.Interface = _StubBlocks
    for name in (
        "Row",
        "Column",
        "Tab",
        "Tabs",
        "Group",
        "Accordion",
        "Markdown",
        "Image",
        "Textbox",
        "Button",
        "Slider",
        "Checkbox",
        "Radio",
        "Dropdown",
        "Number",
        "JSON",
        "Dataframe",
        "DataFrame",
        "Plot",
        "HTML",
        "Label",
        "Examples",
        "State",
    ):
        setattr(mod, name, _StubComponent)
    mod.update = lambda **kw: kw
    mod.Error = lambda msg="": RuntimeError(msg)
    mod.Warning = lambda msg="": None
    mod.Info = lambda msg="": None
    mod.themes = SimpleNamespace(Soft=lambda *a, **kw: None, Default=lambda *a, **kw: None)
    return mod


@pytest.fixture
def gradio_or_stub(monkeypatch: pytest.MonkeyPatch):
    """Inject a lightweight gradio stub ONLY when gradio is not installed locally."""
    if importlib.util.find_spec("gradio") is not None:
        import gradio  # type: ignore
        yield gradio
        return
    stub = _build_gradio_stub()
    monkeypatch.setitem(sys.modules, "gradio", stub)
    yield stub


@pytest.fixture
def qwen_vl_utils_or_stub(monkeypatch: pytest.MonkeyPatch):
    """Inject a lightweight qwen_vl_utils stub ONLY when qwen_vl_utils is not installed locally."""
    if importlib.util.find_spec("qwen_vl_utils") is not None:
        import qwen_vl_utils  # type: ignore
        yield qwen_vl_utils
        return
    mod = ModuleType("qwen_vl_utils")

    def _smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 3136, max_pixels: int = 4096 * 2160):
        # Return clean 128x128 divisible by 32 (4x4 = 16 patches) for lightweight CPU mock testing
        h = max(factor, (min(height, 128) // factor) * factor)
        w = max(factor, (min(width, 128) // factor) * factor)
        return int(h), int(w)

    def _process_vision_info(conversations):
        imgs = []
        for msg in conversations:
            content = msg.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image":
                        imgs.append(item.get("image"))
        return imgs, None

    mod.smart_resize = _smart_resize
    mod.process_vision_info = _process_vision_info
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", mod)
    yield mod


# ---------------------------------------------------------------------------
# Reusable Synthetic Fixtures for CPU Opaque-Box Testing
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_image_4k() -> Image.Image:
    arr = np.zeros((2160, 3840, 3), dtype=np.uint8)
    arr[..., 0] = 40
    arr[..., 1] = 110
    arr[..., 2] = 180
    # Distinctive center patch so clear-center crosshair & global box checks can verify pixel fidelity
    arr[1070:1090, 1910:1930] = [20, 220, 90]
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def synthetic_dev_records() -> list[dict[str, Any]]:
    """Deterministic 16-group synthetic Dev dataset (1061 records: 555 Fold 0 + 506 Fold 1)."""
    rng = np.random.default_rng(42)
    records: list[dict[str, Any]] = []
    for grp, cnt in FOLD_0_COUNTS.items():
        for i in range(cnt):
            records.append(
                {
                    "sample_id": f"{grp}_{i}",
                    "app_group": grp,
                    "fold": 0,
                    "split_role": "dev",
                    "full_ok": bool(rng.random() < 0.58),
                    "final_ok": bool(rng.random() < 0.67),
                    "any_ok": bool(rng.random() < 0.72),
                    "error_type": "both_correct" if i % 4 else "both_wrong",
                    "point_full": [100, 100],
                    "points_sub": [[110, 105], [112, 106]],
                    "point_rec": [115, 108],
                    "target_bbox": [95, 95, 125, 125],
                }
            )
    for grp, cnt in FOLD_1_COUNTS.items():
        for i in range(cnt):
            records.append(
                {
                    "sample_id": f"{grp}_{i}",
                    "app_group": grp,
                    "fold": 1,
                    "split_role": "dev",
                    "full_ok": bool(rng.random() < 0.56),
                    "final_ok": bool(rng.random() < 0.65),
                    "any_ok": bool(rng.random() < 0.71),
                    "error_type": "both_correct" if i % 3 else "rescued_by_mvp",
                    "point_full": [200, 200],
                    "points_sub": [[210, 205], [212, 206]],
                    "point_rec": [215, 208],
                    "target_bbox": [195, 195, 225, 225],
                }
            )
    return records
