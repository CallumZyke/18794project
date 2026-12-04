"""E2E Tests for F4 (Local Core Unit Suites: test_manifest_and_splits.py & test_suppression_and_iou.py)."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import VSR_ROOT, require_artifact, require_module


def _run_pytest_explicit(target: Path, extra_args: list[str] | None = None, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)
    cmd = [sys.executable, "-m", "pytest", str(target), "-v"]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(cmd, cwd=str(VSR_ROOT), env=env, capture_output=True, text=True, timeout=60)


def _parse_pytest_counts(output: str) -> dict[str, int]:
    counts: dict[str, int] = {"passed": 0, "failed": 0, "skipped": 0, "xfailed": 0}
    for key in counts:
        matches = re.findall(rf"(\d+)\s+{key}\b", output)
        if matches:
            counts[key] = int(matches[-1])
    return counts


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier1
def test_f4_t1_unit_test_files_exist_and_valid_ast(request: pytest.FixtureRequest) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    f_supp = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    for p in (f_manifest, f_supp):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        test_fns = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
        assert len(test_fns) >= 3, f"{p.name} has too few test_* functions: {test_fns}"


@pytest.mark.tier1
def test_f4_t1_manifest_unit_suite_passes_subprocess(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    proc = _run_pytest_explicit(f_manifest, extra_args=["-o", f"cache_dir={tmp_path / 'cache'}"])
    assert proc.returncode == 0, f"F4 manifest unit suite failed:\n{proc.stdout}\n{proc.stderr}"
    counts = _parse_pytest_counts(proc.stdout)
    assert counts["passed"] >= 3 and counts["skipped"] == 0 and counts["xfailed"] == 0


@pytest.mark.tier1
def test_f4_t1_suppression_unit_suite_passes_subprocess(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_supp = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    proc = _run_pytest_explicit(f_supp, extra_args=["-o", f"cache_dir={tmp_path / 'cache'}"])
    assert proc.returncode == 0, f"F4 suppression unit suite failed:\n{proc.stdout}\n{proc.stderr}"
    counts = _parse_pytest_counts(proc.stdout)
    assert counts["passed"] >= 3 and counts["skipped"] == 0 and counts["xfailed"] == 0


@pytest.mark.tier1
def test_f4_t1_cpu_only_fast_execution(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    f_supp = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    import time
    for f in (f_manifest, f_supp):
        t0 = time.perf_counter()
        proc = _run_pytest_explicit(
            f,
            extra_args=["-o", f"cache_dir={tmp_path / f.stem}"],
            env_overrides={"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
        )
        elapsed = time.perf_counter() - t0
        assert proc.returncode == 0, f"{f.name} failed in CPU env:\n{proc.stdout}\n{proc.stderr}"
        assert elapsed < 15.0, f"{f.name} took {elapsed:.2f}s (> 15s)"


@pytest.mark.tier1
def test_f4_t1_covers_core_denominators_and_suppression_invariants(request: pytest.FixtureRequest) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    f_supp = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    m_text = f_manifest.read_text(encoding="utf-8")
    s_text = f_supp.read_text(encoding="utf-8")
    for token in ("1581", "555", "506", "520", "864", "1025", "1114"):
        assert token in m_text, f"test_manifest_and_splits.py missing denominator check {token}"
    assert "gaussian_soft_suppression" in s_text and "compute_iou" in s_text
    assert "0.6" in s_text


@pytest.mark.tier1
def test_f4_t1_idempotent_back_to_back_runs(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    f_supp = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    p1 = _run_pytest_explicit(f_manifest, extra_args=["-o", f"cache_dir={tmp_path / 'c1'}"])
    p2 = _run_pytest_explicit(f_manifest, extra_args=["-o", f"cache_dir={tmp_path / 'c2'}"])
    assert p1.returncode == 0 and p2.returncode == 0
    assert _parse_pytest_counts(p1.stdout) == _parse_pytest_counts(p2.stdout)

    q1 = _run_pytest_explicit(f_supp, extra_args=["-o", f"cache_dir={tmp_path / 'c3'}"])
    q2 = _run_pytest_explicit(f_supp, extra_args=["-o", f"cache_dir={tmp_path / 'c4'}"])
    assert q1.returncode == 0 and q2.returncode == 0
    assert _parse_pytest_counts(q1.stdout) == _parse_pytest_counts(q2.stdout)


# ---------------------------------------------------------------------------
# Tier 2 — Boundary / Negative / Sensitivity (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier2
def test_f4_t2_failure_sensitivity_manifest(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    orig_manifest = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1")
    # Build a tampered copy of all_candidates.jsonl (1580 lines) and point pytest at a shadow workspace if needed
    bad_jsonl = tmp_path / "all_candidates.jsonl"
    lines = orig_manifest.read_text(encoding="utf-8").splitlines()[:-1]
    bad_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Run the test file inside a wrapper that monkeypatches Path.read_text/open on all_candidates.jsonl -> bad_jsonl
    wrapper = tmp_path / "run_tampered.py"
    wrapper.write_text(
        f"import pathlib, pytest, sys\n"
        f"sys.path.insert(0, r'{VSR_ROOT}')\n"
        f"_orig_open = pathlib.Path.open\n"
        f"def _patched_open(self, *a, **kw):\n"
        f"    if self.name == 'all_candidates.jsonl':\n"
        f"        return _orig_open(pathlib.Path(r'{bad_jsonl}'), *a, **kw)\n"
        f"    return _orig_open(self, *a, **kw)\n"
        f"pathlib.Path.open = _patched_open\n"
        f"_orig_rt = pathlib.Path.read_text\n"
        f"def _patched_rt(self, *a, **kw):\n"
        f"    if self.name == 'all_candidates.jsonl':\n"
        f"        return _orig_rt(pathlib.Path(r'{bad_jsonl}'), *a, **kw)\n"
        f"    return _orig_rt(self, *a, **kw)\n"
        f"pathlib.Path.read_text = _patched_rt\n"
        f"sys.exit(pytest.main([r'{f_manifest}', '-q', '-o', 'cache_dir={tmp_path / 'cache'}']))\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(wrapper)], cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0, "F4 manifest unit tests passed even when 1 sample was deleted (1580 vs 1581)!"


@pytest.mark.tier2
def test_f4_t2_failure_sensitivity_suppression_iou(request: pytest.FixtureRequest) -> None:
    require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    mod = require_module(request, "src.mvp_engine", "M1")
    import numpy as np
    g = np.ones((10, 10))
    assert mod.gaussian_soft_suppression(g, [(5.0, 5.0)], [1.0])[5, 5] == pytest.approx(1.0, abs=1e-6)
    assert mod.gaussian_soft_suppression(g, [(5.0, 5.0)], [0.0], lam=0.8)[5, 5] == pytest.approx(0.2, abs=1e-6)


@pytest.mark.tier2
def test_f4_t2_path_isolation_no_e2e_recursion(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    f_supp = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(f_manifest), str(f_supp), "-v", "-o", f"cache_dir={tmp_path / 'c'}"],
        cwd=str(VSR_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    assert "tests/e2e" not in proc.stdout and "test_e2e_" not in proc.stdout


@pytest.mark.tier2
def test_f4_t2_zero_network_offline_constraint(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    f_supp = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    runner = tmp_path / "offline_runner.py"
    runner.write_text(
        f"import socket, sys, pytest\n"
        f"def _block(*a, **kw): raise RuntimeError('Network blocked in F4 test')\n"
        f"socket.create_connection = _block\n"
        f"sys.exit(pytest.main([r'{f_manifest}', r'{f_supp}', '-q', '-o', 'cache_dir={tmp_path / 'c'}']))\n",
        encoding="utf-8",
    )
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    proc = subprocess.run([sys.executable, str(runner)], cwd=str(VSR_ROOT), env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"F4 failed under blocked network:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier2
def test_f4_t2_custom_cache_dir_cleanliness(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    cdir = tmp_path / "isolated_pytest_cache"
    proc = _run_pytest_explicit(f_manifest, extra_args=["-o", f"cache_dir={cdir}"])
    assert proc.returncode == 0
    assert cdir.exists()


@pytest.mark.tier2
def test_f4_t2_no_silent_skips_or_xfails(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_manifest = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    f_supp = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    for f in (f_manifest, f_supp):
        proc = _run_pytest_explicit(f, extra_args=["-o", f"cache_dir={tmp_path / f.stem}"])
        counts = _parse_pytest_counts(proc.stdout)
        assert counts["skipped"] == 0 and counts["xfailed"] == 0, f"{f.name} had skipped/xfailed tests: {counts}"
