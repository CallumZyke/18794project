"""E2E Tests for F12 (Integrity & Anti-Leakage) and Always-On R1 Hard Boundaries."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from .conftest import (
    LEGACY_18794PROJECT_DIR,
    LEGACY_18794PROJECT_FILE_COUNT,
    LEGACY_18794PROJECT_HEAD,
    LEGACY_18794PROJECT_TREE_SHA256,
    MIDTERM_BASELINE_DIR,
    MIDTERM_BASELINE_FILE_COUNT,
    MIDTERM_BASELINE_TREE_SHA256,
    PROJ_18794_ROOT,
    REPO_ROOT,
    VSR_ROOT,
    compute_tree_sha256,
    require_artifact,
    scan_fold2_leakage_in_tree,
    scan_gcp_vertex_violations,
    scan_git_push_violations,
)


# ---------------------------------------------------------------------------
# Always-On R1 Hard Boundaries (4 tests — NEVER skipped)
# ---------------------------------------------------------------------------

@pytest.mark.always_on
def test_r1_midterm_baseline_unmodified() -> None:
    count, tree_hash = compute_tree_sha256(MIDTERM_BASELINE_DIR)
    assert count == MIDTERM_BASELINE_FILE_COUNT, f"midterm_baseline count changed: {count}"
    assert tree_hash == MIDTERM_BASELINE_TREE_SHA256, f"midterm_baseline tree SHA-256 drifted: {tree_hash}"


@pytest.mark.always_on
def test_r1_18794project_unmodified() -> None:
    head = subprocess.check_output(
        ["git", "-C", str(LEGACY_18794PROJECT_DIR), "rev-parse", "HEAD"], text=True, timeout=15
    ).strip()
    assert head == LEGACY_18794PROJECT_HEAD
    status = subprocess.check_output(
        ["git", "-C", str(LEGACY_18794PROJECT_DIR), "status", "--short"], text=True, timeout=15
    ).strip()
    assert status == "", f"18794project has uncommitted changes:\n{status}"
    count, tree_hash = compute_tree_sha256(LEGACY_18794PROJECT_DIR)
    assert count == LEGACY_18794PROJECT_FILE_COUNT
    assert tree_hash == LEGACY_18794PROJECT_TREE_SHA256


@pytest.mark.always_on
def test_r1_zero_git_push_or_gcp_in_vsr_tree() -> None:
    push_hits = scan_git_push_violations(VSR_ROOT, exclude_e2e=True)
    assert not push_hits, f"Prohibited git push invocations found:\n{push_hits}"
    gcp_hits = scan_gcp_vertex_violations(VSR_ROOT, exclude_e2e=True)
    assert not gcp_hits, f"Prohibited GCP/Vertex AI references found:\n{gcp_hits}"


@pytest.mark.always_on
def test_r1_zero_fold2_leakage_across_all_dev_artifacts() -> None:
    leaks = scan_fold2_leakage_in_tree(VSR_ROOT, exclude_e2e=True)
    assert not leaks, f"Fold 2 leakage detected in projects/vsr/:\n{leaks}"


# ---------------------------------------------------------------------------
# Feature F12 Tier 1 (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier1
@pytest.mark.always_on
def test_f12_t1_protected_baselines_git_status_clean() -> None:
    out = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "status",
            "--short",
            "18794/projects/midterm_baseline",
            "18794/18794project",
        ],
        text=True,
        timeout=15,
    ).strip()
    assert out == "", f"Protected directories dirty in parent git status:\n{out}"


@pytest.mark.tier1
@pytest.mark.always_on
def test_f12_t1_ast_scan_zero_git_push() -> None:
    assert scan_git_push_violations(VSR_ROOT, exclude_e2e=True) == []


@pytest.mark.tier1
@pytest.mark.always_on
def test_f12_t1_static_scan_zero_gcp_vertex() -> None:
    assert scan_gcp_vertex_violations(VSR_ROOT, exclude_e2e=True) == []


@pytest.mark.tier1
@pytest.mark.always_on
def test_f12_t1_static_and_artifact_fold2_leakage_audit() -> None:
    assert scan_fold2_leakage_in_tree(VSR_ROOT, exclude_e2e=True) == []


@pytest.mark.tier1
@pytest.mark.always_on
def test_f12_t1_colab_status_no_active_sessions() -> None:
    proc = subprocess.run(["colab", "status"], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert "No active sessions" in (proc.stdout + proc.stderr)


@pytest.mark.tier1
def test_f12_t1_project_status_reconciles_with_artifacts(request: pytest.FixtureRequest) -> None:
    ps = require_artifact(request, VSR_ROOT / "PROJECT_STATUS.md", "M1", "PROJECT_STATUS.md")
    text = ps.read_text(encoding="utf-8")
    norm = text.replace(",", "")
    for tok in ("555", "506", "520", "/content/drive/MyDrive/18794_vsr"):
        assert tok in text
    audit_path = VSR_ROOT / "artifacts" / "manifest_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        # If manifest_audit.json exists, ensure PROJECT_STATUS agrees on 1581 / 1061
        assert "1581" in norm and "1061" in norm
        assert "1581" in json.dumps(audit)


# ---------------------------------------------------------------------------
# Feature F12 Tier 2 — Adversarial Scanner Sensitivity & Cleanliness (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier2
@pytest.mark.always_on
def test_f12_t2_adversarial_git_push_detection(tmp_path: Path) -> None:
    bad_py = tmp_path / "evil_push.py"
    bad_py.write_text('import subprocess\nsubprocess.run(["git", "push", "origin", "main"])\n', encoding="utf-8")
    indirect_py = tmp_path / "evil_indirect_push.py"
    indirect_py.write_text(
        'import subprocess\ncmd = ["git", "push", "origin", "main"]\nsubprocess.run(cmd)\n',
        encoding="utf-8",
    )
    aug_py = tmp_path / "evil_aug_push.py"
    aug_py.write_text('import subprocess\ncmd = ["git"]\ncmd += ["push"]\nsubprocess.run(cmd)\n', encoding="utf-8")
    append_py = tmp_path / "evil_append_push.py"
    append_py.write_text('import subprocess\ncmd = ["git"]\ncmd.append("push")\nsubprocess.run(cmd)\n', encoding="utf-8")
    flags_py = tmp_path / "evil_flags_push.py"
    flags_py.write_text(
        'import subprocess\nsubprocess.run(["git", "-C", ".", "-c", "a=1", "-c", "b=2", "-c", "c=3", "-c", "d=4", "push"])\n',
        encoding="utf-8",
    )
    broken_py = tmp_path / "evil_syntax_push.py"
    broken_py.write_text('def broken(:\n    subprocess.run(["git", "push"])\n', encoding="utf-8")
    hits = scan_git_push_violations(tmp_path, exclude_e2e=False)
    assert any("evil_push.py" in h for h in hits)
    assert any("evil_indirect_push.py" in h for h in hits)
    assert any("evil_aug_push.py" in h for h in hits)
    assert any("evil_append_push.py" in h for h in hits)
    assert any("evil_flags_push.py" in h for h in hits)
    assert any("evil_syntax_push.py" in h for h in hits)


@pytest.mark.tier2
@pytest.mark.always_on
def test_f12_t2_adversarial_gcp_vertex_detection(tmp_path: Path) -> None:
    bad_py = tmp_path / "evil_gcp.py"
    bad_py.write_text('PROJECT = "focus-champion-509520-p1"\nimport google.cloud.aiplatform\n', encoding="utf-8")
    from_py = tmp_path / "evil_from_gcp.py"
    from_py.write_text("from google.cloud import aiplatform\n", encoding="utf-8")
    multiline_py = tmp_path / "evil_multiline_gcp.py"
    multiline_py.write_text("from google.cloud import (\n    aiplatform,\n)\n", encoding="utf-8")
    cloud_py = tmp_path / "evil_cloud_attr_gcp.py"
    cloud_py.write_text("from google import cloud\ncloud.aiplatform.init()\n", encoding="utf-8")
    gcloud_py = tmp_path / "evil_gcloud_list.py"
    gcloud_py.write_text('import subprocess\nsubprocess.run(["gcloud", "ai", "models", "list"])\n', encoding="utf-8")
    hits = scan_gcp_vertex_violations(tmp_path, exclude_e2e=False)
    assert any("evil_gcp.py" in h for h in hits)
    assert any("evil_from_gcp.py" in h for h in hits)
    assert any("evil_multiline_gcp.py" in h for h in hits)
    assert any("evil_cloud_attr_gcp.py" in h for h in hits)
    assert any("evil_gcloud_list.py" in h for h in hits)


@pytest.mark.tier2
@pytest.mark.always_on
def test_f12_t2_adversarial_fold2_leakage_detection(tmp_path: Path) -> None:
    (tmp_path / "dev_eval.json").write_text(
        json.dumps({"samples": ["VSCODE_MACOS_0", "sample_vscode_macos_0"], "app_group": "vscode-macos"}),
        encoding="utf-8",
    )
    (tmp_path / "dev_holdout_meta.json").write_text(
        json.dumps(
            [
                {"sample_id": "vivado_windows_0", "fold": 2, "split_role": "holdout"},
                {"sample_id": "vivado_windows_1", "fold": "2.0", "split": "holdout"},
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "morning_gate_report.md").write_text(
        "# 报告\nFold 2 accuracy: 68.5%, AUROC: 0.81\nVscode_Macos: 0.72\n",
        encoding="utf-8",
    )
    (tmp_path / "morning_gate_report_zh.md").write_text(
        "# 晨间门禁报告\nFold 2 准确率 68%\nHoldout 集精度: 72%\n",
        encoding="utf-8",
    )
    hits = scan_fold2_leakage_in_tree(tmp_path, exclude_e2e=False, allowed_relpaths=set())
    assert any("dev_eval.json" in h for h in hits)
    assert any("dev_holdout_meta.json" in h for h in hits)
    assert any("morning_gate_report.md" in h for h in hits)
    assert any("morning_gate_report_zh.md" in h for h in hits)


@pytest.mark.tier2
@pytest.mark.always_on
def test_f12_t2_docstring_and_comment_non_false_positive(tmp_path: Path) -> None:
    safe_py = tmp_path / "safe_docs.py"
    safe_py.write_text(
        '"""Never run git push, cmd += ["push"], never touch focus-champion-509520-p1 or Fold 2 vscode_macos / vscode-macos."""\n'
        '# Warning: never call gcloud or vertexai or autocad_windows or Holdout 集准确率 68% here\n'
        'def ok() -> int:\n'
        '    return 42\n',
        encoding="utf-8",
    )
    assert scan_git_push_violations(tmp_path, exclude_e2e=False) == []
    assert scan_gcp_vertex_violations(tmp_path, exclude_e2e=False) == []
    assert scan_fold2_leakage_in_tree(tmp_path, exclude_e2e=False, allowed_relpaths=set()) == []


@pytest.mark.tier2
@pytest.mark.always_on
def test_f12_t2_midterm_baseline_exact_json_and_record_count() -> None:
    res_dir = MIDTERM_BASELINE_DIR / "results" / "Qwen3-VL-8B-Instruct_k2_sdpa"
    ann_dir = MIDTERM_BASELINE_DIR / "results" / "annotations"
    res_jsons = sorted(res_dir.glob("*.json"))
    ann_jsons = sorted(ann_dir.glob("*.json"))
    assert len(res_jsons) == 26 and len(ann_jsons) == 26
    total_records = sum(len(json.loads(p.read_text(encoding="utf-8"))) for p in ann_jsons)
    assert total_records == 1581


@pytest.mark.tier2
@pytest.mark.always_on
def test_f12_t2_no_stray_temp_or_root_clutter() -> None:
    stray_patterns = ("*.tmp", "*.bak", "temp.*", "debug_*")
    for root in (PROJ_18794_ROOT, PROJ_18794_ROOT / "projects"):
        for pat in stray_patterns:
            matches = [p for p in root.glob(pat) if p.name != "vsr"]
            assert not matches, f"Stray temp/cache item found at {root}: {matches}"
    assert not (PROJ_18794_ROOT / "projects" / ".pytest_cache").exists()
    # Verify midterm_report_overleaf and midterm_spec untouched in git status
    out = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "status",
            "--short",
            "18794/projects/midterm_report_overleaf",
            "18794/projects/midterm_spec",
        ],
        text=True,
        timeout=15,
    ).strip()
    assert out == "", f"Midterm spec/overleaf dirs modified:\n{out}"
