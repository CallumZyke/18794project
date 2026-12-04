"""E2E Tests for F5 (8-Page Paper Draft, Vector Diagram, BibTeX & 6-Min Presentation Script)."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from .conftest import (
    FOLD_2_GROUPS,
    PROPOSAL_STYLE_SHA256,
    STYLE_STY_BYTES,
    STYLE_STY_SHA256,
    VSR_ROOT,
    require_artifact,
)


def _strip_tex_comments(tex: str) -> str:
    lines = []
    for line in tex.splitlines():
        # Strip unescaped % comments
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        lines.append(cleaned)
    return "\n".join(lines)


def _extract_cite_keys(tex_no_comments: str) -> set[str]:
    keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}", tex_no_comments):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                keys.add(k)
    return keys


def _parse_bib_keys(bib_text: str) -> list[str]:
    return re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text)


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier1
def test_f5_t1_style_sty_exact_midterm_copy(request: pytest.FixtureRequest) -> None:
    sty = require_artifact(request, VSR_ROOT / "report" / "style.sty", "M2", "Official report style.sty")
    raw = sty.read_bytes()
    assert len(raw) == STYLE_STY_BYTES
    assert hashlib.sha256(raw).hexdigest() == STYLE_STY_SHA256


@pytest.mark.tier1
def test_f5_t1_main_tex_neurips_8page_structure(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2", "8-page paper main.tex")
    tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    assert "style" in tex and "\\usepackage" in tex
    assert "natbib" in tex
    assert "\\begin{document}" in tex and "\\end{document}" in tex
    low = tex.lower()
    for sec in ("introduction", "related work", "method", "experiment", "ai usage"):
        assert sec in low, f"Missing expected NeurIPS section {sec!r} in main.tex"


@pytest.mark.tier1
def test_f5_t1_vector_architecture_diagram_present_and_referenced(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2", "main.tex")
    fig_dir = require_artifact(request, VSR_ROOT / "report" / "figures", "M2", "report/figures/")
    svgs = list(fig_dir.glob("*.svg"))
    pdfs = list(fig_dir.glob("*.pdf"))
    assert svgs or pdfs, "Expected formal vector diagram (.svg/.pdf) in report/figures/"
    if svgs:
        svg_text = svgs[0].read_text(encoding="utf-8")
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        low_svg = svg_text.lower()
        assert "skip" in low_svg and "verify" in low_svg and "recover" in low_svg
    if pdfs:
        pdf_bytes = pdfs[0].read_bytes()
        assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 1000

    tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    assert "\\includegraphics" in tex, "main.tex must include the architecture diagram via \\includegraphics"


@pytest.mark.tier1
def test_f5_t1_eight_dim_comparison_table_and_stats_methodology(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2", "main.tex")
    tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    low = tex.lower()
    for competitor in ("gui-actor", "mvp", "adaground"):
        assert competitor in low, f"Comparison table/text missing competitor {competitor}"
    assert "\\begin{tabular" in tex, "Expected LaTeX comparison table (tabular)"
    assert "mcnemar" in low and "bootstrap" in low, "Expected statistical methodology (McNemar + Bootstrap)"


@pytest.mark.tier1
def test_f5_t1_references_bib_valid_and_all_cites_resolve(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2", "main.tex")
    bib_path = require_artifact(request, VSR_ROOT / "report" / "references.bib", "M2", "references.bib")
    bib_text = bib_path.read_text(encoding="utf-8")
    bib_keys = set(_parse_bib_keys(bib_text))
    assert len(bib_keys) >= 6, f"Expected >= 6 BibTeX entries, got {len(bib_keys)}"
    assert "XXXX.XXXXX" not in bib_text and "TBD" not in bib_text

    cites = _extract_cite_keys(_strip_tex_comments(tex_path.read_text(encoding="utf-8")))
    assert len(cites) >= 5
    missing = cites - bib_keys
    assert not missing, f"Unresolved \\cite keys in main.tex: {sorted(missing)}"


@pytest.mark.tier1
def test_f5_t1_ai_usage_policy_and_6min_presentation_script(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2", "main.tex")
    script_path = require_artifact(request, VSR_ROOT / "report" / "presentation_6min.md", "M2", "presentation_6min.md")

    tex_low = _strip_tex_comments(tex_path.read_text(encoding="utf-8")).lower()
    assert "ai usage" in tex_low

    script = script_path.read_text(encoding="utf-8")
    low = script.lower()
    assert "demo" in low
    assert "skip" in low and "verify" in low
    assert "6:00" in script or "360" in script or "6 min" in low


# ---------------------------------------------------------------------------
# Tier 2 — Boundary / Negative (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier2
def test_f5_t2_rejects_wrong_style_and_macos_junk(request: pytest.FixtureRequest) -> None:
    sty = require_artifact(request, VSR_ROOT / "report" / "style.sty", "M2")
    assert hashlib.sha256(sty.read_bytes()).hexdigest() != PROPOSAL_STYLE_SHA256
    assert not list((VSR_ROOT / "report").rglob("__MACOSX*"))


@pytest.mark.tier2
def test_f5_t2_zero_unfilled_placeholder_tokens(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2")
    script_path = require_artifact(request, VSR_ROOT / "report" / "presentation_6min.md", "M2")
    for p in (tex_path, script_path):
        txt = _strip_tex_comments(p.read_text(encoding="utf-8")) if p.suffix == ".tex" else p.read_text(encoding="utf-8")
        for pat in (r"\bTBD\b", r"\bTODO\b", r"XX\.X%", r"\?\?%", r"\b00\.00%"):
            assert not re.search(pat, txt), f"Unfilled placeholder {pat!r} found in {p.name}"


@pytest.mark.tier2
def test_f5_t2_no_fold2_result_leakage_in_report(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2")
    script_path = require_artifact(request, VSR_ROOT / "report" / "presentation_6min.md", "M2")
    from .conftest import FOLD2_IDENTIFIER_RE, _FOLD2_METRIC_RE

    for p in (tex_path, script_path):
        txt = p.read_text(encoding="utf-8")
        m_id = FOLD2_IDENTIFIER_RE.search(txt)
        assert not m_id, f"Holdout Fold 2 identifier {m_id.group(1)!r} leaked into {p.name}"
        m_met = _FOLD2_METRIC_RE.search(txt)
        assert not m_met, f"Holdout Fold 2 metric leaked into {p.name}: {m_met.group(0)!r}"


@pytest.mark.tier2
def test_f5_t2_citation_hygiene_no_duplicates_or_bibitem(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2")
    bib_path = require_artifact(request, VSR_ROOT / "report" / "references.bib", "M2")
    tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    assert "\\bibitem" not in tex, "Use references.bib rather than inline \\bibitem"
    keys = _parse_bib_keys(bib_path.read_text(encoding="utf-8"))
    assert len(keys) == len(set(keys)), f"Duplicate BibTeX keys found: {keys}"


@pytest.mark.tier2
def test_f5_t2_diagram_vector_not_raster_wrapper_and_paths_resolve(request: pytest.FixtureRequest) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2")
    fig_dir = require_artifact(request, VSR_ROOT / "report" / "figures", "M2")
    for svg in fig_dir.glob("*.svg"):
        txt = svg.read_text(encoding="utf-8")
        assert len(txt) > 500
        assert "<image" not in txt.lower(), f"{svg.name} wraps a raster image (<image> tag forbidden)!"
    tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        inc = m.group(1).strip()
        cand_paths = [
            VSR_ROOT / "report" / inc,
            VSR_ROOT / "report" / f"{inc}.pdf",
            VSR_ROOT / "report" / f"{inc}.svg",
            VSR_ROOT / "report" / f"{inc}.png",
        ]
        assert any(cp.exists() for cp in cand_paths), f"Missing \\includegraphics target {inc!r}"


@pytest.mark.tier2
def test_f5_t2_latex_environment_balance_and_optional_compile(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    tex_path = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2")
    tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    begins = re.findall(r"\\begin\{([^}]+)\}", tex)
    ends = re.findall(r"\\end\{([^}]+)\}", tex)
    assert len(begins) == len(ends), f"Unbalanced LaTeX environments: {len(begins)} begin vs {len(ends)} end"
    for env_name in set(begins) | set(ends):
        assert begins.count(env_name) == ends.count(env_name), f"Unbalanced environment {{{env_name}}}"

    pdflatex = shutil.which("pdflatex")
    if pdflatex:
        work = tmp_path / "tex_build"
        shutil.copytree(VSR_ROOT / "report", work)
        proc = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"pdflatex failed (rc={proc.returncode}):\n{proc.stdout[-1500:]}\n{proc.stderr}"
        fatal_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("! ")]
        assert not fatal_lines, f"pdflatex reported fatal LaTeX errors: {fatal_lines}"
        assert (work / "main.pdf").exists(), "pdflatex produced no main.pdf"
