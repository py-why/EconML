# Copyright (c) PyWhy contributors. All rights reserved.
# Licensed under the MIT License.

"""Exercise candidate packaging without installing EconML or building documentation."""

import importlib.util
import json
import os
import runpy
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "docs_candidate.py"
SPEC = importlib.util.spec_from_file_location("docs_candidate", SCRIPT)
CANDIDATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CANDIDATE)


@pytest.fixture
def build(tmp_path, monkeypatch):
    """Supply synthetic HTML, an installed-package stand-in and Actions environment files."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    html = tmp_path / "build" / "sphinx" / "html"
    (html / "_static").mkdir(parents=True)
    (html / "index.html").write_bytes(b"<html>Example</html>")
    (html / "objects.inv").write_bytes(b"Sphinx inventory")
    (html / "_static" / "example.bin").write_bytes(b"\x00\xff")
    monkeypatch.setitem(sys.modules, "econml", SimpleNamespace(__version__="0.17.1"))
    monkeypatch.setenv("GITHUB_WORKFLOW_SHA", "b" * 40)
    output = tmp_path / "outputs"
    output.write_text("existing=value\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    return tmp_path, html, output


def test_candidate_preserves_html_and_records_source_environment_and_outputs(build, monkeypatch):
    """Use source-checkout Git identity and the active interpreter, preserving Actions outputs."""
    root, html, output = build
    def check_output(command, *, text):
        """Stand in for Git and pip while checking their exact invocation."""
        assert text is True
        if command == ["git", "rev-parse", "HEAD"]:
            assert Path.cwd() == root
            return "a" * 40 + "\n"
        assert command == [sys.executable, "-m", "pip", "freeze", "--all"]
        return "example==1.0\nother==2.0\n"

    monkeypatch.setattr(CANDIDATE.subprocess, "check_output", check_output)
    before = datetime.now(timezone.utc)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    candidate = root / "build" / "docs-candidate"
    for source in html.rglob("*"):
        if source.is_file():
            assert (candidate / "html" / source.relative_to(html)).read_bytes() == source.read_bytes()
    info = json.loads((candidate / "build.json").read_text(encoding="utf-8"))
    assert info == {
        "source_sha": "a" * 40,
        "version": "0.17.1",
        "builder_sha": "b" * 40,
        "python": sys.version,
        "built_at": info["built_at"],
        "requirements": ["example==1.0", "other==2.0"],
    }
    assert before <= datetime.fromisoformat(info["built_at"]) <= datetime.now(timezone.utc)
    assert output.read_text(encoding="utf-8") == "existing=value\nsource_sha=" + "a" * 40 + "\nversion=0.17.1\n"


@pytest.mark.parametrize("action", ["--validate", "package"])
@pytest.mark.parametrize("target", ["file", "directory", "missing", "root"])
@pytest.mark.skipif(os.name == "nt", reason="Windows symlink creation requires special privileges")
def test_symlinks_are_rejected_before_upload_or_packaging(build, monkeypatch, action, target):
    """Reject external files, directory links and broken links while they are still visible."""
    root, html, output = build
    outside = root / "outside"
    if target == "file":
        outside.write_text("Not documentation", encoding="utf-8")
    elif target == "directory":
        outside.mkdir()
        (outside / "file").touch()
    if target == "root":
        html.rename(outside)
        html.symlink_to(outside, target_is_directory=True)
    else:
        (html / "_static" / "linked").symlink_to(outside, target_is_directory=target == "directory")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)] + ([] if action == "package" else [action]))
    with pytest.raises(ValueError, match="Symlinks"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert not (root / "build" / "docs-candidate").exists()
    assert output.read_text(encoding="utf-8") == "existing=value\n"


def test_validation_needs_no_installed_package_or_provenance(build, monkeypatch):
    """Run the pre-upload check before importing source code to package provenance."""
    monkeypatch.delitem(sys.modules, "econml")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--validate"])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_failed_provenance_command_does_not_emit_success_outputs(build, monkeypatch):
    """Surface subprocess failures without emitting incomplete provenance or Actions outputs."""
    root, _, output = build

    def fail(command, **kwargs):
        """Model a Git failure while resolving candidate provenance."""
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(CANDIDATE.subprocess, "check_output", fail)
    with pytest.raises(subprocess.CalledProcessError):
        CANDIDATE.main()
    assert not (root / "build" / "docs-candidate" / "build.json").exists()
    assert output.read_text(encoding="utf-8") == "existing=value\n"


@pytest.mark.parametrize("mode,source_ref", [("release", "releases/v0.17.1"), ("prerelease", "main")])
def test_summary_identifies_packaged_candidate_and_publication_effect(build, monkeypatch, mode, source_ref):
    """Explain release intent using stored provenance, even if current checkout identity differs."""
    root, _, _ = build
    candidate = root / "build" / "docs-candidate"
    candidate.mkdir()
    (candidate / "build.json").write_text(json.dumps({
        "source_sha": "a" * 40, "builder_sha": "b" * 40, "version": "0.17.1",
    }), encoding="utf-8")
    summary = root / "summary"
    summary.write_text("Existing summary\n", encoding="utf-8")
    for key, value in {
        "GITHUB_SERVER_URL": "https://github.example.com",
        "GITHUB_REPOSITORY": "py-why/EconML",
        "SOURCE_REF": source_ref,
        "MODE": mode,
        "ARTIFACT_URL": "https://github.example.com/py-why/EconML/actions/runs/123/artifacts/456",
        "DIGEST": "c" * 64,
        "GITHUB_STEP_SUMMARY": str(summary),
    }.items():
        monkeypatch.setenv(key, value)

    def unexpected_command(*args, **kwargs):
        raise AssertionError("Summary must not re-resolve source or rebuild provenance")

    monkeypatch.setattr(CANDIDATE.subprocess, "check_output", unexpected_command)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--summary"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("Existing summary\n")
    assert ('Repository / Pages destination when publishing: '
            '<a href="https://github.example.com/py-why/EconML"><code>py-why/EconML</code></a>') in text
    assert "Documentation candidate: <code>0.17.1</code>" in text
    assert f"/tree/{source_ref.replace('/', '%2F')}" in text
    assert "/commit/" + "a" * 40 in text
    assert "/commit/" + "b" * 40 in text
    assert "/actions/runs/123/artifacts/456" in text
    assert "c" * 64 in text
    assert ("make it the stable documentation; retain existing versions" in text) == (mode == "release")
    assert ("leave stable documentation and named releases unchanged" in text) == (mode == "prerelease")
    assert "manual hash comparison is not normally required" in text

    monkeypatch.setenv("SOURCE_REF", 'tag"><script>alert(1)</script>')
    CANDIDATE.write_summary()
    appended = summary.read_text(encoding="utf-8")[len(text):]
    assert "<script>" not in appended
    assert "&lt;script&gt;" in appended
