# Copyright (c) PyWhy contributors. All rights reserved.
# Licensed under the MIT License.

"""Check Pages publishing and the build-only reusable workflow contract."""

import json
import os
import shlex
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml

WORKFLOW_DIR = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.load(
    (WORKFLOW_DIR / "publish-documentation.yml").read_text(encoding="utf-8"),
    Loader=yaml.BaseLoader,
)
CI = yaml.load((WORKFLOW_DIR / "ci.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
PRERELEASE = yaml.load((WORKFLOW_DIR / "docs-prerelease.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_publisher_preflight_uses_the_ci_workflow_test_environment():
    """Install the full helper-test dependencies, including upstream's TOML parser."""
    ci_step = next(step for step in CI["jobs"]["lint"]["steps"] if step.get("name") == "Test workflow helpers")
    publisher_step = next(
        step for step in WORKFLOW["jobs"]["check_site"]["steps"]
        if step.get("name") == "Test archive and workflow contracts"
    )
    assert publisher_step["run"] == ci_step["run"]


@pytest.mark.parametrize("trigger", ["workflow_dispatch", "workflow_call"])
def test_inputs_keep_build_only_without_azure_test_environment(trigger):
    """Both entry points support build-only runs without an obsolete test destination."""
    inputs = WORKFLOW["on"][trigger]["inputs"]
    assert inputs["publish"]["type"] == "boolean"
    assert "environment" not in inputs
    caller = CI["jobs"]["docs"]
    assert caller["with"]["publish"] == "false"
    assert set(caller["with"]) <= set(inputs)
    assert caller["uses"] == "./.github/workflows/publish-documentation.yml"


def test_pages_deployment_uses_successful_build_artifact():
    """Deploy an assembled site from an immutable candidate, not an arbitrary rebuild."""
    build = WORKFLOW["jobs"]["create_docs"]
    publish = WORKFLOW["jobs"]["publish-docs"]
    assert build["needs"] == "check_site"
    assert publish["needs"] == "create_docs"
    assert publish["if"] == "${{ inputs.publish }}"
    assert not any(
        step.get("uses", "").startswith(("actions/configure-pages@", "actions/deploy-pages@"))
        for step in build["steps"]
    )
    build_steps = build["steps"]
    docs_artifact = next(step for step in build_steps if step.get("uses", "").startswith("actions/upload-artifact@"))
    assert docs_artifact["with"]["if-no-files-found"] == "error"
    assert any("sphinx-build" in step.get("run", "") and "-W" in step["run"] for step in build_steps)
    assert any(
        "-b doctest" in step.get("run", "") and "inputs.run_doctests" in step["if"]
        for step in build_steps
    )
    pages_artifact = next(step for step in build_steps if step.get("name") == "Upload build-only GitHub Pages artifact")
    assert pages_artifact["with"]["path"] == "${{ runner.temp }}/artifact.tar"
    assert "if" not in pages_artifact
    steps = publish["steps"]
    configure = next(step for step in steps if step.get("uses", "").startswith("actions/configure-pages@"))
    deploy = next(step for step in steps if step.get("uses", "").startswith("actions/deploy-pages@"))
    download = next(step for step in steps if step.get("uses", "").startswith("actions/download-artifact@"))
    upload = next(step for step in steps if step.get("name") == "Upload complete GitHub Pages site")
    assert download["with"]["artifact-ids"] == "${{ needs.create_docs.outputs.candidate-id }}"
    assert "artifact-id" in build["outputs"]["candidate-id"]
    assert "candidate-id" in build["outputs"]
    assert configure["uses"].startswith("actions/configure-pages@")
    assert deploy["uses"].startswith("actions/deploy-pages@")
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["path"] == "${{ runner.temp }}/artifact.tar"
    assert upload["with"].get("name", "github-pages") == deploy.get("with", {}).get(
        "artifact_name", "github-pages"
    )
    assert pages_artifact["with"]["name"] != upload["with"].get("name", "github-pages")
    assert publish["environment"]["url"] == "${{ steps." + deploy["id"] + ".outputs.page_url }}"


def test_html_doctree_cache_is_outside_published_content():
    """Keep Sphinx's pickle cache out of every HTML artifact without filtering dotfiles."""
    steps = WORKFLOW["jobs"]["create_docs"]["steps"]
    command = shlex.split(next(step["run"] for step in steps if step.get("name") == "Build documentation"))
    build = command[command.index("sphinx-build") + 1:]
    output = Path(build[1])
    cache = Path(build[build.index("-d") + 1])
    assert cache != output
    assert not cache.is_relative_to(output)
    for name in ("Upload docs as artifact", "Upload immutable build candidate"):
        artifact = next(step for step in steps if step.get("name") == name)
        assert not cache.is_relative_to(Path(artifact["with"]["path"]))
        assert artifact["with"]["include-hidden-files"] == "true"


def test_publishing_preserves_approval_and_serializes_deployments():
    """Retain production approval gates and avoid cancelling an in-progress site deployment."""
    publish = WORKFLOW["jobs"]["publish-docs"]
    assert publish["environment"]["name"] == (
        "${{ inputs.publication == 'prerelease' && 'docs-prerelease' || 'prod' }}"
    )
    assert publish["concurrency"] == {"group": "github-pages", "queue": "max", "cancel-in-progress": "false"}


def test_pages_permissions_are_scoped_and_supported_by_ci_caller():
    """Build read-only; permit only the deployment job to publish with the built-in token."""
    assert WORKFLOW["permissions"] == {"contents": "read"}
    publish = WORKFLOW["jobs"]["publish-docs"]
    assert publish["permissions"] == {"contents": "write", "pages": "write", "id-token": "write"}
    assert CI["jobs"]["docs"]["permissions"] == publish["permissions"]
    assert WORKFLOW["jobs"]["create_docs"]["permissions"] == {"contents": "read"}
    assert all("secrets." not in str(step) for step in publish["steps"])


def test_automatic_prerelease_builds_exact_push_without_arbitrary_ref_or_build_secrets():
    """Pushes build the event SHA; candidate code is never checked out in the publisher."""
    assert "push" not in WORKFLOW["on"]
    assert PRERELEASE["on"]["push"] == {"branches": ["main"]}
    caller = PRERELEASE["jobs"]["docs"]
    assert caller["uses"] == "./.github/workflows/publish-documentation.yml"
    assert caller["with"] == {
        "publish": "true", "publication": "prerelease", "ref": "${{ github.sha }}",
        "use_lkg": "true", "run_doctests": "true",
    }
    assert caller["permissions"] == WORKFLOW["jobs"]["publish-docs"]["permissions"]
    build = WORKFLOW["jobs"]["create_docs"]
    checkout = next(step for step in build["steps"] if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["ref"] == "${{ steps.release.outputs.source_sha || steps.request.outputs.source_ref }}"
    assert checkout["with"]["persist-credentials"] == "false"
    guard = build["steps"][0]
    assert '"$SOURCE_REF" == "$EVENT_SHA"' in guard["run"]
    publisher = WORKFLOW["jobs"]["publish-docs"]
    assert publisher["steps"][0]["with"]["ref"] == "${{ github.workflow_sha }}"
    assert publisher["steps"][0]["with"]["persist-credentials"] == "false"


def test_candidate_helper_comes_from_workflow_revision_not_historical_source():
    """Run current packaging tooling against the source checkout and its build environment."""
    steps = WORKFLOW["jobs"]["create_docs"]["steps"]
    metadata_index = next(i for i, step in enumerate(steps) if step.get("id") == "metadata")
    tooling_index = next(i for i, step in enumerate(steps)
                         if step.get("name") == "Checkout candidate tooling from workflow revision")
    tooling = steps[tooling_index]
    assert tooling["uses"].startswith("actions/checkout@")
    assert tooling["with"] == {
        "ref": "${{ github.workflow_sha }}",
        "path": "docs-tooling",
        "sparse-checkout": ".github/workflows",
        "persist-credentials": "false",
    }
    assert steps[metadata_index]["run"] == "python docs-tooling/.github/workflows/docs_candidate.py"
    assert "working-directory" not in steps[metadata_index]
    assert metadata_index > next(i for i, step in enumerate(steps) if step.get("name") == "Run doctests")
    validation_index = next(i for i, step in enumerate(steps)
                            if step.get("name") == "Validate HTML before uploading artifacts")
    assert tooling_index < validation_index
    assert steps[validation_index]["run"] == "python docs-tooling/.github/workflows/docs_candidate.py --validate"
    assert all(
        validation_index < i for i, step in enumerate(steps)
        if step.get("uses", "").startswith(("actions/upload-artifact@", "actions/upload-pages-artifact@"))
    )
    summary_index = next(
        i for i, step in enumerate(steps) if step.get("name") == "Describe release candidate for approval"
    )
    summary = steps[summary_index]
    assert summary["run"] == "python docs-tooling/.github/workflows/docs_candidate.py --summary"
    assert summary["env"]["ARTIFACT_URL"] == "${{ steps.candidate.outputs.artifact-url }}"
    assert summary["env"]["DIGEST"] == "${{ steps.candidate.outputs.artifact-digest }}"
    source_checkout = next(step for step in steps if step.get("name") == "Checkout repository")
    assert summary["env"]["SOURCE_REF"] == "${{ steps.request.outputs.source_ref }}"
    assert "steps.release.outputs.source_sha" in source_checkout["with"]["ref"]
    assert "inputs.publication" in summary["env"]["MODE"]
    assert summary_index > next(i for i, step in enumerate(steps) if step.get("id") == "candidate")


def test_archive_assembly_persistence_and_deploy_share_lock_and_stale_guard():
    """The full critical section shares one lock; stale main candidates cannot persist/deploy."""
    publish = WORKFLOW["jobs"]["publish-docs"]
    assert publish["concurrency"]["group"] == "github-pages"
    steps = publish["steps"]
    fresh_index = next(i for i, step in enumerate(steps) if step.get("id") == "fresh")
    guard = steps[fresh_index]["run"]
    assert "refs/heads/main" in guard
    assert '"$SOURCE_SHA" != "$latest"' in guard
    assert "current=false" in guard and "GITHUB_STEP_SUMMARY" in guard
    for step in steps[fresh_index + 1:]:
        assert step["if"] == "steps.fresh.outputs.current == 'true'"
    assembly_index = next(i for i, step in enumerate(steps) if "--archive docs-store" in step.get("run", ""))
    persist_index = next(i for i, step in enumerate(steps) if "refs/heads/docs-archive" in step.get("run", "")
                         and "push origin" in step["run"])
    deploy_index = next(i for i, step in enumerate(steps) if step.get("uses", "").startswith("actions/deploy-pages@"))
    assert fresh_index < assembly_index < persist_index < deploy_index
    assert '--expected-sha "$SOURCE_SHA"' in steps[assembly_index]["run"]
    assert "rsync -a --delete --exclude=.git site/ docs-store/" in steps[persist_index]["run"]


def test_reruns_do_not_collide_with_previous_attempt_artifacts():
    """Failed-job reruns retain the candidate ID but upload a fresh deployment artifact."""
    for job in WORKFLOW["jobs"].values():
        for step in job.get("steps", []):
            if step.get("uses", "").startswith(("actions/upload-artifact@", "actions/upload-pages-artifact@")):
                assert "${{ github.run_attempt }}" in step["with"]["name"]
    publisher = WORKFLOW["jobs"]["publish-docs"]
    download = next(
        step for step in publisher["steps"] if step.get("uses", "").startswith("actions/download-artifact@")
    )
    assert download["with"]["artifact-ids"] == "${{ needs.create_docs.outputs.candidate-id }}"


@pytest.mark.parametrize("job,step_name,tree,tar_name", [
    ("publish-docs", "Package exact GitHub Pages tree", "site", "artifact.tar"),
    ("create_docs", "Package documentation for GitHub Pages", "build/sphinx/html", "artifact.tar"),
])
def test_pages_tar_preserves_every_validated_file_including_dotfiles(tmp_path, job, step_name, tree, tar_name):
    """Inspect the actual upload payload, not just the pre-packaging directory."""
    root = tmp_path / tree
    files = {
        "index.html": b"<html>Landing page</html>",
        ".nojekyll": b"",
        ".gitignore": b"ignored",
        ".buildinfo": b"Sphinx metadata",
        "v0.16.0/.nojekyll": b"",
        "_static/.nested/data": b"\x00\xff",
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    steps = WORKFLOW["jobs"][job]["steps"]
    index = next(i for i, step in enumerate(steps) if step.get("name") == step_name)
    subprocess.run(
        [shutil.which("bash"), "-c", 'set -euo pipefail; export RUNNER_TEMP="$PWD";\n' + steps[index]["run"]],
        cwd=tmp_path,
        capture_output=True, text=True, check=True,
    )
    with tarfile.open(tmp_path / tar_name) as artifact:
        contents = {member.name.removeprefix("./"): artifact.extractfile(member).read()
                    for member in artifact.getmembers() if member.isfile()}
    assert contents == files
    assert steps[index + 1]["uses"].startswith("actions/upload-artifact@")
    assert steps[index + 1]["with"]["path"] == "${{ runner.temp }}/" + tar_name


def test_raw_html_and_candidate_uploads_preserve_hidden_files():
    """Prevent artifact transport from removing files before complete-site validation."""
    for name in ("Upload docs as artifact", "Upload immutable build candidate"):
        step = next(step for step in WORKFLOW["jobs"]["create_docs"]["steps"] if step.get("name") == name)
        assert step["with"]["include-hidden-files"] == "true"


@pytest.fixture
def release_repository(tmp_path):
    """Provide real branch, lightweight-tag and annotated-tag refs without network access."""
    repo = tmp_path / "source"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE).strip()

    git("init", "--quiet")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    git("-c", "commit.gpgsign=false", "commit", "--quiet", "--allow-empty", "-m", "Released source")
    released = git("rev-parse", "HEAD")
    git("tag", "v0.17.1")
    git("-c", "tag.gpgsign=false", "tag", "-a", "annotated", "-m", "Annotated release")
    git("branch", "collision")
    git("tag", "collision")
    git("branch", "development")
    git("-c", "commit.gpgsign=false", "commit", "--quiet", "--allow-empty", "-m", "Later source")
    return repo, released


@pytest.mark.parametrize("ref,valid", [
    ("v0.17.1", True), ("refs/tags/v0.17.1", True), ("annotated", True),
    ("refs/tags/annotated", True), ("refs/tags/collision", True), ("commit", True),
    ("development", False), ("refs/heads/development", False), ("collision", False),
    ("missing", False), ("v*", False), ("HEAD", False),
])
def test_release_refs_resolve_to_commits_and_reject_branches(tmp_path, release_repository, ref, valid):
    """Freeze annotated/lightweight tags before checkout; do not guess branch/tag collisions."""
    repo, released = release_repository
    if ref == "commit":
        ref = released
    steps = WORKFLOW["jobs"]["create_docs"]["steps"]
    index = next(i for i, step in enumerate(steps) if step.get("id") == "release")
    assert steps[index]["if"] == "${{ inputs.publish && inputs.publication == 'release' }}"
    assert steps[index + 1]["with"]["ref"] == (
        "${{ steps.release.outputs.source_sha || steps.request.outputs.source_ref }}"
    )
    output = tmp_path / "output"
    result = subprocess.run(
        [shutil.which("bash"), "-c", "set -euo pipefail;\n" + steps[index]["run"]],
        env={**os.environ, "SOURCE_REF": ref, "REPOSITORY_URL": repo.as_uri(), "GITHUB_OUTPUT": output.as_posix()},
        capture_output=True, text=True,
    )
    assert (result.returncode == 0) == valid, result.stdout + result.stderr
    if valid:
        assert output.read_text() == f"source_sha={released}\n"
    else:
        assert "::error::" in result.stdout
        assert not output.exists()


@pytest.mark.parametrize(
    "mode,source,latest,current",
    [("prerelease", "a" * 40, "a" * 40, "true"),
     ("prerelease", "a" * 40, "b" * 40, "false"),
     ("release", "a" * 40, "b" * 40, "true"),
     ("prerelease", "a" * 40, "", None)],
)
def test_stale_guard_executes_for_current_superseded_and_release_builds(tmp_path, mode, source, latest, current):
    """Execute the actual workflow guard; only superseded prereleases should be skipped."""
    guard = next(step["run"] for step in WORKFLOW["jobs"]["publish-docs"]["steps"] if step.get("id") == "fresh")
    output, summary = tmp_path / "output", tmp_path / "summary"
    output.touch()
    summary.touch()
    result = subprocess.run(
        [
            shutil.which("bash"), "-c",
            'set -euo pipefail; git() { printf "%s\\trefs/heads/main\\n" "$LATEST"; }\n' + guard,
        ],
        env={**os.environ, "MODE": mode, "SOURCE_SHA": source, "LATEST": latest,
             "GITHUB_OUTPUT": output.as_posix(), "GITHUB_STEP_SUMMARY": summary.as_posix()},
        capture_output=True, text=True,
    )
    if current is None:
        assert result.returncode != 0
        assert "Could not resolve" in result.stdout
        assert not output.read_text()
        return
    result.check_returncode()
    assert f"current={current}" in output.read_text()
    assert ("Skipping superseded" in result.stdout) == (current == "false")


@pytest.mark.parametrize(
    "publish,mode,ref,valid",
    [("true", "release", "", False),
     ("true", "release", "v0.17.1", True),
     ("true", "prerelease", "unreviewed-branch", False),
     ("true", "prerelease", "", True),
     ("true", "unknown", "", False),
     ("false", "release", "", True)],
)
def test_publication_request_requires_explicit_release_or_unoverridden_main(tmp_path, publish, mode, ref, valid):
    """Run the actual input guard, including the build-only CI path."""
    guard = WORKFLOW["jobs"]["create_docs"]["steps"][0]["run"]
    result = subprocess.run(
        [shutil.which("bash"), "-c", "set -euo pipefail;\n" + guard],
        env={**os.environ, "PUBLISH": publish, "MODE": mode, "SOURCE_REF": ref,
             "EVENT_NAME": "pull_request", "REPOSITORY": "py-why/EconML", "CONFIRM_REPOSITORY": "",
             "BOOTSTRAP": "false", "EVENT_SHA": "a" * 40, "GITHUB_OUTPUT": (tmp_path / "output").as_posix()},
        capture_output=True, text=True,
    )
    assert (result.returncode == 0) == valid


@pytest.mark.parametrize(
    "event,publish,confirmation,valid",
    [("workflow_dispatch", "true", "", False),
     ("workflow_dispatch", "true", "py-why/EconML", False),
     ("workflow_dispatch", "true", "reviewer/EconML", True),
     ("workflow_dispatch", "false", "", True),
     ("push", "true", "", True),
     ("schedule", "true", "", True)],
)
def test_manual_publication_requires_exact_destination_confirmation(tmp_path, event, publish, confirmation, valid):
    """Reject missing/wrong manual destinations without changing automatic or build-only runs."""
    guard = WORKFLOW["jobs"]["create_docs"]["steps"][0]
    assert guard["env"]["CONFIRM_REPOSITORY"] == "${{ inputs.confirm_repository }}"
    assert guard["env"]["REPOSITORY"] == "${{ github.repository }}"
    assert guard["env"]["EVENT_NAME"] == "${{ github.event_name }}"
    result = subprocess.run(
        [shutil.which("bash"), "-c", "set -euo pipefail;\n" + guard["run"]],
        env={**os.environ, "PUBLISH": publish, "MODE": "prerelease", "SOURCE_REF": "",
             "EVENT_NAME": event, "REPOSITORY": "reviewer/EconML", "CONFIRM_REPOSITORY": confirmation,
             "BOOTSTRAP": "false", "EVENT_SHA": "a" * 40, "GITHUB_OUTPUT": (tmp_path / "output").as_posix()},
        capture_output=True, text=True,
    )
    assert (result.returncode == 0) == valid
    if not valid:
        assert "::error::Publication destination is reviewer/EconML" in result.stdout


def test_destination_is_visible_and_confirmation_is_blank_by_default():
    """Show the owning repository in run/job titles without pre-filling manual confirmation."""
    assert "${{ github.repository }}" in WORKFLOW["run-name"]
    assert "${{ github.repository }}" in WORKFLOW["jobs"]["publish-docs"]["name"]
    for trigger in ("workflow_dispatch", "workflow_call"):
        confirmation = WORKFLOW["on"][trigger]["inputs"]["confirm_repository"]
        assert confirmation["default"] == ""
        assert confirmation["required"] == "false"


@pytest.mark.parametrize(
    "event,publish,mode,ref,expected",
    [("push", "false", "prerelease", "my-feature", "my-feature"),
     ("push", "false", "release", "my-feature", "my-feature"),
     ("workflow_dispatch", "false", "prerelease", "my-feature", "my-feature"),
     ("pull_request", "false", "prerelease", "", "a" * 40),
     ("push", "true", "prerelease", "a" * 40, "a" * 40),
     ("workflow_dispatch", "true", "prerelease", "", "main"),
     ("push", "true", "release", "v0.17.1", "v0.17.1")],
)
def test_source_selection_honors_build_only_and_explicit_publication(tmp_path, event, publish, mode, ref, expected):
    """Execute source selection, including a push caller explicitly opting out of publication."""
    guard = WORKFLOW["jobs"]["create_docs"]["steps"][0]
    assert guard["env"]["PUBLISH"] == "${{ inputs.publish }}"
    assert guard["env"]["MODE"] == "${{ inputs.publication }}"
    assert WORKFLOW["jobs"]["publish-docs"]["if"] == "${{ inputs.publish }}"
    assert WORKFLOW["jobs"]["publish-docs"]["env"]["MODE"] == "${{ inputs.publication }}"
    output = tmp_path / "output"
    subprocess.run(
        [shutil.which("bash"), "-c", "set -euo pipefail;\n" + guard["run"]],
        env={**os.environ, "PUBLISH": publish, "MODE": mode, "SOURCE_REF": ref, "EVENT_NAME": event,
             "EVENT_SHA": "a" * 40, "BOOTSTRAP": "false", "REPOSITORY": "reviewer/EconML",
             "CONFIRM_REPOSITORY": "reviewer/EconML", "GITHUB_OUTPUT": output.as_posix()},
        capture_output=True, text=True, check=True,
    )
    assert output.read_text() == f"source_ref={expected}\n"


@pytest.mark.parametrize("event", ["push", "pull_request", "workflow_dispatch"])
def test_bootstrap_requires_manual_dispatch(tmp_path, event):
    """Automatic and reusable push callers cannot initialize a missing archive."""
    guard = WORKFLOW["jobs"]["create_docs"]["steps"][0]["run"]
    result = subprocess.run(
        [shutil.which("bash"), "-c", "set -euo pipefail;\n" + guard],
        env={**os.environ, "PUBLISH": "true", "MODE": "prerelease", "SOURCE_REF": "", "EVENT_NAME": event,
             "EVENT_SHA": "a" * 40, "BOOTSTRAP": "true", "REPOSITORY": "reviewer/EconML",
             "CONFIRM_REPOSITORY": "reviewer/EconML", "GITHUB_OUTPUT": (tmp_path / "output").as_posix()},
        capture_output=True, text=True,
    )
    assert (result.returncode == 0) == (event == "workflow_dispatch")
    if event != "workflow_dispatch":
        assert "bootstrap requires an explicit manual dispatch" in result.stdout


@pytest.mark.parametrize("exists,bootstrap,expected", [
    (True, "false", "docs-archive"), (True, "true", "docs-archive"),
    (False, "false", None), (False, "true", "gh-pages"),
])
def test_missing_archive_fails_unless_bootstrap_was_explicit(tmp_path, exists, bootstrap, expected):
    """Archive deletion must not be interpreted as permission to discard later releases."""
    steps = WORKFLOW["jobs"]["publish-docs"]["steps"]
    guard = next(step["run"] for step in steps if step.get("name") == "Locate durable archive")
    output = tmp_path / "output"
    result = subprocess.run(
        [shutil.which("bash"), "-c",
         'set -euo pipefail; git() { printf "%s" "$ARCHIVE_REF"; }\n' + guard],
        env={**os.environ, "BOOTSTRAP": bootstrap, "ARCHIVE_REF": "archive-sha" if exists else "",
             "GITHUB_OUTPUT": output.as_posix()},
        capture_output=True, text=True,
    )
    if expected is None:
        assert result.returncode != 0
        assert "Restore the archive" in result.stdout
        assert not output.exists()
    else:
        result.check_returncode()
        assert output.read_text() == f"ref={expected}\n"
    for trigger in ("workflow_dispatch", "workflow_call"):
        assert WORKFLOW["on"][trigger]["inputs"]["bootstrap"]["default"] == "false"
    assembly = next(step["run"] for step in steps if "--archive docs-store" in step.get("run", ""))
    assert 'bootstrap=(--bootstrap)' in assembly
    assert '"${bootstrap[@]}"' in assembly
    assert '--navigation-sha "$GITHUB_WORKFLOW_SHA"' in assembly


@pytest.mark.parametrize("bootstrap", ["true", "false"])
def test_assembly_receives_explicit_bootstrap_permission_and_navigation_revision(tmp_path, bootstrap):
    """Execute the assembly command, checking that an ordinary publication cannot initialize it."""
    assembly = next(step["run"] for step in WORKFLOW["jobs"]["publish-docs"]["steps"]
                    if "--archive docs-store" in step.get("run", ""))
    arguments = tmp_path / "arguments"
    subprocess.run(
        [shutil.which("bash"), "-c", 'set -euo pipefail;\n'
         'python() { if [[ "$1" != -m ]]; then printf "%s\\n" "$@" > "$ARGUMENTS"; fi; }\n'
         'git() { printf "%s\\n" "$ARCHIVE_COMMIT"; }\n' + assembly],
        env={**os.environ, "BOOTSTRAP": bootstrap, "SOURCE_SHA": "a" * 40, "GITHUB_WORKFLOW_SHA": "b" * 40,
             "ARCHIVE_COMMIT": "c" * 40, "MODE": "release", "ARGUMENTS": arguments.as_posix()},
        capture_output=True, text=True, check=True,
    )
    args = arguments.read_text().splitlines()
    assert ("--bootstrap" in args) == (bootstrap == "true")
    assert args[args.index("--navigation-sha") + 1] == "b" * 40
    assert args[args.index("--bootstrap-commit") + 1] == "c" * 40


@pytest.mark.parametrize("shallow", [False, True])
@pytest.mark.parametrize("order", ["bootstrap", "same", "newer", "older", "divergent", "missing", "invalid"])
def test_navigation_revision_guard_rejects_stale_or_divergent_publishers(tmp_path, order, shallow):
    """Use real Git history to keep a delayed release from reverting newer shared UI."""
    history = tmp_path / "history"
    history.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(history), *args], text=True, stderr=subprocess.PIPE,
        ).strip()

    git("init", "--quiet")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    git("-c", "commit.gpgsign=false", "commit", "--quiet", "--allow-empty", "-m", "Initial")
    first = git("rev-parse", "HEAD")
    git("-c", "commit.gpgsign=false", "commit", "--quiet", "--allow-empty", "-m", "New navigation")
    second = git("rev-parse", "HEAD")
    if order == "divergent":
        git("checkout", "--quiet", "--detach", first)
        git("-c", "commit.gpgsign=false", "commit", "--quiet", "--allow-empty", "-m", "Other navigation")
        previous, current = second, git("rev-parse", "HEAD")
    else:
        previous, current = {
            "same": (second, second), "newer": (first, second), "older": (second, first),
            "missing": ("f" * 40, second), "invalid": ("bad-revision", second),
            "bootstrap": (None, second),
        }[order]
    git("checkout", "--quiet", "--detach", current)
    subprocess.run(
        ["git", "clone", "--quiet", *(["--depth", "1"] if shallow else []),
         history.as_uri(), str(tmp_path / "tooling")],
        capture_output=True, text=True, check=True,
    )
    store = tmp_path / "docs-store"
    store.mkdir()
    if previous is not None:
        (store / "versions.json").write_text(json.dumps({"navigation_sha": previous}), encoding="utf-8")
    steps = WORKFLOW["jobs"]["publish-docs"]["steps"]
    guard_index = next(i for i, step in enumerate(steps) if step.get("name") == "Prevent shared navigation rollback")
    assembly_index = next(i for i, step in enumerate(steps) if "--archive docs-store" in step.get("run", ""))
    assert guard_index < assembly_index
    result = subprocess.run(
        [shutil.which("bash"), "-c", "set -euo pipefail;\n" + steps[guard_index]["run"]],
        cwd=tmp_path, env={**os.environ, "GITHUB_WORKFLOW_SHA": current},
        capture_output=True, text=True,
    )
    assert (result.returncode == 0) == (order in {"bootstrap", "same", "newer"}), result.stdout + result.stderr
    if previous is not None:
        assert json.loads((store / "versions.json").read_text()) == {"navigation_sha": previous}
    else:
        assert not (store / "versions.json").exists()
    if order not in {"bootstrap", "same", "newer"}:
        assert "::error::" in result.stdout
