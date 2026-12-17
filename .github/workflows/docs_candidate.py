# Copyright (c) PyWhy contributors. All rights reserved.
# Licensed under the MIT License.

"""Package built HTML and provenance from the documentation source working directory."""

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote


def write_summary():
    """Describe the packaged candidate for human review without resolving its source again."""
    info = json.loads(Path("build/docs-candidate/build.json").read_text(encoding="utf-8"))
    repository = f'{os.environ["GITHUB_SERVER_URL"]}/{os.environ["GITHUB_REPOSITORY"]}'
    source_ref = os.environ["SOURCE_REF"]
    mode = os.environ["MODE"]

    def link(url, label):
        """Render links without interpreting ref names as HTML or Markdown."""
        return f'<a href="{html.escape(url, quote=True)}"><code>{html.escape(label)}</code></a>'

    version = html.escape(info["version"])
    effect = (
        f"Publish version <code>{version}</code> and make it the stable documentation; retain existing versions."
        if mode == "release" else
        "Replace the prerelease documentation; leave stable documentation and named releases unchanged."
    )
    summary = (
        f"### Documentation candidate: <code>{version}</code>\n\n"
        f"**Repository / Pages destination when publishing: {link(repository, os.environ['GITHUB_REPOSITORY'])}**\n\n"
        f"{effect}\n\n"
        f"Requested source: {link(repository + '/tree/' + quote(source_ref, safe=''), source_ref)}\n\n"
        f"Built source commit: {link(repository + '/commit/' + info['source_sha'], info['source_sha'])}\n\n"
        f"Workflow revision: {link(repository + '/commit/' + info['builder_sha'], info['builder_sha'])}\n\n"
        f"Candidate artifact: {link(os.environ['ARTIFACT_URL'], 'Download packaged HTML and build.json')}\n\n"
        "Review the intended release and build results; manual hash comparison is not normally required. "
        "Inspect the packaged HTML if needed. "
        "The requested ref is a navigation link and may move; the built source commit above is fixed.\n\n"
        "Candidate artifact SHA-256 (identity, not a quality check): "
        f"<code>{html.escape(os.environ['DIGEST'])}</code>\n"
    )
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
        stream.write(summary)


def main():
    """Capture the checked-out source and installed build environment for publication."""
    import econml

    from docs_site import check_html

    check_html(Path("build/sphinx/html"))
    candidate = Path("build/docs-candidate")
    shutil.copytree("build/sphinx/html", candidate / "html", symlinks=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    info = {
        "source_sha": sha,
        "version": econml.__version__,
        "builder_sha": os.environ["GITHUB_WORKFLOW_SHA"],
        "python": sys.version,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "requirements": subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze", "--all"], text=True
        ).splitlines(),
    }
    (candidate / "build.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        stream.write(f"source_sha={sha}\nversion={econml.__version__}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--summary", action="store_true", help="Describe the already packaged candidate for approval")
    action.add_argument("--validate", action="store_true", help="Reject unsafe HTML before uploading any artifacts")
    args = parser.parse_args()
    if args.summary:
        write_summary()
    elif args.validate:
        from docs_site import check_html

        check_html(Path("build/sphinx/html"))
    else:
        main()
