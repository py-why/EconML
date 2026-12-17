# Maintaining documentation publication

This repository-side guide covers operating the documentation publisher.
For local builds and a site overview, see the [README](../../README.md#generating-the-documentation).
For implementation contracts, design rationale and the deferred withdrawal specification, see the
[architecture spec](../design/documentation-publishing.md). The entry point is
[`publish-documentation.yml`](../../.github/workflows/publish-documentation.yml).

## One-time repository setup

Before enabling automatic publication, configure these settings **in the target repository**:

- Set **Settings > Pages > Source** to **GitHub Actions**.
- Protect `main` with PR reviews and required checks; require owner review of publication code.
- Create the **`docs-prerelease` environment**, with **Selected branches and tags** allowing the
  `main` branch only, and no required deployment reviewers.
- Retain required reviewers on **`prod`** for release promotion. Restrict its deployment branches to
  trusted workflow branches, normally `main`.
- Permit the publishing workflow to write repository contents and Pages. Ordinary builds explicitly
  use a read-only token; only the separate publisher can write the archive and deploy.

Environment names do not enforce approvals by themselves: GitHub auto-creates missing environments
without protection rules. Configure them before the workflow reaches `main`. Forks have independent
settings, environments and tokens; upstream configuration is not inherited.

After merging, initialize the archive once by manually dispatching `publish-documentation.yml`
from `main` with `publish: true`, `publication: prerelease`, `bootstrap: true`, and
`confirm_repository: py-why/EconML` (substitute the fork name when testing). Leave `ref` empty.
The first automatic push publication will fail if this initialization has not happened yet.
After successful initialization, leave `bootstrap` false. A missing archive thereafter is a
recovery error: restore the complete `docs-archive` history/tree, not the old 0.16.0 snapshot.

## Durable HTML archives and changing build environments

The workflow stores the complete assembled site in a generated **`docs-archive` branch** in the
same repository. That branch is storage, not the configured Pages publishing source. Ordinary code
and PR checkouts do not fetch it. The explicit initial publication bootstraps the existing `gh-pages` HTML,
checks that it identifies itself as **0.16.0**, and preserves it as both the stable root and
`v0.16.0/`. An unknown snapshot fails explicitly instead of being assigned a guessed version.
The existing `gh-pages` branch remains unchanged.

Each later release is built once. Later Python/dependency/Sphinx changes do not rebuild old HTML.
A named release cannot be overwritten with a different build. An identical release candidate may
be retried only while that release is still stable; otherwise it fails rather than reverting a
later promotion. Use the rollback procedure for an intentional stable rollback.
Do not edit archived HTML or bypass integrity errors to republish a release.

Only the selected release and current prerelease need usable build environments. For this initial
implementation, new builds still use Python 3.12 and the workflow's Sphinx/dependency installation
recipe. Update that recipe as supported environments change, or build a maintained release branch
with its compatible publisher workflow. There is deliberately no promise to rebuild every old tag.
Changing the publisher does not require migrating existing HTML.

Monitor archive growth and the 1 GB assembled-site budget. Actions artifacts expire; preserve
the archive branch and its history for recovery.

## Automatic prerelease publication

Every push to `main` builds that event's exact commit, runs doctests, then publishes through
`docs-prerelease` without a second approval. Superseded main builds are skipped visibly. Prerelease
updates replace only the stored prerelease tree and shared navigation, not archived releases or the
stable-root selection.
The small `docs-prerelease.yml` wrapper supplies these publication inputs explicitly; reusable
build-only calls remain build-only even when their caller was triggered by a push.

The assembler maintains an explicit entry for each published version in `versions.json`, validates
every listed tree, and generates the static versions page. The archive commit is recorded in the run
summary before its site is deployed.

## Promoting a release

Dispatch with **`publication: release`**, **`publish: true`**, and an explicit
release tag or full 40-character commit SHA in **`ref`**, not a branch. Tags (including annotated
tags) are resolved to a fixed source SHA before building. If a branch and tag share the same name,
use `refs/tags/TAG` explicitly. The build records the package's three-part final version.
For manual publication, set **`confirm_repository`** to the exact destination owner/repository
(for upstream, `py-why/EconML`). It is blank by default; a missing or mismatched confirmation
fails before the documentation build. Build-only and automatic main runs do not need confirmation.
The run title, publisher job name and candidate summary also display the destination repository.
Before approving `prod`, use the build job summary to confirm the requested release, built package
version and intent to make it stable, then review the build results. The summary links to the
resolved source commit, workflow revision and packaged candidate for investigation when needed.
Manual hash comparisons and downloading HTML are not routine requirements; the artifact digest
records identity, not release suitability. The requested tag/ref link can move, while the recorded
source commit identifies what was actually built.
The publisher consumes the already-built artifact by its immutable artifact ID; it does not resolve
the tag again after approval. Release publication adds the named tree and promotes a copy to the root.
Development, release-candidate, local and post-release version strings are not stable promotions.

If deployment fails, rerun the failed job with the same candidate. Because persistence precedes
deployment, the archive can contain an update that is not yet live. If another release has since
become stable, the old retry is rejected: publish current state rather than re-promoting that release.
Rerun only the failed publisher job, not the build: a new build changes provenance such as
`built_at` and is not an identical candidate, even from the same source commit. If the original
candidate is unavailable or its publisher is blocked by the navigation-revision guard, dispatch
a prerelease publication from current `main` to validate and deploy the latest archive. This
preserves archived releases and the stable selection while refreshing prerelease and shared UI.

## Overlapping publications and permissions

The configuration queues up to 100 pending publishers without replacing waiting jobs or canceling
the running publisher. Arrivals beyond that limit are canceled and must be retried. Check the
run's candidate information before approving a retried release publication again. Superseded
prerelease builds are skipped automatically.
If another publication has already installed shared navigation from a newer or divergent workflow
revision, an older publisher fails rather than reverting those assets. If the release has not
yet been persisted in `docs-archive`, dispatch a new run from current `main` with the same intended
release `ref`; retrying the old workflow cannot refresh its code. If it has already been persisted,
do not rebuild it: use the original-candidate retry or prerelease recovery described above.
Maintained publishing branches must include the archived navigation revision in their Git ancestry.

Do not edit `docs-archive` while publication is running. If an external branch update causes a
push rejection, investigate the competing change rather than force-pushing. See the
[serialization design](../design/documentation-publishing.md#serialization-and-authorization)
for the concurrency mechanism and its queue limitations.

**Environments are not directory-level isolation.** Pages replaces the entire site each time.
Archive checks and promotion rules protect against mistakes in reviewed workflows, not a malicious
actor with enough repository/workflow write access to bypass them. Stronger stable/prerelease
isolation would require a separately controlled destination.

## Reviewing navigation changes

Perform these checks during PR review when shared navigation assets or the Sphinx theme change,
not for every documentation publication. There is no automatic staging deployment or per-PR
preview. Serve a complete assembled multi-version site locally, or use your own fork's Pages
site as an isolated test destination following [fork testing](#build-only-and-fork-testing).
A build-only artifact does not include archive assembly, so it is insufficient on its own for
testing navigation across retained releases. Production `prerelease/` is not a staging area for
these changes: the shared CSS/JavaScript affects stable and archived pages too.

Check representative retained releases as well as prerelease. Verify sidebar keyboard use, mobile
navigation, scrolling, colors, printing, version notices, corresponding-page links, and missing-page
fallback. Also check that the all-versions link remains usable when the manifest cannot load.
Select a version and activate **Go**; moving through the options alone must not navigate. After
following an in-page anchor, check that opening the stable link in a new tab retains that anchor.
The automated JavaScript tests do not replace browser layout/accessibility checks.

Before changing shared assets or themes, read the
[archived HTML and frontend contract](../design/documentation-publishing.md#archived-html-and-shared-frontend-contract).

## Build-only and fork testing

### Local multi-version preview

You do not need to rebuild historical releases. Assemble their preserved HTML with one candidate
using `docs_site.py`; it reads both inputs without changing them or publishing anything.
Start with a successful build-only workflow run containing the documentation source you want to
preview. Download its `docs-candidate-<attempt>` artifact, not the single-version Pages artifact.
Run the following from the source checkout containing the tooling/assets you want to review.
It requires Git, authenticated `gh`, and a Python environment with `packaging` installed.
This PowerShell example uses the repository's `.venv`; substitute your interpreter path if needed.

Replace `RUN-ID` and `ATTEMPT` with that run's values. Use fresh input/output directories;
the assembler intentionally refuses an existing output directory.

```powershell
git clone --depth 1 --single-branch --branch docs-archive https://github.com/py-why/EconML.git build\docs-preview-archive
gh run download RUN-ID --repo py-why/EconML --name docs-candidate-ATTEMPT --dir build\docs-preview-candidate
$sourceSha = (Get-Content build\docs-preview-candidate\build.json -Raw | ConvertFrom-Json).source_sha
$navigationSha = git rev-parse HEAD
$archiveCommit = git -C build\docs-preview-archive rev-parse HEAD
.\.venv\Scripts\python.exe .github\workflows\docs_site.py --archive build\docs-preview-archive --candidate build\docs-preview-candidate --output build\docs-preview --mode prerelease --expected-sha $sourceSha --navigation-sha $navigationSha --bootstrap-commit $archiveCommit
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory build\docs-preview
```

Open `http://127.0.0.1:8765/` and use the version picker to inspect retained releases and the new
prerelease. Stop the server with Ctrl+C. The local preview does not require the candidate to be
current `main`; that freshness check belongs to the publishing workflow.
For a fork's build/archive, change both repository URLs/arguments to that fork. Before upstream's
first archive publication, clone `gh-pages` instead of `docs-archive`; the assembler will perform
the initial 0.16.0 bootstrap locally only if you add `--bootstrap`. This preview exercises assembly
and browser behavior, not GitHub environment approvals or Pages deployment.

### Workflow and fork testing

For a build-only run, set **`publish: false`** and optionally `ref`. This runs publisher regression
checks, builds HTML, runs the selected doctests, uploads `docs-<attempt>` and an immutable
`docs-candidate-<attempt>`, and tests Pages packaging as `docs-build-pages-<attempt>`. Artifact names
include the run attempt so retries cannot collide with earlier uploads; a failed-publisher retry
still consumes the original candidate ID. Build-only runs do not read or write the archive or
require Pages configuration. Reusable PR/nightly CI uses this mode.
Build-only `ref` selection is independent of `publication`; choosing `prerelease` does not replace
your requested feature-branch source with `main`.

For an end-to-end fork test, configure that fork's Pages and environments first, then dispatch the
workflow from the feature branch. Its `prod` environment must allow that branch. For example:

```sh
gh workflow run publish-documentation.yml --repo YOUR-ACCOUNT/EconML --ref docs-pages-test \
  -f publish=true -f publication=release -f ref=RELEASE-COMMIT-SHA \
  -f confirm_repository=YOUR-ACCOUNT/EconML
```

The confirmation must name your fork, not upstream. Choosing a branch does not change the
destination repository, and the fork's `prod` environment is separate from upstream's `prod`.

The fork also needs the real initial documentation snapshot. A placeholder `gh-pages` containing
only an `index.html` is deliberately rejected. In a fresh test fork, seed the missing `gh-pages`
branch from upstream's preserved snapshot:

```sh
git fetch https://github.com/py-why/EconML.git gh-pages
git push https://github.com/YOUR-ACCOUNT/EconML.git FETCH_HEAD:refs/heads/gh-pages
```

For the first test publication only, add `-f bootstrap=true` to the dispatch above. Do not overwrite
an existing fork snapshot blindly, and do not use bootstrap to replace a lost multi-version archive.
Previously generated experimental archives without `navigation_sha` predate this contract; restore
a current complete archive or use a fresh test destination instead of guessing that provenance.

The dispatchable workflow must already exist on the fork's default branch, but the updated version
can run from the selected branch without merging it. A manual **`publication: prerelease`** test
always builds current `main` and rejects a `ref` override; allow the workflow branch in the fork's
`docs-prerelease` environment for that test. No production settings need changing. Remove temporary
deployment-branch exceptions after testing.

### Restoring a fork after experiments

The fork's documentation archive and deployed Pages site are separate state. To discard test
versions, first stop or finish outstanding fork publishers and save the current fork archive
commit if you may want it later. Copy the complete tree from a chosen upstream `docs-archive`
commit into the fork's `docs-archive` as a new commit, removing test-only entries rather than
merging the trees. This preserves fork history while restoring upstream's retained versions,
stable selection and inventory. Use upstream's real archive once available; before migration,
only its legacy `gh-pages` bootstrap snapshot exists.

Updating that branch alone does not update Pages. A subsequent fork prerelease publication
validates the restored archive and deploys it, but replaces prerelease with the fork's current
`main` build and installs the selected workflow's shared assets. For the same source and navigation
code as upstream, synchronize those fork branches too; the rebuilt provenance can still differ.
For an exact copy of upstream's site bytes, deploy the restored tree directly using a fork-only
Actions workflow, without running candidate assembly. Package the complete tree into `artifact.tar`,
upload it with `actions/upload-artifact`, and deploy it with `actions/deploy-pages`, as the publisher
does. Do not use `upload-pages-artifact` for exact copies: it strips dotfiles. The current publishing
workflow has no archive-only deployment mode. Do not copy experimental fork state back to upstream.

## Rollback

To undo the migration entirely, restore **Deploy from a branch**, `gh-pages`, `/(root)`.
For a later stable-site rollback, restore a known-good `docs-archive` tree as a new archive commit
(do not force-push away archive history), then run a prerelease publication to validate and deploy
that stable tree with the current main preview. If main itself is faulty, revert it through the
normal review process first. Find a recovery snapshot in `docs-archive` history using commit
messages, dates, and the snapshot's `versions.json` and HTML. No separate list of commit IDs
is required. When available, a successful deployment's workflow summary records the archive
commit as a convenient cross-reference; archive contents alone do not prove deployment succeeded,
because the archive push precedes Pages deployment.

## Withdrawing a release (not implemented)

The initial publisher lists every archived release. It does not interpret withdrawal metadata or
offer a withdrawal operation. Withdrawal support is deliberately deferred; do not treat manual
manifest edits as a supported substitute.

The planned policy is to preserve URLs and HTML, omit withdrawn releases from normal navigation,
and display a reason and replacement on direct visits. Implementation requirements are in the
[deferred withdrawal spec](../design/documentation-publishing.md#deferred-extension-release-withdrawal).
