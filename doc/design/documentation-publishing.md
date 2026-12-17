# Documentation publication architecture

This specification describes the current implementation unless a section is explicitly marked
**deferred**. For setup, releases, testing and recovery, use the
[maintainer guide](../maintainer/documentation-publishing.md).

## Goals and boundaries

- Publish a main-tracking prerelease and explicitly approved stable documentation.
- Preserve release HTML across changes in Python, dependencies, Sphinx and themes. Rebuilding
  historical source is not required.
- Preserve stable-root deep links and let archived pages discover new versions without being rewritten.
- Use GitHub-hosted storage and native Pages deployments, with no external versioning service.

The archive is not a promise of complete historical coverage or indefinite rebuildability.
The initial build recipe uses Python 3.12; changing that recipe affects subsequent builds, not
retained HTML. Published Pages output has a 1 GB assembly budget. Generated commits grow Git history;
release ZIP assets could provide a future backend, but expiring Actions artifacts are not durable storage.

## Components and ownership

| Component | Responsibility |
| --- | --- |
| [`publish-documentation.yml`](../../.github/workflows/publish-documentation.yml) | Define the publishing workflow: build documentation candidates, enforce approval gates, serialize publication, and coordinate archive persistence and deployment |
| [`docs-prerelease.yml`](../../.github/workflows/docs-prerelease.yml) | On a main push, call the publisher with explicit prerelease inputs and the event's exact source SHA |
| [`docs_candidate.py`](../../.github/workflows/docs_candidate.py) | Package built HTML and record source/environment provenance and Actions outputs |
| [`docs_site.py`](../../.github/workflows/docs_site.py) | Validate inputs and archive integrity; assemble the complete site and shared navigation |
| `docs-archive` branch | Store the complete assembled site and authoritative version inventory |
| [`docs_assets`](../../.github/workflows/docs_assets) | JavaScript and CSS for the version picker and prerelease/outdated-version notices, using `versions.json` to identify available versions and the stable release |

Pages is configured to deploy through GitHub Actions, not from a source branch.
The latest `docs-archive` commit stores the whole multi-version site in one directory tree:
stable root, named releases, prerelease and shared assets. Each publication updates that tree,
commits it back to `docs-archive`, and uploads the same complete tree as the Pages deployment
artifact. It does not assemble individual versions from historical commits. Deploying only one
version would replace the other versions on Pages.

## Archive and manifest contract

`versions.json` is generated and persisted with the site. Its schema is currently `1`:

- `stable`: the documentation version identifier (the `id` field of an entry in `versions`),
  such as `v0.17.1`, whose pages are copied to the site root. This is not a Git tag or commit SHA,
  and cannot be `prerelease`.
- `navigation_sha`: the full workflow Git commit SHA supplying the shared assets and HTML-hook
  injector. Before updating an existing archive, the workflow requires this revision to be an
  ancestor of (or equal to) the new publisher revision. Older or divergent publishers fail before
  assembly; source-release age does not matter.
- `root_files`: a JSON array of immediate file and directory names belonging to the stable-root
  copy, for example `["index.html", "_static", "_autosummary", "objects.inv"]`. It contains names
  only, not file contents or a nested tree; the actual files and directories live at the site root.
  Version directories and shared version-navigation files are tracked separately.
- `root_sha256`: one combined checksum of all files under those entries, traversing directories
  recursively. In sorted relative-path order, hash each UTF-8 path (using `/` separators), a NUL
  byte, and the binary SHA-256 digest of that file's contents; store the final SHA-256 as hexadecimal.
- `versions`: an explicit inventory of all published trees. Each entry contains `id`, `label`,
  `path`, and `sha256`, plus new-build provenance or bootstrap archive provenance.

The site root contains both the stable release's pages/assets and separately managed entries:
the version directories, `_versions/`, `versions.json` and `versions.html`. `root_files` identifies
only the stable release's content. During release promotion, the assembler removes those listed
entries before copying the new stable release, so obsolete files disappear without deleting
archived versions or shared navigation. The same list scopes `root_sha256`, allowing prerelease
and shared-navigation updates without changing the stable-root checksum. The `root_files` list
controls which stable-root entries are replaced during release promotion; it does not limit
deployment, which always publishes the whole assembled site.

Named release IDs have the form `vX.Y.Z`; the mutable development entry is `prerelease`.
Paths must match IDs. New-build provenance records the source SHA, publisher-workflow SHA,
interpreter, installed packages and build time. Bootstrap records the original HTML archive commit,
not an inferred source revision or a claim that the old environment was rebuilt.

For a newly built version, the entry's `build` object contains the candidate's `build.json`
unchanged, with these fields:

| Field | JSON type | Meaning |
| --- | --- | --- |
| `source_sha` | string | Full Git commit SHA of the documentation source checkout |
| `version` | string | `econml.__version__` from the installed source package |
| `builder_sha` | string | `GITHUB_WORKFLOW_SHA`, identifying the workflow revision used for the build |
| `python` | string | Full `sys.version` string from the build interpreter |
| `built_at` | string | UTC timestamp recorded when packaging the candidate, in ISO 8601 format |
| `requirements` | array of strings | Output lines from the build interpreter's `pip freeze --all` |

These fields describe the same build for releases and prereleases; a prerelease entry's `id`
is still `prerelease`, while `build.version` records the package's actual development version.
The installed-package list is a provenance record, not a guarantee of a reproducible environment.

For the bootstrap version, the entry instead has an `archive_commit` string containing the full
Git SHA of the original HTML snapshot checked out for migration. It has no `build` object, because
the migration does not rebuild that HTML or recover its original build environment.
In both cases, the entry's separate `sha256` field checks the stored documentation tree,
including the version-navigation markup added during assembly; it is not a Git commit SHA.

Archive validation checks tree hashes, the stable-root hash, navigation revision, duplicate IDs,
permitted paths and unexpected root entries. Assembly rejects symlinks, nested Git metadata, unsafe output/input
overlap and missing HTML/inventory files. A named release cannot be replaced with a different
build; retrying the identical candidate is allowed only while that release remains stable.
If another release has since been promoted, retrying an archived release fails rather than
silently rolling stable backward. Deliberate rollback uses the archive recovery procedure.

The existing `gh-pages` snapshot is accepted only when its HTML identifies itself as 0.16.0 and
bootstrap was explicitly enabled. Ordinary publication fails if the archive branch or manifest
is missing; it never silently resets the site to the legacy snapshot. Workflow bootstrap requires
a manual dispatch with `bootstrap: true` and the normal destination confirmation. This is a
first-migration operation, not archive recovery.
Bootstrap copies that prebuilt site to both the stable root and `v0.16.0/`, then calls
`add_navigation()` on each copy to insert the version-navigation markup and CSS/JavaScript
references before each HTML page's closing `</body>`. It does not rebuild Sphinx or modify the
original branch. Checksums are recorded after insertion; later publications preserve the named
release's modified HTML.

## Publication state transitions

Manual dispatches that request publication must supply `confirm_repository` matching
`github.repository` exactly. The build job validates it before checking out or building source.
Build-only runs, automatic pushes and non-dispatch reusable-workflow callers are unaffected.
Run/job titles and the candidate summary display the repository to make the destination visible.
This is an accidental-publication safeguard, not an authorization boundary.

The main-push wrapper passes `publish: true`, `publication: prerelease`, the push SHA, and enabled
LKG/doctests explicitly. The reusable publisher honors its inputs regardless of the caller's event:
`publish: false` always means build-only, including push callers. Build-only runs honor `ref` for
either mode and otherwise use the event SHA. A manual prerelease publication resolves `main`;
the push wrapper pins its event SHA and the publisher later checks freshness.

Build jobs have read-only repository access and do not retain checkout credentials. They create
HTML plus `build.json` in a candidate artifact. For release publication, a human required reviewer
approves the publisher job through the GitHub Actions `prod` environment protection gate.
The build job summary shows the requested tag/ref, built package version, publication effect,
and links to the resolved source commit, workflow revision and candidate artifact. Normally the
reviewer confirms that this is the intended release and reviews the build results; manually
comparing hashes or downloading HTML is not required for routine approval. The artifact digest
is supporting identity information, not evidence of release quality. Source and workflow commits
come from the packaged provenance, not a fresh resolution of the requested ref at approval time.
The requested-ref link may move, so the recorded source commit is authoritative.
Release publication accepts a full 40-character commit SHA or a tag, not a branch. Tags are
resolved before source checkout, peeling annotated tags to their target; checkout uses that fixed
SHA. A short name shared by a branch and tag is rejected unless explicitly written as
`refs/tags/...`. This prevents accidental release selection, not malicious or incorrect release
content; approving the intended candidate remains necessary. Build-only refs are unrestricted.
This requires configuring required reviewers in the repository's environment
settings; naming `prod` in the workflow does not itself enforce human approval.
After approval, the publisher downloads by immutable artifact ID rather than resolving the
source tag again. Upload names include the run attempt so retries do not collide.

The candidate helper is checked out separately at the workflow revision, so historical source
does not need to contain current publication tooling. It runs from the documentation source
checkout using the build interpreter, recording that checkout's Git SHA and installed environment.
It validates HTML before the first upload and again when packaging the candidate. Artifact uploads
follow symlinks and omit broken ones, so downloaded-artifact validation alone cannot enforce the
no-symlinks contract. This is artifact hygiene, not a sandbox for malicious documentation source:
the source build already executes Python code with the build job's permissions.

The publisher checks out workflow code separately from candidate code:

1. A prerelease publisher checks its source SHA against current `main`, skipping superseded builds.
2. Read and validate the latest archive, or explicitly bootstrap the known snapshot.
3. Replace prerelease, or add an immutable release and promote a copy to the stable root.
4. Generate the manifest and shared UI, validate the result and enforce the site-size budget.
5. Commit and push the exact assembled site, then package and deploy it.

Persistence precedes deployment. A failed deployment can leave archive state ahead of the live
site; rerunning the publisher with the same candidate is supported subject to the stable-release
retry and navigation-revision guards. Raw HTML/candidate uploads include hidden files explicitly.
Both build-only and complete-site Pages artifacts contain an `artifact.tar` created directly from
the HTML tree, preserving dotfiles at every depth. The convenience Pages upload action excludes
dotfiles and would make the deployment differ from its own persisted checksums, so it is not used.
The HTML build places Sphinx's doctree cache in `build/sphinx/doctrees`, outside the uploaded
`build/sphinx/html` tree, so preserving documentation dotfiles does not publish build-cache pickles.

## Serialization and authorization

Both publication modes use the publisher job's repository-scoped GitHub Actions concurrency group:

```yaml
concurrency:
  group: github-pages
  queue: max
  cancel-in-progress: false
```

The critical section covers archive checkout through Pages deployment. Builds can overlap, but
publishers using the same group cannot. Reading the archive inside that section avoids assembling
from a snapshot taken before an earlier publisher persisted its changes.

This is not a Git branch lock: manual writers and workflows outside the group are not serialized.
Normal, non-force pushes reject conflicting external branch updates rather than overwriting them.
Concurrency does not guarantee source-commit ordering, hence the independent prerelease freshness check.
It also does not order workflow revisions. Under the same lock, the publisher checks the archive's
`navigation_sha` against its own Git ancestry. A delayed older release cannot replace newer shared
assets or emit hooks from divergent tooling. If this check fails before a release has been persisted,
dispatch a new run from current `main`, retaining the intended release source; rerunning the old
workflow does not update its code. After persistence, rebuilding changes candidate provenance and
correctly fails release immutability checks. Retry only the original publisher with its original
candidate while the guards permit it, or publish prerelease from current `main` to deploy the
latest archive without rebuilding archived releases or changing the stable selection.
This conservatively orders entire workflow commits even when their UI files happen to be identical.
The ancestry check is workflow-side; local assembly can deliberately preview another navigation revision.

`queue: max` retains up to 100 pending publishers instead of replacing the single pending job.
This prevents a slower older build from displacing the current-main publisher, and protects
waiting releases from routine publications. The running job is not canceled; arrivals beyond
the queue limit are canceled and require a retry.
See [GitHub's concurrency documentation](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency).

Prereleases use `docs-prerelease`; stable promotion uses reviewer-protected `prod`.
Only the publisher receives contents/Pages write and OIDC permissions. These gates are operational
safeguards, not directory-level isolation or protection from malicious privileged workflow writers:
any authorized Pages deployment replaces the entire site.

## Archived HTML and shared frontend contract

Navigation is added by post-processing HTML, not by modifying Sphinx templates. For every new
release or prerelease candidate, `docs_site.py` calls `add_navigation()` on a copy of the built
HTML, visiting each page and inserting markup before its closing `</body>`. Release promotion
also prepares the stable-root copy this way, using relative asset URLs appropriate to that location.
Bootstrap uses the same function for the prebuilt HTML described above.

The inserted hook is bounded by `econml-versions:start` and `econml-versions:end` comments:

- `aside#econml-docs-versions` with `data-version` identifying the page's release or prerelease.
- A `strong` current-version label, including the source abbreviation for prerelease.
- A static all-versions link, associated label/select, and a `role="status"` element.
- Relative references to site-wide `_versions/versions.css` and deferred `versions.js`.

The hook is retained in named archives; shared assets must support previously emitted hooks.
Changing it only for new builds does not migrate old pages. Shared JavaScript adds notices and
restructures the hook in memory, without changing archived bytes.

The UI is custom, not the Read the Docs service widget. With the RTD theme 2.x sidebar present,
the script moves the panel into it and uses native `details`/`summary` for keyboard-accessible
disclosure. CSS reserves footer space, overrides theme-specific visibility/colors, and hides
navigation when printing. Without a recognized sidebar the hook remains inline; the static
all-versions link remains available when scripting or manifest loading fails.
The shared script adds a native **Go** button alongside the selector, including on archived HTML.
Selection alone never navigates; keyboard users can explore options before explicitly activating Go.

The shared asset URL determines the site base, independent of page depth and production/fork
hosting prefixes. Navigation removes a named-version mount prefix when present; stable-root pages
have no such prefix. It resolves the remaining path under the target version, preserving queries
and anchors. A leading `./` prevents colon-containing filenames from becoming URL schemes.

Ordinary picker/banner navigation probes the target with HEAD. Only 404 falls back to the version
home; other failures keep the page open and show a retry message. When the target page exists,
navigation preserves the current URL's query string and anchor fragment unchanged. The browser
scrolls to that anchor if it exists; the script does not inspect the target HTML to verify it or
find a replacement for a renamed or missing anchor. Renamed pages are not mapped to new paths.
The 404 fallback goes to the version home without the original query or fragment.
The picker restores its current selection and enabled state after either outcome, so browser
Back/forward-cache restoration does not retain a disabled control.
Modified banner clicks retain native browser behavior using
the corresponding-page href directly, without the probe/fallback.
The stable-link href is refreshed on fragment and history navigation so new-tab gestures use
the reader's current anchor, just as ordinary clicks do.

Manifest entries are validated before controls are exposed, and labels are inserted as text,
not HTML. Prerelease notices do not depend on loading the manifest; outdated-release notices do.

## Evidence and compatibility checks

- [Archive tests](../../.github/workflows/tests/test_docs_site.py) exercise lifecycle, immutability,
  checksums, paths, navigation injection, retries and size limits.
- [Workflow tests](../../.github/workflows/tests/test_publish_documentation.py) check permissions,
  candidate handling, serialization, prerequisites and executed request/freshness guards.
- [Frontend tests](../../.github/workflows/tests/versions.test.cjs) exercise manifest handling,
  URL/navigation behavior, notices and fallback behavior with a simplified DOM.

The DOM tests do not establish browser layout or accessibility. Shared UI changes need browser
checks against representative retained HTML, including keyboard, mobile, scrolling and printing.
Keep short implementation comments for local non-obvious decisions; use this spec for cross-file
contracts and rationale.

## Deferred extension: release withdrawal

No withdrawal fields or operation are currently interpreted. The intended behavior is **unlist and
mark withdrawn**, not delete. Manual manifest edits are not a supported withdrawal mechanism.

The extension should satisfy these requirements:

- Keep release HTML, URLs, build provenance and checksums intact. Add a withdrawal record with a
  nonempty reason and an existing, non-withdrawn replacement to the authoritative manifest entry.
- Omit withdrawn versions from the picker and normal versions page, but retain them in the public
  manifest. Unlisted does not mean private.
- Display a shared-script warning on direct visits, rendering the reason as text and linking to
  the corresponding replacement page with the existing fallback rules. Navigation must still work
  when the current release is absent from the selectable list. Without JavaScript, the new warning
  would not appear.
- Withdrawing stable requires an explicit replacement-stable selection in the same approved operation,
  using archived HTML without rebuilding it.
- Provide a `prod`-approved metadata-only publication with fixed withdrawal inputs. After admission
  to the shared concurrency group, read the latest archive, apply only the requested change, and
  persist/deploy the complete result. Resolve pending-job replacement before enabling this operation.
- Ordinary publications preserve withdrawals and cannot silently reactivate or promote them.
  Identical retries are harmless; unknown versions, withdrawn/self replacements and conflicting
  requests fail explicitly.

Keep one manifest on `docs-archive`, without a second exceptions file. Automatic PyPI-yank detection,
unpublishing and a general policy language are outside the initial extension.
Tests must cover prerelease publication before and after withdrawal, unchanged archived bytes,
unlisted-page navigation/notices, stable replacement, invalid inputs and retries.
