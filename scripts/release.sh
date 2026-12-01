#!/usr/bin/env bash
# Bump the workspace version in Cargo.toml, commit, and tag the release.
#
# Tag format: vX.Y.Z (e.g. v0.2.2). The tag must match the version field in
# the root Cargo.toml [package] section:
#   - `pickbrain --version` prints CARGO_PKG_VERSION, and `brew audit --strict`
#     fails on `Pickbrain#{version}` mismatches with a Homebrew formula.
#   - .github/workflows/build.yml versions the release tarballs as
#     pickbrain-<version>-<arch>.tar.gz from ${GITHUB_REF_NAME#v}, which is
#     exactly how the Homebrew formula wants the asset named.
# Only the root package version is bumped: tools/* and crates/* are internal
# crates with their own versions, and Cargo.lock is gitignored, so nothing else
# needs to move.
#
# usage: scripts/release.sh [major|minor|patch|X.Y.Z]     (default: patch)
#        scripts/release.sh --dry-run [kind]
set -euo pipefail

cd "$(dirname "$0")/.."

dry_run=false
case "${1:-}" in
    --dry-run) dry_run=true; shift ;;
esac

kind="${1:-patch}"
case "$kind" in
    major|minor|patch) ;;
    [0-9]*.[0-9]*.[0-9]*) kind="$kind" ;;
    *) echo "usage: $0 [major|minor|patch|X.Y.Z]" >&2; exit 1 ;;
esac

# A dirty tree means a compiled binary from an unbumped source tree would still
# be what the workflow builds after this lands.
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "Uncommitted changes; commit or stash first." >&2
    exit 1
fi
branch=$(git rev-parse --abbrev-ref HEAD)

current=$(awk '/^\[package\]/{p=1;next} p && /^version = /{gsub("version = \"|\"", "");print;exit}' Cargo.toml)
if [[ -z "$current" ]]; then
    echo "Cannot find the [package] version in Cargo.toml." >&2
    exit 1
fi

if [[ "$kind" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    next="$kind"
else
    IFS=. read -r ma mi pa <<< "$current"
    case "$kind" in
        major) next="$((ma + 1)).0.0" ;;
        minor) next="$ma.$((mi + 1)).0" ;;
        patch) next="$ma.$mi.$((pa + 1))" ;;
    esac
fi
tag="v$next"
if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
    echo "Tag $tag already exists." >&2
    exit 1
fi

pkg_line=$(awk '/^\[package\]/{p=1;next} p && /^version = /{print NR;exit}' Cargo.toml)
echo "witchcraft $current -> $next ($tag, on $branch)"

if $dry_run; then
    echo "dry run; nothing changed"
    exit 0
fi

sed -i.bak "${pkg_line}s/version = \"[^\"]*\"/version = \"$next\"/" Cargo.toml
rm -f Cargo.toml.bak

# Sanity-check the edit before tagging: the binary's --version output and the
# tarball names both come from this value.
new_version=$(awk '/^\[package\]/{p=1;next} p && /^version = /{gsub("version = \"|\"", "");print;exit}' Cargo.toml)
[[ "$new_version" == "$next" ]] || { echo "Cargo.toml edit failed" >&2; git checkout -- Cargo.toml; exit 1; }

git commit -m "Release $tag" -- Cargo.toml
git tag -a "$tag" -m "pickbrain $next"

echo "Created $tag. The build workflow will attach pickbrain-$next-*.tar.gz and"
echo ".sha256 files to the GitHub release; reference those in the tap formula:"
echo "  url \"https://github.com/dropbox/witchcraft/releases/download/$tag/pickbrain-$next-macos-arm64.tar.gz\""
echo
echo now run: git push origin "$branch" "$tag"

