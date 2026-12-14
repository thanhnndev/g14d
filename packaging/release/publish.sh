#!/usr/bin/env bash
# Publish a GitHub release from this machine (tag, build, upload with `gh`). The bundle does not link XRT: the NPU is
# driven through the in-kernel amdxdna driver, so any x86_64 Linux machine with Rust can build it.
# Usage: packaging/release/publish.sh   (tags v<Cargo.toml version> on HEAD, pushes the tag, uploads the bundle)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
[ -z "$(git status --porcelain)" ] || { echo "working tree not clean"; exit 1; }
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
TAG=v$VERSION
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null && { echo "tag $TAG exists: bump the version first"; exit 1; }
cargo test --locked --release
packaging/release/build-bundle.sh
git tag -a "$TAG" -m "g14d $VERSION"
git push origin "$TAG"
gh release create "$TAG" --generate-notes \
  dist/g14d-x86_64-linux.tar.gz dist/g14d-x86_64-linux.tar.gz.sha256 install.sh
