#!/usr/bin/env bash
# Build the release bundle: dist/g14d-x86_64-linux.tar.gz (+ .sha256), the same layout install.sh installs from.
# Usage: packaging/release/build-bundle.sh [--no-build]   (CI and `install.sh --build` both use it)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
[ "${1:-}" = "--no-build" ] || cargo build --release --locked
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
NAME=g14d-x86_64-linux
OUT=dist/$NAME
rm -rf "$OUT" "dist/$NAME.tar.gz" "dist/$NAME.tar.gz.sha256"
mkdir -p "$OUT"/{bin,lib/ladspa,share/systemd/user,share/applications,share/icons/hicolor/scalable/apps,share/noctalia/plugins,share/g14d/umbriel}
for b in g14d g14 g14d-gui g14d-tray g14d-shell g14d-mic-setup g14d-camera; do install -m755 "target/release/$b" "$OUT/bin/$b"; done
install -m644 target/release/libg14d_dsp.so target/release/libg14d_mic.so "$OUT/lib/ladspa/"
install -m644 packaging/systemd/g14d.service packaging/systemd/g14d-tray.service "$OUT/share/systemd/user/"
install -m644 packaging/desktop/dev.thanhnn.g14d.desktop "$OUT/share/applications/"
install -m644 packaging/icons/dev.thanhnn.g14d.svg "$OUT/share/icons/hicolor/scalable/apps/"
cp -r packaging/noctalia/g14d "$OUT/share/noctalia/plugins/g14d"
install -m644 packaging/umbriel/g14d.toml "$OUT/share/g14d/umbriel/"
install -m755 install.sh "$OUT/install.sh"
install -m644 LICENSE README.md "$OUT/"
echo "$VERSION" > "$OUT/VERSION"
tar -C dist -czf "dist/$NAME.tar.gz" "$NAME"
(cd dist && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
echo "dist/$NAME.tar.gz ($VERSION, $(du -h "dist/$NAME.tar.gz" | cut -f1))"
