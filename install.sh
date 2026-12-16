#!/usr/bin/env bash
# g14d installer: user level, no root. Installs into ~/.local (or --prefix), then runs `g14 setup`, which starts the
# daemon and makes "G14 Speakers" the default sink without a jump in loudness.
#
#   From a release (downloads the latest bundle from GitHub and checks its sha256):
#     curl -fsSLO https://github.com/thanhnndev/g14d/releases/latest/download/install.sh && bash install.sh
#   From an unpacked release bundle:   ./install.sh
#   From a git checkout (needs cargo):  ./install.sh --build
#   Remove everything again:            bash install.sh --uninstall   (or ~/.local/share/g14d/install.sh --uninstall)
#
# Options: --prefix DIR (default ~/.local), --no-setup (copy files only), --tray / --no-tray, --force (speaker
# processing on another model than the GA403WM). Arch/CachyOS users can install the package instead (packaging/arch).
set -euo pipefail

REPO=thanhnndev/g14d
ASSET=g14d-x86_64-linux.tar.gz
# G14D_RELEASE_URL: another place to download the bundle from (a mirror, or file:// for tests).
BASE=${G14D_RELEASE_URL:-https://github.com/$REPO/releases/latest/download}
PREFIX=$HOME/.local
BUILD=0 SETUP=1 UNINSTALL=0
SETUP_ARGS=()
while [ $# -gt 0 ]; do
  case $1 in
    --prefix) PREFIX=$2; shift ;;
    --build) BUILD=1 ;;
    --no-setup) SETUP=0 ;;
    --uninstall) UNINSTALL=1 ;;
    --tray|--no-tray|--force) SETUP_ARGS+=("$1") ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

CONFIG_HOME=${XDG_CONFIG_HOME:-$HOME/.config}
DATA_HOME=${XDG_DATA_HOME:-$HOME/.local/share}
STATE_HOME=${XDG_STATE_HOME:-$HOME/.local/state}
MANIFEST=$STATE_HOME/g14d/installed-files
say() { printf '==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -ne 0 ] || die "run as your user, not root: g14d is a per-user service"

uninstall() {
  [ -f "$MANIFEST" ] || die "nothing to remove: $MANIFEST not found"
  local g14
  g14=$(grep -m1 '/bin/g14$' "$MANIFEST" || true)
  if [ -n "$g14" ] && [ -x "$g14" ]; then "$g14" setup --undo || true; fi
  say "removing $(wc -l < "$MANIFEST") installed files"
  tac "$MANIFEST" | while read -r f; do
    if [ -d "$f" ] && [ ! -L "$f" ]; then rmdir "$f" 2>/dev/null || true; else rm -f "$f"; fi
  done
  rm -f "$MANIFEST"
  rmdir "$DATA_HOME/noctalia/plugins/g14d/translations" "$DATA_HOME/noctalia/plugins/g14d" \
    "$DATA_HOME/g14d/umbriel" 2>/dev/null || true
  systemctl --user daemon-reload 2>/dev/null || true
  say "removed. Your settings stay in $CONFIG_HOME/g14d and $STATE_HOME/g14d; delete them by hand if you want."
}

if [ "$UNINSTALL" = 1 ]; then uninstall; exit 0; fi

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ "$BUILD" = 1 ]; then
  [ -f "$HERE/Cargo.toml" ] || die "--build needs a git checkout of g14d"
  command -v cargo >/dev/null || die "--build needs cargo (pacman -S rust)"
  say "building (cargo build --release)"
  "$HERE/packaging/release/build-bundle.sh"
  exec "$HERE/dist/g14d-x86_64-linux/install.sh" --prefix "$PREFIX" $([ "$SETUP" = 1 ] || echo --no-setup) "${SETUP_ARGS[@]}"
fi
if [ ! -x "$HERE/bin/g14d" ]; then
  # Standalone script: fetch the latest release bundle, check it, and run the installer inside it.
  command -v curl >/dev/null || die "curl is needed to download the release"
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  say "downloading the latest release of $REPO"
  curl -fsSL -o "$TMP/$ASSET" "$BASE/$ASSET"
  curl -fsSL -o "$TMP/$ASSET.sha256" "$BASE/$ASSET.sha256"
  (cd "$TMP" && sha256sum -c --quiet "$ASSET.sha256") || die "checksum mismatch, not installing"
  tar -C "$TMP" -xzf "$TMP/$ASSET"
  "$TMP/g14d-x86_64-linux/install.sh" --prefix "$PREFIX" $([ "$SETUP" = 1 ] || echo --no-setup) "${SETUP_ARGS[@]}"
  exit $?
fi

# Installing from a bundle ($HERE/bin, $HERE/lib, $HERE/share).
[ -e /dev/accel/accel0 ] || echo "note: no NPU (/dev/accel/accel0, amdxdna driver); G14 Mic will run on the CPU"
for cmd in pipewire wpctl pactl systemctl; do
  command -v $cmd >/dev/null || die "$cmd not found: install pipewire, wireplumber and pipewire-pulse first"
done
command -v asusctl >/dev/null || echo "note: asusctl/asusd not found; the settings window needs asusd for ASUS controls"
VERSION=$(cat "$HERE/VERSION" 2>/dev/null || echo "?")
say "installing g14d $VERSION into $PREFIX"
mkdir -p "$(dirname "$MANIFEST")"
NEW_MANIFEST=$(mktemp)
put() { # put SRC DEST MODE: install a file and record it
  install -Dm"$3" "$1" "$2"
  echo "$2" >> "$NEW_MANIFEST"
}
for b in "$HERE"/bin/*; do put "$b" "$PREFIX/bin/$(basename "$b")" 755; done
put "$HERE/lib/ladspa/libg14d_dsp.so" "$PREFIX/lib/ladspa/libg14d_dsp.so" 644
put "$HERE/lib/ladspa/libg14d_mic.so" "$PREFIX/lib/ladspa/libg14d_mic.so" 644

UNIT_DIR=$CONFIG_HOME/systemd/user
for u in g14d g14d-tray; do
  put "$HERE/share/systemd/user/$u.service" "$UNIT_DIR/$u.service" 644
  sed -i "s|^ExecStart=/usr/bin/|ExecStart=$PREFIX/bin/|" "$UNIT_DIR/$u.service"
done
put "$HERE/share/applications/dev.thanhnn.g14d.desktop" "$DATA_HOME/applications/dev.thanhnn.g14d.desktop" 644
sed -i "s|^Exec=/usr/bin/|Exec=$PREFIX/bin/|" "$DATA_HOME/applications/dev.thanhnn.g14d.desktop"
put "$HERE/share/icons/hicolor/scalable/apps/dev.thanhnn.g14d.svg" "$DATA_HOME/icons/hicolor/scalable/apps/dev.thanhnn.g14d.svg" 644

PLUGIN=$DATA_HOME/noctalia/plugins/g14d
if [ -L "$PLUGIN" ]; then
  echo "note: $PLUGIN is a symlink (a development checkout); left as it is"
else
  (cd "$HERE/share/noctalia/plugins/g14d" && find . -type f) | while read -r f; do
    put "$HERE/share/noctalia/plugins/g14d/$f" "$PLUGIN/${f#./}" 644
  done
  # Noctalia may not have ~/.local/bin on its PATH: point the plugin at the installed binaries.
  sed -i "s|default = \"g14d-shell\"|default = \"$PREFIX/bin/g14d-shell\"|; s|default = \"g14d-gui\"|default = \"$PREFIX/bin/g14d-gui\"|" "$PLUGIN/plugin.toml"
fi
put "$HERE/share/g14d/umbriel/g14d.toml" "$DATA_HOME/g14d/umbriel/g14d.toml" 644
put "$HERE/install.sh" "$DATA_HOME/g14d/install.sh" 755

# Files of a previous install that this version no longer has.
if [ -f "$MANIFEST" ]; then
  grep -vxFf "$NEW_MANIFEST" "$MANIFEST" | while read -r f; do rm -f "$f"; done || true
fi
sort -u "$NEW_MANIFEST" > "$MANIFEST"
rm -f "$NEW_MANIFEST"

systemctl --user daemon-reload
# An upgrade: restart what is running so the new binaries are used.
systemctl --user try-restart g14d.service g14d-tray.service 2>/dev/null || true

case ":$PATH:" in *":$PREFIX/bin:"*) ;; *) echo "note: $PREFIX/bin is not on your PATH; add it to use \`g14\` from a shell" ;; esac
if [ "$SETUP" = 1 ]; then
  "$PREFIX/bin/g14" setup "${SETUP_ARGS[@]}"
else
  say "files installed; run \`$PREFIX/bin/g14 setup\` to start g14d"
fi
# G14 Mic (noise suppression) needs the DPDFNet2 model; until it is there the source passes the mic through.
if [ ! -f "$DATA_HOME/g14d/models/dpdfnet2_48khz_hr.onnx" ]; then
  echo "note: for noise suppression on \"G14 Mic\", put dpdfnet2_48khz_hr.onnx (DPDFNet2, Apache-2.0) in $DATA_HOME/g14d/models/"
elif [ ! -d "$DATA_HOME/g14d/npu/designs" ] && [ -x "$PREFIX/bin/g14d-mic-setup" ]; then
  echo "note: run \`$PREFIX/bin/g14d-mic-setup\` once (about 75 s) to run noise suppression on the NPU instead of the CPU"
elif [ -x "$PREFIX/bin/g14d-mic-setup" ]; then
  echo "note: run \`$PREFIX/bin/g14d-mic-setup\` after an update: it rebuilds the NPU design of G14 Mic when it changed (about 75 s), else it ends at once"
fi
# G14 Camera needs a person model, the v4l2loopback device and its NPU design.
if [ ! -f "$DATA_HOME/g14d/camera/models/longpipe/matting_landscape.onnx" ]; then
  echo "note: for background blur on \"G14 Camera\", see docs/studio-effects.md (Setup): model file, v4l2loopback, g14d-camera --setup"
fi
if command -v umbriel >/dev/null && ! grep -qs 'thanhnn' "$CONFIG_HOME/umbriel/config.toml"; then
  echo "note: for the quick-settings popover on Umbriel, append $DATA_HOME/g14d/umbriel/g14d.toml to ~/.config/umbriel/config.toml"
fi
say "uninstall later with: $DATA_HOME/g14d/install.sh --uninstall"
