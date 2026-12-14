#!/bin/sh
# Install face unlock system-wide. Run as root from the repo root, after building as the user:
#   cargo build --release -p g14d-face --features npu && cargo build --profile pam -p pam-g14face
#   ./target/release/g14d-face-setup
#   sudo sh packaging/face/install.sh            (or: sudo sh packaging/face/install.sh uninstall)
# Does not touch /etc/pam.d: add the PAM line yourself once Test works in the settings window.
set -eu
[ "$(id -u)" = 0 ] || { echo "run as root (sudo)"; exit 1; }
user_home=$(getent passwd "${SUDO_USER:?run through sudo}" | cut -d: -f6)
p=packaging/face

if [ "${1:-}" = uninstall ]; then
    if grep -ls pam_g14face /etc/pam.d/* /usr/lib/pam.d/* 2>/dev/null; then
        echo "remove the pam_g14face.so lines from the files above first"; exit 1
    fi
    systemctl disable --now g14d-face-root.socket g14d-face-user.socket g14d-faced.service 2>/dev/null || true
    if ls /var/lib/g14d/face/*.keyring.cred >/dev/null 2>&1; then
        echo "a login keyring is on face login: run g14d-face-keyring restore as that user first"; exit 1
    fi
    rm -f /usr/bin/g14d-faced /usr/bin/g14d-face-keyring /usr/lib/security/pam_g14face.so \
        /usr/lib/systemd/system/g14d-faced.service /usr/lib/systemd/system/g14d-face-root.socket \
        /usr/lib/systemd/system/g14d-face-user.socket /usr/share/dbus-1/system.d/dev.thanhnn.G14d.Face.conf \
        /usr/share/dbus-1/system-services/dev.thanhnn.G14d.Face.service /usr/share/polkit-1/actions/dev.thanhnn.g14d.face.policy
    rm -rf /usr/share/g14d/face /var/lib/g14d/face
    systemctl daemon-reload
    echo "face unlock removed (enrolled faces deleted)"; exit 0
fi

for f in target/release/g14d-faced target/release/g14d-face-keyring target/pam/libpam_g14face.so "$user_home/.local/share/g14d/face/npu/runtime.bin" \
    "$user_home/.local/share/g14d/face/models/face_detection_yunet_2026may.onnx" \
    "$user_home/.local/share/g14d/face/models/face_recognition_sface_2021dec.onnx"; do
    [ -e "$f" ] || { echo "missing $f (see the build steps at the top of this file)"; exit 1; }
done
install -Dm755 target/release/g14d-faced /usr/bin/g14d-faced
install -Dm755 target/release/g14d-face-keyring /usr/bin/g14d-face-keyring
install -Dm755 target/pam/libpam_g14face.so /usr/lib/security/pam_g14face.so
install -Dm644 $p/g14d-faced.service $p/g14d-face-root.socket $p/g14d-face-user.socket -t /usr/lib/systemd/system/
install -Dm644 $p/dev.thanhnn.G14d.Face.conf -t /usr/share/dbus-1/system.d/
install -Dm644 $p/dev.thanhnn.G14d.Face.service -t /usr/share/dbus-1/system-services/
install -Dm644 $p/dev.thanhnn.g14d.face.policy -t /usr/share/polkit-1/actions/
install -Dm644 "$user_home/.local/share/g14d/face/models/face_detection_yunet_2026may.onnx" \
    "$user_home/.local/share/g14d/face/models/face_recognition_sface_2021dec.onnx" -t /usr/share/g14d/face/models/
install -d -m700 /var/lib/g14d/face
rm -rf /var/lib/g14d/face/npu
cp -r "$user_home/.local/share/g14d/face/npu" /var/lib/g14d/face/npu
chown -R root:root /var/lib/g14d/face/npu
systemctl daemon-reload
systemctl reload dbus 2>/dev/null || true
systemctl enable --now g14d-face-root.socket g14d-face-user.socket
# from boot, for the lock screen; restart so an update takes effect
systemctl enable g14d-faced.service
systemctl restart g14d-faced.service
echo "installed. Open g14d settings → Face unlock, add your face, press Test recognition."
