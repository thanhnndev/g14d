# Face unlock: install files

Nothing here is installed by g14d itself. Build as the user first (the PAM module needs its own profile, which unwinds panics instead of aborting the caller):

```sh
cargo build --release -p g14d-face --features xrt
cargo build --profile pam -p pam-g14face
./target/release/g14d-face-setup            # 10 s in front of the camera; builds the NPU designs into ~/.local/share/g14d/face/npu
```

Then as root, from the repo root:

```sh
install -Dm755 target/release/g14d-faced /usr/bin/g14d-faced
install -Dm755 target/pam/libpam_g14face.so /usr/lib/security/pam_g14face.so
install -Dm644 packaging/face/g14d-faced.service packaging/face/g14d-face-root.socket packaging/face/g14d-face-user.socket -t /usr/lib/systemd/system/
install -Dm644 packaging/face/dev.thanhnn.G14d.Face.conf -t /usr/share/dbus-1/system.d/
install -Dm644 packaging/face/dev.thanhnn.G14d.Face.service -t /usr/share/dbus-1/system-services/
install -Dm644 packaging/face/dev.thanhnn.g14d.face.policy -t /usr/share/polkit-1/actions/
install -Dm644 ~/.local/share/g14d/face/models/face_detection_yunet_2026may.onnx ~/.local/share/g14d/face/models/face_recognition_sface_2021dec.onnx -t /usr/share/g14d/face/models/
# NPU designs built by `g14d-face-setup` (as the user); without them the service uses the CPU
install -d -m700 /var/lib/g14d/face
cp -r ~/.local/share/g14d/face/npu /var/lib/g14d/face/npu
systemctl daemon-reload
systemctl enable --now g14d-face-root.socket g14d-face-user.socket
```

Then add faces in the g14d settings window (Face unlock), test there, and only then add the PAM line it shows.

Uninstall: first remove the `pam_g14face.so` lines you added to `/etc/pam.d`, then
`systemctl disable --now g14d-face-root.socket g14d-face-user.socket g14d-faced`, remove the files above
and `/var/lib/g14d/face` (enrolled faces).
