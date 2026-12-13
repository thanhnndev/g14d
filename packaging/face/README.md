# Face unlock: install files

Nothing here is installed by g14d itself. Build as the user first (the PAM module needs its own profile, which
unwinds panics instead of aborting the program that called PAM):

```sh
cargo build --release -p g14d-face --features xrt
cargo build --profile pam -p pam-g14face
./target/release/g14d-face-setup     # 10 s in front of the camera; builds the NPU designs into ~/.local/share/g14d/face/npu
```

Then, from the repo root:

```sh
sudo sh packaging/face/install.sh
```

[`install.sh`](install.sh) copies `g14d-faced`, `pam_g14face.so`, the systemd units, D-Bus files, polkit actions, models and
NPU designs, and enables the two sockets. Without NPU designs the service uses the CPU.

Then add faces in the g14d settings window (Face unlock), press Test recognition, and only then add the PAM line the
page shows. The script never edits `/etc/pam.d`.

To uninstall, first remove the `pam_g14face.so` lines you added, then run `sudo sh packaging/face/install.sh uninstall`.
This also deletes the enrolled faces in `/var/lib/g14d/face`.
