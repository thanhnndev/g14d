# Face unlock: install files

Preferred: the pacman package, `cd packaging/face && makepkg -si` (see [PKGBUILD](PKGBUILD)); it installs the same
files as `install.sh` below and prints the remaining steps.

Nothing here is installed by g14d itself. Build as the user first (the PAM module needs its own profile, which
unwinds panics instead of aborting the program that called PAM):

```sh
cargo build --release -p g14d-face --features npu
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

## Face login with the GNOME keyring (greetd)

1. `g14d-face-keyring setup` (as yourself, in the desktop): moves the `login` keyring to a TPM-sealed random password
   and prints a **recovery key**. Keep it in a password manager or on paper.
2. `sudo cp /etc/pam.d/greetd /etc/pam.d/greetd.bak && sudo cp packaging/face/greetd.pam /etc/pam.d/greetd`
3. Optional: `[auth] allow_empty_password = true` in `/var/lib/noctalia-greeter/greeter.toml`, so Enter on an empty
   field tries the face.

If the greeter misbehaves: Ctrl+Alt+F2, log in with your password, `sudo mv /etc/pam.d/greetd.bak /etc/pam.d/greetd`.
If the keyring asks for a password you do not know: type the recovery key (`g14d-face-keyring recovery-key` shows it
while the service works). Undo everything: `g14d-face-keyring restore`. Details: docs/face-unlock.md, "Login keyring
with face login".
