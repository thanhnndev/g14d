[English](README.md) | Tiếng Việt

# g14d

Ứng dụng Rust native, gọn nhẹ cho **ASUS ROG Zephyrus G14 2025 (GA403WM)** trên Linux (CachyOS, compositor Umbriel, shell Noctalia).

g14d làm những phần OEM mà Windows có **và asusctl không có**:

| Mảng | g14d làm gì | Trạng thái |
|---|---|---|
| Loa | Dựng lại đáp ứng loa Dolby Atmos đã đo (EQ, virtualizer, dialog enhancer, leveler, limiter) bằng PipeWire filter-chain | Đang làm: kiểm tra offline đạt, chưa chạy ra loa |
| Mic | Chống ồn thời gian thực; chọn engine bằng benchmark, **ưu tiên thử NPU (XDNA2) trước** | Benchmark |
| Màn hình | Profile màu theo app: đổi ICC factory của GameVisual và chế độ HDR khi app tương ứng được focus | Nghiên cứu |

Trạng thái: **pre-alpha, chưa dùng được.** Kế hoạch và thứ tự làm nằm trong [ROADMAP.md](ROADMAP.md).

## g14d không làm gì

Điều khiển phần cứng ASUS giữ nguyên ở **[asusctl / asusd](https://gitlab.com/asus-linux/asusctl)**, g14d không viết lại.
Trên máy này asusctl 6.5 đã có: profile hiệu năng, fan curve 3 quạt, giới hạn sạc, firmware attribute (MUX, tắt dGPU, TGP,
PPT, panel overdrive, boot sound), đèn bàn phím Aura và lệnh Slash.

g14d chỉ thêm phần ASUS khi đã kiểm tra là asusctl không làm được trên model này. Nếu thiếu, ưu tiên gửi patch cho asusctl.

## Nguyên tắc thiết kế

- **Không có daemon root.** g14d chạy trong phiên người dùng; quyền phần cứng đi qua asusd.
- **DSP âm thanh chạy trong PipeWire**, không chạy trong g14d. Đổi preset là đổi tham số của filter đang chạy, nên không mất tiếng.
  Phần PipeWire không có sẵn thì viết thành plugin LADSPA (`g14d-dsp`).
- **Chọn bằng số đo.** Mọi lựa chọn engine đều được benchmark trên chính máy này trước khi làm mặc định; kết quả nằm trong `bench/`.
- **Lúc rảnh gần như không tốn tài nguyên.** Daemon ngủ chờ sự kiện; GUI chỉ chạy khi mở.
- **Không dùng code hay file của Dolby.** Chuỗi xử lý loa dựng lại từ số đo loopback, không dùng binary hay file tuning của Dolby.

## Cài đặt

Mọi thứ cài theo user, không cần root, vào `~/.local`. Sau đó trình cài chạy `g14 setup`: bật service `g14d` của
user và đặt "G14 Speakers" làm đầu ra mặc định ở đúng mức âm lượng bạn đang nghe (loa lên 100 %, núm âm lượng chuyển
ra sau phần xử lý, nên không bị to lên đột ngột).

**Từ bản release** (tải bundle mới nhất và kiểm tra SHA-256):

```bash
curl -fsSLO https://github.com/thanhnndev/g14d/releases/latest/download/install.sh && bash install.sh
```

**Gói Arch / CachyOS** (build từ git; sau đó chạy `g14 setup` một lần bằng user của bạn):

```bash
cd packaging/arch && makepkg -si
```

**Từ mã nguồn** (cần Rust 1.90 trở lên):

```bash
./install.sh --build
```

Gỡ: `~/.local/share/g14d/install.sh --uninstall` trả lại đầu ra mặc định và âm lượng cũ, tắt service và xoá các file
đã cài (cài đặt trong `~/.config/g14d` được giữ). Với gói Arch: `g14 setup --undo` rồi `sudo pacman -R g14d-git`.

## Liên quan

- [zephyrus-g14-linux-migration](https://github.com/thanhnndev/zephyrus-g14-linux-migration): số đo Dolby (19 trạng thái) và nghiên cứu migration.

## Ủng hộ

Nếu g14d có ích cho bạn, bạn có thể ủng hộ dự án:

- MoMo: **0346542636**
- [GitHub Sponsors](https://github.com/sponsors/thanhnndev) (không mất phí với tài khoản cá nhân)
- [Ko-fi](https://ko-fi.com/thanhnndev)

## License

MIT. Không liên kết với ASUS, Dolby Laboratories, AMD hay Cirrus Logic.
