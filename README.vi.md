[English](README.md) | Tiếng Việt

# g14d

Ứng dụng Rust native, gọn nhẹ cho **ASUS ROG Zephyrus G14 2025 (GA403WM)** trên Linux (CachyOS, compositor Umbriel, shell Noctalia).
Tác giả: [thanhnndev](https://github.com/thanhnndev) · [Tài trợ qua GitHub Sponsors](https://github.com/sponsors/thanhnndev).

g14d làm những phần OEM mà Windows có **và asusctl không có**:

| Mảng | g14d làm gì | Trạng thái |
|---|---|---|
| Loa | Dựng lại đáp ứng loa Dolby Atmos đã đo (EQ, virtualizer, dialog enhancer, leveler, limiter) bằng PipeWire filter-chain, đủ 19 preset đã đo | Chạy được: kiểm tra offline đạt, đang chạy trên máy của tác giả, đang nghe thử |
| Mic | Chống ồn thời gian thực trên NPU (DPDFNet2, chọn bằng benchmark), dự phòng CPU; nguồn "G14 Mic" | Chạy được trên máy của tác giả; chưa đánh giá bằng tai |
| Camera | "G14 Camera", camera ảo có làm mờ nền, tự căn khung, ánh sáng chân dung và gương; tìm người trên NPU; webcam chỉ bật khi có app đang dùng | Chạy được trên máy tác giả (30 fps ở 720p); chưa thử Zoom, Discord và khi chạy pin; cần [cài thêm bằng tay](docs/studio-effects.md#setup) |
| Mở khoá bằng khuôn mặt | Đăng nhập bằng camera IR cho greetd, màn hình khoá, sudo và polkit; nhận diện chạy trên NPU; mật khẩu vẫn là dự phòng | Chạy được cho tác giả, mỗi kiểu mặt một mẫu (có kính / không kính); gói root riêng `g14d-face` |
| Màn hình | Profile màu theo app: đổi ICC factory của GameVisual và chế độ HDR khi app tương ứng được focus | Chạy được trên máy tác giả qua IPC của Umbriel (ICC cần tắt HDR; đổi HDR tối màn hình ~1,2 s); chưa so ICC với Windows bằng mắt |

Trạng thái: **alpha, mới thử trên một máy.** Bản release mới nhất: [v0.3.0](https://github.com/thanhnndev/g14d/releases/tag/v0.3.0). Kế hoạch và thứ tự làm nằm trong [ROADMAP.md](ROADMAP.md).

## Ứng dụng

![G14 Settings: một màn hình gồm số liệu trực tiếp, chế độ hiệu năng, âm thanh, mic, mở khoá bằng khuôn mặt, pin, GPU, bàn phím và màn hình](docs/images/g14d-settings.png)

- **G14 Settings** (`g14d-gui`) chỉ có một màn hình, không có menu bên: nhiệt độ CPU, công suất chip và ba quạt theo
  thời gian thực; chế độ hiệu năng (và chế độ dùng khi cắm sạc, khi chạy pin); preset loa; chống ồn mic; mở khoá bằng
  khuôn mặt; giới hạn sạc, chế độ GPU, đèn bàn phím và panel overdrive. Những thứ chỉ cài một lần (fan curve, giới hạn
  công suất, hiệu ứng đèn, thêm khuôn mặt, engine mic…) mở thành hộp thoại; bấm Esc để đóng.
- Cửa sổ vẽ bằng iGPU Radeon (Vulkan chỉ dùng driver của nó nên GPU NVIDIA vẫn ngủ), khoảng 2 ms mỗi khung hình; nếu
  không dùng được GPU thì vẽ bằng CPU. Đóng cửa sổ là không còn tốn gì.
- **Panel Noctalia** (plugin `thanhnn/g14d`): các nút hay dùng ngay trên thanh bar, theo theme của shell, chỉ mục đang
  chọn mang màu đỏ của g14d. Ở desktop khác, icon trên khay (`g14d-tray`) mở một popover nhỏ.
- **Thiết bị mặc định** (General): một công tắc đặt G14 Mic làm mic mặc định của hệ thống, một công tắc đưa G14 Camera
  lên đầu danh sách camera của Edge, Chrome, Chromium, Brave và Vivaldi, nên app dùng luôn mà không phải chọn lại; tắt
  đi là trở lại lựa chọn trước đó. App khác tự chọn camera riêng ([từng app làm gì](docs/default-devices.md)). Lệnh:
  `g14 defaults`.
- **Click to Do** (General): mở app anh em [Click to Do](https://github.com/thanhnndev/click-to-do-linux) (đóng băng màn hình rồi lấy chữ,
  link, mã QR, màu hoặc một vùng), hoặc chỉ chỗ tải nếu chưa cài. Bộ tìm chữ của nó chạy bằng phần NPU của g14d.
  Nút này có sau bản v0.3.0: từ giờ tới bản kế tiếp thì phải tự build từ mã nguồn.
- **About** (General): phiên bản, tác giả, mã nguồn và nút Sponsor; link mở trong trình duyệt của bạn. Lệnh:
  `g14 about`.
- **Listen live** (nghe lại chính mình qua G14 Mic) chỉ chạy khi cắm tai nghe: phát ra loa trong máy thì mic sẽ thu lại
  chính nó (echo).

## g14d không làm gì

Điều khiển phần cứng ASUS giữ nguyên ở **[asusctl / asusd](https://gitlab.com/asus-linux/asusctl)**, g14d không viết lại.
Trên máy này asusctl 6.5 đã có: profile hiệu năng, fan curve 3 quạt, giới hạn sạc, firmware attribute (MUX, tắt dGPU, TGP,
PPT, panel overdrive, boot sound), đèn bàn phím Aura và lệnh Slash.

g14d chỉ thêm phần ASUS khi đã kiểm tra là asusctl không làm được trên model này. Nếu thiếu, ưu tiên gửi patch cho asusctl.

## Nguyên tắc thiết kế

- **App chính không có daemon root.** g14d chạy trong phiên người dùng; quyền phần cứng đi qua asusd. Ngoại lệ duy nhất là
  mở khoá bằng khuôn mặt (`g14d-faced`), phải chạy root để dùng ở màn hình đăng nhập; phần này là gói riêng.
- **DSP âm thanh chạy trong PipeWire**, không chạy trong g14d. Đổi preset là đổi tham số của filter đang chạy, nên không mất tiếng.
  Phần PipeWire không có sẵn thì viết thành plugin LADSPA (`g14d-dsp`).
- **Chọn bằng số đo.** Mọi lựa chọn engine đều được benchmark trên chính máy này trước khi làm mặc định; kết quả nằm trong `bench/`.
- **Lúc rảnh gần như không tốn tài nguyên.** Daemon ngủ chờ sự kiện; GUI chỉ chạy khi mở.
- **Không dùng code hay file của Dolby.** Chuỗi xử lý loa dựng lại từ số đo loopback, không dùng binary hay file tuning của Dolby.

## Cài đặt

Mọi thứ cài theo user, không cần root, vào `~/.local`. Sau đó trình cài chạy `g14 setup`: bật service `g14d` của
user và đặt "G14 Speakers" làm đầu ra mặc định ở đúng mức âm lượng bạn đang nghe (loa lên 100 %, núm âm lượng chuyển
ra sau phần xử lý, nên không bị to lên đột ngột), và đặt mic trong máy ở 35 %, mức cao nhất mà mic chưa bị vỡ tiếng.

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

G14 Mic chạy trên NPU qua driver `amdxdna` có sẵn trong kernel; không cần AMD XRT để chạy. Chạy `g14d-mic-setup` một
lần, và chạy lại sau khi cập nhật (khoảng 75 giây), để build design NPU (bằng toolchain aiecc + Peano, không cần XRT). Chưa có design thì mic chạy
trên CPU. Model DPDFNet2 không đi kèm; trình cài sẽ báo chỗ đặt file. Mở khoá bằng khuôn mặt là gói root
riêng: xem [packaging/face](packaging/face/README.md).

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

MIT, © thanhnndev. Không liên kết với ASUS, Dolby Laboratories, AMD hay Cirrus Logic.
