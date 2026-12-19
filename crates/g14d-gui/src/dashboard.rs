//! The settings window as one screen (approved 2026-12-13, layout A of docs/mockups/dashboard-brainstorm.html): no
//! side menu. Top row: live readings and the performance mode. Middle row: what g14d adds (sound, microphone, face
//! unlock). Bottom row: five small tiles with their everyday control inline. Anything set once (fan curves, power
//! limits, lighting effects, face enrolment, engines…) opens as a dialog over the dimmed screen, with the page it
//! used to be.

use std::path::{Path, PathBuf};

use iced::mouse::Cursor;
use iced::widget::canvas::{self, Path as Shape, Stroke, path::Arc};
use iced::widget::{
    Canvas, Column, column, container, mouse_area, opaque, pick_list, row, scrollable, space,
    stack, text, toggler,
};
use iced::{Element, Fill, Length, Point, Radians, Rectangle, Renderer, Theme};

use super::{App, Message, Page, Reload, speaker_controls};
use crate::ui;
use g14d_gui::camera::CameraWrite;
use g14d_gui::dbus::{Profile, Write};
use g14d_gui::face::Target;
use g14d_gui::mic::MicWrite;

/// Heights of the three dashboard rows: cards in a row line up.
const TOP: f32 = 268.0;
const MIDDLE: f32 = 206.0;
const BOTTOM: f32 = 132.0;

/// What the live card shows. The window is drawn in software, so a redraw of the whole window costs tens of ms: the
/// sensor stream sends a new value only when one of these changes.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Shown {
    pub temp: Option<f32>,
    pub power: Option<f32>,
    /// CPU, GPU and middle fan, rpm.
    pub fans: [Option<u32>; 3],
}

/// Live sensor readings, smoothed so the numbers do not flicker (as in rog-control-macos): the shown value moves only
/// when the smoothed one is 1 °C, 2 W or 300 rpm away from it.
#[derive(Debug, Default)]
struct Live {
    sensors: Sensors,
    temp: Option<f32>,
    power: Option<f32>,
    shown: Shown,
}

/// The sensors read once a second, sent only when what is shown changes.
pub fn updates() -> impl iced::futures::Stream<Item = Message> {
    iced::stream::channel(4, async |mut tx| {
        let mut live = Live::new();
        let _ = tx.try_send(Message::Live(live.shown));
        loop {
            async_io::Timer::after(std::time::Duration::from_secs(1)).await;
            let before = live.shown;
            live.tick();
            if live.shown != before {
                let _ = tx.try_send(Message::Live(live.shown));
            }
        }
    })
}

#[derive(Debug, Default)]
struct Sensors {
    temp: Option<PathBuf>,
    power: Option<PathBuf>,
    fans: [Option<PathBuf>; 3],
}

/// Fan speeds shown as full on the stripes (the highest seen on this laptop, rounded up).
const FAN_MAX: [f32; 3] = [6500.0, 6500.0, 9500.0];

impl Live {
    /// Finds the sensors by hwmon name: `k10temp` (Tctl), `amdgpu` (PPT: the whole APU package), `asus` (fans).
    fn new() -> Live {
        let mut s = Sensors::default();
        if let Ok(dir) = std::fs::read_dir("/sys/class/hwmon") {
            for h in dir.flatten().map(|e| e.path()) {
                let name = read(&h.join("name")).unwrap_or_default();
                match name.as_str() {
                    "k10temp" => s.temp = Some(h.join("temp1_input")),
                    "amdgpu" => s.power = Some(h.join("power1_input")),
                    "asus" => {
                        for n in 1..=3 {
                            let i = match read(&h.join(format!("fan{n}_label"))).as_deref() {
                                Some("cpu_fan") => 0,
                                Some("gpu_fan") => 1,
                                Some("mid_fan") => 2,
                                _ => continue,
                            };
                            s.fans[i] = Some(h.join(format!("fan{n}_input")));
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut live = Live {
            sensors: s,
            ..Live::default()
        };
        live.tick();
        live
    }

    fn tick(&mut self) {
        let num = |p: &Option<PathBuf>| {
            p.as_deref()
                .and_then(read)
                .and_then(|v| v.parse::<f64>().ok())
        };
        let smooth = |old: Option<f32>, new: Option<f32>| match (old, new) {
            (Some(o), Some(n)) => Some(o + 0.35 * (n - o)),
            (_, n) => n,
        };
        self.temp = smooth(
            self.temp,
            num(&self.sensors.temp).map(|v| (v / 1000.0) as f32),
        );
        self.power = smooth(
            self.power,
            num(&self.sensors.power).map(|v| (v / 1e6) as f32),
        );
        self.shown.temp = hold(self.shown.temp, self.temp, 1.0);
        self.shown.power = hold(self.shown.power, self.power, 2.0);
        for (i, f) in self.sensors.fans.iter().enumerate() {
            let now = num(f).map(|v| v as f32);
            let old = self.shown.fans[i].map(|v| v as f32);
            // 0 rpm (fan stopped) always shows at once.
            self.shown.fans[i] = if now == Some(0.0) {
                Some(0)
            } else {
                hold(old, now, 300.0).map(|v| v as u32)
            };
        }
    }
}

fn hold(shown: Option<f32>, now: Option<f32>, step: f32) -> Option<f32> {
    match (shown, now) {
        (Some(s), Some(n)) if (n - s).abs() < step => Some(s),
        (_, n) => n.map(f32::round),
    }
}

fn read(p: &Path) -> Option<String> {
    std::fs::read_to_string(p).ok().map(|s| s.trim().to_owned())
}

impl App {
    /// The whole window: the dashboard, and the open dialog over it.
    pub(super) fn dashboard_view(&self) -> Element<'_, Message> {
        let mut screen = Column::new()
            .spacing(12)
            .padding([16, 22])
            .push(self.header());
        if let Some(e) = &self.error {
            screen = screen.push(ui::card(
                row![
                    text(e.as_str()).size(13).color(ui::WARN).width(Fill),
                    ui::link("Dismiss", Message::DismissError),
                ]
                .spacing(12)
                .align_y(iced::Center),
            ));
        }
        screen = screen
            .push(
                row![
                    container(self.live_card()).width(Length::FillPortion(13)),
                    container(self.mode_card()).width(Length::FillPortion(6)),
                ]
                .spacing(12)
                .height(TOP),
            )
            .push(
                row![
                    container(self.sound_card()).width(Length::FillPortion(9)),
                    container(self.mic_card()).width(Length::FillPortion(6)),
                    container(self.face_card()).width(Length::FillPortion(6)),
                ]
                .spacing(12)
                .height(MIDDLE),
            )
            .push(
                row![
                    self.camera_tile(),
                    self.battery_tile(),
                    self.gpu_tile(),
                    self.keyboard_tile(),
                    self.display_tile(),
                ]
                .spacing(12)
                .height(BOTTOM),
            );
        let base = scrollable(screen).width(Fill).height(Fill);
        match self.dialog {
            None => base.into(),
            // The dashboard is not drawn under a dialog: a see-through layer over it made the software renderer
            // repaint the whole window every frame (about 40 ms at 2840×1760), and the camera check went jerky.
            Some(p) => self.dialog_view(p),
        }
    }

    fn header(&self) -> Element<'_, Message> {
        let asusd = match &self.asus {
            Some(a) => ui::status(true, format!("● asusd {}", a.version)),
            None => ui::status(false, "● asusd"),
        };
        let daemon = match &self.speaker {
            Ok(_) => ui::status(true, "● g14d"),
            Err(_) => ui::status(false, "● g14d"),
        };
        row![
            ui::big("G14D", 24),
            text("ZEPHYRUS G14 · GA403WM")
                .size(12)
                .font(ui::BOLD)
                .color(ui::MUTED),
            space::horizontal(),
            chip(asusd),
            chip(daemon),
            chip(ui::note(super::power_text(self.power)).into()),
            ui::secondary("Settings", Message::Nav(Page::General)),
        ]
        .spacing(10)
        .align_y(iced::Center)
        .into()
    }

    fn live_card(&self) -> Element<'_, Message> {
        let l = &self.live;
        let gauge = stack![
            Canvas::new(Gauge {
                value: l.temp.map(|t| (t - 30.0) / 70.0),
            })
            .width(170)
            .height(170),
            container(
                column![
                    ui::big(l.temp.map_or("–".into(), |t| format!("{t:.0}°")), 50),
                    ui::label("CPU"),
                ]
                .spacing(4)
                .align_x(iced::Center),
            )
            .center(170),
        ];
        let fan = |name: &'static str, i: usize| -> Element<'_, Message> {
            let rpm = l.fans[i];
            column![
                row![
                    ui::label(name),
                    space::horizontal(),
                    text(rpm.map_or("–".into(), |r| r.to_string()))
                        .size(18)
                        .font(ui::BOLD),
                    ui::note(" rpm"),
                ]
                .align_y(iced::Center),
                ui::stripes(rpm.map_or(0.0, |r| r as f32 / FAN_MAX[i]), None),
            ]
            .spacing(2)
            .into()
        };
        let gpu = self
            .asus
            .as_ref()
            .and_then(|a| a.attr("gpu_mux_mode"))
            .map_or("–", |m| super::mux_name(m.value));
        let facts = row![
            stat(
                "Package",
                l.power.map_or("–".into(), |w| format!("{w:.0} W"))
            ),
            stat("GPU", gpu.to_string()),
            stat(
                "Battery",
                self.power.percent.map_or("–".into(), |p| format!("{p} %"))
            ),
            space::horizontal(),
            ui::link("Fans and limits ›", Message::Nav(Page::Performance)),
        ]
        .spacing(28)
        .align_y(iced::Bottom);
        ui::panel(
            row![
                gauge,
                column![
                    fan("CPU fan", 0),
                    fan("GPU fan", 1),
                    fan("Middle fan", 2),
                    space::vertical(),
                    facts,
                ]
                .spacing(10)
                .height(Fill),
            ]
            .spacing(26)
            .align_y(iced::Center),
        )
    }

    fn mode_card(&self) -> Element<'_, Message> {
        let Some(a) = &self.asus else {
            return ui::panel(column![ui::label("Mode"), ui::note("Reading asusd…")].spacing(14));
        };
        let on_battery = self.power.on_ac == Some(false);
        let current = if on_battery { a.on_battery } else { a.on_ac };
        let mut modes = Column::new().spacing(6);
        for (p, level) in Profile::ALL.into_iter().zip(1..) {
            let on = p == current;
            let line = row![
                text(p.name()).size(16).font(ui::BOLD).width(Fill),
                levels(level, on),
            ]
            .align_y(iced::Center);
            modes = modes.push(ui::press(
                ui::tile(line, on),
                Message::Write(Write::ProfileNow(p, on_battery), Reload::Asus),
            ));
        }
        let names: Vec<String> = Profile::ALL.iter().map(|p| p.name().to_string()).collect();
        let by_name = |n: &str| Profile::ALL.into_iter().find(|p| p.name() == n);
        let auto = |label: &'static str, now: bool, value: Profile, write: fn(Profile) -> Write| {
            row![
                text(label)
                    .size(13)
                    .color(if now { ui::TEXT } else { ui::MUTED }),
                space::horizontal(),
                pick_list(names.clone(), Some(value.name().to_string()), move |n| {
                    Message::Write(write(by_name(&n).unwrap_or(value)), Reload::Asus)
                })
                .text_size(13)
                .padding([4, 10]),
            ]
            .align_y(iced::Center)
        };
        ui::panel(
            column![
                row![
                    ui::label("Mode"),
                    space::horizontal(),
                    ui::note(if on_battery {
                        "on battery"
                    } else {
                        "on charger"
                    }),
                ],
                modes,
                auto("On charger", !on_battery, a.on_ac, Write::ProfileOnAc),
                auto(
                    "On battery",
                    on_battery,
                    a.on_battery,
                    Write::ProfileOnBattery
                ),
            ]
            .spacing(10),
        )
    }

    fn sound_card(&self) -> Element<'_, Message> {
        let body: Element<'_, Message> = match &self.speaker {
            Ok(s) => {
                let current = s.presets.iter().find(|p| p.0 == s.current);
                let mut c = speaker_controls(s, true);
                if !s.error.is_empty() {
                    c = c.push(text(s.error.as_str()).size(12).color(ui::WARN));
                } else {
                    c = c.push(ui::note(match current {
                        Some(p) => format!("{} · rebuilt from the Windows measurement", p.2),
                        None => s.current.clone(),
                    }));
                }
                c.into()
            }
            Err(e) => column![
                ui::note(e.as_str()),
                ui::secondary("Try again", Message::Nav(Page::Audio)),
            ]
            .spacing(10)
            .into(),
        };
        let status = match &self.speaker {
            Ok(s) if s.running => ui::status(true, "● G14 Speakers"),
            _ => ui::status(false, "● stopped"),
        };
        ui::panel(column![row![ui::label("Sound"), space::horizontal(), status], body].spacing(12))
    }

    fn mic_card(&self) -> Element<'_, Message> {
        let head = |toggle: Option<Element<'static, Message>>| {
            let mut r = row![ui::label("Microphone"), space::horizontal()].align_y(iced::Center);
            if let Some(t) = toggle {
                r = r.push(t);
            }
            r
        };
        let body: Element<'_, Message> = match &self.mic {
            None => ui::note("Reading the g14d daemon…").into(),
            Some(Err(_)) => column![
                ui::note("G14 Mic is not available."),
                ui::link("Details ›", Message::Nav(Page::Microphone)),
            ]
            .spacing(8)
            .into(),
            Some(Ok(m)) => {
                let engine = match m.active_engine.as_str() {
                    "npu-dpdfnet2" => "DPDFNet2 on the NPU",
                    "cpu-dpdfnet2" => "DPDFNet2 on the CPU",
                    "failed" => "failed, mic passed through",
                    _ => "",
                };
                let level = self
                    .mic_levels
                    .map_or(0.0, |(_, out)| ((out as f32 + 60.0) / 60.0).clamp(0.0, 1.0));
                column![
                    text("Noise suppression").size(17).font(ui::BOLD),
                    ui::note(if m.enabled && engine.is_empty() {
                        "On · starts when an app records".to_string()
                    } else if m.enabled {
                        format!(
                            "{engine} · {:.0} ms · {:.0} % CPU",
                            m.latency_ms, m.cpu_percent
                        )
                    } else {
                        "Off: apps get the raw mic".to_string()
                    }),
                    ui::stripes(if m.enabled { level } else { 0.0 }, None),
                    row![
                        ui::note(if m.monitor { "● Listening" } else { "" }),
                        space::horizontal(),
                        ui::link("Details ›", Message::Nav(Page::Microphone)),
                    ],
                ]
                .spacing(8)
                .into()
            }
        };
        let toggle = match &self.mic {
            Some(Ok(m)) => Some(
                toggler(m.enabled)
                    .on_toggle(|on| Message::MicWrite(MicWrite::Enabled(on)))
                    .into(),
            ),
            _ => None,
        };
        ui::panel(column![head(toggle), body].spacing(12))
    }

    fn face_card(&self) -> Element<'_, Message> {
        let body: Element<'_, Message> = match &self.face {
            None => ui::note("Looking for the face service…").into(),
            Some(Err(_)) => column![
                ui::note("The face service is not installed or not running."),
                ui::link("Details ›", Message::Nav(Page::FaceUnlock)),
            ]
            .spacing(8)
            .into(),
            Some(Ok(f)) => {
                let ready = f.camera && f.models_ok && !f.models.is_empty();
                let state = if ready {
                    text("Ready").size(22).font(ui::BOLD).color(ui::OK)
                } else if f.models.is_empty() {
                    text("No face added")
                        .size(22)
                        .font(ui::BOLD)
                        .color(ui::WARN)
                } else {
                    text("Not ready").size(22).font(ui::BOLD).color(ui::WARN)
                };
                let last = f.recent.first().map_or("No attempt yet".to_string(), |a| {
                    format!(
                        "Last: {} · {} · {:.2}",
                        a.service,
                        if a.matched { "matched" } else { "no match" },
                        a.score
                    )
                });
                let targets = row(Target::ALL
                    .into_iter()
                    .map(|t| ui::badge(self.pam.get(&t).copied().unwrap_or(false), t.name())))
                .spacing(6)
                .wrap();
                column![
                    state,
                    ui::note(last),
                    targets,
                    row![
                        space::horizontal(),
                        ui::link("Details ›", Message::Nav(Page::FaceUnlock))
                    ],
                ]
                .spacing(10)
                .into()
            }
        };
        ui::panel(column![ui::label("Face unlock"), body].spacing(12))
    }

    fn camera_tile(&self) -> Element<'_, Message> {
        let mut c = column![row![
            ui::label("Camera"),
            space::horizontal(),
            ui::link("Details ›", Message::Nav(Page::Camera)),
        ]]
        .spacing(10);
        c = match &self.camera {
            None => c.push(ui::note("Reading the g14d daemon…")),
            Some(Err(_)) => c.push(ui::note("G14 Camera is not available.")),
            Some(Ok(s)) => c.push(ui::note(s.summary())).push(
                toggler(s.blur)
                    .label("Blur background")
                    .text_size(13)
                    .on_toggle(|on| Message::CameraWrite(CameraWrite::Blur(on))),
            ),
        };
        ui::panel(c)
    }

    fn battery_tile(&self) -> Element<'_, Message> {
        let mut c = column![row![
            ui::label("Battery"),
            space::horizontal(),
            ui::link("Details ›", Message::Nav(Page::Battery)),
        ]]
        .spacing(10);
        if let Some(a) = &self.asus {
            let limit = a.charge_limit;
            c = c
                .push(ui::note(format!("Charges up to {limit} %")))
                .push(ui::segmented(
                    [60u8, 80, 100].map(|v| (v, format!("{v} %"))),
                    Some(limit),
                    |v| Message::Write(Write::ChargeLimit(v), Reload::Asus),
                ));
        }
        ui::panel(c)
    }

    fn gpu_tile(&self) -> Element<'_, Message> {
        let mut c = column![row![
            ui::label("GPU"),
            space::horizontal(),
            ui::link("Details ›", Message::Nav(Page::Gpu)),
        ]]
        .spacing(10);
        if let Some(a) = &self.asus {
            let rtx = match a.attr("dgpu_disable") {
                Some(d) if d.value == 1 => "RTX off",
                Some(_) => "RTX on",
                None => "",
            };
            c = c.push(ui::note(rtx));
            if let Some(mux) = a.attr("gpu_mux_mode") {
                c = c.push(ui::segmented(
                    mux.possible
                        .iter()
                        .map(|&v| (v, if v == 0 { "Discrete" } else { "Hybrid" }.to_string())),
                    Some(mux.value),
                    |v| Message::Write(Write::Attr("gpu_mux_mode".into(), v), Reload::Asus),
                ));
            }
        }
        ui::panel(c)
    }

    fn keyboard_tile(&self) -> Element<'_, Message> {
        let mut c = column![row![
            ui::label("Keyboard"),
            space::horizontal(),
            ui::link("Lighting ›", Message::Nav(Page::Lighting)),
        ]]
        .spacing(10);
        if let Some(aura) = self.aura() {
            let slash = aura.slash.map_or(String::new(), |s| {
                if s.enabled {
                    format!("Slash: {}", g14d_gui::dbus::slash_mode_name(s.mode))
                } else {
                    "Slash off".into()
                }
            });
            let path = aura.path.clone();
            c = c.push(ui::note(slash)).push(ui::segmented(
                ["Off", "Low", "Med", "High"]
                    .into_iter()
                    .zip(0u32..)
                    .map(|(n, i)| (i, n.to_string())),
                Some(aura.brightness),
                move |v| Message::Write(Write::AuraBrightness(path.clone(), v), Reload::Asus),
            ));
        }
        ui::panel(c)
    }

    /// One line for the Display tile: what the per-app colour switch does now.
    fn colour_summary(&self) -> String {
        match &self.colour {
            None => "Colour per app: reading…".into(),
            Some(Err(_)) => "Colour per app: not available".into(),
            Some(Ok(s)) if !s.enabled => "Colour per app: off".into(),
            Some(Ok(s)) if !s.connected => "Colour per app: compositor not reachable".into(),
            Some(Ok(s)) if !s.active_rule.is_empty() => format!(
                "Now {} for {}",
                s.describe(&s.applied.0, &s.applied.1),
                s.active_rule
            ),
            Some(Ok(s)) => match s.rules.len() {
                0 => "Colour per app: no rules yet".into(),
                1 => "Colour per app: 1 rule, as configured now".into(),
                n => format!("Colour per app: {n} rules, as configured now"),
            },
        }
    }

    fn display_tile(&self) -> Element<'_, Message> {
        let mut c = column![row![
            ui::label("Display"),
            space::horizontal(),
            ui::link("Details ›", Message::Nav(Page::Display)),
        ]]
        .spacing(10);
        c = c.push(ui::note(self.colour_summary()));
        if let Some(o) = self.asus.as_ref().and_then(|a| a.attr("panel_overdrive")) {
            c = c.push(
                toggler(o.value == 1)
                    .label("Overdrive")
                    .text_size(13)
                    .on_toggle(|on| {
                        Message::Write(
                            Write::Attr("panel_overdrive".into(), i32::from(on)),
                            Reload::Asus,
                        )
                    }),
            );
        }
        ui::panel(c)
    }

    /// The page `p` as a dialog: a dimmed screen (a click on it closes) and the page on a panel in the middle.
    fn dialog_view(&self, p: Page) -> Element<'_, Message> {
        let body: Element<'_, Message> = match (&self.asus, p) {
            (_, Page::Audio) => self.audio(),
            (_, Page::Microphone) => self.microphone(),
            (_, Page::Camera) => self.camera_page(),
            (_, Page::FaceUnlock) => self.face_unlock(),
            (Some(a), Page::Performance) => self.performance(a),
            (Some(a), Page::Gpu) => super::gpu(a),
            (Some(a), Page::Battery) => self.battery(a),
            (Some(a), Page::Lighting) => self.lighting(a),
            (_, Page::Display) => self.display_page(),
            (a, Page::General) => super::general(a.as_ref(), self.defaults.as_ref()),
            (None, _) => ui::card(ui::note("Reading asusd…")),
        };
        // Wide pages (face unlock) get the whole width; the others a comfortable column.
        let width = match p {
            Page::FaceUnlock | Page::Camera => Length::Fill,
            Page::Performance | Page::Microphone | Page::Lighting => Length::Fixed(860.0),
            _ => Length::Fixed(680.0),
        };
        // The camera page keeps its picture in place and scrolls its settings itself.
        let body: Element<'_, Message> = if p == Page::Camera {
            body
        } else {
            scrollable(container(body).padding(iced::Padding {
                right: 16.0,
                ..iced::Padding::ZERO
            }))
            .height(Length::Shrink)
            .into()
        };
        let sheet = ui::plate(
            column![
                row![
                    ui::title(p.name()),
                    space::horizontal(),
                    ui::secondary("Close", Message::CloseDialog),
                ]
                .align_y(iced::Center),
                body,
            ]
            .spacing(16),
            ui::BG,
            ui::LINE,
            18.0,
            [20, 24],
        );
        let dim = mouse_area(
            container(space::horizontal())
                .width(Fill)
                .height(Fill)
                .style(|_| container::Style {
                    background: Some(iced::Color::from_rgb8(8, 9, 11).into()),
                    ..container::Style::default()
                }),
        )
        .on_press(Message::CloseDialog);
        stack![
            dim,
            container(opaque(container(sheet).width(width).max_height(2000)))
                .center_x(Fill)
                .padding([36, 40])
                .height(Fill),
        ]
        .into()
    }
}

/// Small caps name over a bold value.
fn stat(name: &'static str, value: String) -> Element<'static, Message> {
    column![ui::label(name), text(value).size(19).font(ui::BOLD)]
        .spacing(6)
        .into()
}

fn chip(content: Element<'_, Message>) -> Element<'_, Message> {
    container(content)
        .padding([7, 12])
        .style(|_| container::Style {
            background: Some(ui::CARD.into()),
            ..container::Style::default()
        })
        .into()
}

/// Three small slanted bars, `n` of them lit: how much power a mode allows.
fn levels(n: usize, on: bool) -> Element<'static, Message> {
    row((1..=3).map(|i| {
        let lit = i <= n;
        container(space::horizontal())
            .width(10)
            .height(5)
            .style(move |_| container::Style {
                background: Some(
                    if lit && on {
                        ui::ACCENT
                    } else if lit {
                        ui::MUTED
                    } else {
                        ui::LINE
                    }
                    .into(),
                ),
                ..container::Style::default()
            })
            .into()
    }))
    .spacing(3)
    .into()
}

/// CPU temperature gauge: a 270° arc, red up to `value` (0–1 over 30–100 °C).
struct Gauge {
    value: Option<f32>,
}

impl canvas::Program<Message> for Gauge {
    type State = ();
    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<canvas::Geometry> {
        let mut pen = canvas::Frame::new(renderer, bounds.size());
        let c = Point::new(bounds.width / 2.0, bounds.height / 2.0);
        let r = bounds.width.min(bounds.height) / 2.0 - 8.0;
        // Clockwise from the x axis: the gap is at the bottom, from 135° round to 405°.
        let start = 135f32.to_radians();
        let sweep = 270f32.to_radians();
        let arc = |to: f32| {
            Shape::new(|b| {
                b.arc(Arc {
                    center: c,
                    radius: r,
                    start_angle: Radians(start),
                    end_angle: Radians(start + sweep * to),
                })
            })
        };
        let stroke = |color| {
            Stroke::default()
                .with_color(color)
                .with_width(10.0)
                .with_line_cap(canvas::LineCap::Butt)
        };
        pen.stroke(&arc(1.0), stroke(ui::RAISED));
        if let Some(v) = self.value {
            let v = v.clamp(0.0, 1.0);
            if v > 0.0 {
                pen.stroke(&arc(v), stroke(ui::ACCENT));
            }
        }
        // Ticks every 10 °C, inside the arc.
        for i in 0..=7 {
            let a = start + sweep * i as f32 / 7.0;
            let (s, co) = a.sin_cos();
            pen.stroke(
                &Shape::line(
                    Point::new(c.x + co * (r - 16.0), c.y + s * (r - 16.0)),
                    Point::new(c.x + co * (r - 22.0), c.y + s * (r - 22.0)),
                ),
                Stroke::default().with_color(ui::FAINT).with_width(1.5),
            );
        }
        vec![pen.into_geometry()]
    }
}
