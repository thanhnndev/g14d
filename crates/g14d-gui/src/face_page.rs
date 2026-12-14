//! Face unlock page: status and test, enrolled faces, where face unlock is used (PAM), recognition settings.
//!
//! The service (`g14d-faced`, root) does the camera and the matching; this page only calls it. Enrolling and the
//! settings ask for a password through polkit.

use std::time::Instant;

use iced::mouse::Cursor;
use iced::widget::canvas::{self, Frame as Pen, Geometry, Path, Stroke};
use iced::widget::{
    Canvas, Column, Row, button, column, container, image, progress_bar, row, slider, space, stack,
    text, text_input, toggler,
};
use iced::{
    Border, Element, Fill, FillPortion, Font, Length, Point, Rectangle, Renderer, Size, Theme,
};

use super::{App, Message, Page};
use crate::ui;
use g14d_gui::dbus::Unavailable;
use g14d_gui::face::{self as face, FaceCall, FaceState, Frame, Look, Settings, Target};
use g14d_gui::keyring::{self, DisableError};
use iced::Task;

/// The service keeps about five faces per user.
pub const MAX_FACES: usize = 5;
/// Poses asked for, in order, while enrolling.
const POSES: [&str; 5] = [
    "Look straight at the screen",
    "Turn your head slightly left",
    "Now slightly right",
    "Tilt your chin up a little",
    "And down a little",
];

/// Names offered when adding a face, so one click names it.
pub const NAME_PRESETS: [&str; 6] = [
    "No glasses",
    "Glasses",
    "Sunglasses",
    "Hat or cap",
    "Headphones",
    "Evening light",
];
/// How long the service tries to enroll (g14d-faced ENROLL_TIMEOUT).
const ENROLL_SECS: u64 = 30;
/// How long a camera check runs.
pub const PREVIEW_MS: u32 = 20_000;
/// Shown size of the camera picture (the service sends 320×200).
const PICTURE: Size = Size::new(400.0, 250.0);

/// An enrollment, or a camera check (`preview`), in progress or being set up.
#[derive(Debug, Clone, Default)]
pub struct Enroll {
    pub name: String,
    /// Glasses on, off, or another look: each look is its own face.
    pub look: Look,
    /// A camera check: shows the picture and the live match, saves nothing.
    pub preview: bool,
    /// Job object path once the service started capturing.
    pub job: Option<String>,
    pub started: Option<Instant>,
    /// The job ended (a camera check stays on screen to read).
    pub finished: bool,
    pub captured: u32,
    pub needed: u32,
    pub hint: String,
    pub error: Option<String>,
    pub frame: Option<Shown>,
    pub frames: u32,
}

/// A camera picture ready to draw, mirrored so moving left moves left on screen.
#[derive(Debug, Clone)]
pub struct Shown {
    pub picture: image::Handle,
    pub width: u32,
    pub height: u32,
    pub face: Option<[u32; 4]>,
    pub score: Option<f64>,
}

impl Shown {
    pub fn new(f: &Frame) -> Shown {
        let (w, h) = (f.width as usize, f.height as usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in (0..w).rev() {
                let g = f.grey[y * w + x];
                rgba.extend([g, g, g, 255]);
            }
        }
        Shown {
            picture: image::Handle::from_rgba(f.width, f.height, rgba),
            width: f.width,
            height: f.height,
            face: f
                .face
                .map(|[x, y, bw, bh]| [f.width.saturating_sub(x + bw), y, bw, bh]),
            score: f.score,
        }
    }
}

/// A new enrollment: the glasses look not enrolled yet when only one is, else the first name preset no face uses.
pub fn new_enroll(s: Option<&FaceState>) -> Enroll {
    if let Some(l) = s.and_then(|s| face::missing_look(&s.models)) {
        return Enroll::for_look(l);
    }
    let name = NAME_PRESETS
        .iter()
        .find(|p| s.is_none_or(|s| !s.models.iter().any(|m| m.name.eq_ignore_ascii_case(p))))
        .unwrap_or(&NAME_PRESETS[0])
        .to_string();
    Enroll {
        look: Look::from_name(&name),
        name,
        ..Default::default()
    }
}

impl Enroll {
    pub fn for_look(look: Look) -> Enroll {
        Enroll {
            name: look.name().to_string(),
            look,
            ..Default::default()
        }
    }
}

impl App {
    pub(super) fn face_unlock(&self) -> Element<'_, Message> {
        let s = match &self.face {
            None => return ui::card(ui::note("Looking for the face service…")),
            Some(Err(why)) => return unavailable(why),
            Some(Ok(s)) => s,
        };
        if let Some(e) = &self.enroll
            && !e.preview
        {
            return enrolling(e, s);
        }
        let mut page = column![
            status_chips(s),
            row![
                container(self.hero(s)).width(Fill),
                container(self.targets(s)).width(380),
            ]
            .spacing(14),
        ]
        .spacing(14);
        if let Some(t) = self.pam_open {
            page = page.push(self.pam_how(t));
        }
        page = page.push(
            row![
                container(self.faces(s)).width(FillPortion(5)),
                container(recent(s)).width(FillPortion(4)),
                container(self.quick_settings(s)).width(380),
            ]
            .spacing(14),
        );
        if self.face_advanced {
            page = page.push(self.recognition(s));
        }
        if let Some(k) = self.keyring_section(s) {
            page = page.push(k);
        }
        page.push(
            column![
                ui::note("Your password always works too: face unlock only goes first. It does not work over SSH, with the lid closed, or while another app uses the camera."),
                ui::note("A convenience, weaker than a password: there is no check yet that the face is a live person. Only numbers describing your face are stored, never pictures."),
            ]
            .spacing(4),
        )
        .into()
    }

    /// Camera picture (live during a check) and the similarity of the last check or test.
    fn hero<'a>(&'a self, s: &'a FaceState) -> Element<'a, Message> {
        let needs = s.settings.as_ref().map_or(0.5, |x| x.threshold);
        let live = self.enroll.as_ref().filter(|e| e.preview);
        let camera: Element<'_, Message> = match live {
            Some(e) => picture(e),
            None => container(
                column![
                    ui::label("Camera off"),
                    ui::note("Check camera shows what the IR camera sees and the live match. Nothing is saved."),
                ]
                .spacing(8)
                .align_x(iced::Center),
            )
            .padding(30)
            .width(PICTURE.width)
            .height(PICTURE.height)
            .center_x(PICTURE.width)
            .center_y(PICTURE.height)
            .style(|_| container::Style {
                background: Some(ui::BG.into()),
                ..container::Style::default()
            })
            .into(),
        };
        // (score, matched, face name, took) from the live check, else the last test
        let reading: Option<(f64, bool, String, String)> = match live {
            Some(e) => e.frame.as_ref().and_then(|f| f.score).map(|sc| {
                let name = e
                    .hint
                    .strip_prefix("Matches ")
                    .map(|m| {
                        m.rsplit_once(' ')
                            .map_or(m, |(n, _)| n)
                            .trim_matches(|c| c == '"' || c == '\u{201c}' || c == '\u{201d}')
                            .to_string()
                    })
                    .unwrap_or_default();
                (sc, sc >= needs, name, format!("{} pictures", e.frames))
            }),
            None => match &self.face_test {
                Some(Ok(r)) => Some((
                    r.score,
                    r.matched,
                    model_name(s, &r.model).to_string(),
                    format!("{:.2} s", f64::from(r.elapsed_ms) / 1000.0),
                )),
                _ => None,
            },
        };
        let mut side = Column::new()
            .spacing(10)
            .width(Fill)
            .push(ui::label("Similarity"));
        match &reading {
            Some((score, matched, name, _)) => {
                side = side.push(
                    row![
                        ui::big(format!("{score:.2}"), 56),
                        text("/ 1").size(20).font(ui::BOLD).color(ui::MUTED)
                    ]
                    .spacing(8)
                    .align_y(iced::Bottom),
                );
                side = side.push(if *matched {
                    row![
                        text("Match").size(16).font(ui::BOLD).color(ui::OK),
                        text(if name.is_empty() {
                            String::new()
                        } else {
                            format!("· {name}")
                        })
                        .size(16),
                    ]
                    .spacing(6)
                } else {
                    row![text("No match").size(16).font(ui::BOLD).color(ui::WARN)]
                });
            }
            None => {
                side = side.push(ui::big("—", 56).color(ui::FAINT)).push(ui::note(
                    "Test once, or check the camera, to see how well your face matches.",
                ));
            }
        }
        side = side
            .push(ui::stripes(
                reading.as_ref().map_or(0.0, |r| r.0) as f32,
                Some(needs as f32),
            ))
            .push(row![
                ui::note("0"),
                space::horizontal(),
                text(format!("needs {needs:.2}")).size(12),
                space::horizontal(),
                ui::note("1"),
            ]);
        if let Some(e) = live
            && !e.hint.is_empty()
            && !e.hint.starts_with("Matches ")
        {
            side = side.push(text(e.hint.as_str()).size(13).color(ui::WARN));
        }
        match &self.face_test {
            Some(Err(e)) if live.is_none() => {
                side = side.push(text(e.as_str()).size(13).color(ui::BAD))
            }
            _ => {}
        }
        let fact = |k: &'a str, v: String| column![ui::label(k), ui::big(v, 20)].spacing(6);
        side = side.push(
            row![
                fact(
                    if live.is_some() { "Seen" } else { "Time" },
                    reading.as_ref().map_or("—".into(), |r| r.3.clone())
                ),
                fact("On", if s.npu { "NPU".into() } else { "CPU".into() }),
                fact("Faces", s.models.len().to_string()),
            ]
            .spacing(30),
        );
        let check = match live {
            Some(e) if !e.finished => ui::primary("Stop", Message::EnrollCancel),
            Some(_) => ui::primary("Check again", Message::FacePreview),
            None => ui::primary("Check camera", Message::FacePreview),
        };
        let test: Element<'_, Message> = if self.face_testing {
            ui::note("Look at the screen…").into()
        } else if live.is_some_and(|e| e.finished) {
            ui::secondary("Close", Message::EnrollCancel)
        } else {
            ui::secondary(
                "Test once",
                Message::FaceCall(FaceCall::Test(
                    s.settings.as_ref().map_or(2500, |x| x.timeout_ms),
                )),
            )
        };
        side = side.push(row![check, test].spacing(10).align_y(iced::Center));
        ui::card(row![camera, side].spacing(24))
    }

    /// Where face unlock is used: one tile each; a tile opens how to turn it on or off.
    fn targets<'a>(&'a self, s: &'a FaceState) -> Element<'a, Message> {
        let mut body = Column::new()
            .spacing(8)
            .push(ui::label("Use face unlock for"));
        for t in Target::ALL {
            let on = self.pam.get(&t).copied().unwrap_or(false);
            let lock_off = t == Target::LockScreen
                && s.settings.as_ref().and_then(|x| x.lock_screen) == Some(false);
            let (title, what, icon) = match t {
                Target::Sudo => ("sudo", "Commands in a terminal", Icon::Terminal),
                Target::Polkit => ("Admin prompts", "Password windows (polkit)", Icon::Shield),
                Target::LockScreen => (
                    "Lock screen",
                    if lock_off {
                        "Only after typing (unlock on sight is off)"
                    } else {
                        "Unlocks when you touch a key"
                    },
                    Icon::Lock,
                ),
                Target::Greeter => ("Login after boot", "Also opens the keyring", Icon::Power),
            };
            let tile = row![
                icon_box(icon, on),
                column![text(title).size(15).font(ui::BOLD), ui::note(what)].spacing(2),
                space::horizontal(),
                ui::badge(on, if on { "ON" } else { "OFF" }),
                text(if self.pam_open == Some(t) {
                    "⌄"
                } else {
                    "›"
                })
                .size(16)
                .color(ui::FAINT),
            ]
            .spacing(12)
            .align_y(iced::Center);
            body = body.push(ui::tile(
                button(tile)
                    .padding(0)
                    .width(Fill)
                    .on_press(Message::PamToggle(t))
                    .style(|_, _| button::Style {
                        text_color: ui::TEXT,
                        ..button::Style::default()
                    }),
                false,
            ));
        }
        body = body.push(ui::note(
            "Open a row to see how to turn it on or off. g14d never edits /etc/pam.d itself.",
        ));
        ui::card(body)
    }

    /// How to turn target `t` on or off (lines to run as root).
    fn pam_how(&self, t: Target) -> Element<'_, Message> {
        let on = self.pam.get(&t).copied().unwrap_or(false);
        let how = if on {
            format!(
                "# Remove the line with {} from {}",
                g14d_gui::face::MODULE,
                t.active_file().unwrap_or_else(|| t.file())
            )
        } else {
            t.instructions()
        };
        let mut block = Column::new()
            .spacing(10)
            .push(
                row![
                    ui::label(format!(
                        "{} {} · {}",
                        if on { "Turn off" } else { "Turn on" },
                        t.name(),
                        t.active_file().unwrap_or_else(|| t.file())
                    )),
                    space::horizontal(),
                    ui::link("Copy", Message::Copy(how.clone())),
                    ui::link("Close", Message::PamToggle(t)),
                ]
                .spacing(16),
            )
            .push(
                container(text(how).size(12).font(Font::MONOSPACE))
                    .padding(12)
                    .width(Fill)
                    .style(|_| container::Style {
                        background: Some(ui::BG.into()),
                        ..container::Style::default()
                    }),
            );
        if t == Target::Greeter && !on {
            block = block.push(ui::note(
                "Login also needs a one-time keyring setup, so a face login can open your saved passwords.",
            ));
        }
        block = block.push(ui::note(
            "Run these as root. The page reads the files back to show what is on.",
        ));
        ui::card(block)
    }

    fn faces<'a>(&'a self, s: &'a FaceState) -> Element<'a, Message> {
        let mut cards = Row::new().spacing(10);
        for m in &s.models {
            let last = s.recent.iter().find(|a| a.matched && a.detail == m.id);
            let body: Element<'_, Message> = match &self.face_rename {
                Some((id, name)) if *id == m.id => column![
                    text_input("Name", name)
                        .size(13)
                        .on_input(Message::RenameText)
                        .on_submit(Message::RenameCommit),
                    row![
                        ui::link("Save", Message::RenameCommit),
                        ui::link("Cancel", Message::RenameCancel)
                    ]
                    .spacing(14),
                ]
                .spacing(8)
                .into(),
                _ => {
                    let remove: Element<'_, Message> =
                        if self.face_remove.as_deref() == Some(m.id.as_str()) {
                            ui::link(
                                "Remove for good",
                                Message::FaceCall(FaceCall::Remove(m.id.clone())),
                            )
                        } else {
                            ui::link("Remove", Message::RemoveAsk(m.id.clone()))
                        };
                    column![
                        icon_box(Icon::Person, false),
                        text(m.name.as_str()).size(15).font(ui::BOLD),
                        ui::note(if m.samples > 0 {
                            format!("{} · {} views", m.look.title(), m.samples)
                        } else {
                            m.look.title().to_string()
                        }),
                        ui::note(format!("Added {}", short_date(m.created))),
                        ui::note(last.map_or("No match yet".into(), |a| format!(
                            "Last match {:.2}",
                            a.score
                        ))),
                        row![
                            ui::link("Rename", Message::RenameStart(m.id.clone(), m.name.clone())),
                            remove
                        ]
                        .spacing(14),
                    ]
                    .spacing(5)
                    .into()
                }
            };
            cards = cards.push(container(ui::tile(body, false)).width(Fill));
        }
        // only one of glasses on / off enrolled: matching the other way drops (measured p50 0.61–0.67 against 0.69–0.80)
        let missing = face::missing_look(&s.models)
            .filter(|_| s.models.len() < MAX_FACES)
            .map(|l| -> Element<'_, Message> {
                let (now, add) = match l {
                    Look::NoGlasses => ("with glasses", "Add the look without glasses"),
                    _ => ("without glasses", "Add the look with glasses"),
                };
                row![
                    ui::note(format!(
                        "Your face is enrolled only {now}. If you also unlock the other way, add that look: it matches more surely."
                    ))
                    .width(Fill),
                    ui::link(add, Message::EnrollOpenLook(l)),
                ]
                .spacing(14)
                .align_y(iced::Center)
                .into()
            });
        if s.models.len() < MAX_FACES {
            cards = cards.push(
                button(
                    column![
                        text("+").size(28).color(ui::ACCENT),
                        text("Add a face").size(14),
                        ui::note("10 s at the camera"),
                    ]
                    .spacing(4)
                    .align_x(iced::Center),
                )
                .width(Fill)
                .height(150)
                .padding(10)
                .on_press(Message::EnrollOpen)
                .style(|_, status| button::Style {
                    background: matches!(status, button::Status::Hovered)
                        .then_some(ui::RAISED.into()),
                    text_color: ui::TEXT,
                    border: Border {
                        color: ui::LINE,
                        width: 1.5,
                        radius: 0.0.into(),
                    },
                    ..button::Style::default()
                }),
            );
        }
        let mut body = column![
            row![
                ui::label("Faces"),
                space::horizontal(),
                ui::label(format!("{} of {MAX_FACES}", s.models.len()))
            ],
            cards.align_y(iced::Top),
        ]
        .spacing(14);
        if let Some(m) = missing {
            body = body.push(m);
        }
        ui::card(body)
    }

    /// Strictness, how long to look, unlock on sight; "More" opens the sliders.
    fn quick_settings<'a>(&'a self, s: &'a FaceState) -> Element<'a, Message> {
        let Some(v) = s.settings.clone() else {
            return ui::card(ui::note("The service did not report its settings."));
        };
        let set = |k: &'a str, d: String, ctl: Element<'a, Message>| -> Element<'a, Message> {
            row![
                column![text(k).size(14), ui::note(d)]
                    .spacing(2)
                    .width(Fill),
                ctl
            ]
            .spacing(10)
            .align_y(iced::Center)
            .into()
        };
        let strict = {
            let v = v.clone();
            let near = [0.40, 0.50, 0.60]
                .into_iter()
                .min_by(|a, b| (a - v.threshold).abs().total_cmp(&(b - v.threshold).abs()));
            container(ui::segmented(
                [
                    (0.40, "Relaxed".to_string()),
                    (0.50, "Balanced".into()),
                    (0.60, "Strict".into()),
                ],
                near.filter(|n| (n - v.threshold).abs() < 0.005),
                move |t| {
                    Message::FaceSettings(Settings {
                        threshold: t,
                        ..v.clone()
                    })
                },
            ))
            .width(220)
        };
        let look = {
            let v = v.clone();
            container(ui::segmented(
                [
                    (1500u32, "1.5 s".to_string()),
                    (2500, "2.5 s".into()),
                    (4000, "4 s".into()),
                ],
                Some(v.timeout_ms),
                move |ms| {
                    Message::FaceSettings(Settings {
                        timeout_ms: ms,
                        ..v.clone()
                    })
                },
            ))
            .width(170)
        };
        let mut body = column![
            set(
                "Strictness",
                format!("Needs {:.2}", v.threshold),
                strict.into()
            ),
            set("Look for", "Then ask for the password".into(), look.into()),
        ]
        .spacing(14);
        if let Some(on) = v.lock_screen {
            let v2 = v.clone();
            body = body.push(set(
                "Unlock on sight",
                "Locked screen: a key press looks for you".into(),
                toggler(on)
                    .on_toggle(move |on| {
                        Message::FaceSettings(Settings {
                            lock_screen: Some(on),
                            ..v2.clone()
                        })
                    })
                    .into(),
            ));
        }
        body = body.push(row![
            ui::note("Changes ask for an administrator password."),
            space::horizontal(),
            ui::link(
                if self.face_advanced { "Less" } else { "More" },
                Message::FaceAdvanced
            ),
        ]);
        ui::card(body)
    }
}

/// Chips along the top: what the service found.
fn status_chips(s: &FaceState) -> Element<'_, Message> {
    let chip = |ok: bool, words: String| -> Element<'_, Message> {
        ui::plate(
            row![
                text("●").size(10).color(if ok { ui::OK } else { ui::BAD }),
                text(words).size(13).color(ui::TEXT)
            ]
            .spacing(8)
            .align_y(iced::Center),
            ui::CARD,
            iced::Color::TRANSPARENT,
            8.0,
            [8, 14],
        )
    };
    let backend = match s.backend.to_ascii_lowercase().as_str() {
        "" => "loads when needed".to_string(),
        "busy" => "in use".to_string(),
        _ => "ready".to_string(),
    };
    let mut r = Row::new()
        .spacing(8)
        .push(
            container(chip(
                s.npu,
                if s.npu {
                    format!("NPU · {backend}")
                } else {
                    "CPU (no NPU)".into()
                },
            ))
            .width(Length::Shrink),
        )
        .push(
            container(chip(
                s.camera,
                if s.camera {
                    "IR camera".into()
                } else {
                    "No IR camera".into()
                },
            ))
            .width(Length::Shrink),
        )
        .push(
            container(chip(
                s.models_ok,
                if s.models_ok {
                    "Models".into()
                } else {
                    "Models missing".into()
                },
            ))
            .width(Length::Shrink),
        );
    if let Some(k) = s.keyring {
        r = r.push(
            container(chip(
                k,
                if k {
                    "Keyring on face".into()
                } else {
                    "Keyring on password".into()
                },
            ))
            .width(Length::Shrink),
        );
    }
    if !s.version.is_empty() {
        r = r
            .push(space::horizontal())
            .push(ui::note(format!("g14d-faced {}", s.version)));
    }
    r.align_y(iced::Center).into()
}

/// The last attempts the service saw.
fn recent(s: &FaceState) -> Element<'_, Message> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mut body = Column::new().spacing(0).push(ui::label("Recent"));
    if s.recent.is_empty() {
        body = body
            .push(container(ui::note("No attempts since the service started.")).padding([12, 0]));
    }
    for a in s.recent.iter().take(5) {
        let result: Element<'_, Message> = if a.matched {
            text(format!("{:.2} s", f64::from(a.elapsed_ms) / 1000.0))
                .size(13)
                .font(ui::BOLD)
                .color(ui::OK)
                .into()
        } else if a.score > 0.0 {
            ui::note("password").into()
        } else {
            ui::note(if a.detail.is_empty() {
                "no face"
            } else {
                a.detail.as_str()
            })
            .into()
        };
        body = body.push(ui::rule()).push(
            row![
                text(a.what()).size(13).width(Fill),
                ui::note(ago(now, a.at)).width(64),
                text(if a.score > 0.0 {
                    format!("{:.2}", a.score)
                } else {
                    "—".into()
                })
                .size(13)
                .color(if a.matched { ui::TEXT } else { ui::WARN })
                .width(40),
                container(result).width(76).align_x(iced::Right),
            ]
            .spacing(8)
            .padding([9, 0])
            .align_y(iced::Center),
        );
    }
    ui::card(body)
}

/// "now", "5 min", "2 h", "3 d".
fn ago(now: u64, at: u64) -> String {
    let d = now.saturating_sub(at);
    match d {
        0..60 => "now".into(),
        60..3600 => format!("{} min", d / 60),
        3600..86_400 => format!("{} h", d / 3600),
        _ => format!("{} d", d / 86_400),
    }
}

/// "11 Dec" (UTC).
fn short_date(unix: u64) -> String {
    let d = date(unix);
    let (m, day) = (&d[5..7], d[8..10].trim_start_matches('0'));
    let name = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ][m.parse::<usize>().unwrap_or(1).clamp(1, 12) - 1];
    format!("{day} {name}")
}

#[derive(Debug, Clone, Copy)]
enum Icon {
    Terminal,
    Shield,
    Lock,
    Power,
    Person,
}

/// A square icon box: red when `on`.
fn icon_box<'a>(icon: Icon, on: bool) -> Element<'a, Message> {
    container(Canvas::new(IconArt(icon)).width(18).height(18))
        .padding(8)
        .style(move |_| container::Style {
            background: Some(if on { ui::ACCENT } else { ui::LINE }.into()),
            ..container::Style::default()
        })
        .into()
}

struct IconArt(Icon);

impl<M> canvas::Program<M> for IconArt {
    type State = ();
    fn draw(
        &self,
        _: &(),
        renderer: &Renderer,
        _: &Theme,
        bounds: Rectangle,
        _: Cursor,
    ) -> Vec<Geometry> {
        let mut pen = Pen::new(renderer, bounds.size());
        let k = bounds.width / 24.0;
        let p = |x: f32, y: f32| Point::new(x * k, y * k);
        let st = Stroke::default().with_color(ui::TEXT).with_width(1.8);
        let path = Path::new(|b| match self.0 {
            Icon::Terminal => {
                b.move_to(p(4.0, 6.0));
                b.line_to(p(10.0, 12.0));
                b.line_to(p(4.0, 18.0));
                b.move_to(p(12.0, 18.0));
                b.line_to(p(20.0, 18.0));
            }
            Icon::Shield => {
                b.move_to(p(12.0, 3.0));
                b.line_to(p(19.0, 6.0));
                b.line_to(p(19.0, 12.0));
                b.quadratic_curve_to(p(19.0, 18.0), p(12.0, 21.0));
                b.quadratic_curve_to(p(5.0, 18.0), p(5.0, 12.0));
                b.line_to(p(5.0, 6.0));
                b.close();
            }
            Icon::Lock => {
                b.rectangle(p(5.0, 11.0), Size::new(14.0 * k, 10.0 * k));
                b.move_to(p(8.0, 11.0));
                b.line_to(p(8.0, 8.0));
                b.arc(canvas::path::Arc {
                    center: p(12.0, 8.0),
                    radius: 4.0 * k,
                    start_angle: iced::Radians(std::f32::consts::PI),
                    end_angle: iced::Radians(2.0 * std::f32::consts::PI),
                });
                b.line_to(p(16.0, 11.0));
            }
            Icon::Power => {
                b.move_to(p(12.0, 3.0));
                b.line_to(p(12.0, 12.0));
                b.arc(canvas::path::Arc {
                    center: p(12.0, 13.0),
                    radius: 8.0 * k,
                    start_angle: iced::Radians(-1.0),
                    end_angle: iced::Radians(std::f32::consts::PI + 1.0),
                });
            }
            Icon::Person => {
                b.circle(p(12.0, 9.0), 4.0 * k);
                b.move_to(p(4.0, 21.0));
                b.quadratic_curve_to(p(12.0, 11.0), p(20.0, 21.0));
            }
        });
        pen.stroke(&path, st);
        vec![pen.into_geometry()]
    }
}

impl App {
    fn recognition<'a>(&'a self, s: &'a FaceState) -> Element<'a, Message> {
        let Some(saved) = &s.settings else {
            return ui::section(
                "Recognition",
                None,
                ui::note("The service did not report its settings."),
            );
        };
        if !self.face_advanced {
            return ui::section(
                "Recognition",
                Some(ui::link("Show", Message::FaceAdvanced)),
                ui::note("How strict matching is, and how long to look for a face."),
            );
        }
        let v = self.face_draft.clone().unwrap_or_else(|| saved.clone());
        let threshold = {
            let v = v.clone();
            move |t: f64| {
                Message::FaceDraft(Settings {
                    threshold: t,
                    ..v.clone()
                })
            }
        };
        let timeout = {
            let v = v.clone();
            move |ms: u32| {
                Message::FaceDraft(Settings {
                    timeout_ms: ms,
                    ..v.clone()
                })
            }
        };
        let warm = {
            let v = v.clone();
            move |m: u32| {
                Message::FaceDraft(Settings {
                    warm_minutes: m,
                    ..v.clone()
                })
            }
        };
        let lock = v.lock_screen.map(|on| {
            let v = v.clone();
            column![
                toggler(on)
                    .label("Unlock the lock screen when it sees you")
                    .text_size(13)
                    .on_toggle(move |on| Message::FaceSettings(Settings {
                        lock_screen: Some(on),
                        ..v.clone()
                    })),
                ui::note(
                    "While the screen is locked, a key press, a touch or opening the lid looks for your face. Locking does not unlock at once.",
                ),
            ]
            .spacing(6)
        });
        let body = column![
            column![
                row![
                    ui::label("Matching"),
                    iced::widget::space::horizontal(),
                    ui::value(strictness(v.threshold)),
                ],
                slider(0.30..=0.80, v.threshold, threshold)
                    .step(0.01)
                    .on_release(Message::FaceDraftRelease),
                row![
                    ui::note("Lenient"),
                    iced::widget::space::horizontal(),
                    ui::note("Strict")
                ],
            ]
            .spacing(6),
            column![
                row![
                    ui::label("Look for a face for"),
                    iced::widget::space::horizontal(),
                    ui::value(format!("{:.1} s", f64::from(v.timeout_ms) / 1000.0)),
                ],
                slider(1000..=5000, v.timeout_ms, timeout)
                    .step(250u32)
                    .on_release(Message::FaceDraftRelease),
            ]
            .spacing(6),
            column![
                row![
                    ui::label("Keep the service ready after use"),
                    iced::widget::space::horizontal(),
                    ui::value(if v.warm_minutes == 0 {
                        "no".to_string()
                    } else {
                        format!("{} min", v.warm_minutes)
                    }),
                ],
                slider(0..=30, v.warm_minutes, warm)
                    .step(1u32)
                    .on_release(Message::FaceDraftRelease),
                ui::note("Faster the next time, but the service stays in memory meanwhile."),
            ]
            .spacing(6),
            ui::note("These apply to every user and ask for an administrator password."),
        ]
        .push(lock.unwrap_or_else(|| column![]))
        .spacing(14);
        ui::section(
            "Recognition",
            Some(ui::link("Hide", Message::FaceAdvanced)),
            body,
        )
    }
}

fn model_name<'a>(s: &'a FaceState, id: &'a str) -> &'a str {
    s.models
        .iter()
        .find(|m| m.id == id)
        .map_or(id, |m| m.name.as_str())
}

/// A 0–1 bar of `score` with a tick where `threshold` is.
fn meter<'a>(score: f64, threshold: f64) -> Element<'a, Message> {
    Canvas::new(Meter { score, threshold })
        .width(Fill)
        .height(14)
        .into()
}

struct Meter {
    score: f64,
    threshold: f64,
}

impl<M> canvas::Program<M> for Meter {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut pen = Pen::new(renderer, bounds.size());
        let (w, h) = (bounds.width, bounds.height);
        pen.fill(
            &Path::rounded_rectangle(Point::new(0.0, 4.0), Size::new(w, 6.0), 3.0.into()),
            ui::RAISED,
        );
        let x = (self.score.clamp(0.0, 1.0) as f32) * w;
        let ok = self.score >= self.threshold;
        pen.fill(
            &Path::rounded_rectangle(Point::new(0.0, 4.0), Size::new(x, 6.0), 3.0.into()),
            if ok { ui::OK } else { ui::WARN },
        );
        let t = (self.threshold.clamp(0.0, 1.0) as f32) * w;
        pen.stroke(
            &Path::line(Point::new(t, 0.0), Point::new(t, h)),
            Stroke::default().with_color(ui::TEXT).with_width(2.0),
        );
        vec![pen.into_geometry()]
    }
}

/// The face box over the camera picture.
struct FaceBox {
    size: (u32, u32),
    face: Option<[u32; 4]>,
    good: bool,
}

impl<M> canvas::Program<M> for FaceBox {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut pen = Pen::new(renderer, bounds.size());
        if let Some([x, y, w, h]) = self.face {
            let sx = bounds.width / self.size.0.max(1) as f32;
            let sy = bounds.height / self.size.1.max(1) as f32;
            // corner brackets, red (amber while the face is too small)
            let (x0, y0) = (x as f32 * sx, y as f32 * sy);
            let (x1, y1) = (x0 + w as f32 * sx, y0 + h as f32 * sy);
            let c = ((x1 - x0).min(y1 - y0) * 0.22).max(8.0);
            let br = Path::new(|b| {
                for (px, py, dx, dy) in [
                    (x0, y0, 1.0, 1.0),
                    (x1, y0, -1.0, 1.0),
                    (x0, y1, 1.0, -1.0),
                    (x1, y1, -1.0, -1.0),
                ] {
                    b.move_to(Point::new(px + dx * c, py));
                    b.line_to(Point::new(px, py));
                    b.line_to(Point::new(px, py + dy * c));
                }
            });
            pen.stroke(
                &br,
                Stroke::default()
                    .with_color(if self.good { ui::ACCENT } else { ui::WARN })
                    .with_width(2.5),
            );
        }
        vec![pen.into_geometry()]
    }
}

/// Whether the face is big enough in the picture (the service wants 80 px of 640).
fn good_size(f: &Shown) -> bool {
    f.face.is_some_and(|b| b[2] * 8 >= f.width)
}

/// How the face sits in the picture.
fn distance(f: &Shown) -> &'static str {
    match f.face {
        None => "not seen",
        Some(_) if !good_size(f) => "seen, move closer",
        Some([_, _, w, _]) if w * 2 > f.width => "seen, a little too close",
        Some(_) => "seen, good distance",
    }
}

/// The camera picture with the face box, or a placeholder until pictures come.
fn picture(e: &Enroll) -> Element<'_, Message> {
    if let Some(f) = &e.frame {
        return stack![
            image(f.picture.clone())
                .width(PICTURE.width)
                .height(PICTURE.height)
                .border_radius(12.0),
            Canvas::new(FaceBox {
                size: (f.width, f.height),
                face: f.face,
                good: good_size(f),
            })
            .width(PICTURE.width)
            .height(PICTURE.height),
        ]
        .into();
    }
    let waited = e.started.is_some_and(|t| t.elapsed().as_secs() >= 3);
    let words = if waited {
        "This g14d-faced does not send the camera picture yet. Follow the hints on the right."
    } else {
        "Waiting for the camera…"
    };
    container(ui::note(words))
        .padding(24)
        .width(PICTURE.width)
        .height(PICTURE.height)
        .center_x(PICTURE.width)
        .center_y(PICTURE.height)
        .style(|_| container::Style {
            background: Some(ui::BG.into()),
            border: Border {
                radius: 12.0.into(),
                color: ui::LINE,
                width: 1.0,
            },
            ..container::Style::default()
        })
        .into()
}

fn enrolling<'a>(e: &'a Enroll, s: &'a FaceState) -> Element<'a, Message> {
    if e.preview {
        return camera_check(e, s);
    }
    let Some(_job) = &e.job else {
        return naming(e, s);
    };
    let needed = e.needed.max(1);
    let step = (e.captured as usize * POSES.len() / needed as usize).min(POSES.len() - 1);
    let elapsed = e.started.map_or(0, |t| t.elapsed().as_secs());
    let hint_color = if e.hint.starts_with("Turn") {
        ui::OK
    } else {
        ui::WARN
    };
    let mut info = column![
        ui::note(format!("Step {} of {}", step + 1, POSES.len())),
        text(POSES[step]).size(18),
        text(if e.hint.is_empty() {
            "Starting the camera…"
        } else {
            e.hint.as_str()
        })
        .size(14)
        .color(hint_color),
        row![
            progress_bar(0.0..=needed as f32, e.captured as f32).girth(6),
            ui::note(format!("{} of {}", e.captured, needed)),
        ]
        .spacing(12)
        .align_y(iced::Center),
        ui::fact(
            "Views kept",
            ui::value(format!("{} of {needed}", e.captured))
        ),
        ui::fact(
            "Time",
            ui::value(format!("{elapsed} s of at most {ENROLL_SECS} s")),
        ),
    ]
    .spacing(10)
    .width(Fill);
    if let Some(f) = &e.frame {
        info = info.push(ui::fact("Face", ui::value(distance(f))));
    }
    info = info.push(ui::note(
        "A view is kept only when your face is lit by the IR light, close enough, and different from the last one.",
    ));
    info = info.push(ui::link("Cancel", Message::EnrollCancel));
    if let Some(err) = &e.error {
        info = info.push(text(err.as_str()).size(13).color(ui::BAD));
    }
    ui::section(
        "Adding a face",
        Some(ui::note(e.name.as_str()).into()),
        row![picture(e), info].spacing(20),
    )
}

/// Before an enrollment: the name (presets or typed) and what is about to happen.
fn naming<'a>(e: &'a Enroll, s: &'a FaceState) -> Element<'a, Message> {
    let start = (!e.name.trim().is_empty())
        .then(|| Message::FaceCall(FaceCall::StartEnroll(e.name.trim().to_string(), e.look)));
    let looks = row([Look::Glasses, Look::NoGlasses, Look::Other]
        .map(|l| ui::chip(l.title().to_string(), e.look == l, Message::EnrollLook(l))))
    .spacing(8);
    let enrolled: Vec<&str> = [Look::Glasses, Look::NoGlasses]
        .into_iter()
        .filter(|l| s.models.iter().any(|m| m.look == *l))
        .map(|l| l.title())
        .collect();
    let mut start_button = button(text("Start").size(13)).padding([6, 14]);
    if let Some(m) = start {
        start_button = start_button.on_press(m);
    }
    let used = |p: &str| s.models.iter().any(|m| m.name.eq_ignore_ascii_case(p));
    let presets = row(NAME_PRESETS.iter().filter(|p| !used(p)).map(|p| {
        ui::chip(
            p.to_string(),
            e.name == *p,
            Message::EnrollName(p.to_string()),
        )
    }))
    .spacing(8)
    .wrap();
    let taken: Vec<&str> = s.models.iter().map(|m| m.name.as_str()).collect();
    let mut body = column![
        ui::label("Look"),
        looks,
        ui::note(match (e.look, enrolled.is_empty()) {
            (Look::Other, _) => "Something else that changes your face, for example a hat or headphones.".to_string(),
            (_, true) => "If you wear glasses only sometimes, add one face with them and one without: a face enrolled one way matches the other way worse.".to_string(),
            (_, false) => format!("Enrolled: {}. Recognition takes the best match of all your faces.", enrolled.join(", ")),
        }),
        ui::label("Name"),
        presets,
        text_input("Or type a name", &e.name)
            .size(13)
            .on_input(Message::EnrollName),
        ui::note(if taken.is_empty() {
            "The name is only for you, to tell faces apart later.".to_string()
        } else {
            format!("Already added: {}.", taken.join(", "))
        }),
        ui::label("What happens"),
        ui::note("1. You are asked for your password (polkit)."),
        ui::note("2. The IR camera turns on; its light may blink."),
        ui::note(format!(
            "3. Look at the screen and turn your head a little. It keeps 10 different views: about 5 s, at most {ENROLL_SECS} s."
        )),
        ui::note("4. Only numbers describing your face are saved, never pictures. Then the camera turns off."),
        ui::note(match e.look {
            Look::Glasses => "Put your glasses on now and sit as you usually do.",
            Look::NoGlasses => "Take your glasses off now and sit as you usually do.",
            Look::Other => "Sit as you usually do. Add one face for each look that changes your face.",
        }),
        row![start_button, ui::link("Cancel", Message::EnrollCancel)]
            .spacing(16)
            .align_y(iced::Center),
    ]
    .spacing(10);
    if let Some(err) = &e.error {
        body = body.push(text(err.as_str()).size(13).color(ui::BAD));
    }
    ui::section("Add a face", None, body)
}

fn camera_check<'a>(e: &'a Enroll, s: &'a FaceState) -> Element<'a, Message> {
    let needs = s.settings.as_ref().map_or(0.5, |x| x.threshold);
    let elapsed = e.started.map_or(0, |t| t.elapsed().as_secs());
    let title = if e.finished {
        "Camera check finished"
    } else if e.job.is_some() {
        "Look at the screen"
    } else {
        "Starting the camera…"
    };
    let mut info = Column::new()
        .spacing(10)
        .width(Fill)
        .push(text(title).size(18));
    // "Matches Glasses 0.93": the name goes in the Match line; any other hint is advice ("Move closer").
    let matched = e
        .hint
        .strip_prefix("Matches ")
        .map(|m| m.rsplit_once(' ').map_or(m, |(name, _)| name));
    if matched.is_none() && !e.hint.is_empty() {
        info = info.push(text(e.hint.as_str()).size(14).color(ui::WARN));
    }
    if let Some(f) = &e.frame {
        info = info.push(ui::fact("Face", ui::value(distance(f))));
        match f.score {
            Some(score) => {
                let ok = score >= needs;
                info = info
                    .push(ui::fact(
                        "Match",
                        ui::status(
                            ok,
                            match (ok, matched) {
                                (true, Some(name)) => {
                                    format!("{score:.2}, \u{201c}{name}\u{201d}, would unlock")
                                }
                                (true, None) => format!("{score:.2}, would unlock"),
                                (false, _) => format!("{score:.2}, would not unlock"),
                            },
                        ),
                    ))
                    .push(meter(score, needs))
                    .push(ui::note(format!(
                        "A match needs {needs:.2} (the white line)."
                    )));
            }
            None if s.models.is_empty() => {
                info = info.push(ui::note("Add a face to see how well it matches."));
            }
            None => {}
        }
        info = info.push(ui::fact(
            "Pictures",
            ui::value(format!("{} in {elapsed} s", e.frames)),
        ));
    }
    info = info.push(ui::note(
        "The picture comes from the IR camera: black and white, lit by its own IR light. It is shown here only, never saved.",
    ));
    let again: Element<'_, Message> = if e.finished {
        ui::link("Check again", Message::FacePreview)
    } else {
        iced::widget::space::horizontal().width(0).into()
    };
    info = info.push(
        row![
            ui::secondary(
                if e.finished { "Close" } else { "Stop" },
                Message::EnrollCancel
            ),
            again,
        ]
        .spacing(16)
        .align_y(iced::Center),
    );
    if let Some(err) = &e.error {
        info = info.push(text(err.as_str()).size(13).color(ui::BAD));
    }
    ui::section("Camera check", None, row![picture(e), info].spacing(20))
}

fn strictness(threshold: f64) -> &'static str {
    match threshold {
        t if t < 0.42 => "lenient",
        t if t < 0.58 => "balanced",
        _ => "strict",
    }
}

/// `yyyy-mm-dd` (UTC) from unix seconds.
fn date(unix: u64) -> String {
    // Howard Hinnant's civil_from_days.
    let z = (unix / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn unavailable(why: &Unavailable) -> Element<'_, Message> {
    let (state, intro) = match why {
        Unavailable::NotRunning | Unavailable::NotInstalled => (
            "● Not installed",
            "The face service (g14d-faced) isn't installed yet.".to_string(),
        ),
        Unavailable::Denied(e) | Unavailable::Failed(e) => ("● Error", e.clone()),
    };
    let body = column![
        text(intro).size(13),
        ui::note(
            "Once it is, this page adds your face from the IR camera, tests recognition, and shows how to use it for sudo, admin prompts, the lock screen and login. Recognition runs on the NPU.",
        ),
        ui::secondary("Try again", Message::Nav(Page::FaceUnlock)),
    ]
    .spacing(10);
    ui::section("Face unlock", Some(ui::status(false, state)), body)
}

/// The login keyring section's state: what is open and what is being typed.
#[derive(Debug, Clone, Default)]
pub struct Keyring {
    pub step: KeyringStep,
    pub error: Option<String>,
    pub pam_open: bool,
}

#[derive(Debug, Clone, Default)]
pub enum KeyringStep {
    #[default]
    Idle,
    /// Moving to face login: the keyring's current password.
    Enable {
        password: String,
    },
    /// Moving back: the new password, twice.
    Disable {
        password: String,
        again: String,
    },
    Working(&'static str),
    /// The recovery key on screen.
    Key(String),
    /// Moving back failed after the service forgot the sealed password: this is the only copy.
    OnlyCopy(String),
}

#[derive(Debug, Clone)]
pub enum KeyringMsg {
    ShowKey,
    StartEnable,
    StartDisable,
    Password(String),
    Again(String),
    Submit,
    Close,
    TogglePam,
    KeyShown(Result<String, String>),
    Enabled(Result<String, String>),
    Disabled(Result<(), DisableError>),
}

impl App {
    pub(super) fn keyring_update(&mut self, m: KeyringMsg) -> Task<Message> {
        let k = &mut self.keyring;
        let wrap = |m: KeyringMsg| Message::Keyring(m);
        let buses = self
            .buses
            .as_ref()
            .map(|b| (face::bus(b), b.session.clone()));
        match m {
            KeyringMsg::TogglePam => k.pam_open = !k.pam_open,
            KeyringMsg::Close => {
                k.step = KeyringStep::Idle;
                k.error = None;
            }
            KeyringMsg::StartEnable => {
                k.step = KeyringStep::Enable {
                    password: String::new(),
                };
                k.error = None;
            }
            KeyringMsg::StartDisable => {
                k.step = KeyringStep::Disable {
                    password: String::new(),
                    again: String::new(),
                };
                k.error = None;
            }
            KeyringMsg::Password(p) => match &mut k.step {
                KeyringStep::Enable { password } | KeyringStep::Disable { password, .. } => {
                    *password = p;
                }
                _ => {}
            },
            KeyringMsg::Again(p) => {
                if let KeyringStep::Disable { again, .. } = &mut k.step {
                    *again = p;
                }
            }
            KeyringMsg::ShowKey => {
                let Some((sys, _)) = buses else {
                    return Task::none();
                };
                k.error = None;
                k.step = KeyringStep::Working("Asking g14d-faced for the recovery key…");
                return Task::perform(keyring::recovery_key(sys), move |r| {
                    wrap(KeyringMsg::KeyShown(r))
                });
            }
            KeyringMsg::Submit => {
                let Some((sys, ses)) = buses else {
                    return Task::none();
                };
                match std::mem::take(&mut k.step) {
                    KeyringStep::Enable { password } if !password.is_empty() => {
                        k.error = None;
                        k.step = KeyringStep::Working("Moving the keyring to face login…");
                        return Task::perform(keyring::enable(sys, ses, password), move |r| {
                            wrap(KeyringMsg::Enabled(r))
                        });
                    }
                    KeyringStep::Disable { password, again }
                        if password.is_empty() || password != again =>
                    {
                        k.error = Some("The two passwords differ.".into());
                        k.step = KeyringStep::Disable { password, again };
                    }
                    KeyringStep::Disable { password, .. } => {
                        k.error = None;
                        k.step = KeyringStep::Working("Moving the keyring back to your password…");
                        return Task::perform(keyring::disable(sys, ses, password), move |r| {
                            wrap(KeyringMsg::Disabled(r))
                        });
                    }
                    other => k.step = other,
                }
            }
            KeyringMsg::KeyShown(r) | KeyringMsg::Enabled(r) => {
                let enabled = matches!(k.step, KeyringStep::Working(w) if w.starts_with("Moving"));
                match r {
                    Ok(key) => k.step = KeyringStep::Key(key),
                    Err(e) => {
                        k.step = KeyringStep::Idle;
                        k.error = Some(e);
                    }
                }
                if enabled {
                    return self.reload(super::Reload::Face);
                }
            }
            KeyringMsg::Disabled(r) => {
                match r {
                    Ok(()) => k.step = KeyringStep::Idle,
                    Err(e) => {
                        k.error = Some(e.message);
                        k.step = match e.only_copy {
                            Some(key) => KeyringStep::OnlyCopy(key),
                            None => KeyringStep::Idle,
                        };
                    }
                }
                return self.reload(super::Reload::Face);
            }
        }
        Task::none()
    }

    pub(super) fn keyring_section<'a>(&'a self, s: &'a FaceState) -> Option<Element<'a, Message>> {
        let on = s.keyring?;
        let k = &self.keyring;
        let msg = Message::Keyring;
        let in_pam = keyring::in_greetd();
        let mut body = Column::new().spacing(10).push(ui::fact(
            "Now",
            ui::status(
                on,
                if on {
                    "opens with your face login (TPM)"
                } else {
                    "opens with your password"
                },
            ),
        ));
        body = body.push(ui::note(
            "The GNOME keyring holds saved passwords (browsers, Wi-Fi, apps). On face login it gets a long random password that g14d-faced keeps sealed in this laptop's TPM, so a face login can open it too. It stays the same keyring.",
        ));
        if on && !in_pam {
            body = body.push(
                text(
                    "/etc/pam.d/greetd does not pass the sealed password on yet, so at the next login the keyring will ask for a password: type the recovery key. Set up login below to fix it.",
                )
                .size(13)
                .color(ui::BAD),
            );
        }
        let secure = |placeholder: &'a str, value: &'a str, on_input: fn(String) -> KeyringMsg| {
            text_input(placeholder, value)
                .secure(true)
                .size(13)
                .on_input(move |v| Message::Keyring(on_input(v)))
                .on_submit(Message::Keyring(KeyringMsg::Submit))
        };
        match &k.step {
            KeyringStep::Idle => {
                let mut actions = row![].spacing(14).align_y(iced::Center);
                if on {
                    actions = actions
                        .push(ui::secondary("Show recovery key", msg(KeyringMsg::ShowKey)))
                        .push(ui::link(
                            "Move back to a password",
                            msg(KeyringMsg::StartDisable),
                        ));
                } else {
                    actions = actions.push(ui::secondary(
                        "Use with face login",
                        msg(KeyringMsg::StartEnable),
                    ));
                }
                body = body.push(actions);
            }
            KeyringStep::Enable { password } => {
                body = body
                    .push(ui::label("The keyring's password now (usually your login password)"))
                    .push(secure("Keyring password", password, KeyringMsg::Password))
                    .push(ui::note(
                        "It is checked first; nothing changes if it is wrong. Then you are asked to authenticate for g14d-faced.",
                    ))
                    .push(
                        row![
                            ui::secondary("Use with face login", msg(KeyringMsg::Submit)),
                            ui::link("Cancel", msg(KeyringMsg::Close)),
                        ]
                        .spacing(14)
                        .align_y(iced::Center),
                    );
            }
            KeyringStep::Disable { password, again } => {
                body = body
                    .push(ui::label("New keyring password"))
                    .push(secure("New password", password, KeyringMsg::Password))
                    .push(secure("Again", again, KeyringMsg::Again))
                    .push(ui::note(
                        "Use your login password, so a password login keeps opening the keyring. g14d-faced then forgets the sealed one.",
                    ))
                    .push(
                        row![
                            ui::secondary("Move back to this password", msg(KeyringMsg::Submit)),
                            ui::link("Cancel", msg(KeyringMsg::Close)),
                        ]
                        .spacing(14)
                        .align_y(iced::Center),
                    );
            }
            KeyringStep::Working(what) => body = body.push(ui::note(*what)),
            KeyringStep::Key(key) => {
                body = body
                    .push(ui::label("Recovery key"))
                    .push(key_box(key))
                    .push(ui::note(
                        "Keep it in a password manager or on paper. If the TPM is cleared, type it at the keyring prompt.",
                    ))
                    .push(
                        row![
                            ui::secondary("Copy", Message::Copy(key.clone())),
                            ui::link("Hide", msg(KeyringMsg::Close)),
                        ]
                        .spacing(14)
                        .align_y(iced::Center),
                    );
            }
            KeyringStep::OnlyCopy(key) => {
                body = body
                    .push(
                        text("The keyring did not change, and g14d-faced has already forgotten its password. This is now the only copy: save it before closing.")
                            .size(14)
                            .color(ui::BAD),
                    )
                    .push(key_box(key))
                    .push(ui::note(
                        "The keyring opens with it. Change it later in Seahorse (Passwords and Keys), or try again here once it is saved.",
                    ))
                    .push(
                        row![
                            ui::secondary("Copy", Message::Copy(key.clone())),
                            ui::link("I saved it", msg(KeyringMsg::Close)),
                        ]
                        .spacing(14)
                        .align_y(iced::Center),
                    );
            }
        }
        if let Some(e) = &k.error {
            body = body.push(text(e.as_str()).size(13).color(ui::BAD));
        }
        // The greeter's PAM file, like the rows above.
        body = body.push(
            row![
                column![
                    text("Login (greetd) hands the password to the keyring").size(13),
                    ui::note("/etc/pam.d/greetd needs the g14d lines (packaging/face/greetd.pam)"),
                ]
                .spacing(2)
                .width(Fill),
                ui::status(in_pam, if in_pam { "On" } else { "Off" }),
                ui::link(
                    if k.pam_open {
                        "Hide"
                    } else if in_pam {
                        "Show"
                    } else {
                        "How to turn on"
                    },
                    msg(KeyringMsg::TogglePam)
                ),
            ]
            .spacing(16)
            .align_y(iced::Center),
        );
        if k.pam_open {
            let how = Target::Greeter.instructions();
            body = body.push(
                container(
                    column![
                        text(how.clone()).size(12).font(Font::MONOSPACE),
                        ui::link("Copy", Message::Copy(how)),
                    ]
                    .spacing(8),
                )
                .padding(10)
                .width(Fill)
                .style(|_| container::Style {
                    background: Some(ui::BG.into()),
                    border: Border {
                        radius: 8.0.into(),
                        ..Border::default()
                    },
                    ..container::Style::default()
                }),
            );
        }
        Some(ui::section("Login keyring", None, body))
    }
}

/// A secret in a monospace box, large enough to copy by hand.
fn key_box(key: &str) -> Element<'_, Message> {
    container(text(key).size(15).font(Font::MONOSPACE))
        .padding([10, 12])
        .width(Fill)
        .style(|_| container::Style {
            background: Some(ui::BG.into()),
            border: Border {
                radius: 8.0.into(),
                color: ui::LINE,
                width: 1.0,
            },
            ..container::Style::default()
        })
        .into()
}

#[cfg(test)]
mod tests {
    #[test]
    fn dates() {
        assert_eq!(super::date(0), "1970-01-01");
        assert_eq!(super::date(951_782_400), "2000-02-29");
        assert_eq!(super::date(1_797_000_000), "2026-12-11");
    }
}
