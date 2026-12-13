//! Face unlock page: status and test, enrolled faces, where face unlock is used (PAM), recognition settings.
//!
//! The service (`g14d-faced`, root) does the camera and the matching; this page only calls it. Enrolling and the
//! settings ask for a password through polkit.

use std::time::Instant;

use iced::mouse::Cursor;
use iced::widget::canvas::{self, Frame as Pen, Geometry, Path, Stroke};
use iced::widget::{
    Canvas, Column, button, column, container, image, progress_bar, row, slider, stack, text,
    text_input, toggler,
};
use iced::{Border, Element, Fill, Font, Point, Rectangle, Renderer, Size, Theme};

use super::{App, Message, Page};
use crate::ui;
use g14d_gui::dbus::Unavailable;
use g14d_gui::face::{self as face, FaceCall, FaceState, Frame, Settings, Target, TestResult};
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

/// The first name preset no face uses yet.
pub fn first_free_name(s: Option<&FaceState>) -> String {
    NAME_PRESETS
        .iter()
        .find(|p| s.is_none_or(|s| !s.models.iter().any(|m| m.name.eq_ignore_ascii_case(p))))
        .unwrap_or(&NAME_PRESETS[0])
        .to_string()
}

impl App {
    pub(super) fn face_unlock(&self) -> Element<'_, Message> {
        let s = match &self.face {
            None => return ui::card(ui::note("Looking for the face service…")),
            Some(Err(why)) => return unavailable(why),
            Some(Ok(s)) => s,
        };
        if let Some(e) = &self.enroll {
            return enrolling(e, s);
        }
        column![
            self.face_status(s),
            self.faces(s),
            self.targets(),
            self.keyring_section(s).unwrap_or_else(|| column![].into()),
            self.recognition(s),
            ui::section(
                "Good to know",
                None,
                column![
                    ui::note("Your password always works too: face unlock only goes first."),
                    ui::note(
                        "It does not work over SSH, with the lid closed, or while another app uses the camera."
                    ),
                    ui::note(
                        "It is a convenience, weaker than a password: there is no check yet that the face is a live person."
                    ),
                    ui::note("Only numbers describing your face are stored, never pictures."),
                ]
                .spacing(6),
            ),
        ]
        .spacing(12)
        .into()
    }

    fn face_status<'a>(&'a self, s: &'a FaceState) -> Element<'a, Message> {
        let yes_no = |ok: bool, yes: &'a str, no: &'a str| -> Element<'a, Message> {
            ui::status(ok, if ok { yes } else { no })
        };
        let backend = match s.backend.to_ascii_lowercase().as_str() {
            "" => "loads when needed (about a second)".to_string(),
            "busy" => "in use right now".to_string(),
            b => format!("ready on the {}", b.to_ascii_uppercase()),
        };
        let mut body = Column::new()
            .spacing(8)
            .push(ui::fact(
                "IR camera",
                yes_no(s.camera, "found", "not found"),
            ))
            .push(ui::fact(
                "Recognition runs on",
                ui::value(if s.npu {
                    "NPU"
                } else {
                    "CPU (NPU not available)"
                }),
            ))
            .push(ui::fact("Recognizer", ui::value(backend)))
            .push(ui::fact(
                "Models",
                yes_no(s.models_ok, "installed", "missing or damaged"),
            ));
        if let Some(t) = &s.settings {
            body = body.push(ui::fact(
                "A match needs",
                ui::value(format!(
                    "{:.2} similarity ({}), looking for {:.1} s",
                    t.threshold,
                    strictness(t.threshold),
                    f64::from(t.timeout_ms) / 1000.0
                )),
            ));
        }
        let test: Element<'_, Message> = if self.face_testing {
            ui::note("Look at the screen…").into()
        } else {
            ui::secondary(
                "Test recognition",
                Message::FaceCall(FaceCall::Test(
                    s.settings.as_ref().map_or(2500, |x| x.timeout_ms),
                )),
            )
        };
        body = body.push(
            row![
                ui::secondary("Check camera", Message::FacePreview),
                test,
                ui::note(
                    "Check camera shows what the camera sees and the live match. Nothing is saved."
                ),
            ]
            .spacing(14)
            .align_y(iced::Center),
        );
        match &self.face_test {
            Some(Err(e)) => body = body.push(text(e.as_str()).size(13).color(ui::BAD)),
            Some(Ok(r)) => body = body.push(test_result(r, s)),
            None => {}
        }
        if self.face_history.len() > 1 {
            let mut past = Column::new().spacing(2).push(ui::label("Earlier tests"));
            for r in self.face_history.iter().rev().skip(1).take(4) {
                past = past.push(ui::note(summary(r, s)));
            }
            body = body.push(past);
        }
        let version = ui::note(if s.version.is_empty() {
            String::new()
        } else {
            format!("g14d-faced {}", s.version)
        });
        ui::section("Status", Some(version.into()), body)
    }

    fn faces<'a>(&'a self, s: &'a FaceState) -> Element<'a, Message> {
        let mut body = Column::new().spacing(6);
        if s.models.is_empty() {
            body = body.push(text("No face added yet.").size(13));
        }
        for m in &s.models {
            let line: Element<'_, Message> = match &self.face_rename {
                Some((id, name)) if *id == m.id => row![
                    text_input("Name", name)
                        .size(13)
                        .on_input(Message::RenameText)
                        .on_submit(Message::RenameCommit),
                    ui::secondary("Save", Message::RenameCommit),
                    ui::link("Cancel", Message::RenameCancel),
                ]
                .spacing(10)
                .align_y(iced::Center)
                .into(),
                _ => {
                    let remove: Element<'_, Message> =
                        if self.face_remove.as_deref() == Some(m.id.as_str()) {
                            ui::secondary(
                                "Remove for good",
                                Message::FaceCall(FaceCall::Remove(m.id.clone())),
                            )
                        } else {
                            ui::link("Remove", Message::RemoveAsk(m.id.clone()))
                        };
                    row![
                        column![
                            text(m.name.as_str()).size(13),
                            ui::note(format!("Added {}", date(m.created)))
                        ]
                        .spacing(2)
                        .width(Fill),
                        ui::link("Rename", Message::RenameStart(m.id.clone(), m.name.clone())),
                        remove,
                    ]
                    .spacing(16)
                    .align_y(iced::Center)
                    .into()
                }
            };
            body = body.push(container(line).padding([8, 10]).width(Fill).style(|_| {
                container::Style {
                    background: Some(ui::RAISED.into()),
                    border: Border {
                        radius: 8.0.into(),
                        ..Border::default()
                    },
                    ..container::Style::default()
                }
            }));
        }
        let add: Element<'_, Message> = if s.models.len() < MAX_FACES {
            ui::secondary("Add a face", Message::EnrollOpen)
        } else {
            ui::note(format!(
                "{MAX_FACES} faces is the most; remove one to add another."
            ))
            .into()
        };
        body = body.push(add);
        body = body.push(ui::note(
            "Add a second face for how you often look different, for example with glasses.",
        ));
        ui::section(
            "Faces",
            Some(ui::note(format!("{} of {MAX_FACES}", s.models.len())).into()),
            body,
        )
    }

    fn targets(&self) -> Element<'_, Message> {
        let mut body = Column::new().spacing(6);
        for t in Target::ALL {
            let on = self.pam.get(&t).copied().unwrap_or(false);
            let open = self.pam_open == Some(t);
            body = body.push(
                row![
                    column![
                        text(t.name()).size(13),
                        ui::note(format!(
                            "{} · {}",
                            what_it_covers(t),
                            t.active_file()
                                .unwrap_or_else(|| format!("no PAM file for {}", t.service()))
                        )),
                    ]
                    .spacing(2)
                    .width(Fill),
                    ui::status(on, if on { "On" } else { "Off" }),
                    ui::link(
                        if open {
                            "Hide"
                        } else if on {
                            "How to turn off"
                        } else {
                            "How to turn on"
                        },
                        Message::PamToggle(t)
                    ),
                ]
                .spacing(16)
                .align_y(iced::Center),
            );
            if open {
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
                    .spacing(8)
                    .push(text(how.clone()).size(12).font(Font::MONOSPACE));
                if t == Target::Greeter && !on {
                    block = block.push(ui::note(
                        "Login also needs a one-time keyring setup, so a face login can open your saved passwords.",
                    ));
                }
                block = block.push(ui::link("Copy", Message::Copy(how)));
                body = body.push(container(block).padding(10).width(Fill).style(|_| {
                    container::Style {
                        background: Some(ui::BG.into()),
                        border: Border {
                            radius: 8.0.into(),
                            ..Border::default()
                        },
                        ..container::Style::default()
                    }
                }));
            }
        }
        body = body.push(ui::note(
            "g14d never edits /etc/pam.d: run these as root yourself. This list reads the files back to show what is on.",
        ));
        ui::section("Use face unlock for", None, body)
    }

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

fn what_it_covers(t: Target) -> &'static str {
    match t {
        Target::Sudo => "commands run as root in a terminal",
        Target::Polkit => "password windows for system changes",
        Target::LockScreen => "the Noctalia lock screen",
        Target::Greeter => "signing in after boot",
    }
}

fn model_name<'a>(s: &'a FaceState, id: &'a str) -> &'a str {
    s.models
        .iter()
        .find(|m| m.id == id)
        .map_or(id, |m| m.name.as_str())
}

fn summary(r: &TestResult, s: &FaceState) -> String {
    let took = format!("{:.2} s", f64::from(r.elapsed_ms) / 1000.0);
    if r.matched {
        format!(
            "Recognised \u{201c}{}\u{201d} · {:.2} · {took}",
            model_name(s, &r.model),
            r.score
        )
    } else {
        format!("Not recognised · best {:.2} · {took}", r.score)
    }
}

/// The last test: what it found, a meter of the score against the threshold, and what to make of it.
fn test_result<'a>(r: &TestResult, s: &'a FaceState) -> Element<'a, Message> {
    let needs = s.settings.as_ref().map_or(0.5, |x| x.threshold);
    let margin = r.score - needs;
    let advice = if r.matched && margin >= 0.15 {
        "A clear match."
    } else if r.matched {
        "Only just above what a match needs: add a face for this light or pose so it works every time."
    } else if margin > -0.12 {
        "Close, but not enough: add a face for how you look right now, or make matching more lenient."
    } else {
        "Far from a match: use Check camera to see whether the camera sees your whole face."
    };
    column![
        text(summary(r, s))
            .size(13)
            .color(if r.matched { ui::OK } else { ui::WARN }),
        meter(r.score, needs),
        ui::note(format!(
            "Similarity {:.2}; a match needs {needs:.2} (the white line). {advice}",
            r.score
        )),
    ]
    .spacing(6)
    .into()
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
            pen.stroke(
                &Path::rounded_rectangle(
                    Point::new(x as f32 * sx, y as f32 * sy),
                    Size::new(w as f32 * sx, h as f32 * sy),
                    8.0.into(),
                ),
                Stroke::default()
                    .with_color(if self.good { ui::OK } else { ui::WARN })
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
        .then(|| Message::FaceCall(FaceCall::StartEnroll(e.name.trim().to_string())));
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
        ui::note("Sit as you usually do. Add one face for each look that changes your face, for example glasses."),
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
