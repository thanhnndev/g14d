//! Face unlock page: status and test, enrolled faces, where face unlock is used (PAM), recognition settings.
//!
//! The service (`g14d-faced`, root) does the camera and the matching; this page only calls it. Enrolling and the
//! settings ask for a password through polkit.

use iced::widget::{
    Column, button, column, container, progress_bar, row, slider, text, text_input, toggler,
};
use iced::{Border, Element, Fill, Font};

use super::{App, Message, Page};
use crate::ui;
use g14d_gui::dbus::Unavailable;
use g14d_gui::face::{FaceCall, FaceState, Settings, Target, TestResult};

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

/// An enrollment in progress (or being named).
#[derive(Debug, Clone, Default)]
pub struct Enroll {
    pub name: String,
    /// Job object path once the service started capturing.
    pub job: Option<String>,
    pub captured: u32,
    pub needed: u32,
    pub hint: String,
    pub error: Option<String>,
}

impl App {
    pub(super) fn face_unlock(&self) -> Element<'_, Message> {
        let s = match &self.face {
            None => return ui::card(ui::note("Looking for the face service…")),
            Some(Err(why)) => return unavailable(why),
            Some(Ok(s)) => s,
        };
        if let Some(e) = &self.enroll {
            return enrolling(e);
        }
        column![
            self.face_status(s),
            self.faces(s),
            self.targets(),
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
            .push(ui::fact(
                "Models",
                yes_no(s.models_ok, "installed", "missing or damaged"),
            ));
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
        let result: Element<'_, Message> = match &self.face_test {
            None => iced::widget::space::horizontal().into(),
            Some(Ok(r)) => test_result(r, s).into(),
            Some(Err(e)) => text(e.as_str()).size(13).color(ui::BAD).into(),
        };
        body = body.push(row![test, result].spacing(14).align_y(iced::Center));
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
                        ui::note(
                            t.active_file()
                                .unwrap_or_else(|| format!("no PAM file for {}", t.service()))
                        ),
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
        .push(lock.map_or_else(|| column![], |l| l))
        .spacing(14);
        ui::section(
            "Recognition",
            Some(ui::link("Hide", Message::FaceAdvanced)),
            body,
        )
    }
}

fn test_result<'a>(r: &TestResult, s: &FaceState) -> iced::widget::Text<'a> {
    let needs = s.settings.as_ref().map(|x| x.threshold);
    let score = match needs {
        Some(t) => format!("score {:.2}, needs {t:.2}", r.score),
        None => format!("score {:.2}", r.score),
    };
    let took = format!("{:.2} s", f64::from(r.elapsed_ms) / 1000.0);
    if r.matched {
        let name = s
            .models
            .iter()
            .find(|m| m.id == r.model)
            .map_or(r.model.as_str(), |m| m.name.as_str());
        text(format!(
            "Recognised \u{201c}{name}\u{201d} · {score} · {took}"
        ))
        .size(13)
        .color(ui::OK)
    } else {
        text(format!("Not recognised · {score} · {took}"))
            .size(13)
            .color(ui::WARN)
    }
}

fn enrolling(e: &Enroll) -> Element<'_, Message> {
    let Some(_job) = &e.job else {
        let start = (!e.name.trim().is_empty())
            .then(|| Message::FaceCall(FaceCall::StartEnroll(e.name.trim().to_string())));
        let mut start_button = button(text("Start").size(13)).padding([6, 14]);
        if let Some(m) = start {
            start_button = start_button.on_press(m);
        }
        let mut body = column![
            ui::label("Name"),
            text_input("For example: Glasses", &e.name)
                .size(13)
                .on_input(Message::EnrollName),
            ui::note(
                "Sit as you usually do, in normal light. The camera turns on only until this is done; you will be asked for your password first.",
            ),
            row![start_button, ui::link("Cancel", Message::EnrollCancel)]
                .spacing(16)
                .align_y(iced::Center),
        ]
        .spacing(10);
        if let Some(err) = &e.error {
            body = body.push(text(err.as_str()).size(13).color(ui::BAD));
        }
        return ui::section("Add a face", None, body);
    };
    let needed = e.needed.max(1);
    let pose = POSES[(e.captured as usize * POSES.len() / needed as usize).min(POSES.len() - 1)];
    let preview = container(
        column![
            text(pose).size(16),
            text(if e.hint.is_empty() {
                " "
            } else {
                e.hint.as_str()
            })
            .size(13)
            .color(ui::WARN),
        ]
        .spacing(8)
        .align_x(iced::Center),
    )
    .center_x(Fill)
    .center_y(220)
    .style(|_| container::Style {
        background: Some(ui::BG.into()),
        border: Border {
            radius: 12.0.into(),
            color: ui::LINE,
            width: 1.0,
        },
        ..container::Style::default()
    });
    let mut body = column![
        preview,
        row![
            progress_bar(0.0..=needed as f32, e.captured as f32).girth(6),
            ui::note(format!("{} of {}", e.captured, needed)),
        ]
        .spacing(12)
        .align_y(iced::Center),
        ui::link("Cancel", Message::EnrollCancel),
    ]
    .spacing(12);
    if let Some(err) = &e.error {
        body = body.push(text(err.as_str()).size(13).color(ui::BAD));
    }
    ui::section(
        "Adding a face",
        Some(ui::note(e.name.as_str()).into()),
        body,
    )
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

#[cfg(test)]
mod tests {
    #[test]
    fn dates() {
        assert_eq!(super::date(0), "1970-01-01");
        assert_eq!(super::date(951_782_400), "2000-02-29");
        assert_eq!(super::date(1_797_000_000), "2026-12-11");
    }
}
