//! Microphone page: noise suppression in the g14d daemon ("G14 Mic" virtual source).

use iced::widget::{Column, column, pick_list, row, slider, text, toggler};
use iced::{Element, Fill};

use super::{App, Message, Page};
use crate::ui;
use g14d_gui::dbus::Unavailable;
use g14d_gui::mic::{self, MicState, MicWrite};

/// Level meters show −60…0 dBFS.
const FLOOR_DB: f32 = -60.0;

impl App {
    pub(super) fn microphone(&self) -> Element<'_, Message> {
        let s = match &self.mic {
            None => return ui::card(ui::note("Reading the g14d daemon…")),
            Some(Err(why)) => return unavailable(why),
            Some(Ok(s)) => s,
        };
        column![
            self.mic_main(s),
            self.mic_listen(s),
            engines(s),
            self.mic_status(s),
            ui::section(
                "Good to know",
                None,
                column![
                    ui::note(
                        "Suppression adds delay: fine for calls, noticeable when you listen to yourself or record music."
                    ),
                    ui::note("Changing the engine restarts processing: a short gap in the sound."),
                    ui::note(
                        "DPDFNet2 works on the full 48 kHz band, so music and instruments keep their highs; it is tuned for speech."
                    ),
                    ui::note(
                        "The NPU is let go 3 s after the last app stops recording, so face unlock can use it."
                    ),
                ]
                .spacing(6),
            ),
        ]
        .spacing(12)
        .into()
    }

    fn mic_main<'a>(&'a self, s: &'a MicState) -> Element<'a, Message> {
        let state = if s.enabled {
            ui::status(
                true,
                format!("● On · {}", mic::engine_name(&s.active_engine)),
            )
        } else {
            ui::status(false, "● Off")
        };
        let strength = self.mic_strength.unwrap_or(s.strength);
        let mut body = Column::new().spacing(12).push(
            toggler(s.enabled)
                .label("Remove background noise")
                .text_size(13)
                .on_toggle(|on| Message::MicWrite(MicWrite::Enabled(on))),
        );
        body = body.push(ui::note(
            "Apps record from the \u{201c}G14 Mic\u{201d} input; it passes the sound through untouched when this is off.",
        ));
        body = body.push(
            column![
                row![
                    ui::label("Strength"),
                    iced::widget::space::horizontal(),
                    ui::value(format!("{:.0} %", strength * 100.0)),
                ],
                slider(0.0..=1.0, strength, Message::MicStrengthDrag)
                    .step(0.05)
                    .on_release(Message::MicStrengthRelease),
                ui::note("Below 100 % some of the original sound is mixed back in: more natural, less quiet."),
            ]
            .spacing(6),
        );
        let names: Vec<String> = s.devices.iter().map(|d| d.1.clone()).collect();
        let current = s
            .devices
            .iter()
            .find(|d| d.0 == s.input_device)
            .map(|d| d.1.clone());
        let devices = s.devices.clone();
        let input: Element<'_, Message> = if names.is_empty() {
            ui::value(if s.input_device.is_empty() {
                "System default".to_string()
            } else {
                s.input_device.clone()
            })
            .into()
        } else {
            pick_list(names, current, move |name: String| {
                let node = devices
                    .iter()
                    .find(|d| d.1 == name)
                    .map(|d| d.0.clone())
                    .unwrap_or_default();
                Message::MicWrite(MicWrite::InputDevice(node))
            })
            .text_size(13)
            .into()
        };
        body = body.push(ui::fact("Microphone", input));
        ui::section("Noise suppression", Some(state), body)
    }

    /// Listen live (like EasyEffects' monitor): hear G14 Mic, and switch between cleaned and original while listening.
    fn mic_listen<'a>(&'a self, s: &'a MicState) -> Element<'a, Message> {
        let state = if s.monitor {
            ui::status(true, "● Listening")
        } else {
            ui::status(false, "● Off")
        };
        let mut body = Column::new().spacing(10).push(
            toggler(s.monitor)
                .label("Hear yourself")
                .text_size(13)
                .on_toggle(|on| Message::MicWrite(MicWrite::Monitor(on))),
        );
        body = body.push(
            text(
                "Use headphones: through the laptop speakers the mic hears itself and it can howl.",
            )
            .size(12)
            .color(ui::WARN),
        );
        if s.monitor {
            body = body
                .push(ui::label("Compare"))
                .push(ui::choice(
                    s.enabled,
                    "Cleaned",
                    "What apps get now".into(),
                    Some(Message::MicWrite(MicWrite::Enabled(true))),
                ))
                .push(ui::choice(
                    !s.enabled,
                    "Original",
                    "Noise suppression off (same delay, so the switch is fair)".into(),
                    Some(Message::MicWrite(MicWrite::Enabled(false))),
                ));
            let (before, after) = self
                .mic_levels
                .unwrap_or((FLOOR_DB as f64, FLOOR_DB as f64));
            body = body
                .push(meter("Mic", before, true))
                .push(meter("You hear", after, false));
            body = body.push(ui::note(format!(
                "You hear yourself about {:.0} ms late (processing plus the monitor); apps get the same sound.",
                s.latency_ms.max(80.0) + 20.0
            )));
        } else {
            body = body.push(ui::note(
                "Plays the G14 Mic input to your output so you can hear what apps get, and compare it with the original.",
            ));
        }
        ui::section("Listen live", Some(state), body)
    }

    fn mic_status<'a>(&'a self, s: &'a MicState) -> Element<'a, Message> {
        let mut body = Column::new().spacing(8);
        if !s.enabled {
            body = body.push(ui::note(
                "Turn noise suppression on to see what it is doing.",
            ));
            return ui::section("Status", None, body);
        }
        let active = mic::engine_name(&s.active_engine);
        body = body.push(ui::fact("Running", ui::value(active)));
        if s.engine != "auto" && s.engine != s.active_engine {
            body = body.push(
                text(format!(
                    "{} is not usable right now, so {} runs instead.",
                    mic::engine_name(&s.engine),
                    active
                ))
                .size(12)
                .color(ui::WARN),
            );
        }
        body = body
            .push(ui::fact(
                "Added delay",
                ui::value(format!("{:.0} ms", s.latency_ms)),
            ))
            .push(ui::fact(
                "CPU",
                ui::value(format!("{:.1} % of one core", s.cpu_percent)),
            ))
            .push(ui::fact(
                "NPU",
                ui::value(if s.npu_available {
                    "available"
                } else {
                    "not available"
                }),
            ));
        if s.active_engine != "off" {
            body = body.push(ui::fact(
                "Late steps passed through unprocessed",
                ui::value(s.fallback_count.to_string()),
            ));
        }
        let (before, after) = self
            .mic_levels
            .unwrap_or((FLOOR_DB as f64, FLOOR_DB as f64));
        body = body
            .push(meter("Before", before, true))
            .push(meter("After", after, false));
        if !s.error.is_empty() {
            body = body.push(text(s.error.as_str()).size(13).color(ui::BAD));
        }
        ui::section("Status", None, body)
    }
}

fn engines(s: &MicState) -> Element<'_, Message> {
    let rows = s.engines.iter().map(|e| {
        let mut detail = mic::engine_cost(&e.id).unwrap_or_default().to_string();
        if !e.available {
            detail = if e.reason.is_empty() {
                "Not available".into()
            } else {
                e.reason.clone()
            };
        }
        let msg = e
            .available
            .then(|| Message::MicWrite(MicWrite::Engine(e.id.clone())));
        ui::choice(e.id == s.engine, e.name(), detail, msg)
    });
    ui::section(
        "Engine",
        None,
        Column::with_children(rows).spacing(2).width(Fill),
    )
}

/// Level meter in the ROG look: caps label and a big dB number over the striped meter. `clip` puts the white tick at
/// −6 dBFS, the level the internal mic should stay under.
fn meter<'a>(name: &'a str, db: f64, clip: bool) -> Element<'a, Message> {
    let v = (db as f32).clamp(FLOOR_DB, 0.0);
    let frac = |d: f32| (d - FLOOR_DB) / -FLOOR_DB;
    let number = if db <= FLOOR_DB as f64 {
        "SILENT".to_string()
    } else {
        format!("{db:.0} dB")
    };
    let hot = clip && db > -6.0;
    column![
        row![
            ui::label(name),
            iced::widget::space::horizontal(),
            ui::big(number, 18).color(if hot { ui::WARN } else { ui::TEXT }),
        ]
        .align_y(iced::Center),
        ui::stripes(frac(v), clip.then(|| frac(-6.0))),
    ]
    .spacing(6)
    .into()
}

fn unavailable(why: &Unavailable) -> Element<'_, Message> {
    let (state, lines): (&str, Vec<String>) = match why {
        Unavailable::NotRunning => (
            "● Daemon not running",
            vec![
                "The g14d daemon isn't running.".into(),
                "Start it with `systemctl --user start g14d`, then try again.".into(),
            ],
        ),
        Unavailable::NotInstalled => (
            "● Not installed",
            vec![
                "This g14d daemon has no microphone noise suppression yet.".into(),
                "When it does, this page turns it on for every app through a \u{201c}G14 Mic\u{201d} input, runs it on the NPU when it can (about 5 % CPU) and shows what it costs.".into(),
            ],
        ),
        Unavailable::Denied(e) | Unavailable::Failed(e) => ("● Error", vec![e.clone()]),
    };
    let mut body = Column::new().spacing(8);
    for l in lines {
        body = body.push(text(l).size(13));
    }
    body = body.push(ui::secondary("Try again", Message::Nav(Page::Microphone)));
    ui::section("Noise suppression", Some(ui::status(false, state)), body)
}
