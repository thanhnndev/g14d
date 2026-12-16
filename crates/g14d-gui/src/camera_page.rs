//! Camera page: the virtual webcam "G14 Camera", its effects and a live view of what applications get.

use iced::widget::{
    Column, column, container, image, pick_list, row, scrollable, slider, space, text, toggler,
};
use iced::{Element, Fill, Length, Subscription};

use super::{App, Message, Page};
use crate::ui;
use g14d_gui::camera::{self, CameraState, CameraWrite, Frame};
use g14d_gui::dbus::Unavailable;

/// Height of the empty live view.
const EMPTY: f32 = 340.0;

/// The live view. The webcam is on only while this exists.
#[derive(Debug, Default)]
pub struct Live {
    pub picture: Option<image::Handle>,
    pub error: Option<String>,
}

impl Live {
    pub fn show(&mut self, f: Frame) {
        self.picture = Some(image::Handle::from_rgba(f.width, f.height, f.rgba));
    }
    pub fn demo() -> Live {
        let mut l = Live::default();
        l.show(camera::demo_frame());
        l
    }
}

#[derive(Debug, Clone)]
pub enum LiveEvent {
    Frame(Frame),
    Ended(String),
}

/// Pictures from the socket. Dropping the subscription closes the connection, and with it the webcam.
pub fn live(socket: String) -> Subscription<Message> {
    Subscription::run_with(socket, |socket| {
        let socket = socket.clone();
        iced::stream::channel(2, async move |tx| {
            let _ = std::thread::Builder::new()
                .name("camera view".into())
                .spawn(move || {
                    let mut frames = tx.clone();
                    let end = camera::watch(&socket, |f| {
                        // A full queue drops the picture; a closed one means nobody looks any more.
                        match frames.try_send(LiveEvent::Frame(f)) {
                            Ok(()) => true,
                            Err(e) => !e.is_disconnected(),
                        }
                    });
                    if let Err(e) = end {
                        let mut tx = tx;
                        let _ = tx.try_send(LiveEvent::Ended(e.to_string()));
                    }
                });
        })
    })
    .map(Message::CameraLive)
}

impl App {
    pub(super) fn camera_page(&self) -> Element<'_, Message> {
        let s = match &self.camera {
            None => return ui::card(ui::note("Reading the g14d daemon…")),
            Some(Err(why)) => return unavailable(why),
            Some(Ok(s)) => s,
        };
        if !s.ready() {
            return ui::section(
                "G14 Camera",
                Some(ui::status(false, "● Not running")),
                column![
                    text(s.error.as_str()).size(13).color(ui::WARN),
                    ui::secondary("Try again", Message::Nav(Page::Camera)),
                ]
                .spacing(10),
            );
        }
        // The picture stays in place; only the settings beside it scroll.
        let settings = column![
            self.camera_effects(s),
            camera_status(s),
            ui::section(
                "Good to know",
                None,
                column![
                    ui::note(
                        "Pick \u{201c}G14 Camera\u{201d} as the camera in the app. The webcam turns on when an app opens it and off when the last one closes it."
                    ),
                    ui::note("One app at a time can read G14 Camera; the live view here does not count."),
                    ui::note("The picture never leaves this laptop: the person is found on the NPU."),
                ]
                .spacing(6),
            ),
        ]
        .spacing(12);
        row![
            container(self.camera_live(s)).width(Length::FillPortion(3)),
            scrollable(container(settings).padding(iced::Padding {
                right: 16.0,
                ..iced::Padding::ZERO
            }))
            .width(Length::FillPortion(2)),
        ]
        .spacing(12)
        .into()
    }

    fn camera_live<'a>(&'a self, s: &'a CameraState) -> Element<'a, Message> {
        let state = if s.state == "error" {
            ui::status(false, "● Webcam problem")
        } else if s.state == "on" {
            ui::status(true, "● Webcam on")
        } else {
            ui::status(false, "● Webcam off")
        };
        let words = |w: &'a str| -> Element<'a, Message> {
            container(ui::note(w))
                .center_x(Fill)
                .center_y(Length::Fixed(EMPTY))
                .style(|_| container::Style {
                    background: Some(ui::BG.into()),
                    ..container::Style::default()
                })
                .into()
        };
        let (view, button): (Element<'_, Message>, _) = match &self.camera_live {
            None => (
                words("Your picture appears here, as apps get it."),
                ui::primary("Turn on live view", Message::CameraView(true)),
            ),
            Some(l) => (
                match (&l.picture, &l.error) {
                    (_, Some(e)) => words(e),
                    (Some(p), None) => container(image(p.clone()).width(Fill))
                        .center_x(Fill)
                        .into(),
                    (None, None) => words("Starting the webcam…"),
                },
                ui::secondary("Turn off", Message::CameraView(false)),
            ),
        };
        ui::section(
            "Live view",
            Some(state),
            column![
                view,
                row![
                    ui::note("Turns the webcam on until you close this page."),
                    space::horizontal(),
                    button
                ]
                .align_y(iced::Center),
            ]
            .spacing(10),
        )
    }

    fn camera_effects<'a>(&'a self, s: &'a CameraState) -> Element<'a, Message> {
        let slide = |light: bool, saved: f64| {
            // The slider being dragged shows the new value before it is saved.
            let v = match self.camera_strength {
                Some((l, v)) if l == light => v,
                _ => saved,
            };
            column![
                row![
                    ui::label("Strength"),
                    space::horizontal(),
                    ui::value(format!("{:.0} %", v * 100.0)),
                ],
                slider(0.0..=1.0, v, move |v| Message::CameraStrengthDrag(light, v))
                    .step(0.05)
                    .on_release(Message::CameraStrengthRelease),
            ]
            .spacing(6)
        };
        let switch = |on: bool, name: &'static str, write: fn(bool) -> CameraWrite| {
            toggler(on)
                .label(name)
                .text_size(13)
                .on_toggle(move |on| Message::CameraWrite(write(on)))
        };
        let mut body = Column::new().spacing(12);
        body = body.push(switch(s.blur, "Blur the background", CameraWrite::Blur));
        if s.blur {
            body = body.push(slide(false, s.strength)).push(switch(
                s.private,
                "Blur everything if the NPU is not available",
                CameraWrite::Private,
            ));
            body = body.push(ui::note(
                "Off: the plain picture is shown instead, background included.",
            ));
        }
        body = body
            .push(ui::rule())
            .push(switch(
                s.framing,
                "Keep me in the middle",
                CameraWrite::Framing,
            ))
            .push(ui::note(
                "Zooms in up to two times and follows when you move.",
            ))
            .push(ui::rule())
            .push(switch(s.light, "Portrait light", CameraWrite::Light));
        if s.light {
            body = body.push(slide(true, s.light_strength));
        }
        body = body
            .push(ui::note(
                "Brightens you, not the room; the darker your face, the more.",
            ))
            .push(ui::rule());
        body = body
            .push(switch(s.mirror, "Mirror the picture", CameraWrite::Mirror))
            .push(ui::note(
                "Left and right swapped, for the others in the call too: text you hold up reads backwards.",
            ))
            .push(ui::rule());
        const BUILT_IN: &str = "Built-in camera";
        let mut names = vec![BUILT_IN.to_string()];
        names.extend(s.devices.iter().map(|d| format!("{} ({})", d.1, d.0)));
        let current = s
            .devices
            .iter()
            .position(|d| d.0 == s.input_device)
            .map_or(BUILT_IN.to_string(), |i| names[i + 1].clone());
        let devices = s.devices.clone();
        body = body.push(ui::fact(
            "Webcam",
            pick_list(names, Some(current), move |n: String| {
                let d = devices.iter().find(|d| n.ends_with(&format!("({})", d.0)));
                Message::CameraWrite(CameraWrite::InputDevice(
                    d.map(|d| d.0.clone()).unwrap_or_default(),
                ))
            })
            .text_size(13),
        ));
        ui::section("Effects", None, body)
    }
}

fn camera_status(s: &CameraState) -> Element<'_, Message> {
    let mut body = Column::new().spacing(8);
    if s.state == "on" {
        let n = |k: &str| s.stats.get(k).copied().unwrap_or(0.0);
        body = body
            .push(ui::fact(
                "Frame rate",
                ui::value(format!("{:.0} fps", n("fps"))),
            ))
            .push(ui::fact(
                "Added delay",
                ui::value(format!("{:.0} ms", n("added_ms_p50"))),
            ))
            .push(ui::fact(
                "Runs on",
                ui::value(match s.engine.as_str() {
                    "npu" => format!("NPU, {:.1} ms a frame", n("npu_ms_p50")),
                    "starting" => "NPU, starting".into(),
                    "none" => "NPU not available".into(),
                    _ => "no effect is on".into(),
                }),
            ));
    } else {
        body = body.push(ui::note(
            "The webcam is off and G14 Camera uses no CPU and no NPU.",
        ));
    }
    if !s.error.is_empty() {
        body = body.push(text(s.error.as_str()).size(13).color(ui::BAD));
    }
    ui::section("Status", None, body)
}

fn unavailable(why: &Unavailable) -> Element<'_, Message> {
    let (state, line) = match why {
        Unavailable::NotRunning => (
            "● Daemon not running",
            "Start it with `systemctl --user start g14d`, then try again.".to_string(),
        ),
        Unavailable::NotInstalled => (
            "● Not installed",
            "This g14d daemon has no virtual camera yet.".to_string(),
        ),
        Unavailable::Denied(e) | Unavailable::Failed(e) => ("● Error", e.clone()),
    };
    ui::section(
        "G14 Camera",
        Some(ui::status(false, state)),
        column![
            text(line).size(13),
            ui::secondary("Try again", Message::Nav(Page::Camera)),
        ]
        .spacing(8),
    )
}
