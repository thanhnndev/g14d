//! Quick settings popover (`g14d-gui --popover`), opened from the tray: the controls used every day.
//!
//! It is an ordinary undecorated window; the compositor places it (Umbriel window rule on its app id) and it closes
//! itself when it loses focus or on Escape.

use iced::widget::{Column, column, container, row, space, text};
use iced::{Border, Element, Fill};

use super::{App, Message, Reload, speaker_controls};
use crate::ui;
use g14d_gui::dbus::{Profile, Write};

pub const APP_ID: &str = "dev.thanhnn.g14d.Popover";
pub const WIDTH: f32 = 380.0;
/// Fits the content, which has a fixed height (the speaker options row is always there). Umbriel ignores client
/// resizes of floating windows, so the window could not follow a changing height anyway.
pub const HEIGHT: f32 = 538.0;

impl App {
    pub(super) fn popover_view(&self) -> Element<'_, Message> {
        let on_battery = self.power.on_ac == Some(false);
        let header = row![
            text("g14d").size(16),
            space::horizontal(),
            ui::note(super::power_text(self.power)),
        ]
        .align_y(iced::Center);

        let mut body = Column::new().spacing(8).push(header);

        match &self.asus {
            Some(a) => {
                let current = if on_battery { a.on_battery } else { a.on_ac };
                body = body.push(ui::section(
                    "Performance",
                    Some(ui::note(if on_battery { "on battery" } else { "on AC" }).into()),
                    ui::segmented(
                        Profile::ALL.map(|p| (p, p.name().to_string())),
                        Some(current),
                        move |p| Message::Write(Write::ProfileNow(p, on_battery), Reload::Asus),
                    ),
                ));
            }
            None => body = body.push(ui::card(ui::note("Reading asusd…"))),
        }

        body = body.push(match &self.speaker {
            Ok(s) => {
                let status = if s.running {
                    ui::status(true, "● running")
                } else {
                    ui::status(false, "● stopped")
                };
                ui::section("Speakers", Some(status), speaker_controls(s, false))
            }
            Err(e) => ui::section("Speakers", None, ui::note(e.as_str())),
        });

        if let Some(a) = &self.asus {
            let gpu = a
                .attr("gpu_mux_mode")
                .map_or("–", |m| super::mux_name(m.value));
            let dgpu = match a.attr("dgpu_disable") {
                Some(d) if d.value == 1 => "RTX off",
                Some(_) => "RTX on",
                None => "",
            };
            let tiles = row![
                tile("GPU", gpu.to_string(), ui::note(dgpu).into()),
                tile(
                    "Charge limit",
                    format!("{} %", a.charge_limit),
                    ui::link(
                        "Charge to 100 % once",
                        Message::Write(Write::FullChargeOnce, Reload::Asus)
                    ),
                ),
            ]
            .spacing(8);
            body = body.push(tiles);

            if let Some(aura) = &a.aura {
                let path = aura.path.clone();
                body = body.push(ui::section(
                    "Keyboard",
                    None,
                    ui::segmented(
                        ["Off", "Low", "Med", "High"]
                            .into_iter()
                            .zip(0u32..)
                            .map(|(n, i)| (i, n.to_string())),
                        Some(aura.brightness),
                        move |v| {
                            Message::Write(Write::AuraBrightness(path.clone(), v), Reload::Asus)
                        },
                    ),
                ));
            }
        }

        if let Some(e) = &self.error {
            body = body.push(text(e.as_str()).size(12).color(ui::BAD));
        }

        body = body.push(
            row![
                ui::link("Open settings", Message::OpenSettings),
                space::horizontal(),
                ui::note(
                    self.asus
                        .as_ref()
                        .map(|a| format!("asusd {}", a.version))
                        .unwrap_or_default()
                ),
            ]
            .padding([4, 2]),
        );

        container(body)
            .padding(12)
            .width(Fill)
            .height(Fill)
            .style(|_| container::Style {
                background: Some(ui::BG.into()),
                border: Border {
                    color: ui::LINE,
                    width: 1.0,
                    radius: 16.0.into(),
                },
                ..container::Style::default()
            })
            .into()
    }
}

fn tile<'a>(title: &'a str, value: String, foot: Element<'a, Message>) -> Element<'a, Message> {
    container(ui::card(
        column![ui::label(title), text(value).size(15), foot].spacing(4),
    ))
    .width(Fill)
    .into()
}
