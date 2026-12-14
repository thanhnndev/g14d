//! Display page: panel overdrive (asusd) and per-app colour profiles (the g14d daemon, through Umbriel).

use iced::widget::{Column, button, column, pick_list, row, space, text, text_input, toggler};
use iced::{Element, Fill, Length};

use super::{App, Message, Page, Reload};
use crate::ui;
use g14d_gui::colour::{self, ColourState, ColourWrite, HDR_MODES, LEAVE, RuleParts};
use g14d_gui::dbus::{Unavailable, Write};

impl App {
    pub(super) fn display_page(&self) -> Element<'_, Message> {
        let mut page = Column::new().spacing(12);
        if let Some(o) = self.asus.as_ref().and_then(|a| a.attr("panel_overdrive")) {
            page = page.push(ui::section(
                "Panel",
                None,
                row![
                    toggler(o.value == 1)
                        .label("Overdrive")
                        .text_size(13)
                        .on_toggle(|on| Message::Write(
                            Write::Attr("panel_overdrive".into(), i32::from(on)),
                            Reload::Asus
                        )),
                    space::horizontal(),
                    ui::note("Faster pixel response, less blur in motion."),
                ]
                .align_y(iced::Center),
            ));
        }
        let s = match &self.colour {
            None => {
                return page
                    .push(ui::card(ui::note("Reading the g14d daemon…")))
                    .into();
            }
            Some(Err(why)) => return page.push(unavailable(why)).into(),
            Some(Ok(s)) => s,
        };
        page.push(colour_main(s))
            .push(self.colour_rules(s))
            .push(ui::section(
                "Good to know",
                None,
                column![
                    ui::note(
                        "An ICC profile shows only while HDR is off: with HDR on the compositor reads it and ignores it. Pick HDR Off in the rule to see it."
                    ),
                    ui::note(
                        "Turning HDR on or off blanks the screen for about 1.2 s; changing only the ICC takes about 40 ms and does not blank."
                    ),
                    ui::note(format!(
                        "An app must keep focus for {:.1} s before its profile applies, so a quick Alt-Tab changes nothing. Launchers and the lock screen do not count as a focus change.",
                        f64::from(s.hold_ms) / 1000.0
                    )),
                    ui::note(
                        "The ICC files are the factory GameVisual profiles from the Windows backup; they stay on this machine."
                    ),
                ]
                .spacing(6),
            ))
            .into()
    }

    fn colour_rules<'a>(&'a self, s: &'a ColourState) -> Element<'a, Message> {
        let icc_names: Vec<String> = std::iter::once(LEAVE.to_string())
            .chain(s.icc.iter().map(|(_, name, present)| {
                if *present {
                    name.clone()
                } else {
                    format!("{name} (file missing)")
                }
            }))
            .collect();
        let hdr_names: Vec<String> = HDR_MODES.iter().map(|m| m.1.to_string()).collect();
        let mut body = Column::new().spacing(10);
        if s.rules.is_empty() {
            body = body.push(ui::note(
                "No rules yet: every app gets the compositor's own colour settings.",
            ));
        }
        for (i, (app, icc, hdr)) in s.rules.iter().enumerate() {
            let active = s.active_rule == *app;
            let icc_ids: Vec<String> = std::iter::once(String::new())
                .chain(s.icc.iter().map(|i| i.0.clone()))
                .collect();
            let current_icc = icc_ids
                .iter()
                .position(|id| id == icc)
                .and_then(|p| icc_names.get(p).cloned());
            let (names, rules) = (icc_names.clone(), s.rules.clone());
            let icc_pick = pick_list(icc_names.clone(), current_icc, move |name: String| {
                let id = names
                    .iter()
                    .position(|n| *n == name)
                    .and_then(|p| icc_ids.get(p).cloned())
                    .unwrap_or_default();
                edit(&rules, i, |r| r.1 = id)
            })
            .text_size(13)
            .width(Length::FillPortion(4));
            let rules = s.rules.clone();
            let hdr_pick = pick_list(
                hdr_names.clone(),
                Some(colour::hdr_name(hdr).to_string()),
                move |name: String| {
                    let id = HDR_MODES
                        .iter()
                        .find(|m| m.1 == name)
                        .map_or("", |m| m.0)
                        .to_string();
                    edit(&rules, i, |r| r.2 = id)
                },
            )
            .text_size(13)
            .width(Length::FillPortion(4));
            let mut without = s.rules.clone();
            without.remove(i);
            let name = text(app.clone())
                .size(13)
                .color(if active { ui::ACCENT_TEXT } else { ui::TEXT })
                .width(Length::FillPortion(4));
            body = body.push(
                row![
                    name,
                    icc_pick,
                    hdr_pick,
                    ui::link("Remove", Message::ColourWrite(ColourWrite::Rules(without))),
                ]
                .spacing(10)
                .align_y(iced::Center),
            );
        }
        body = body.push(ui::rule());
        let new = self.colour_new.trim().to_string();
        let mut add_rules = s.rules.clone();
        // A new rule starts as sRGB with HDR off: the combination that visibly changes something.
        add_rules.push((new.clone(), "srgb".into(), "off".into()));
        let exists = s.rules.iter().any(|r| r.0.eq_ignore_ascii_case(&new));
        let can_add = !new.is_empty() && new != "*" && !new.contains([':', ';']) && !exists;
        let add = button(text("Add").size(13).font(ui::BOLD))
            .padding([8, 16])
            .on_press_maybe(can_add.then(|| Message::ColourWrite(ColourWrite::Rules(add_rules))));
        let mut add_row = row![
            text_input("App id, e.g. mpv or steam_app_* ", &self.colour_new)
                .size(13)
                .on_input(Message::ColourNew)
                .width(Fill),
        ]
        .spacing(10)
        .align_y(iced::Center);
        let open: Vec<String> = s
            .open_apps
            .iter()
            .filter(|a| !s.rules.iter().any(|r| r.0.eq_ignore_ascii_case(a)))
            .cloned()
            .collect();
        if !open.is_empty() {
            add_row = add_row.push(
                pick_list(open, None::<String>, Message::ColourNew)
                    .placeholder("Open apps")
                    .text_size(13),
            );
        }
        body = body.push(add_row.push(add));
        if exists {
            body = body.push(ui::note("There is a rule for this app already."));
        }
        ui::section("Rules", Some(ui::note("first match wins").into()), body)
    }
}

/// The rules with rule `i` changed by `f`.
fn edit(rules: &[RuleParts], i: usize, f: impl FnOnce(&mut RuleParts)) -> Message {
    let mut r = rules.to_vec();
    if let Some(rule) = r.get_mut(i) {
        f(rule);
    }
    // A rule that changes nothing is refused by the daemon; drop it instead.
    r.retain(|x| !(x.1.is_empty() && x.2.is_empty()));
    Message::ColourWrite(ColourWrite::Rules(r))
}

fn colour_main(s: &ColourState) -> Element<'_, Message> {
    let state = if !s.connected {
        ui::status(false, "● Compositor not reachable")
    } else if !s.enabled {
        ui::status(false, "● Off")
    } else if s.active_rule.is_empty() {
        ui::status(true, "● On · as configured")
    } else {
        ui::status(
            true,
            format!("● On · {}", s.describe(&s.applied.0, &s.applied.1)),
        )
    };
    let mut body = Column::new().spacing(10).push(
        toggler(s.enabled)
            .label("Switch colour per focused app")
            .text_size(13)
            .on_toggle(|on| Message::ColourWrite(ColourWrite::Enabled(on))),
    );
    body = body.push(ui::fact(
        "Focused app",
        ui::value(if s.focused_app.is_empty() {
            "none".to_string()
        } else {
            s.focused_app.clone()
        }),
    ));
    body = body.push(ui::fact(
        "Applied now",
        ui::value(if s.active_rule.is_empty() {
            "the compositor's own settings".to_string()
        } else {
            format!(
                "{} (rule {})",
                s.describe(&s.applied.0, &s.applied.1),
                s.active_rule
            )
        }),
    ));
    if s.icc_dir.is_empty() {
        body = body.push(
            text("No ICC folder found: put the factory .icm files in ~/.local/share/g14d/icc.")
                .size(12)
                .color(ui::WARN),
        );
    }
    if !s.error.is_empty() {
        body = body.push(text(s.error.clone()).size(12).color(ui::WARN));
    }
    ui::section("Colour per app", Some(state), body)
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
            "● Not available",
            vec![
                "This g14d daemon does not switch colour per app (too old, or `display.enabled = false` in its config).".into(),
            ],
        ),
        Unavailable::Denied(e) | Unavailable::Failed(e) => ("● Error", vec![e.clone()]),
    };
    let mut body = Column::new().spacing(8);
    for l in lines {
        body = body.push(text(l).size(13));
    }
    body = body.push(ui::secondary("Try again", Message::Nav(Page::Display)));
    ui::section("Colour per app", Some(ui::status(false, state)), body)
}
