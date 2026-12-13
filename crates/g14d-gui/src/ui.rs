//! Look of the app: palette (Material-3-like dark, close to Noctalia), cards, segmented controls, nav items.

use iced::widget::{button, column, container, row, text};
use iced::{Background, Border, Color, Element, Fill, Theme, color};

pub const BG: Color = color!(0x16171f);
pub const CARD: Color = color!(0x20222d);
pub const RAISED: Color = color!(0x2a2c3a);
pub const LINE: Color = color!(0x33354a);
pub const ACCENT: Color = color!(0xc3b8ff);
pub const ON_ACCENT: Color = color!(0x2b2166);
pub const TEXT: Color = color!(0xe4e2ee);
pub const MUTED: Color = color!(0x9b99ab);
pub const OK: Color = color!(0x7fd8a6);
pub const WARN: Color = color!(0xffc875);
pub const BAD: Color = color!(0xff8a9a);

pub fn theme() -> Theme {
    Theme::custom(
        "g14d",
        iced::theme::Palette {
            background: BG,
            text: TEXT,
            primary: ACCENT,
            success: OK,
            warning: WARN,
            danger: BAD,
        },
    )
}

/// Rounded card on the page background.
pub fn card<'a, M: 'a>(content: impl Into<Element<'a, M>>) -> Element<'a, M> {
    container(content)
        .padding([14, 16])
        .width(Fill)
        .style(|_| container::Style {
            background: Some(CARD.into()),
            border: Border {
                radius: 12.0.into(),
                ..Border::default()
            },
            ..container::Style::default()
        })
        .into()
}

/// Card with a small muted heading and an optional right-hand note.
pub fn section<'a, M: 'a>(
    title: &'a str,
    note: Option<Element<'a, M>>,
    body: impl Into<Element<'a, M>>,
) -> Element<'a, M> {
    let mut head = row![label(title)].align_y(iced::Center);
    if let Some(n) = note {
        head = head.push(iced::widget::space::horizontal()).push(n);
    }
    card(column![head, body.into()].spacing(10))
}

pub fn label<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(12).color(MUTED)
}

pub fn title<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(20)
}

pub fn note<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(12).color(MUTED)
}

/// Segmented control: one button per option, the selected one filled with the accent.
pub fn segmented<'a, T: Copy + PartialEq + 'a, M: Clone + 'a>(
    options: impl IntoIterator<Item = (T, String)>,
    selected: Option<T>,
    on_select: impl Fn(T) -> M + 'a,
) -> Element<'a, M> {
    let buttons = options.into_iter().map(|(value, name)| {
        let on = selected == Some(value);
        button(text(name).size(13).center().width(Fill))
            .width(Fill)
            .padding([6, 8])
            .on_press(on_select(value))
            .style(move |_, status| pill_style(on, status, 8.0))
            .into()
    });
    container(row(buttons).spacing(3))
        .padding(3)
        .width(Fill)
        .style(|_| container::Style {
            background: Some(RAISED.into()),
            border: Border {
                radius: 10.0.into(),
                ..Border::default()
            },
            ..container::Style::default()
        })
        .into()
}

/// Chip (rounded pill), accent-filled when selected.
pub fn chip<'a, M: Clone + 'a>(name: String, on: bool, msg: M) -> Element<'a, M> {
    button(text(name).size(13))
        .padding([6, 14])
        .on_press(msg)
        .style(move |_, status| {
            let mut s = pill_style(on, status, 999.0);
            if !on {
                s.border = Border {
                    color: LINE,
                    width: 1.0,
                    radius: 999.0.into(),
                };
            }
            s
        })
        .into()
}

fn pill_style(on: bool, status: button::Status, radius: f32) -> button::Style {
    let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
    button::Style {
        background: match (on, hover) {
            (true, _) => Some(Background::Color(ACCENT)),
            (false, true) => Some(Background::Color(LINE)),
            (false, false) => None,
        },
        text_color: if on { ON_ACCENT } else { TEXT },
        border: Border {
            radius: radius.into(),
            ..Border::default()
        },
        ..button::Style::default()
    }
}

/// Sidebar navigation item.
pub fn nav_item<'a, M: Clone + 'a>(name: &'a str, on: bool, msg: M) -> Element<'a, M> {
    button(text(name).size(14))
        .width(Fill)
        .padding([8, 12])
        .on_press(msg)
        .style(move |_, status| {
            let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
            button::Style {
                background: (on || hover).then_some(Background::Color(RAISED)),
                text_color: if on { TEXT } else { MUTED },
                border: Border {
                    radius: 8.0.into(),
                    ..Border::default()
                },
                ..button::Style::default()
            }
        })
        .into()
}

/// Quiet text button in the accent colour (links such as "Reset to default").
pub fn link<'a, M: Clone + 'a>(name: &'a str, msg: M) -> Element<'a, M> {
    button(text(name).size(12))
        .padding(0)
        .on_press(msg)
        .style(|_, status| button::Style {
            text_color: if matches!(status, button::Status::Hovered) {
                TEXT
            } else {
                ACCENT
            },
            ..button::Style::default()
        })
        .into()
}

/// Secondary outlined button.
pub fn secondary<'a, M: Clone + 'a>(name: &'a str, msg: M) -> Element<'a, M> {
    button(text(name).size(13))
        .padding([6, 14])
        .on_press(msg)
        .style(|_, status| {
            let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
            button::Style {
                background: hover.then_some(Background::Color(RAISED)),
                text_color: TEXT,
                border: Border {
                    color: LINE,
                    width: 1.0,
                    radius: 8.0.into(),
                },
                ..button::Style::default()
            }
        })
        .into()
}

/// Status dot with a label.
pub fn status<'a, M: 'a>(ok: bool, s: impl text::IntoFragment<'a>) -> Element<'a, M> {
    text(s).size(12).color(if ok { OK } else { BAD }).into()
}

/// Selectable row (radio-like): a dot, a title and a muted detail line. Without a message it is shown disabled.
pub fn choice<'a, M: Clone + 'a>(
    on: bool,
    title: &'a str,
    detail: String,
    msg: Option<M>,
) -> Element<'a, M> {
    let enabled = msg.is_some();
    let dot = text(if on { "●" } else { "○" })
        .size(14)
        .color(if on { ACCENT } else { MUTED });
    let words = column![
        text(title)
            .size(13)
            .color(if enabled { TEXT } else { MUTED }),
        note(detail),
    ]
    .spacing(2);
    let mut b = button(row![dot, words].spacing(10).align_y(iced::Center))
        .width(Fill)
        .padding([8, 10])
        .style(move |_, status| {
            let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
            button::Style {
                background: (on || hover).then_some(Background::Color(RAISED)),
                text_color: TEXT,
                border: Border {
                    radius: 8.0.into(),
                    ..Border::default()
                },
                ..button::Style::default()
            }
        });
    if let Some(m) = msg {
        b = b.on_press(m);
    }
    b.into()
}

/// One "name ............ value" line.
pub fn fact<'a, M: 'a>(name: &'a str, value: impl Into<Element<'a, M>>) -> Element<'a, M> {
    row![
        text(name).size(13).color(MUTED),
        iced::widget::space::horizontal(),
        value.into()
    ]
    .align_y(iced::Center)
    .into()
}

/// Plain value text for [`fact`].
pub fn value<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(13)
}
