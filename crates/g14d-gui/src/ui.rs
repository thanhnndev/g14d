//! Look of the app (approved 2026-12-13, docs/mockups/face-unlock-rog.html): near-black, one fixed ROG red accent,
//! chamfered panels (top-right corner cut), big bold numerals, small bold caps labels, red-filled selections.

use iced::mouse::Cursor;
use iced::widget::canvas::{self, Path, Stroke};
use iced::widget::{Canvas, button, column, container, row, stack, text};
use iced::{
    Background, Border, Color, Element, Fill, Font, Point, Rectangle, Renderer, Theme, color, font,
};

pub const BG: Color = color!(0x0e0f12);
pub const CARD: Color = color!(0x1b1c20);
pub const RAISED: Color = color!(0x26272d);
pub const LINE: Color = color!(0x303239);
pub const ACCENT: Color = color!(0xe0383e);
/// Fill behind a selected tile (deep red).
pub const ACCENT_DEEP: Color = color!(0x3a1418);
/// Accent for text on dark backgrounds (links, "ON").
pub const ACCENT_TEXT: Color = color!(0xff6a6f);
pub const ON_ACCENT: Color = color!(0xffffff);
pub const TEXT: Color = color!(0xeceef2);
pub const MUTED: Color = color!(0x9a9ca5);
pub const FAINT: Color = color!(0x60636c);
pub const OK: Color = color!(0x4cc26a);
pub const WARN: Color = color!(0xf0b03a);
pub const BAD: Color = color!(0xff6a6f);

pub const BOLD: Font = Font {
    weight: font::Weight::Bold,
    ..Font::DEFAULT
};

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

/// A chamfered plate drawn under a panel: `fill`, a 1 px `line` border, the top-right corner cut by `cut` px.
pub struct Chamfer {
    pub fill: Color,
    pub line: Color,
    pub cut: f32,
}

impl<M> canvas::Program<M> for Chamfer {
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
        let (w, h, c) = (bounds.width - 0.5, bounds.height - 0.5, self.cut);
        let shape = Path::new(|p| {
            p.move_to(Point::new(0.5, 0.5));
            p.line_to(Point::new(w - c, 0.5));
            p.line_to(Point::new(w, c));
            p.line_to(Point::new(w, h));
            p.line_to(Point::new(0.5, h));
            p.close();
        });
        pen.fill(&shape, self.fill);
        if self.line.a > 0.0 {
            pen.stroke(
                &shape,
                Stroke::default().with_color(self.line).with_width(1.0),
            );
        }
        vec![pen.into_geometry()]
    }
}

/// `content` on a chamfered plate.
pub fn plate<'a, M: 'a>(
    content: impl Into<Element<'a, M>>,
    fill: Color,
    line: Color,
    cut: f32,
    padding: [u16; 2],
) -> Element<'a, M> {
    stack![container(content).padding(padding).width(Fill)]
        .push_under(
            Canvas::new(Chamfer { fill, line, cut })
                .width(Fill)
                .height(Fill),
        )
        .width(Fill)
        .into()
}

/// Panel on the page background.
pub fn card<'a, M: 'a>(content: impl Into<Element<'a, M>>) -> Element<'a, M> {
    plate(content, CARD, LINE, 14.0, [18, 20])
}

/// Small raised tile inside a panel; `on` draws it selected (deep red, red edge).
pub fn tile<'a, M: 'a>(content: impl Into<Element<'a, M>>, on: bool) -> Element<'a, M> {
    if on {
        plate(content, ACCENT_DEEP, ACCENT, 9.0, [12, 14])
    } else {
        plate(content, RAISED, Color::TRANSPARENT, 9.0, [12, 14])
    }
}

/// Card with a caps heading and an optional right-hand note.
pub fn section<'a, M: 'a>(
    title: &'a str,
    note: Option<Element<'a, M>>,
    body: impl Into<Element<'a, M>>,
) -> Element<'a, M> {
    let mut head = row![label(title)].align_y(iced::Center);
    if let Some(n) = note {
        head = head.push(iced::widget::space::horizontal()).push(n);
    }
    card(column![head, body.into()].spacing(14))
}

/// Small bold caps label ("CPU FAN").
pub fn label<'a>(s: impl AsRef<str>) -> iced::widget::Text<'a> {
    text(s.as_ref().to_uppercase())
        .size(11)
        .font(BOLD)
        .color(MUTED)
}

/// Page title: bold caps.
pub fn title<'a>(s: impl AsRef<str>) -> iced::widget::Text<'a> {
    text(s.as_ref().to_uppercase()).size(22).font(BOLD)
}

/// A big bold reading ("0.71", "78 °C").
pub fn big<'a>(s: impl text::IntoFragment<'a>, size: u32) -> iced::widget::Text<'a> {
    text(s).size(size).font(BOLD)
}

pub fn note<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(12).color(MUTED)
}

fn square(on: bool, status: button::Status) -> button::Style {
    let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
    button::Style {
        background: Some(Background::Color(match (on, hover) {
            (true, false) => ACCENT,
            (true, true) => color!(0xec4b51),
            (false, true) => LINE,
            (false, false) => RAISED,
        })),
        text_color: if on { ON_ACCENT } else { MUTED },
        border: Border {
            radius: 2.0.into(),
            ..Border::default()
        },
        ..button::Style::default()
    }
}

/// Segmented control: one square button per option, the selected one filled red.
pub fn segmented<'a, T: Copy + PartialEq + 'a, M: Clone + 'a>(
    options: impl IntoIterator<Item = (T, String)>,
    selected: Option<T>,
    on_select: impl Fn(T) -> M + 'a,
) -> Element<'a, M> {
    let buttons = options.into_iter().map(|(value, name)| {
        let on = selected == Some(value);
        button(text(name).size(13).font(BOLD).center().width(Fill))
            .width(Fill)
            .padding([8, 10])
            .on_press(on_select(value))
            .style(move |_, status| square(on, status))
            .into()
    });
    row(buttons).spacing(6).width(Fill).into()
}

/// Chip: a small square button, red when selected.
pub fn chip<'a, M: Clone + 'a>(name: String, on: bool, msg: M) -> Element<'a, M> {
    button(text(name).size(13).font(BOLD))
        .padding([7, 14])
        .on_press(msg)
        .style(move |_, status| square(on, status))
        .into()
}

/// Sidebar navigation item: a red bar and a deep-red wash when selected.
pub fn nav_item<'a, M: Clone + 'a>(name: &'a str, on: bool, msg: M) -> Element<'a, M> {
    let bar = container(iced::widget::space::vertical())
        .width(3)
        .height(20)
        .style(move |_| container::Style {
            background: on.then_some(ACCENT.into()),
            ..container::Style::default()
        });
    button(
        row![bar, text(name).size(14)]
            .spacing(12)
            .align_y(iced::Center),
    )
    .width(Fill)
    .padding([9, 0])
    .on_press(msg)
    .style(move |_, status| {
        let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
        button::Style {
            background: if on {
                Some(Background::Color(ACCENT_DEEP))
            } else if hover {
                Some(Background::Color(RAISED))
            } else {
                None
            },
            text_color: if on { TEXT } else { MUTED },
            ..button::Style::default()
        }
    })
    .into()
}

/// Quiet text button ("Reset to default", "Details").
pub fn link<'a, M: Clone + 'a>(name: &'a str, msg: M) -> Element<'a, M> {
    button(text(name).size(12).font(BOLD))
        .padding(0)
        .on_press(msg)
        .style(|_, status| button::Style {
            text_color: if matches!(status, button::Status::Hovered) {
                TEXT
            } else {
                ACCENT_TEXT
            },
            ..button::Style::default()
        })
        .into()
}

/// Secondary button: raised, square.
pub fn secondary<'a, M: Clone + 'a>(name: &'a str, msg: M) -> Element<'a, M> {
    button(text(name).size(13).font(BOLD))
        .padding([9, 16])
        .on_press(msg)
        .style(|_, status| {
            let mut s = square(false, status);
            s.text_color = TEXT;
            s
        })
        .into()
}

/// Main action: red, square.
pub fn primary<'a, M: Clone + 'a>(name: &'a str, msg: M) -> Element<'a, M> {
    button(text(name).size(13).font(BOLD))
        .padding([9, 16])
        .on_press(msg)
        .style(|_, status| square(true, status))
        .into()
}

/// A striped meter: 22 slanted segments, the first `value` (0–1) of them red, and a white tick at `mark` (0–1).
pub fn stripes<'a, M: 'a>(value: f32, mark: Option<f32>) -> Element<'a, M> {
    Canvas::new(Stripes { value, mark })
        .width(Fill)
        .height(22)
        .into()
}

struct Stripes {
    value: f32,
    mark: Option<f32>,
}

impl<M> canvas::Program<M> for Stripes {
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
        let (w, n, gap, skew, y0, h) = (bounds.width, 22usize, 4.0f32, 5.0f32, 5.0f32, 12.0f32);
        let seg = (w - skew - gap * (n as f32 - 1.0)) / n as f32;
        let filled = (self.value.clamp(0.0, 1.0) * n as f32).round() as usize;
        for i in 0..n {
            let x = i as f32 * (seg + gap);
            let p = Path::new(|b| {
                b.move_to(Point::new(x + skew, y0));
                b.line_to(Point::new(x + skew + seg, y0));
                b.line_to(Point::new(x + seg, y0 + h));
                b.line_to(Point::new(x, y0 + h));
                b.close();
            });
            pen.fill(&p, if i < filled { ACCENT } else { RAISED });
        }
        if let Some(m) = self.mark {
            let t = m.clamp(0.0, 1.0) * (w - skew) + skew / 2.0;
            pen.stroke(
                &Path::line(Point::new(t, 0.0), Point::new(t, bounds.height)),
                Stroke::default().with_color(TEXT).with_width(2.0),
            );
        }
        vec![pen.into_geometry()]
    }
}

/// A 1 px divider line.
pub fn rule<'a, M: 'a>() -> Element<'a, M> {
    container(iced::widget::space::horizontal())
        .width(Fill)
        .height(1)
        .style(|_| container::Style {
            background: Some(LINE.into()),
            ..container::Style::default()
        })
        .into()
}

/// Status text in green or red.
pub fn status<'a, M: 'a>(ok: bool, s: impl text::IntoFragment<'a>) -> Element<'a, M> {
    text(s)
        .size(12)
        .font(BOLD)
        .color(if ok { OK } else { BAD })
        .into()
}

/// A small caps state badge: red "ON" / grey "OFF".
pub fn badge<'a, M: 'a>(on: bool, s: &'a str) -> Element<'a, M> {
    container(
        text(s)
            .size(11)
            .font(BOLD)
            .color(if on { ACCENT_TEXT } else { MUTED }),
    )
    .padding([4, 8])
    .style(move |_| container::Style {
        background: Some(if on { ACCENT_DEEP } else { RAISED }.into()),
        ..container::Style::default()
    })
    .into()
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
                background: if on {
                    Some(Background::Color(ACCENT_DEEP))
                } else if hover {
                    Some(Background::Color(RAISED))
                } else {
                    None
                },
                text_color: TEXT,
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
