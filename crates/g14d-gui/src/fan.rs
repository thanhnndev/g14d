//! Fan curve editor: 8 points (temperature, PWM) dragged on a canvas.

use iced::mouse::{self, Button, Cursor};
use iced::widget::canvas::{self, Event, Frame, Geometry, Path, Stroke, Text};
use iced::{Point, Rectangle, Renderer, Size, Theme};

use crate::ui;
use g14d_gui::dbus::FanCurve;

const T_MIN: f32 = 30.0;
const T_MAX: f32 = 100.0;
const PAD_L: f32 = 40.0;
const PAD_B: f32 = 22.0;
const PAD_T: f32 = 10.0;
const PAD_R: f32 = 12.0;
const HIT: f32 = 14.0;

#[derive(Debug, Clone, Copy)]
pub enum Edit {
    /// Point `i` moved to (°C, PWM 0–255).
    Move(usize, u8, u8),
    /// Drag finished: write the curve.
    Done,
}

pub struct Editor<'a> {
    pub curve: &'a FanCurve,
}

#[derive(Default)]
pub struct State {
    drag: Option<usize>,
}

struct Plot {
    x0: f32,
    y0: f32,
    w: f32,
    h: f32,
}

impl Plot {
    fn new(size: Size) -> Self {
        Self {
            x0: PAD_L,
            y0: PAD_T,
            w: size.width - PAD_L - PAD_R,
            h: size.height - PAD_T - PAD_B,
        }
    }

    fn point(&self, temp: u8, pwm: u8) -> Point {
        Point::new(
            self.x0 + (f32::from(temp) - T_MIN) / (T_MAX - T_MIN) * self.w,
            self.y0 + (1.0 - f32::from(pwm) / 255.0) * self.h,
        )
    }

    fn value(&self, p: Point) -> (f32, f32) {
        let t = T_MIN + (p.x - self.x0) / self.w * (T_MAX - T_MIN);
        let pwm = (1.0 - (p.y - self.y0) / self.h) * 255.0;
        (t, pwm)
    }
}

impl<'a> canvas::Program<Edit> for Editor<'a> {
    type State = State;

    fn update(
        &self,
        state: &mut State,
        event: &Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<canvas::Action<Edit>> {
        let plot = Plot::new(bounds.size());
        match event {
            Event::Mouse(mouse::Event::ButtonPressed(Button::Left)) => {
                let pos = cursor.position_in(bounds)?;
                let (i, d) = (0..8)
                    .map(|i| {
                        let p = plot.point(self.curve.temp[i], self.curve.pwm[i]);
                        (i, p.distance(pos))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))?;
                (d < HIT).then(|| {
                    state.drag = Some(i);
                    canvas::Action::capture()
                })
            }
            Event::Mouse(mouse::Event::CursorMoved { .. }) => {
                let i = state.drag?;
                let pos = cursor.position_in(bounds).or_else(|| {
                    cursor
                        .position()
                        .map(|p| Point::new(p.x - bounds.x, p.y - bounds.y))
                })?;
                let (t, pwm) = plot.value(pos);
                // Keep both axes monotonic: a point stays between its neighbours.
                let c = self.curve;
                let t_lo = if i == 0 {
                    T_MIN
                } else {
                    f32::from(c.temp[i - 1]) + 1.0
                };
                let t_hi = if i == 7 {
                    T_MAX
                } else {
                    f32::from(c.temp[i + 1]) - 1.0
                };
                let p_lo = if i == 0 { 0.0 } else { f32::from(c.pwm[i - 1]) };
                let p_hi = if i == 7 {
                    255.0
                } else {
                    f32::from(c.pwm[i + 1])
                };
                let t = t.clamp(t_lo, t_hi.max(t_lo)).round() as u8;
                let pwm = pwm.clamp(p_lo, p_hi.max(p_lo)).round() as u8;
                Some(canvas::Action::publish(Edit::Move(i, t, pwm)).and_capture())
            }
            Event::Mouse(mouse::Event::ButtonReleased(Button::Left)) => {
                state.drag.take()?;
                Some(canvas::Action::publish(Edit::Done).and_capture())
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        state: &State,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let plot = Plot::new(bounds.size());
        let grid = Stroke::default().with_color(ui::RAISED).with_width(1.0);

        for pct in [0u32, 25, 50, 75, 100] {
            let y = plot.y0 + (1.0 - pct as f32 / 100.0) * plot.h;
            frame.stroke(
                &Path::line(Point::new(plot.x0, y), Point::new(plot.x0 + plot.w, y)),
                grid,
            );
            frame.fill_text(Text {
                content: format!("{pct}%"),
                position: Point::new(4.0, y - 7.0),
                color: ui::MUTED,
                size: 11.0.into(),
                ..Text::default()
            });
        }
        for t in [30u8, 40, 50, 60, 70, 80, 90, 100] {
            let x = plot.point(t, 0).x;
            frame.fill_text(Text {
                content: format!("{t}°C"),
                position: Point::new(x - 12.0, plot.y0 + plot.h + 6.0),
                color: ui::MUTED,
                size: 11.0.into(),
                ..Text::default()
            });
        }

        let c = self.curve;
        let pts: Vec<Point> = (0..8).map(|i| plot.point(c.temp[i], c.pwm[i])).collect();
        let accent = if c.enabled { ui::ACCENT } else { ui::MUTED };
        let area = Path::new(|b| {
            b.move_to(Point::new(pts[0].x, plot.y0 + plot.h));
            for p in &pts {
                b.line_to(*p);
            }
            b.line_to(Point::new(pts[7].x, plot.y0 + plot.h));
            b.close();
        });
        frame.fill(&area, accent.scale_alpha(0.12));
        let line = Path::new(|b| {
            b.move_to(pts[0]);
            for p in &pts[1..] {
                b.line_to(*p);
            }
        });
        frame.stroke(&line, Stroke::default().with_color(accent).with_width(2.5));

        let hovered = cursor
            .position_in(bounds)
            .and_then(|pos| (0..8).find(|&i| pts[i].distance(pos) < HIT));
        let active = state.drag.or(hovered);
        for (i, p) in pts.iter().enumerate() {
            let big = active == Some(i);
            let dot = Path::circle(*p, if big { 6.5 } else { 5.0 });
            frame.fill(&dot, if big { accent } else { ui::BG });
            frame.stroke(&dot, Stroke::default().with_color(accent).with_width(2.0));
        }
        if let Some(i) = active {
            let p = pts[i];
            let label = format!(
                "{}°C · {}%",
                c.temp[i],
                (u32::from(c.pwm[i]) * 100 + 127) / 255
            );
            let at = Point::new((p.x - 34.0).max(plot.x0), (p.y - 30.0).max(0.0));
            frame.fill_rectangle(at, Size::new(76.0, 20.0), ui::RAISED);
            frame.fill_text(Text {
                content: label,
                position: Point::new(at.x + 7.0, at.y + 3.0),
                color: ui::TEXT,
                size: 11.0.into(),
                ..Text::default()
            });
        }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(
        &self,
        state: &State,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> mouse::Interaction {
        if state.drag.is_some() {
            return mouse::Interaction::Grabbing;
        }
        let plot = Plot::new(bounds.size());
        let over = cursor.position_in(bounds).is_some_and(|pos| {
            (0..8).any(|i| {
                plot.point(self.curve.temp[i], self.curve.pwm[i])
                    .distance(pos)
                    < HIT
            })
        });
        if over {
            mouse::Interaction::Grab
        } else {
            mouse::Interaction::default()
        }
    }
}
