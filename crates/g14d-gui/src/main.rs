//! g14d settings window: the one app for the G14. ASUS controls go through asusd's D-Bus API (asusctl's daemon,
//! never reimplemented), speakers, the mic, face unlock and per-app colour through the g14d daemon.
//!
//! Renderer: wgpu on the Radeon iGPU (Vulkan limited to its driver, so the NVIDIA GPU is never woken), tiny-skia
//! (software) as the fallback. Measured 2026-12-14 with `G14D_GUI_BENCH_HZ=15` at 2840×1760: software 13–65 ms a
//! frame in a scrolling dialog (the face page, the camera check), wgpu about 2 ms.
//!
//! Development aids (environment): `G14D_GUI_PAGE=<page name>` opens that page, `G14D_GUI_SCREENSHOT=<file.ppm>` saves
//! the window as rendered once, 2 s after start (`G14D_GUI_SHOT_DELAY=<s>` for later), `G14D_GUI_DEMO=1` (or
//! `name`, `one-look`, `enroll`, `check`, `keyring`, `keyring-lost`, `keyring-off`) shows sample microphone and face unlock state, `G14D_GUI_FACE_CHECK=1` starts a camera
//! check against the real face service, `G14D_GUI_BENCH_HZ=<n>` redraws n times a second (to measure a frame).

use g14d_gui::dbus;
mod camera_page;
mod dashboard;
mod display_page;
mod face_page;
mod fan;
mod mic_page;
mod popover;
mod ui;

use std::collections::HashMap;

use g14d_gui::camera::{self, CameraState, CameraWrite};
use g14d_gui::colour::{self, ColourState, ColourWrite};
use g14d_gui::dbus::Unavailable;
use g14d_gui::defaults::{self, DefaultsState, DefaultsWrite};
use g14d_gui::face::{
    self, FaceCall, FaceReply, FaceState, JobEvent, Settings, Target, TestResult,
};
use g14d_gui::links;
use g14d_gui::mic::{self, MicState, MicWrite};

use dbus::{Asus, Buses, FanCurve, Power, Profile, SpeakerState, Write};
use iced::widget::{
    Canvas, Column, column, container, pick_list, row, slider, space, text, toggler,
};
use iced::{Element, Fill, Length, Size, Subscription, Task, Theme, time, window};

fn main() -> iced::Result {
    radeon_only();
    if is_popover() {
        return iced::application(App::new, App::update, App::view)
            .title("g14d")
            .theme(App::theme)
            .subscription(App::subscription)
            // The popover draws its own rounded background; the window itself is transparent.
            .style(|_, _| iced::theme::Style {
                background_color: iced::Color::TRANSPARENT,
                text_color: ui::TEXT,
            })
            .window(window::Settings {
                size: Size::new(popover::WIDTH, popover::HEIGHT),
                resizable: false,
                decorations: false,
                transparent: true,
                platform_specific: window::settings::PlatformSpecific {
                    application_id: popover::APP_ID.into(),
                    ..Default::default()
                },
                ..window::Settings::default()
            })
            .antialiasing(true)
            .run();
    }
    iced::application(App::new, App::update, App::view)
        .title("g14d")
        .theme(App::theme)
        .subscription(App::subscription)
        .window(window::Settings {
            size: Size::new(1240.0, 860.0),
            min_size: Some(Size::new(1040.0, 700.0)),
            platform_specific: window::settings::PlatformSpecific {
                application_id: SETTINGS_APP_ID.into(),
                ..Default::default()
            },
            ..window::Settings::default()
        })
        .antialiasing(true)
        .run()
}

const SETTINGS_APP_ID: &str = "dev.thanhnn.g14d";

/// The window draws on the GPU (wgpu): the software renderer repainted a scrolling dialog in 13–65 ms a frame at
/// 2840×1760, too slow for the camera check. Vulkan is limited to the Radeon iGPU's driver so the window never loads
/// the NVIDIA driver (which would wake the dGPU). Without that driver file wgpu falls back to the software renderer.
fn radeon_only() {
    const RADV: &str = "/usr/share/vulkan/icd.d/radeon_icd.json";
    if std::env::var_os("VK_DRIVER_FILES").is_none()
        && std::env::var_os("VK_ICD_FILENAMES").is_none()
        && std::path::Path::new(RADV).exists()
    {
        // SAFETY: called first thing in main, before any thread exists.
        unsafe {
            std::env::set_var("VK_DRIVER_FILES", RADV);
        }
    }
    if std::env::var_os("WGPU_BACKEND").is_none() {
        // SAFETY: as above.
        unsafe {
            std::env::set_var("WGPU_BACKEND", "vulkan");
        }
    }
}

fn is_popover() -> bool {
    std::env::args().any(|a| a == "--popover")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Page {
    Performance,
    Gpu,
    Battery,
    Lighting,
    Audio,
    Microphone,
    Camera,
    FaceUnlock,
    Display,
    General,
}

impl Page {
    const ALL: [Page; 10] = [
        Page::Performance,
        Page::Gpu,
        Page::Battery,
        Page::Lighting,
        Page::Audio,
        Page::Microphone,
        Page::Camera,
        Page::FaceUnlock,
        Page::Display,
        Page::General,
    ];

    fn name(self) -> &'static str {
        match self {
            Page::Performance => "Performance",
            Page::Gpu => "GPU",
            Page::Battery => "Battery",
            Page::Lighting => "Lighting",
            Page::Audio => "Audio",
            Page::Microphone => "Microphone",
            Page::Camera => "Camera",
            Page::FaceUnlock => "Face unlock",
            Page::Display => "Display",
            Page::General => "General",
        }
    }
}

/// What to read again after a write.
#[derive(Debug, Clone, Copy)]
enum Reload {
    Asus,
    Curves,
    Speaker,
    Mic,
    Camera,
    Face,
    Colour,
    Defaults,
}

#[derive(Debug, Clone)]
enum Message {
    Connected(Result<Buses, String>),
    AsusLoaded(Result<Asus, String>),
    CurvesLoaded(Profile, Result<Vec<FanCurve>, String>),
    SpeakerLoaded(Result<SpeakerState, String>),
    /// Open the page as a dialog over the dashboard.
    Nav(Page),
    CloseDialog,
    /// New temperature, power or fan readings (sent only when what is shown changes).
    Live(dashboard::Shown),
    Write(Write, Reload),
    Written(Reload, Result<(), String>),
    FanProfile(Profile),
    FanSelect(usize),
    Fan(fan::Edit),
    ChargeDrag(u8),
    ChargeRelease,
    AttrDrag(&'static str, i32),
    AttrRelease,
    SlashDrag(u8),
    SlashRelease,
    ToggleLimits,
    DismissError,
    /// Open a link of the About section in the browser.
    OpenLink(&'static str),
    LinkOpened(Result<(), String>),
    ClickToDo,
    TakeScreenshot,
    Screenshot(window::Screenshot),
    OpenSettings,
    Close,
    MicLoaded(Result<MicState, Unavailable>),
    MicWrite(MicWrite),
    MicWritten(Result<(), String>),
    MicStrengthDrag(f64),
    MicStrengthRelease,
    MicLevelsTick,
    MicLevels(Option<(f64, f64)>),
    CameraLoaded(Result<CameraState, Unavailable>),
    DefaultsLoaded(Result<DefaultsState, Unavailable>),
    DefaultsWrite(DefaultsWrite),
    DefaultsWritten(Result<(), String>),
    CameraWrite(CameraWrite),
    CameraWritten(Result<(), String>),
    /// Of the light (true) or the blur.
    CameraStrengthDrag(bool, f64),
    CameraStrengthRelease,
    /// Live view on or off.
    CameraView(bool),
    CameraLive(camera_page::LiveEvent),
    /// Once a second while the camera page is open.
    CameraTick,
    ColourLoaded(Result<ColourState, Unavailable>),
    ColourWrite(ColourWrite),
    ColourWritten(Result<(), String>),
    /// The app id typed (or picked) for a new rule.
    ColourNew(String),
    FaceLoaded(Result<FaceState, Unavailable>),
    FaceCall(FaceCall),
    FaceReplied(Result<FaceReply, Unavailable>),
    FaceJob(JobEvent),
    EnrollOpen,
    /// Open the enrollment set to one look (the page suggests the missing glasses look).
    EnrollOpenLook(face::Look),
    EnrollLook(face::Look),
    /// Open a camera check (live picture and match, nothing saved).
    FacePreview,
    /// Once a second while a face job runs, to move the clock.
    FaceTick,
    EnrollName(String),
    EnrollCancel,
    RenameStart(String, String),
    RenameText(String),
    RenameCommit,
    RenameCancel,
    RemoveAsk(String),
    PamToggle(Target),
    Copy(String),
    FaceDraft(Settings),
    /// Save at once (a toggle, not a slider).
    FaceSettings(Settings),
    FaceDraftRelease,
    FaceAdvanced,
    Keyring(face_page::KeyringMsg),
}

struct App {
    /// The page open as a dialog over the dashboard.
    dialog: Option<Page>,
    live: dashboard::Shown,
    buses: Option<Buses>,
    asus: Option<Asus>,
    speaker: Result<SpeakerState, String>,
    power: Power,
    fan_profile: Profile,
    fan_select: usize,
    curves: Vec<FanCurve>,
    charge_drag: Option<u8>,
    attr_drag: Option<(&'static str, i32)>,
    slash_drag: Option<u8>,
    limits_open: bool,
    error: Option<String>,
    screenshot: Option<std::path::PathBuf>,
    popover: bool,
    /// Sample state instead of the services (`G14D_GUI_DEMO`).
    demo: bool,
    mic: Option<Result<MicState, Unavailable>>,
    mic_strength: Option<f64>,
    mic_levels: Option<(f64, f64)>,
    camera: Option<Result<CameraState, Unavailable>>,
    defaults: Option<Result<DefaultsState, Unavailable>>,
    camera_strength: Option<(bool, f64)>,
    camera_live: Option<camera_page::Live>,
    colour: Option<Result<ColourState, Unavailable>>,
    colour_new: String,
    face: Option<Result<FaceState, Unavailable>>,
    face_testing: bool,
    face_test: Option<Result<TestResult, String>>,
    /// Successful tests this run, oldest first.
    face_history: Vec<TestResult>,
    keyring: face_page::Keyring,
    enroll: Option<face_page::Enroll>,
    face_rename: Option<(String, String)>,
    face_remove: Option<String>,
    face_draft: Option<Settings>,
    face_advanced: bool,
    pam: HashMap<Target, bool>,
    pam_open: Option<Target>,
}

/// A face job to watch; the connection that started it comes along (the service sends only to it).
#[derive(Clone)]
struct JobKey {
    job: String,
    conn: zbus::Connection,
}

impl std::hash::Hash for JobKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.job.hash(state);
    }
}

impl App {
    fn new() -> (Self, Task<Message>) {
        let demo = std::env::var("G14D_GUI_DEMO")
            .ok()
            .filter(|v| !v.is_empty());
        (
            Self {
                dialog: std::env::var("G14D_GUI_PAGE").ok().and_then(|n| {
                    Page::ALL
                        .into_iter()
                        .find(|p| p.name().eq_ignore_ascii_case(&n))
                }),
                live: dashboard::Shown::default(),
                buses: None,
                asus: None,
                speaker: Err("Connecting…".into()),
                power: dbus::read_power(),
                fan_profile: Profile::Performance,
                fan_select: 0,
                curves: Vec::new(),
                charge_drag: None,
                attr_drag: None,
                slash_drag: None,
                limits_open: false,
                error: None,
                screenshot: std::env::var_os("G14D_GUI_SCREENSHOT").map(Into::into),
                popover: is_popover(),
                demo: demo.is_some(),
                mic: demo.is_some().then(|| Ok(mic::demo())),
                mic_strength: None,
                mic_levels: demo.is_some().then_some((-18.0, -24.0)),
                camera: demo.is_some().then(|| Ok(camera::demo())),
                defaults: demo.is_some().then(|| Ok(defaults::demo())),
                camera_strength: None,
                camera_live: demo.is_some().then(camera_page::Live::demo),
                colour: demo.is_some().then(|| Ok(colour::demo())),
                colour_new: String::new(),
                face: demo.as_deref().map(|d| {
                    let mut f = face::demo();
                    if d == "one-look" {
                        // only the glasses look enrolled: the page suggests the other
                        f.models.retain(|m| m.look == face::Look::Glasses);
                    }
                    Ok(f)
                }),
                face_testing: false,
                face_test: demo.is_some().then(|| {
                    Ok(TestResult {
                        matched: true,
                        score: 0.71,
                        model: "b2".into(),
                        elapsed_ms: 420,
                    })
                }),
                face_history: Vec::new(),
                keyring: face_page::Keyring {
                    step: match demo.as_deref() {
                        Some("keyring") => face_page::KeyringStep::Key(
                            "q7Vd0dPpY1m3Xk2mJb6H5sL9tR4wZcA8eN1uGfOiK3o=".into(),
                        ),
                        Some("keyring-lost") => face_page::KeyringStep::OnlyCopy(
                            "q7Vd0dPpY1m3Xk2mJb6H5sL9tR4wZcA8eN1uGfOiK3o=".into(),
                        ),
                        Some("keyring-off") => face_page::KeyringStep::Disable {
                            password: "secret".into(),
                            again: String::new(),
                        },
                        _ => face_page::KeyringStep::Idle,
                    },
                    error: None,
                    pam_open: false,
                },
                enroll: match demo.as_deref() {
                    Some("enroll") => Some(face_page::Enroll {
                        name: "Glasses".into(),
                        job: Some("/dev/thanhnn/G14d/Face/Jobs/1".into()),
                        started: Some(std::time::Instant::now()),
                        captured: 4,
                        needed: 10,
                        hint: "Turn your head a little".into(),
                        frame: Some(face_page::Shown::new(&face::demo_frame())),
                        frames: 31,
                        ..Default::default()
                    }),
                    Some("check") => Some(face_page::Enroll {
                        preview: true,
                        job: Some("/dev/thanhnn/G14d/Face/Jobs/2".into()),
                        started: Some(std::time::Instant::now()),
                        frame: Some(face_page::Shown::new(&face::demo_frame())),
                        frames: 42,
                        hint: "Matches \u{201c}Glasses\u{201d}".into(),
                        ..Default::default()
                    }),
                    Some("name") => Some(face_page::new_enroll(Some(&face::demo()))),
                    _ => None,
                },
                face_rename: None,
                face_remove: None,
                face_draft: None,
                face_advanced: demo.as_deref() == Some("1"),
                pam: read_pam(),
                pam_open: (demo.as_deref() == Some("1")).then_some(Target::Sudo),
            },
            Task::perform(dbus::connect(), Message::Connected),
        )
    }

    fn theme(&self) -> Theme {
        ui::theme()
    }

    fn subscription(&self) -> Subscription<Message> {
        let shot = if self.screenshot.is_some() {
            let delay = std::env::var("G14D_GUI_SHOT_DELAY")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2);
            time::every(std::time::Duration::from_secs(delay)).map(|_| Message::TakeScreenshot)
        } else {
            Subscription::none()
        };
        if !self.popover {
            // The microphone card shows a level meter, so levels are read while suppression or the monitor is on.
            let levels = if !self.demo
                && matches!(&self.mic, Some(Ok(m))
                    if m.monitor || m.enabled && m.active_engine.ends_with("dpdfnet2"))
            {
                time::every(std::time::Duration::from_millis(100)).map(|_| Message::MicLevelsTick)
            } else {
                Subscription::none()
            };
            let job = match (
                self.enroll.as_ref().and_then(|e| e.job.clone()),
                &self.buses,
            ) {
                (Some(job), Some(b)) if !self.demo => Subscription::run_with(
                    JobKey {
                        job,
                        conn: face::bus(b),
                    },
                    |k| {
                        let k = k.clone();
                        iced::stream::channel(64, async move |mut tx| {
                            face::watch_job(k.conn, k.job, |e| {
                                let _ = tx.try_send(e);
                            })
                            .await;
                        })
                    },
                )
                .map(Message::FaceJob),
                _ => Subscription::none(),
            };
            let tick = if self.enroll.as_ref().is_some_and(|e| e.job.is_some()) {
                time::every(std::time::Duration::from_secs(1)).map(|_| Message::FaceTick)
            } else {
                Subscription::none()
            };
            let live = Subscription::run(dashboard::updates);
            let camera = if self.dialog == Some(Page::Camera) && !self.demo {
                let tick =
                    time::every(std::time::Duration::from_secs(1)).map(|_| Message::CameraTick);
                match (&self.camera_live, &self.camera) {
                    (Some(l), Some(Ok(s))) if l.error.is_none() && !s.socket.is_empty() => {
                        Subscription::batch([tick, camera_page::live(s.socket.clone())])
                    }
                    _ => tick,
                }
            } else {
                Subscription::none()
            };
            // `G14D_GUI_BENCH_HZ=<n>`: redraw n times a second (to measure what one frame costs).
            let bench = match std::env::var("G14D_GUI_BENCH_HZ")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
            {
                Some(hz) if hz > 0 => time::every(std::time::Duration::from_millis(1000 / hz))
                    .map(|_| Message::FaceTick),
                _ => Subscription::none(),
            };
            let close = if self.dialog.is_some() {
                iced::keyboard::listen().filter_map(|e| match e {
                    iced::keyboard::Event::KeyPressed {
                        key: iced::keyboard::Key::Named(iced::keyboard::key::Named::Escape),
                        ..
                    } => Some(Message::CloseDialog),
                    _ => None,
                })
            } else {
                Subscription::none()
            };
            return Subscription::batch([shot, levels, job, tick, live, camera, close, bench]);
        }
        // The popover goes away when focus leaves it or on Escape, like a menu.
        let unfocus = window::events()
            .filter_map(|(_, e)| matches!(e, window::Event::Unfocused).then_some(Message::Close));
        let escape = iced::keyboard::listen().filter_map(|e| match e {
            iced::keyboard::Event::KeyPressed {
                key: iced::keyboard::Key::Named(iced::keyboard::key::Named::Escape),
                ..
            } => Some(Message::Close),
            _ => None,
        });
        Subscription::batch([shot, unfocus, escape])
    }

    fn reload(&self, what: Reload) -> Task<Message> {
        let Some(b) = &self.buses else {
            return Task::none();
        };
        match what {
            Reload::Asus => Task::perform(dbus::load_asus(b.system.clone()), Message::AsusLoaded),
            Reload::Curves => {
                let p = self.fan_profile;
                Task::perform(dbus::load_curves(b.system.clone(), p), move |r| {
                    Message::CurvesLoaded(p, r)
                })
            }
            Reload::Speaker => Task::perform(
                dbus::load_speaker(b.session.clone()),
                Message::SpeakerLoaded,
            ),
            Reload::Mic if !self.demo => {
                Task::perform(mic::load(b.session.clone()), Message::MicLoaded)
            }
            Reload::Camera if !self.demo => {
                Task::perform(camera::load(b.session.clone()), Message::CameraLoaded)
            }
            Reload::Face if !self.demo => {
                Task::perform(face::load(face::bus(b)), Message::FaceLoaded)
            }
            Reload::Colour if !self.demo => {
                Task::perform(colour::load(b.session.clone()), Message::ColourLoaded)
            }
            Reload::Defaults if !self.demo => {
                Task::perform(defaults::load(b.session.clone()), Message::DefaultsLoaded)
            }
            Reload::Mic | Reload::Camera | Reload::Face | Reload::Colour | Reload::Defaults => {
                Task::none()
            }
        }
    }

    fn write(&self, w: Write, then: Reload) -> Task<Message> {
        match &self.buses {
            Some(b) => Task::perform(dbus::apply(b.clone(), w), move |r| {
                Message::Written(then, r)
            }),
            None => Task::none(),
        }
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Connected(Ok(b)) => {
                self.buses = Some(b);
                let check = if std::env::var_os("G14D_GUI_FACE_CHECK").is_some() {
                    self.update(Message::FacePreview)
                } else {
                    Task::none()
                };
                return Task::batch([
                    self.reload(Reload::Asus),
                    self.reload(Reload::Speaker),
                    self.reload(Reload::Mic),
                    self.reload(Reload::Camera),
                    self.reload(Reload::Face),
                    self.reload(Reload::Colour),
                    self.reload(Reload::Defaults),
                    check,
                ]);
            }
            Message::Connected(Err(e)) => self.error = Some(format!("D-Bus: {e}")),
            Message::AsusLoaded(Ok(a)) => {
                let first = self.asus.is_none();
                if first {
                    // Open the fan editor on the profile that is active now.
                    self.fan_profile = a.profile;
                }
                self.asus = Some(a);
                self.power = dbus::read_power();
                if first {
                    return self.reload(Reload::Curves);
                }
            }
            Message::AsusLoaded(Err(e)) => self.error = Some(format!("asusd: {e}")),
            Message::CurvesLoaded(p, Ok(c)) => {
                if p == self.fan_profile {
                    self.curves = c;
                    self.fan_select = self.fan_select.min(self.curves.len().saturating_sub(1));
                }
            }
            Message::CurvesLoaded(_, Err(e)) => self.error = Some(format!("Fan curves: {e}")),
            Message::SpeakerLoaded(r) => self.speaker = r,
            Message::CloseDialog => {
                self.dialog = None;
                if !self.demo && self.camera_live.take().is_some() {
                    return self.reload(Reload::Camera);
                }
            }
            Message::Live(l) => {
                self.live = l;
                self.power = dbus::read_power();
            }
            Message::Nav(p) => {
                self.dialog = Some(p);
                self.power = dbus::read_power();
                match p {
                    Page::Audio => return self.reload(Reload::Speaker),
                    Page::Microphone => return self.reload(Reload::Mic),
                    Page::Camera => return self.reload(Reload::Camera),
                    Page::Display => return self.reload(Reload::Colour),
                    Page::General => return self.reload(Reload::Defaults),
                    Page::FaceUnlock => {
                        self.pam = read_pam();
                        return self.reload(Reload::Face);
                    }
                    _ => {}
                }
            }
            Message::Write(w, then) => return self.write(w, then),
            Message::Written(then, r) => {
                if let Err(e) = r {
                    self.error = Some(e);
                }
                return self.reload(then);
            }
            Message::FanProfile(p) => {
                self.fan_profile = p;
                return self.reload(Reload::Curves);
            }
            Message::FanSelect(i) => self.fan_select = i,
            Message::Fan(fan::Edit::Move(i, t, pwm)) => {
                if let Some(c) = self.curves.get_mut(self.fan_select) {
                    c.temp[i] = t;
                    c.pwm[i] = pwm;
                }
            }
            Message::Fan(fan::Edit::Done) => {
                if let Some(c) = self.curves.get(self.fan_select) {
                    // Editing a curve turns the custom curve on for this fan.
                    let c = FanCurve {
                        enabled: true,
                        ..c.clone()
                    };
                    return self.write(Write::FanCurve(self.fan_profile, c), Reload::Curves);
                }
            }
            Message::ChargeDrag(v) => self.charge_drag = Some(v),
            Message::ChargeRelease => {
                if let Some(v) = self.charge_drag.take() {
                    return self.write(Write::ChargeLimit(v), Reload::Asus);
                }
            }
            Message::AttrDrag(k, v) => self.attr_drag = Some((k, v)),
            Message::AttrRelease => {
                if let Some((k, v)) = self.attr_drag.take() {
                    return self.write(Write::Attr(k.to_string(), v), Reload::Asus);
                }
            }
            Message::SlashDrag(v) => self.slash_drag = Some(v),
            Message::SlashRelease => {
                if let (Some(v), Some(a)) = (self.slash_drag.take(), self.aura()) {
                    return self.write(Write::SlashBrightness(a.path.clone(), v), Reload::Asus);
                }
            }
            Message::ToggleLimits => self.limits_open = !self.limits_open,
            Message::DismissError => self.error = None,
            Message::OpenLink(url) => {
                let conn = self.buses.as_ref().map(|b| b.session.clone());
                return Task::perform(links::open(conn, url), Message::LinkOpened);
            }
            Message::LinkOpened(r) => {
                if let Err(e) = r {
                    self.error = Some(e);
                }
            }
            Message::ClickToDo => match links::start_click_to_do() {
                Ok(()) => return iced::exit(),
                Err(e) => self.error = Some(e),
            },
            Message::OpenSettings => {
                if let Ok(exe) = std::env::current_exe() {
                    let _ = std::process::Command::new(exe).spawn();
                }
                return iced::exit();
            }
            Message::Close => return iced::exit(),
            Message::MicLoaded(r) => self.mic = Some(r),
            Message::MicWrite(w) => {
                if let Some(b) = &self.buses
                    && !self.demo
                {
                    return Task::perform(mic::apply(b.session.clone(), w), Message::MicWritten);
                }
            }
            Message::MicWritten(r) => {
                if let Err(e) = r {
                    self.error = Some(e);
                }
                return self.reload(Reload::Mic);
            }
            Message::MicStrengthDrag(v) => self.mic_strength = Some(v),
            Message::MicStrengthRelease => {
                if let Some(v) = self.mic_strength.take() {
                    return self.update(Message::MicWrite(MicWrite::Strength(v)));
                }
            }
            Message::MicLevelsTick => {
                if let Some(b) = &self.buses {
                    return Task::perform(mic::levels(b.session.clone()), Message::MicLevels);
                }
            }
            Message::MicLevels(l) => self.mic_levels = l,
            Message::CameraLoaded(r) => self.camera = Some(r),
            Message::DefaultsLoaded(r) => self.defaults = Some(r),
            Message::DefaultsWrite(w) => {
                if let Some(b) = &self.buses
                    && !self.demo
                {
                    return Task::perform(
                        defaults::apply(b.session.clone(), w),
                        Message::DefaultsWritten,
                    );
                }
            }
            Message::DefaultsWritten(r) => {
                if let Err(e) = r {
                    self.error = Some(e);
                }
                return self.reload(Reload::Defaults);
            }
            Message::CameraTick => return self.reload(Reload::Camera),
            Message::CameraWrite(w) => {
                if let Some(b) = &self.buses
                    && !self.demo
                {
                    return Task::perform(
                        camera::apply(b.session.clone(), w),
                        Message::CameraWritten,
                    );
                }
            }
            Message::CameraWritten(r) => {
                if let Err(e) = r {
                    self.error = Some(e);
                }
                return self.reload(Reload::Camera);
            }
            Message::CameraStrengthDrag(light, v) => self.camera_strength = Some((light, v)),
            Message::CameraStrengthRelease => {
                if let Some((light, v)) = self.camera_strength.take() {
                    if let Some(Ok(s)) = &mut self.camera {
                        *(if light {
                            &mut s.light_strength
                        } else {
                            &mut s.strength
                        }) = v;
                    }
                    let w = if light {
                        CameraWrite::LightStrength(v)
                    } else {
                        CameraWrite::Strength(v)
                    };
                    return self.update(Message::CameraWrite(w));
                }
            }
            Message::CameraView(on) => {
                self.camera_live = on.then(camera_page::Live::default);
                return self.reload(Reload::Camera);
            }
            Message::CameraLive(e) => {
                if let Some(l) = &mut self.camera_live {
                    match e {
                        camera_page::LiveEvent::Frame(f) => l.show(f),
                        camera_page::LiveEvent::Ended(e) => {
                            l.error = Some(format!("The live view stopped: {e}"));
                        }
                    }
                }
            }
            Message::ColourLoaded(r) => self.colour = Some(r),
            Message::ColourWrite(w) => {
                if let ColourWrite::Rules(r) = &w
                    && r.iter()
                        .any(|x| x.0.eq_ignore_ascii_case(self.colour_new.trim()))
                {
                    self.colour_new.clear();
                }
                if let Some(b) = &self.buses
                    && !self.demo
                {
                    return Task::perform(
                        colour::apply(b.session.clone(), w),
                        Message::ColourWritten,
                    );
                }
            }
            Message::ColourWritten(r) => {
                if let Err(e) = r {
                    self.error = Some(e);
                }
                return self.reload(Reload::Colour);
            }
            Message::ColourNew(v) => self.colour_new = v,
            Message::FaceLoaded(r) => self.face = Some(r),
            Message::FaceCall(c) => return self.face_call(c),
            Message::FaceReplied(r) => {
                self.face_testing = false;
                match r {
                    Ok(FaceReply::Job(job)) => {
                        if let Some(e) = &mut self.enroll {
                            e.job = Some(job);
                            e.started = Some(std::time::Instant::now());
                            e.finished = false;
                            e.error = None;
                        }
                    }
                    Ok(FaceReply::Test(t)) => {
                        self.face_history.push(t.clone());
                        if self.face_history.len() > 5 {
                            self.face_history.remove(0);
                        }
                        self.face_test = Some(Ok(t));
                    }
                    Ok(FaceReply::Done) => {
                        self.face_rename = None;
                        self.face_remove = None;
                        self.face_draft = None;
                        return self.reload(Reload::Face);
                    }
                    Err(Unavailable::NotInstalled)
                        if self.enroll.as_ref().is_some_and(|e| e.preview) =>
                    {
                        if let Some(e) = &mut self.enroll {
                            e.finished = true;
                            e.error = Some(
                                "This g14d-faced has no camera check yet: it needs a newer version.".into(),
                            );
                        }
                    }
                    Err(e) => {
                        let msg = format!("Face unlock: {e}");
                        match &mut self.enroll {
                            Some(en) => en.error = Some(msg),
                            None => self.error = Some(msg),
                        }
                    }
                }
            }
            Message::FaceJob(ev) => match ev {
                JobEvent::Progress {
                    captured,
                    needed,
                    hint,
                } => {
                    if let Some(e) = &mut self.enroll {
                        e.captured = captured;
                        e.needed = needed;
                        e.hint = hint;
                    }
                }
                JobEvent::Frame(f) => {
                    if let Some(e) = &mut self.enroll {
                        e.frame = Some(face_page::Shown::new(&f));
                        e.frames += 1;
                    }
                }
                JobEvent::Done { ok, error, .. }
                    if self.enroll.as_ref().is_some_and(|e| e.preview) =>
                {
                    if let Some(e) = &mut self.enroll {
                        e.job = None;
                        e.finished = true;
                        if !ok && !error.is_empty() && error != "cancelled" {
                            e.error = Some(error);
                        }
                    }
                }
                JobEvent::Done { ok, error, .. } => {
                    if ok {
                        self.enroll = None;
                        return self.reload(Reload::Face);
                    }
                    if let Some(e) = &mut self.enroll {
                        e.job = None;
                        e.error = Some(if error.is_empty() {
                            "Adding the face did not finish.".into()
                        } else {
                            error
                        });
                    }
                }
                JobEvent::Lost(why) => {
                    if let Some(e) = &mut self.enroll {
                        e.job = None;
                        e.error = Some(format!("Lost the face service: {why}"));
                    }
                }
            },
            Message::EnrollOpen => {
                self.enroll = Some(face_page::new_enroll(
                    self.face.as_ref().and_then(|f| f.as_ref().ok()),
                ));
            }
            Message::EnrollOpenLook(l) => self.enroll = Some(face_page::Enroll::for_look(l)),
            Message::EnrollLook(l) => {
                if let Some(e) = &mut self.enroll {
                    // a look's default name follows the look; a typed name stays
                    if e.name.is_empty() || e.name == e.look.name() {
                        e.name = l.name().to_string();
                    }
                    e.look = l;
                }
            }
            Message::FacePreview => {
                self.enroll = Some(face_page::Enroll {
                    preview: true,
                    started: Some(std::time::Instant::now()),
                    ..Default::default()
                });
                return self.face_call(FaceCall::Preview(face_page::PREVIEW_MS));
            }
            Message::FaceTick => {}
            Message::EnrollName(n) => {
                if let Some(e) = &mut self.enroll {
                    let l = face::Look::from_name(&n);
                    if l != face::Look::Other {
                        e.look = l;
                    }
                    e.name = n;
                }
            }
            Message::EnrollCancel => {
                if let Some(job) = self.enroll.take().and_then(|e| e.job) {
                    return self.face_call(FaceCall::Cancel(job));
                }
            }
            Message::RenameStart(id, name) => self.face_rename = Some((id, name)),
            Message::RenameText(t) => {
                if let Some((_, name)) = &mut self.face_rename {
                    *name = t;
                }
            }
            Message::RenameCommit => {
                if let Some((id, name)) = self.face_rename.clone()
                    && !name.trim().is_empty()
                {
                    return self.face_call(FaceCall::Rename(id, name.trim().to_string()));
                }
            }
            Message::RenameCancel => self.face_rename = None,
            Message::RemoveAsk(id) => self.face_remove = Some(id),
            Message::PamToggle(t) => {
                self.pam = read_pam();
                self.pam_open = (self.pam_open != Some(t)).then_some(t);
            }
            Message::Copy(s) => return iced::clipboard::write(s),
            Message::FaceDraft(s) => self.face_draft = Some(s),
            Message::FaceSettings(s) => {
                self.face_draft = Some(s.clone());
                return self.face_call(FaceCall::Settings(s));
            }
            Message::FaceDraftRelease => {
                if let Some(s) = self.face_draft.clone() {
                    return self.face_call(FaceCall::Settings(s));
                }
            }
            Message::FaceAdvanced => self.face_advanced = !self.face_advanced,
            Message::Keyring(m) => return self.keyring_update(m),
            Message::TakeScreenshot => {
                return window::latest()
                    .and_then(window::screenshot)
                    .map(Message::Screenshot);
            }
            Message::Screenshot(shot) => {
                if let Some(path) = self.screenshot.take() {
                    let mut ppm =
                        format!("P6\n{} {}\n255\n", shot.size.width, shot.size.height).into_bytes();
                    ppm.extend(
                        shot.rgba
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .flat_map(|px| [px[0], px[1], px[2]]),
                    );
                    if let Err(e) = std::fs::write(&path, ppm) {
                        eprintln!("g14d-gui: screenshot {}: {e}", path.display());
                    }
                }
            }
        }
        Task::none()
    }

    fn face_call(&mut self, c: FaceCall) -> Task<Message> {
        if self.demo {
            return Task::none();
        }
        if matches!(c, FaceCall::Test(_)) {
            self.face_testing = true;
            self.face_test = None;
        }
        match &self.buses {
            Some(b) => Task::perform(face::call(face::bus(b), c), Message::FaceReplied),
            None => Task::none(),
        }
    }

    fn aura(&self) -> Option<&dbus::Aura> {
        self.asus.as_ref().and_then(|a| a.aura.as_ref())
    }

    fn view(&self) -> Element<'_, Message> {
        if self.popover {
            return self.popover_view();
        }
        self.dashboard_view()
    }

    fn performance<'a>(&'a self, a: &'a Asus) -> Element<'a, Message> {
        let profiles = || Profile::ALL.map(|p| (p, p.name().to_string()));
        let active = format!(
            "Now {} · {}",
            a.profile.name(),
            if self.power.on_ac == Some(false) {
                "on battery"
            } else {
                "on AC"
            }
        );
        let modes = ui::section(
            "Profile",
            Some(ui::note(active).into()),
            row![
                column![
                    ui::label("On AC"),
                    ui::segmented(profiles(), Some(a.on_ac), |p| {
                        Message::Write(Write::ProfileOnAc(p), Reload::Asus)
                    }),
                ]
                .spacing(6)
                .width(Fill),
                column![
                    ui::label("On battery"),
                    ui::segmented(profiles(), Some(a.on_battery), |p| {
                        Message::Write(Write::ProfileOnBattery(p), Reload::Asus)
                    }),
                ]
                .spacing(6)
                .width(Fill),
            ]
            .spacing(14),
        );

        let fans: Element<'_, Message> = match self.curves.get(self.fan_select) {
            Some(curve) => {
                let enabled = self.curves.iter().any(|c| c.enabled);
                let fan_names: Vec<(usize, String)> = self
                    .curves
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (i, c.fan.clone()))
                    .collect();
                let profile = self.fan_profile;
                let editor: Element<'_, fan::Edit> = Canvas::new(fan::Editor { curve })
                    .width(Fill)
                    .height(230)
                    .into();
                ui::section(
                    "Fan curve",
                    None,
                    column![
                        row![
                            container(ui::segmented(
                                profiles(),
                                Some(profile),
                                Message::FanProfile
                            ))
                            .width(Length::FillPortion(3)),
                            container(ui::segmented(
                                fan_names,
                                Some(self.fan_select),
                                Message::FanSelect
                            ))
                            .width(Length::FillPortion(2)),
                        ]
                        .spacing(10),
                        editor.map(Message::Fan),
                        row![
                            toggler(enabled)
                                .label("Custom curves")
                                .text_size(13)
                                .on_toggle(move |on| Message::Write(
                                    Write::FansEnabled(profile, on),
                                    Reload::Curves
                                )),
                            space::horizontal(),
                            ui::note(if enabled {
                                "Drag a point to edit."
                            } else {
                                "Firmware curve. Drag a point to customise it."
                            }),
                            space::horizontal().width(16),
                            ui::link(
                                "Reset to default",
                                Message::Write(Write::FanDefaults(profile), Reload::Curves)
                            ),
                        ]
                        .align_y(iced::Center),
                    ]
                    .spacing(10),
                )
            }
            None => ui::section("Fan curve", None, ui::note("asusd reports no fan curves.")),
        };

        const LIMITS: [(&str, &str, &str); 6] = [
            ("ppt_pl1_spl", "CPU sustained (PL1)", "W"),
            ("ppt_pl2_sppt", "CPU boost (PL2)", "W"),
            ("ppt_pl3_fppt", "CPU fast boost (PL3)", "W"),
            ("nv_tgp", "GPU power (TGP)", "W"),
            ("nv_dynamic_boost", "GPU dynamic boost", "W"),
            ("nv_temp_target", "GPU temperature target", "°C"),
        ];
        let mut limits = column![
            row![
                ui::link(
                    if self.limits_open {
                        "▾  Power limits"
                    } else {
                        "▸  Power limits"
                    },
                    Message::ToggleLimits
                ),
                space::horizontal(),
                ui::note("advanced"),
            ]
            .align_y(iced::Center)
        ]
        .spacing(12);
        if self.limits_open {
            for (key, name, unit) in LIMITS {
                let Some(attr) = a.attr(key).filter(|x| x.min < x.max) else {
                    continue;
                };
                let value = match self.attr_drag {
                    Some((k, v)) if k == key => v,
                    _ => attr.value,
                };
                limits = limits.push(
                    row![
                        text(name).size(13).width(190),
                        slider(attr.min..=attr.max, value, move |v| Message::AttrDrag(
                            key, v
                        ))
                        .on_release(Message::AttrRelease),
                        text(format!("{value} {unit}")).size(13).width(64),
                        ui::link(
                            "Default",
                            Message::Write(Write::AttrDefault(key.to_string()), Reload::Asus)
                        ),
                    ]
                    .spacing(12)
                    .align_y(iced::Center),
                );
            }
            limits = limits.push(ui::note(
                "Limits apply to the active profile; asusd may reset them when the profile changes.",
            ));
        }

        column![modes, fans, ui::card(limits)].spacing(12).into()
    }

    fn battery<'a>(&'a self, a: &'a Asus) -> Element<'a, Message> {
        let limit = self.charge_drag.unwrap_or(a.charge_limit);
        let level = ui::section(
            "Battery",
            None,
            row![
                text(match self.power.percent {
                    Some(p) => format!("{p} %"),
                    None => "–".into(),
                })
                .size(28),
                ui::note(match self.power.on_ac {
                    Some(true) => "Plugged in",
                    Some(false) => "On battery",
                    None => "",
                }),
            ]
            .spacing(14)
            .align_y(iced::Center),
        );
        let charge = ui::section(
            "Charge limit",
            Some(text(format!("{limit} %")).size(13).into()),
            column![
                slider(20..=100, limit, Message::ChargeDrag)
                    .step(5u8)
                    .on_release(Message::ChargeRelease),
                row![
                    ui::note(
                        "Stopping at 60–80 % keeps the battery healthy when the laptop stays plugged in."
                    )
                    .width(Fill),
                    ui::secondary(
                        "Charge to 100 % once",
                        Message::Write(Write::FullChargeOnce, Reload::Asus)
                    ),
                ]
                .spacing(12)
                .align_y(iced::Center),
            ]
            .spacing(12),
        );
        column![level, charge].spacing(12).into()
    }

    fn lighting<'a>(&'a self, a: &'a Asus) -> Element<'a, Message> {
        let Some(aura) = &a.aura else {
            return ui::card(ui::note("asusd reports no keyboard lighting."));
        };
        let path = aura.path.clone();
        let brightness = ui::section(
            "Keyboard brightness",
            None,
            ui::segmented(
                ["Off", "Low", "Medium", "High"]
                    .into_iter()
                    .zip(0u32..)
                    .map(|(n, i)| (i, n.to_string())),
                Some(aura.brightness),
                move |v| Message::Write(Write::AuraBrightness(path.clone(), v), Reload::Asus),
            ),
        );
        let data = aura.data.clone();
        let path = aura.path.clone();
        let mode_data = data.clone();
        let mode_path = path.clone();
        let effect = ui::section(
            "Effect",
            None,
            column![
                ui::segmented(
                    aura.modes.iter().map(|&m| (m, mode_name(m).to_string())),
                    Some(data.0),
                    move |m| {
                        let mut d = mode_data.clone();
                        d.0 = m;
                        Message::Write(Write::AuraMode(mode_path.clone(), d), Reload::Asus)
                    }
                ),
                ui::label("Colour"),
                row(SWATCHES.iter().map(|&c| {
                    let mut d = data.clone();
                    d.2 = c;
                    swatch(
                        c,
                        data.2 == c,
                        Message::Write(Write::AuraMode(path.clone(), d), Reload::Asus),
                    )
                }))
                .spacing(8),
            ]
            .spacing(10),
        );
        let mut page = column![brightness, effect].spacing(12);
        if let Some(sl) = aura.slash {
            let path = aura.path.clone();
            let value = self.slash_drag.unwrap_or(sl.brightness);
            let names: Vec<String> = dbus::SLASH_MODES.iter().map(|m| m.1.to_string()).collect();
            let p = path.clone();
            let mode = pick_list(
                names,
                Some(dbus::slash_mode_name(sl.mode)),
                move |name: String| {
                    let v = dbus::SLASH_MODES
                        .iter()
                        .find(|m| m.1 == name)
                        .map_or(sl.mode, |m| m.0);
                    Message::Write(Write::SlashMode(p.clone(), v), Reload::Asus)
                },
            )
            .text_size(13);
            let p = path.clone();
            let interval = ui::segmented(
                (0..=5u8).map(|v| (v, v.to_string())),
                Some(sl.interval),
                move |v| Message::Write(Write::SlashInterval(p.clone(), v), Reload::Asus),
            );
            let p = path.clone();
            let show = row(dbus::SLASH_SHOW.iter().enumerate().map(|(i, name)| {
                let p = p.clone();
                toggler(sl.show[i])
                    .label(*name)
                    .text_size(12)
                    .on_toggle(move |on| {
                        Message::Write(Write::SlashShow(p.clone(), i, on), Reload::Asus)
                    })
                    .into()
            }))
            .spacing(18)
            .wrap();
            let p = path.clone();
            page = page.push(ui::section(
                "Slash light bar",
                None,
                column![
                    row![
                        toggler(sl.enabled)
                            .label("On")
                            .text_size(13)
                            .on_toggle(move |on| {
                                Message::Write(Write::SlashEnabled(p.clone(), on), Reload::Asus)
                            }),
                        space::horizontal().width(24),
                        text("Animation").size(13),
                        mode,
                    ]
                    .spacing(12)
                    .align_y(iced::Center),
                    row![
                        text("Brightness").size(13).width(90),
                        slider(0..=255u8, value, Message::SlashDrag)
                            .on_release(Message::SlashRelease),
                    ]
                    .spacing(12)
                    .align_y(iced::Center),
                    row![text("Interval").size(13).width(90), interval]
                        .spacing(12)
                        .align_y(iced::Center),
                    ui::note("Pause between repeats of the animation."),
                    ui::label("Also play it on its own at"),
                    show,
                ]
                .spacing(12),
            ));
        }
        page.into()
    }

    fn audio(&self) -> Element<'_, Message> {
        let s = match &self.speaker {
            Ok(s) => s,
            Err(e) => {
                return ui::section(
                    "Speakers",
                    None,
                    column![
                        text(e.as_str()).size(13),
                        ui::note("Start it with `systemctl --user start g14d`, then try again."),
                        ui::secondary("Try again", Message::Nav(Page::Audio)),
                    ]
                    .spacing(10),
                );
            }
        };
        let current = s.presets.iter().find(|p| p.0 == s.current);
        let status = if s.running {
            ui::status(true, "● Running")
        } else {
            ui::status(false, "● Stopped")
        };
        let mut body = speaker_controls(s, true);
        body = body.push(ui::note(match current {
            Some(p) => format!("{} · rebuilt from the Windows measurement", p.2),
            None => s.current.clone(),
        }));
        if !s.error.is_empty() {
            body = body.push(text(s.error.as_str()).size(13).color(ui::BAD));
        }
        ui::section("Speakers", Some(status), body)
    }
}

/// Speaker profile chips and, for profiles with options (IEQ, Custom toggles), a segmented control. Without
/// `labels` (popover) the options row is always shown.
fn speaker_controls(s: &SpeakerState, labels: bool) -> Column<'_, Message> {
    let current = s.presets.iter().find(|p| p.0 == s.current);
    let current_profile = current.map_or("", |p| p.1.as_str());
    let mut profiles: Vec<&str> = Vec::new();
    for p in &s.presets {
        if !profiles.contains(&p.1.as_str()) {
            profiles.push(&p.1);
        }
    }
    let chips = row(profiles.iter().map(|&prof| {
        // A profile chip selects that profile's Windows default (listed first).
        let first = s
            .presets
            .iter()
            .find(|p| p.1 == prof)
            .map(|p| p.0.clone())
            .unwrap_or_default();
        ui::chip(
            prof.to_string(),
            prof == current_profile,
            Message::Write(Write::SpeakerPreset(first), Reload::Speaker),
        )
    }))
    .spacing(6)
    .wrap();

    let options: Vec<(usize, String)> = s
        .presets
        .iter()
        .enumerate()
        .filter(|(_, p)| p.1 == current_profile)
        .map(|(i, p)| {
            let opt = p.2.split_once(" · ").map_or("Default", |(_, o)| o);
            (i, capitalise(opt))
        })
        .collect();
    let selected = s.presets.iter().position(|p| p.0 == s.current);
    let ids: Vec<String> = s.presets.iter().map(|p| p.0.clone()).collect();

    let mut body = column![chips].spacing(12);
    if options.len() > 1 {
        if labels {
            body = body.push(ui::label(if current_profile == "Custom" {
                "Options"
            } else {
                "Intelligent EQ"
            }));
        }
        body = body.push(ui::segmented(options, selected, move |i| {
            Message::Write(Write::SpeakerPreset(ids[i].clone()), Reload::Speaker)
        }));
    } else if !labels {
        // The popover keeps the row for every profile so its height never changes.
        let id = s.current.clone();
        body = body.push(ui::segmented(
            [(0, "Default".to_string())],
            Some(0),
            move |_| Message::Write(Write::SpeakerPreset(id.clone()), Reload::Speaker),
        ));
    }
    body
}

fn gpu(a: &Asus) -> Element<'_, Message> {
    let mut page = Column::new().spacing(12);
    if let Some(mux) = a.attr("gpu_mux_mode") {
        page = page.push(ui::section(
            "GPU mode",
            None,
            column![
                ui::segmented(
                    mux.possible.iter().map(|&v| (v, mux_name(v).to_string())),
                    Some(mux.value),
                    |v| Message::Write(Write::Attr("gpu_mux_mode".into(), v), Reload::Asus),
                ),
                ui::note(
                    "Hybrid drives the panel from the Radeon iGPU and wakes the RTX only when an app asks for it. \
                     Discrete wires the panel to the RTX: faster in games, much shorter on battery. \
                     Takes effect after a reboot."
                ),
            ]
            .spacing(10),
        ));
    }
    if let Some(d) = a.attr("dgpu_disable") {
        page = page.push(ui::section(
            "NVIDIA GPU",
            None,
            row![
                toggler(d.value == 0)
                    .label("Enabled")
                    .text_size(13)
                    .on_toggle(|on| Message::Write(
                        Write::Attr("dgpu_disable".into(), i32::from(!on)),
                        Reload::Asus
                    )),
                space::horizontal(),
                ui::note("Off saves the most power; apps that need CUDA stop working."),
            ]
            .align_y(iced::Center),
        ));
    }
    page.into()
}

/// "Default devices": G14 Mic and G14 Camera as what apps get without choosing.
fn default_devices(d: Option<&Result<DefaultsState, Unavailable>>) -> Element<'_, Message> {
    let body: Element<'_, Message> = match d {
        None => ui::note("Reading g14d…").into(),
        Some(Err(Unavailable::NotRunning)) => {
            ui::note("g14d is not running: start it with `systemctl --user start g14d`.").into()
        }
        Some(Err(Unavailable::NotInstalled)) => ui::note(
            "The running g14d is older than this window: restart it to get these settings.",
        )
        .into(),
        Some(Err(Unavailable::Denied(e) | Unavailable::Failed(e))) => ui::status(false, e.clone()),
        Some(Ok(s)) => {
            let mut browsers = Column::new().spacing(2);
            for (b, state) in &s.browsers {
                browsers = browsers.push(
                    row![
                        text(b.clone()).size(12).width(Length::Fixed(150.0)),
                        ui::note(defaults::browser_line(state).to_string()),
                    ]
                    .spacing(8),
                );
            }
            if s.browsers.is_empty() {
                browsers = browsers.push(ui::note("No Chromium-based browser found."));
            }
            column![
                toggler(s.mic)
                    .label("Use G14 Mic as the default microphone")
                    .text_size(13)
                    .on_toggle(|on| Message::DefaultsWrite(DefaultsWrite::Mic(on))),
                ui::note(format!(
                    "Makes G14 Mic the system's default input, kept across restarts. {}",
                    s.mic_line()
                )),
                ui::rule(),
                toggler(s.camera)
                    .label("Use G14 Camera as the default camera in browsers")
                    .text_size(13)
                    .on_toggle(|on| Message::DefaultsWrite(DefaultsWrite::Camera(on))),
                ui::note(
                    "Puts G14 Camera first in Edge, Chrome, Chromium, Brave and Vivaldi; a browser that is open gets it \
                     once it is fully closed (Edge may keep running in the background). Other apps and sites that \
                     remember a camera keep their own choice.",
                ),
                browsers,
                ui::note("Turning a switch off brings back the choice from before."),
            ]
            .spacing(8)
            .into()
        }
    };
    ui::section("Default devices", None, body)
}

/// One link of the About section: its name as a link button, the address beside it in plain text (readable, and
/// copyable by hand if it cannot open).
fn about_link<'a>(name: &'a str, url: &'static str) -> Element<'a, Message> {
    row![
        ui::link(name, Message::OpenLink(url)),
        ui::note(links::shown(url)),
    ]
    .spacing(10)
    .align_y(iced::Center)
    .into()
}

/// The app, its author and where to support it.
fn about(a: Option<&Asus>) -> Element<'_, Message> {
    let mut c = column![
        row![
            text("G14 Settings").size(15).font(ui::BOLD),
            ui::note(format!("g14d {}", env!("CARGO_PKG_VERSION"))),
        ]
        .spacing(10)
        .align_y(iced::Center),
        row![
            text("by").size(13),
            ui::link(links::AUTHOR, Message::OpenLink(links::PROFILE)),
        ]
        .spacing(6)
        .align_y(iced::Center),
        about_link("Source code", links::REPOSITORY),
        about_link("Ko-fi", links::KO_FI),
    ]
    .spacing(6);
    c = c.push(
        row![
            ui::primary("Sponsor on GitHub", Message::OpenLink(links::SPONSORS)),
            ui::note(links::shown(links::SPONSORS)),
        ]
        .spacing(12)
        .align_y(iced::Center),
    );
    c = c.push(ui::note(format!(
        "Free software under the {} license. ASUS controls go through asusd{}; g14d replaces \
         rog-control-center.",
        links::LICENSE,
        a.map_or(String::new(), |a| format!(" {}", a.version)),
    )));
    ui::section("About", None, c)
}

/// The sister app: a button that starts it, or where to get it.
fn click_to_do() -> Element<'static, Message> {
    let action: Element<'_, Message> = if links::click_to_do().is_some() {
        row![
            ui::secondary("Freeze the screen", Message::ClickToDo),
            ui::note("closes this window first"),
        ]
        .spacing(12)
        .align_y(iced::Center)
        .into()
    } else {
        about_link("Get Click to Do", links::CLICK_TO_DO)
    };
    ui::section(
        "Click to Do",
        None,
        column![
            ui::note("Copy text, links, QR codes, colours or a region from anything on the screen. A separate app."),
            action,
        ]
        .spacing(8),
    )
}

fn general<'a>(
    a: Option<&'a Asus>,
    d: Option<&'a Result<DefaultsState, Unavailable>>,
) -> Element<'a, Message> {
    let mut page = Column::new().spacing(12);
    page = page.push(default_devices(d));
    match a {
        None => page = page.push(ui::card(ui::note("Reading asusd…"))),
        Some(a) => {
            if let Some(s) = a.attr("boot_sound") {
                page = page.push(ui::section(
                    "Startup",
                    None,
                    toggler(s.value == 1)
                        .label("Boot sound")
                        .text_size(13)
                        .on_toggle(|on| {
                            Message::Write(
                                Write::Attr("boot_sound".into(), i32::from(on)),
                                Reload::Asus,
                            )
                        }),
                ));
            }
        }
    }
    page.push(click_to_do()).push(about(a)).into()
}

const SWATCHES: [(u8, u8, u8); 8] = [
    (255, 255, 255),
    (195, 184, 255),
    (90, 140, 255),
    (40, 210, 200),
    (100, 220, 120),
    (255, 200, 60),
    (255, 120, 40),
    (255, 40, 80),
];

fn swatch<'a>(c: (u8, u8, u8), on: bool, msg: Message) -> Element<'a, Message> {
    iced::widget::button(space::horizontal().width(26).height(26))
        .padding(0)
        .on_press(msg)
        .style(move |_, _| iced::widget::button::Style {
            background: Some(iced::Color::from_rgb8(c.0, c.1, c.2).into()),
            border: iced::Border {
                color: if on { ui::TEXT } else { ui::LINE },
                width: if on { 2.5 } else { 1.0 },
                radius: 999.0.into(),
            },
            ..iced::widget::button::Style::default()
        })
        .into()
}

fn mode_name(m: u32) -> &'static str {
    match m {
        0 => "Static",
        1 => "Breathe",
        2 => "Rainbow cycle",
        3 => "Rainbow wave",
        10 => "Pulse",
        _ => "Other",
    }
}

fn mux_name(v: i32) -> &'static str {
    match v {
        0 => "Discrete (MUX)",
        1 => "Hybrid",
        _ => "Unknown",
    }
}

fn power_text(p: Power) -> String {
    match (p.percent, p.on_ac) {
        (Some(pc), Some(true)) => format!("Plugged in · {pc} %"),
        (Some(pc), _) => format!("On battery · {pc} %"),
        _ => String::new(),
    }
}

fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map(|f| f.to_uppercase().chain(c).collect())
        .unwrap_or_default()
}

fn read_pam() -> HashMap<Target, bool> {
    Target::ALL
        .into_iter()
        .map(|t| (t, t.installed()))
        .collect()
}
