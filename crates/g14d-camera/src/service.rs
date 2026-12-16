//! The G14 Camera process: sleeps until an application reads the loopback device (or the preview socket has a client),
//! then runs webcam → effects → loopback, and closes everything again when the last one leaves.
//!
//! Settings come as `key=value` lines on stdin (end of file: quit); state goes to the status file, rewritten once a
//! second while the camera is on and on every change.

use crate::blur;
use crate::framing::{self, FULL, Framer};
use crate::image;
use crate::jpeg::{Decoder, Yuv};
use crate::light::Light;
use crate::mask::Smooth;
use crate::npu::Worker;
use crate::preview::Preview;
use crate::sched::realtime;
use crate::segment::SIZE;
use crate::source::Source;
use crate::v4l2::{self, Loopback, Opens};
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub const FPS: u32 = 30;
/// A frame waits this long for its own mask; then the previous one is used. A frame lasts 33 ms.
const MASK_WAIT: Duration = Duration::from_millis(18);
/// Frames an old mask may be used for before the fallback takes over.
const MASK_AGE: u32 = 15;
/// After an NPU or camera error, the next try.
const RETRY: Duration = Duration::from_secs(5);

/// What the picture becomes when blur is on and there is no mask (the NPU is missing or stuck).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fallback {
    Plain,
    BlurAll,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub blur: bool,
    /// 0..1
    pub strength: f32,
    pub fallback: Fallback,
    /// Keep the head in the middle of the picture.
    pub framing: bool,
    pub light: bool,
    /// Swap left and right.
    pub mirror: bool,
    /// 0..1
    pub light_strength: f32,
    /// The webcam; `None`: the first colour camera.
    pub input: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            blur: true,
            strength: 0.5,
            fallback: Fallback::Plain,
            framing: false,
            light: false,
            mirror: false,
            light_strength: 0.5,
            input: None,
        }
    }
}

impl Settings {
    /// Apply one `key=value` line.
    pub fn set(&mut self, line: &str) -> Result<(), String> {
        let (k, v) = line.split_once('=').ok_or("expected key=value")?;
        let on = |v: &str| match v {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(format!("{k}: expected true or false")),
        };
        let part = |v: &str| match v.parse::<f32>() {
            Ok(s) if s.is_finite() => Ok(s.clamp(0.0, 1.0)),
            _ => Err(format!("{k}: expected a number")),
        };
        match k {
            "blur" => self.blur = on(v)?,
            "strength" => self.strength = part(v)?,
            "framing" => self.framing = on(v)?,
            "light" => self.light = on(v)?,
            "mirror" => self.mirror = on(v)?,
            "light_strength" => self.light_strength = part(v)?,
            "fallback" => {
                self.fallback = match v {
                    "plain" => Fallback::Plain,
                    "blur" => Fallback::BlurAll,
                    _ => return Err("fallback: expected plain or blur".into()),
                }
            }
            "input" => self.input = (!v.is_empty()).then(|| v.into()),
            _ => return Err(format!("unknown setting `{k}`")),
        }
        Ok(())
    }
}

/// The laptop's colour webcam: not the infrared one, not our own output.
pub fn webcam() -> Option<PathBuf> {
    v4l2::find(|n| {
        !n.contains("IR ")
            && !n.contains("Infrared")
            && !n.contains("G14 Camera")
            && !n.contains("Dummy")
    })
}

pub struct Paths {
    pub output: PathBuf,
    pub model: PathBuf,
    pub designs: PathBuf,
    pub status: Option<PathBuf>,
    pub preview: Option<PathBuf>,
    /// Picture size.
    pub size: (usize, usize),
}

#[derive(Default)]
struct Stats {
    since: Option<Instant>,
    frames: u32,
    lost: u32,
    /// Frames shown with an older mask, or none.
    stale: u32,
    added: Vec<f32>,
    total: Vec<f32>,
    npu: Vec<f32>,
}

fn quantile(v: &mut [f32], q: usize) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[(v.len() * q / 100).min(v.len() - 1)]
}

/// The camera while it is on.
struct Session {
    cam: Source,
    decoder: Decoder,
    worker: Option<Worker>,
    retry: Option<Instant>,
    smooth: Smooth,
    framer: Framer,
    light: Light,
    /// The framed picture and mask.
    view: Yuv,
    view_mask: Vec<u8>,
    has_mask: bool,
    age: u32,
    last: Option<u32>,
    jpeg: Vec<u8>,
    frame: Yuv,
    out: Vec<u8>,
    engine: &'static str,
    error: String,
    stats: Stats,
}

impl Session {
    fn open(s: &Settings, p: &Paths) -> Result<Session, String> {
        let input = s.input.clone().or_else(webcam).ok_or("no webcam found")?;
        // Framing cuts a part out: start from all the pixels there are.
        let size = if s.framing { (1920, 1080) } else { p.size };
        let cam =
            Source::open(&input, size, FPS).map_err(|e| format!("{}: {e}", input.display()))?;
        Ok(Session {
            cam,
            decoder: Decoder::new()?,
            worker: None,
            retry: None,
            smooth: Smooth::default(),
            framer: Framer::default(),
            light: Light::default(),
            view: Yuv::default(),
            view_mask: Vec::new(),
            has_mask: false,
            age: 0,
            last: None,
            jpeg: Vec::new(),
            frame: Yuv::default(),
            out: vec![0; p.size.0 * p.size.1 * 3 / 2],
            engine: "off",
            error: String::new(),
            stats: Stats::default(),
        })
    }

    fn npu_failed(&mut self, e: String) {
        self.worker = None;
        self.retry = Some(Instant::now() + RETRY);
        self.engine = "none";
        if e != self.error {
            eprintln!("g14d-camera: NPU: {e}");
        }
        self.error = e;
    }

    /// Bring the person mask up to date for this frame.
    fn segment(&mut self, p: &Paths) {
        if self.worker.is_none() && self.retry.is_none_or(|t| Instant::now() >= t) {
            // After a failure the fallback stays until a mask arrives: no flicker at every new try.
            if self.engine != "none" {
                self.engine = "starting";
            }
            match Worker::start(&p.model, &p.designs) {
                Ok(w) => self.worker = Some(w),
                Err(e) => return self.npu_failed(e),
            }
        }
        self.age += 1;
        let Some(w) = &mut self.worker else { return };
        let late = w.busy();
        // A mask that missed its frame may have arrived since.
        let mut got = if late {
            w.mask(Duration::ZERO)
        } else {
            Ok(None)
        };
        if !w.busy() && got.is_ok() {
            w.submit(image::rgb(&self.frame, SIZE.1, SIZE.0));
            // Nothing to wait for while the NPU is still being opened.
            let wait = if self.has_mask {
                MASK_WAIT
            } else {
                Duration::ZERO
            };
            let new = w.mask(wait);
            if !matches!(new, Ok(None)) {
                got = new;
            }
        }
        match got {
            Ok(Some(m)) => {
                self.smooth.add(&m.mask, &m.rgb);
                self.stats.npu.push(m.npu.as_secs_f32() * 1e3);
                self.has_mask = true;
                self.age = 0;
                self.engine = "npu";
                self.error.clear();
            }
            Ok(None) => self.stats.stale += 1,
            Err(e) => self.npu_failed(e),
        }
    }

    /// One frame, from the webcam to `out`. False: a damaged frame, nothing to show.
    fn frame(&mut self, s: &Settings, p: &Paths) -> io::Result<Option<(Duration, Instant)>> {
        let stamp = self.cam.next(&mut self.jpeg, Duration::from_secs(2))?;
        let start = Instant::now();
        if let Some(l) = self.last {
            self.stats.lost += stamp.sequence.wrapping_sub(l).saturating_sub(1);
        }
        self.last = Some(stamp.sequence);
        if let Err(e) = self.decoder.decode(&self.jpeg, &mut self.frame) {
            eprintln!("g14d-camera: {e}");
            return Ok(None);
        }
        if s.blur || s.framing || s.light {
            self.segment(p);
            if self.age > MASK_AGE {
                self.has_mask = false;
                self.smooth.reset();
            }
        } else {
            self.worker = None;
            self.retry = None;
            self.has_mask = false;
            self.smooth.reset();
            self.engine = "off";
            self.error.clear();
        }
        self.effects(s, p.size);
        Ok(Some((stamp.time, start)))
    }

    /// Frame, light and blur what `frame` and the mask hold, into `out`.
    fn effects(&mut self, s: &Settings, size: (usize, usize)) {
        const DT: f32 = 1.0 / FPS as f32;
        let head = match self.has_mask && (s.framing || s.light) {
            true => framing::head(self.smooth.get()),
            false => None,
        };
        let view = self.framer.step(head, s.framing, DT);
        let cut = view != FULL || (self.frame.w, self.frame.h) != size;
        let mut mask = self.has_mask.then(|| self.smooth.get());
        if cut {
            framing::frame(&self.frame, view, size, &mut self.view);
            if view != FULL
                && let Some(m) = mask
            {
                framing::mask(m, view, &mut self.view_mask);
                mask = Some(&self.view_mask);
            }
        }
        let f = if cut { &mut self.view } else { &mut self.frame };
        match mask {
            Some(m) if s.light => {
                let head = head.map(|h| view.place(h));
                self.light.apply(f, m, head, s.light_strength, DT);
            }
            _ => self.light = Light::default(),
        }
        // The first frames, before the NPU is open, must not show the room.
        let hidden = self.engine == "starting" || s.fallback == Fallback::BlurAll;
        if s.blur && (mask.is_some() || hidden) {
            blur::blur(f, mask, s.strength, &mut self.out);
        } else {
            blur::plain(f, &mut self.out);
        }
        if s.mirror {
            blur::mirror(&mut self.out, size);
        }
    }
}

/// Wait until one of `fds` has its event; `None` sleeps until then. Which ones are ready.
fn poll<const N: usize>(
    fds: [(RawFd, i16); N],
    timeout: Option<Duration>,
) -> io::Result<[bool; N]> {
    let mut p = fds.map(|(fd, events)| libc::pollfd {
        fd,
        events,
        revents: 0,
    });
    let ms = timeout.map_or(-1, |t| t.as_millis() as i32);
    // SAFETY: N valid pollfds.
    let r = unsafe { libc::poll(p.as_mut_ptr(), N as libc::nfds_t, ms) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
        return Ok([false; N]);
    }
    Ok(p.map(|p| p.revents != 0))
}

/// Lines from stdin as they come, without a thread.
#[derive(Default)]
struct Commands {
    text: Vec<u8>,
    /// End of file: the daemon is gone.
    over: bool,
}

impl Commands {
    fn read(&mut self, s: &mut Settings) {
        let mut b = [0u8; 4096];
        // SAFETY: reads into a local buffer of the size given.
        let n = unsafe { libc::read(0, b.as_mut_ptr().cast(), b.len()) };
        if n <= 0 {
            self.over = n == 0;
            return;
        }
        self.text.extend_from_slice(&b[..n as usize]);
        while let Some(end) = self.text.iter().position(|c| *c == b'\n') {
            let line: Vec<u8> = self.text.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line);
            if let Err(e) = s.set(line.trim()) {
                eprintln!("g14d-camera: {e}");
            }
        }
    }
}

struct Status {
    path: Option<PathBuf>,
}

impl Status {
    fn write(&self, state: &str, engine: &str, error: &str, more: &str) {
        let Some(path) = &self.path else { return };
        let error = error.replace('\n', " ");
        let text = format!("state={state}\nengine={engine}\nerror={error}\n{more}");
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(tmp, path);
        }
    }

    fn session(&self, s: &mut Session, state: &str) {
        let t = &mut s.stats;
        let secs = t
            .since
            .map_or(1.0, |t| t.elapsed().as_secs_f32())
            .max(0.001);
        let head = s.framer.head.map_or((0.0, 0.0, 0.0), |h| (h.x, h.y, h.h));
        let more = format!(
            "fps={:.1}\nlost={}\nold_mask={}\nadded_ms_p50={:.1}\nadded_ms_p99={:.1}\ntotal_ms_p50={:.1}\nnpu_ms_p50={:.2}\nnpu_ms_p99={:.2}\nview={:.3},{:.3},{:.3}\nhead={:.3},{:.3},{:.3}\n",
            t.frames as f32 / secs,
            t.lost,
            t.stale,
            quantile(&mut t.added, 50),
            quantile(&mut t.added, 99),
            quantile(&mut t.total, 50),
            quantile(&mut t.npu, 50),
            quantile(&mut t.npu, 99),
            s.framer.view.x,
            s.framer.view.y,
            s.framer.view.size,
            head.0,
            head.1,
            head.2,
        );
        self.write(state, s.engine, &s.error, &more);
        s.stats = Stats {
            since: Some(Instant::now()),
            ..Default::default()
        };
    }
}

/// Run until stdin ends.
pub fn run(p: &Paths, mut s: Settings) -> Result<(), String> {
    let text = |e: io::Error| format!("{}: {e}", p.output.display());
    let mut lb = Loopback::open(&p.output, p.size.0, p.size.1, FPS).map_err(text)?;
    let mut opens = Opens::new(&p.output).map_err(text)?;
    let mut preview = Preview::new(p.preview.as_deref()).map_err(|e| format!("preview: {e}"))?;
    let status = Status {
        path: p.status.clone(),
    };
    let mut cmd = Commands::default();
    let mut reader = false;
    let mut session: Option<Session> = None;
    let mut retry = Instant::now();
    status.write("idle", "off", "", "");
    loop {
        // Anything new? Sleep for it only when there is no camera to wait for.
        let wanted = reader || preview.watched();
        let wait = match (&session, wanted) {
            (Some(_), _) => Some(Duration::ZERO),
            (None, true) => Some(retry.saturating_duration_since(Instant::now())),
            (None, false) => None,
        };
        let [event, input, client, opened] = poll(
            [
                (lb.as_raw_fd(), libc::POLLPRI),
                (0, libc::POLLIN),
                (preview.as_raw_fd(), libc::POLLIN),
                (opens.as_raw_fd(), libc::POLLIN),
            ],
            wait,
        )
        .map_err(|e| e.to_string())?;
        if event && let Some(r) = lb.reader(Some(Duration::ZERO)).map_err(text)? {
            if r && !reader {
                lb.black().map_err(text)?;
            }
            reader = r;
        }
        if opened {
            opens.clear();
            // The driver hands a new reader the newest frame it has at once. Left from the last blanking, it would be
            // minutes old, and a program that goes by time stamps fills the gap with black.
            if !reader {
                lb.blank().map_err(text)?;
            }
        }
        if client {
            preview.accept();
        }
        if input {
            let before = s.input.clone();
            cmd.read(&mut s);
            if cmd.over {
                return Ok(());
            }
            if s.input != before {
                session = None;
                retry = Instant::now();
            }
        }
        if !(reader || preview.watched()) {
            if session.take().is_some() {
                realtime(false);
                lb.blank().map_err(text)?;
                // SAFETY: no preconditions. Gives the frames' memory back while we sleep.
                unsafe { libc::malloc_trim(0) };
                status.write("idle", "off", "", "");
            }
            continue;
        }
        if session.is_none() {
            if Instant::now() < retry {
                continue;
            }
            match Session::open(&s, p) {
                Ok(n) => {
                    session = Some(n);
                    realtime(true);
                    status.write("on", "off", "", "");
                }
                Err(e) => {
                    eprintln!("g14d-camera: {e}");
                    status.write("error", "off", &e, "");
                    retry = Instant::now() + RETRY;
                    continue;
                }
            }
        }
        let c = session.as_mut().unwrap();
        match c.frame(&s, p) {
            Ok(Some((taken, start))) => {
                if reader {
                    lb.write(|b| b.copy_from_slice(&c.out)).map_err(text)?;
                }
                preview.show(&c.out, p.size);
                let t = &mut c.stats;
                t.frames += 1;
                t.added.push(start.elapsed().as_secs_f32() * 1e3);
                t.total
                    .push(v4l2::now().saturating_sub(taken).as_secs_f32() * 1e3);
                if t.since.get_or_insert_with(Instant::now).elapsed() >= Duration::from_secs(1) {
                    status.session(c, "on");
                }
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("g14d-camera: webcam: {e}");
                status.write("error", "off", &format!("webcam: {e}"), "");
                session = None;
                realtime(false);
                lb.blank().map_err(text)?;
                retry = Instant::now() + RETRY;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_lines() {
        let mut s = Settings::default();
        s.set("blur=false").unwrap();
        s.set("strength=7").unwrap();
        s.set("fallback=blur").unwrap();
        s.set("input=/dev/video4").unwrap();
        s.set("framing=true").unwrap();
        s.set("mirror=true").unwrap();
        s.set("light_strength=0.25").unwrap();
        assert_eq!(
            s,
            Settings {
                blur: false,
                strength: 1.0,
                fallback: Fallback::BlurAll,
                input: Some("/dev/video4".into()),
                framing: true,
                light: false,
                mirror: true,
                light_strength: 0.25,
            }
        );
        s.set("input=").unwrap();
        assert_eq!(s.input, None);
        for bad in ["blur", "blur=1", "strength=nan", "zoom=2"] {
            assert!(s.set(bad).is_err(), "{bad}");
        }
    }
}
