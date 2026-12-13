//! g14d-tray: StatusNotifierItem for the bar. Left click toggles the quick settings popover (`g14d-gui --popover`),
//! middle or right click opens the settings window.
//!
//! Resident all day, so it stays tiny: D-Bus only (no GUI toolkit), no timers, no polling. It sleeps until the bar
//! calls it. This is meant to move into the g14d daemon later; it is a separate binary for now so the daemon is
//! not touched while it is being reworked.

use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use zbus::object_server::SignalEmitter;
use zbus::{Connection, fdo, interface};

const ITEM_PATH: &str = "/StatusNotifierItem";
const WATCHER: &str = "org.kde.StatusNotifierWatcher";

/// A popover that closed this recently was closed by the click on the tray icon itself (it loses focus first), so
/// that click must not open it again.
const REOPEN_GUARD: Duration = Duration::from_millis(400);

#[derive(Default)]
struct Popover {
    child: Option<Child>,
    closed_at: Option<Instant>,
}

/// Icon pixmap: width, height, ARGB32 bytes.
type Pixmap = (i32, i32, Vec<u8>);

struct Item {
    popover: Arc<Mutex<Popover>>,
    icon: Vec<Pixmap>,
}

fn gui() -> Command {
    // Prefer the g14d-gui next to this binary (cargo target dir, /usr/bin), else PATH.
    let sibling = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("g14d-gui")))
        .filter(|p| p.exists());
    Command::new(
        sibling
            .as_deref()
            .map_or("g14d-gui".as_ref(), |p| p.as_os_str()),
    )
}

impl Item {
    fn toggle_popover(&self) {
        let mut state = self.popover.lock().unwrap();
        if let Some(child) = &mut state.child
            && child.try_wait().ok().flatten().is_none()
        {
            let _ = child.kill();
            let _ = child.wait();
            state.child = None;
            return;
        }
        if state.closed_at.is_some_and(|t| t.elapsed() < REOPEN_GUARD) {
            return;
        }
        match gui().arg("--popover").spawn() {
            Ok(child) => {
                let pid = child.id();
                state.child = Some(child);
                // Block on a thread until it exits (no polling), then note when it closed.
                let shared = Arc::clone(&self.popover);
                std::thread::spawn(move || {
                    wait_pid(pid);
                    let mut s = shared.lock().unwrap();
                    if s.child.as_ref().is_some_and(|c| c.id() == pid) {
                        if let Some(mut c) = s.child.take() {
                            let _ = c.wait();
                        }
                        s.closed_at = Some(Instant::now());
                    }
                });
            }
            Err(e) => eprintln!("g14d-tray: cannot start g14d-gui: {e}"),
        }
    }

    fn open_settings(&self) {
        if let Err(e) = gui().spawn() {
            eprintln!("g14d-tray: cannot start g14d-gui: {e}");
        }
    }
}

/// Block until process `pid` changes state, without reaping it (the `Child` reaps it).
fn wait_pid(pid: u32) {
    unsafe extern "C" {
        fn waitid(idtype: i32, id: u32, info: *mut u8, options: i32) -> i32;
    }
    const P_PID: i32 = 1;
    const WEXITED: i32 = 4;
    const WNOWAIT: i32 = 0x0100_0000;
    let mut info = [0u8; 128];
    // SAFETY: `info` is a buffer larger than siginfo_t; waitid only writes into it.
    unsafe {
        waitid(P_PID, pid, info.as_mut_ptr(), WEXITED | WNOWAIT);
    }
}

#[interface(name = "org.kde.StatusNotifierItem")]
impl Item {
    #[zbus(property)]
    fn category(&self) -> &str {
        "Hardware"
    }
    #[zbus(property)]
    fn id(&self) -> &str {
        "g14d"
    }
    #[zbus(property)]
    fn title(&self) -> &str {
        "g14d"
    }
    #[zbus(property)]
    fn status(&self) -> &str {
        "Active"
    }
    #[zbus(property)]
    fn icon_name(&self) -> &str {
        ""
    }
    #[zbus(property)]
    fn icon_pixmap(&self) -> Vec<Pixmap> {
        self.icon.clone()
    }
    #[zbus(property)]
    fn tool_tip(&self) -> (String, Vec<Pixmap>, String, String) {
        (
            String::new(),
            Vec::new(),
            "g14d".into(),
            "Click: quick settings · Right click: settings".into(),
        )
    }
    #[zbus(property)]
    fn item_is_menu(&self) -> bool {
        false
    }
    #[zbus(property)]
    fn menu(&self) -> zbus::OwnedObjectPath {
        zbus::ObjectPath::from_static_str_unchecked("/NO_DBUSMENU").into()
    }

    fn activate(&self, _x: i32, _y: i32) {
        self.toggle_popover();
    }
    fn secondary_activate(&self, _x: i32, _y: i32) {
        self.open_settings();
    }
    fn context_menu(&self, _x: i32, _y: i32) {
        self.open_settings();
    }
    fn scroll(&self, _delta: i32, _orientation: &str) {}

    #[zbus(signal)]
    async fn new_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;
}

/// Tray icon: a ring with a diagonal slash (the G14's Slash), white, anti-aliased, ARGB32 big-endian.
fn icon(size: i32) -> Pixmap {
    let n = size as f32;
    let c = n / 2.0;
    let r = n * 0.40;
    let stroke = (n * 0.09).max(1.5);
    let mut px = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let (fx, fy) = (x as f32 + 0.5 - c, y as f32 + 0.5 - c);
            let ring = ((fx * fx + fy * fy).sqrt() - r).abs() - stroke / 2.0;
            // Slash from lower left to upper right, inside the ring.
            let along = (fx - fy) / std::f32::consts::SQRT_2;
            let across = (fx + fy) / std::f32::consts::SQRT_2;
            let slash = if along.abs() <= r * 0.55 {
                across.abs() - stroke / 2.0
            } else {
                f32::MAX
            };
            let d = ring.min(slash);
            let a = (0.5 - d).clamp(0.0, 1.0);
            px.extend([(a * 255.0) as u8, 255, 255, 255]);
        }
    }
    (size, size, px)
}

async fn register(conn: &Connection, name: &str) {
    let r = conn
        .call_method(
            Some(WATCHER),
            "/StatusNotifierWatcher",
            Some(WATCHER),
            "RegisterStatusNotifierItem",
            &(name,),
        )
        .await;
    if let Err(e) = r {
        eprintln!("g14d-tray: no tray to register with yet ({e}); waiting for one");
    }
}

fn main() {
    zbus::block_on(async {
        let conn = Connection::session().await.expect("session bus");
        let name = format!("org.kde.StatusNotifierItem-{}-1", std::process::id());
        let item = Item {
            popover: Arc::default(),
            icon: [22, 32, 48].map(icon).to_vec(),
        };
        conn.object_server()
            .at(ITEM_PATH, item)
            .await
            .expect("serve the tray item");
        conn.request_name(name.as_str()).await.expect("bus name");
        register(&conn, &name).await;

        // Register again whenever the bar (the watcher) restarts.
        let dbus = fdo::DBusProxy::new(&conn).await.expect("bus proxy");
        let mut changes = dbus
            .receive_name_owner_changed_with_args(&[(0, WATCHER)])
            .await
            .expect("watch the tray");
        use futures_util_lite::StreamExt;
        while let Some(change) = changes.next().await {
            if change.args().is_ok_and(|a| a.new_owner().is_some()) {
                register(&conn, &name).await;
            }
        }
    });
}

/// Minimal `StreamExt::next` so the tray needs no futures crate.
mod futures_util_lite {
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    pub trait StreamExt: zbus::export::futures_core::Stream + Unpin {
        fn next(&mut self) -> Next<'_, Self> {
            Next(self)
        }
    }
    impl<S: zbus::export::futures_core::Stream + Unpin> StreamExt for S {}

    pub struct Next<'a, S: ?Sized>(&'a mut S);

    impl<S: zbus::export::futures_core::Stream + Unpin + ?Sized> Future for Next<'_, S> {
        type Output = Option<S::Item>;
        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            Pin::new(&mut *self.0).poll_next(cx)
        }
    }
}
