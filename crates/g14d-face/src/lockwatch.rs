//! Unlock the lock screen with the face, through logind.
//!
//! noctalia (and any locker that follows logind) sets `LockedHint` on its session when it locks and unlocks when
//! logind sends the session's `Unlock` signal. While a local session is locked, a key press, a touch or a resume from
//! suspend starts one face attempt for the session's owner; a live match calls `Session.Unlock`. Nothing happens at the
//! moment of locking itself, so locking while sitting in front of the camera keeps the screen locked until you touch
//! the machine (as Windows Hello does).
//!
//! Input devices (`/dev/input/event*`) are opened only while a session is locked, and only to notice that something
//! happened: events are counted, never stored or passed on.

use crate::service::{Core, Outcome};
use futures_lite::StreamExt;
use std::collections::HashMap;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use zbus::{Connection, MatchRule, MessageStream, OwnedObjectPath, message::Type};

const LOGIND: &str = "org.freedesktop.login1";
const MANAGER: &str = "org.freedesktop.login1.Manager";
const SESSION: &str = "org.freedesktop.login1.Session";
const PROPS: &str = "org.freedesktop.DBus.Properties";
/// Input right after the lock is the key or click that locked it.
const QUIET_AFTER_LOCK: Duration = Duration::from_secs(2);
/// One attempt per trigger, at least this long.
const ATTEMPT: Duration = Duration::from_millis(4000);
/// After an attempt that did not unlock, ignore input this long (typing the password should not keep the IR lit).
const COOLDOWN: Duration = Duration::from_secs(3);

#[derive(Debug)]
enum Trigger {
    Input,
    Resume,
}

#[derive(Default)]
struct State {
    /// Locked local user sessions: object path → (owner uid, locked at).
    locked: HashMap<OwnedObjectPath, (u32, Instant)>,
    sleeping: bool,
}

/// Start watching; `only_uid` limits it to one user's sessions (the `--user` test mode).
pub fn spawn(conn: Connection, core: Arc<Core>, only_uid: Option<u32>, log: fn(&str)) {
    let state = Arc::new(Mutex::new(State::default()));
    let (tx, rx) = channel();
    {
        let (state, tx) = (state.clone(), tx.clone());
        std::thread::spawn(move || input_thread(state, tx));
    }
    {
        let (state, conn) = (state.clone(), conn.clone());
        std::thread::spawn(move || attempts(conn, core, state, rx, log));
    }
    std::thread::spawn(move || {
        if let Err(e) = zbus::block_on(watch(conn, state, tx, only_uid, log)) {
            log(&format!("lock screen: logind watch stopped: {e}"));
        }
    });
}

async fn get<T>(conn: &Connection, path: &OwnedObjectPath, prop: &str) -> zbus::Result<T>
where
    T: TryFrom<zbus::OwnedVariant>,
{
    let m = conn
        .call_method(Some(LOGIND), path, Some(PROPS), "Get", &(SESSION, prop))
        .await?;
    let v: zbus::OwnedVariant = m.body().deserialize()?;
    T::try_from(v).map_err(|_| zbus::Error::Failure(format!("{prop}: unexpected type")))
}

/// Update `state` for one session from its current properties.
async fn refresh(
    conn: &Connection,
    state: &Mutex<State>,
    path: &OwnedObjectPath,
    only_uid: Option<u32>,
    log: fn(&str),
) {
    let locked: bool = get(conn, path, "LockedHint").await.unwrap_or(false);
    let remote: bool = get(conn, path, "Remote").await.unwrap_or(true);
    let class: String = get(conn, path, "Class").await.unwrap_or_default();
    let uid = match get::<UserUid>(conn, path, "User").await {
        Ok(u) => u.0,
        Err(_) => return,
    };
    let eligible = locked && !remote && class == "user" && only_uid.is_none_or(|u| u == uid);
    let mut s = state.lock().unwrap();
    match (eligible, s.locked.contains_key(path)) {
        (true, false) => {
            log(&format!(
                "lock screen: {} locked (uid {uid})",
                path.as_str()
            ));
            s.locked.insert(path.clone(), (uid, Instant::now()));
        }
        (false, true) => {
            log(&format!("lock screen: {} unlocked", path.as_str()));
            s.locked.remove(path);
        }
        _ => {}
    }
}

/// The `User` property is `(uo)`: uid and object path.
struct UserUid(u32);
impl TryFrom<zbus::OwnedVariant> for UserUid {
    type Error = ();
    fn try_from(v: zbus::OwnedVariant) -> Result<Self, ()> {
        let (uid, _): (u32, OwnedObjectPath) = v.try_into().map_err(|_| ())?;
        Ok(UserUid(uid))
    }
}

async fn watch(
    conn: Connection,
    state: Arc<Mutex<State>>,
    tx: Sender<Trigger>,
    only_uid: Option<u32>,
    log: fn(&str),
) -> zbus::Result<()> {
    let props = MatchRule::builder()
        .msg_type(Type::Signal)
        .sender(LOGIND)
        .interface(PROPS)
        .member("PropertiesChanged")
        .arg(0, SESSION)
        .build()?;
    let sleep = MatchRule::builder()
        .msg_type(Type::Signal)
        .sender(LOGIND)
        .interface(MANAGER)
        .member("PrepareForSleep")
        .build()?;
    let mut props = MessageStream::for_match_rule(props, &conn, None).await?;
    let mut sleep = MessageStream::for_match_rule(sleep, &conn, None).await?;

    let m = conn
        .call_method(
            Some(LOGIND),
            "/org/freedesktop/login1",
            Some(MANAGER),
            "ListSessions",
            &(),
        )
        .await?;
    let sessions: Vec<(String, u32, String, String, OwnedObjectPath)> = m.body().deserialize()?;
    for (.., path) in sessions {
        refresh(&conn, &state, &path, only_uid, log).await;
    }
    log("lock screen: watching logind");

    loop {
        futures_lite::future::or(
            async {
                if let Some(Ok(m)) = props.next().await {
                    let changed = m
                        .header()
                        .path()
                        .map(|p| OwnedObjectPath::from(p.to_owned()));
                    let body = m.body();
                    let mentions_lock = body
                        .deserialize::<(String, HashMap<String, zbus::OwnedVariant>, Vec<String>)>()
                        .map(|(_, c, inv)| {
                            ["LockedHint", "Active"]
                                .iter()
                                .any(|k| c.contains_key(*k) || inv.iter().any(|i| i == k))
                        })
                        .unwrap_or(false);
                    if let (Some(path), true) = (changed, mentions_lock) {
                        refresh(&conn, &state, &path, only_uid, log).await;
                    }
                }
            },
            async {
                if let Some(Ok(m)) = sleep.next().await
                    && let Ok(going) = m.body().deserialize::<bool>()
                {
                    state.lock().unwrap().sleeping = going;
                    if !going {
                        let _ = tx.send(Trigger::Resume);
                    }
                }
            },
        )
        .await;
    }
}

/// While anything is locked, watch input devices and send `Trigger::Input` on activity.
fn input_thread(state: Arc<Mutex<State>>, tx: Sender<Trigger>) {
    let mut open: Vec<OwnedFd> = Vec::new();
    loop {
        let locked = !state.lock().unwrap().locked.is_empty();
        if !locked {
            open.clear();
            std::thread::sleep(Duration::from_millis(500));
            continue;
        }
        if open.is_empty() {
            open = open_inputs();
            if open.is_empty() {
                std::thread::sleep(Duration::from_secs(2));
                continue;
            }
        }
        let mut fds: Vec<libc::pollfd> = open
            .iter()
            .map(|f| libc::pollfd {
                fd: f.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        // SAFETY: fds is a valid array of pollfd for the duration of the call.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as _, 500) };
        if n <= 0 {
            continue;
        }
        let mut active = false;
        let mut lost = false;
        for p in &fds {
            if p.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
                lost = true;
            }
            if p.revents & libc::POLLIN != 0 {
                active |= drain(p.fd);
            }
        }
        if lost {
            open.clear(); // a device went away: reopen the set
        }
        if active {
            let _ = tx.send(Trigger::Input);
        }
    }
}

/// Keyboards, pointers and touchpads; switches (lid) and sensors are left alone.
fn open_inputs() -> Vec<OwnedFd> {
    let Ok(dir) = std::fs::read_dir("/dev/input") else {
        return Vec::new();
    };
    dir.flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("event"))
        .filter_map(|e| {
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(e.path())
                .ok()
        })
        .map(OwnedFd::from)
        .collect()
}

use std::os::unix::fs::OpenOptionsExt;

/// Read all pending events; true if any was a key press or a pointer/touch movement.
fn drain(fd: i32) -> bool {
    const EV_KEY: u16 = 1;
    const EV_REL: u16 = 2;
    const EV_ABS: u16 = 3;
    let mut buf = [0u8; 24 * 64];
    let mut any = false;
    loop {
        // SAFETY: buf is valid for writes of its length.
        let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n <= 0 {
            return any;
        }
        for ev in buf[..n as usize].as_chunks::<24>().0 {
            let ty = u16::from_ne_bytes([ev[16], ev[17]]);
            let value = i32::from_ne_bytes([ev[20], ev[21], ev[22], ev[23]]);
            any |= (ty == EV_KEY && value == 1) || ty == EV_REL || ty == EV_ABS;
        }
    }
}

fn attempts(
    conn: Connection,
    core: Arc<Core>,
    state: Arc<Mutex<State>>,
    rx: Receiver<Trigger>,
    log: fn(&str),
) {
    let mut quiet_until = Instant::now();
    while let Ok(t) = rx.recv() {
        if Instant::now() < quiet_until {
            continue;
        }
        if !core.settings().lock_screen {
            continue;
        }
        let targets: Vec<(OwnedObjectPath, u32)> = {
            let s = state.lock().unwrap();
            if s.sleeping {
                continue;
            }
            s.locked
                .iter()
                .filter(|(_, (_, at))| at.elapsed() >= QUIET_AFTER_LOCK)
                .map(|(p, (u, _))| (p.clone(), *u))
                .collect()
        };
        for (path, uid) in targets {
            let timeout = ATTEMPT.max(Duration::from_millis(core.settings().timeout_ms as u64));
            let t0 = Instant::now();
            let out = core.authenticate(uid, timeout, &mut |_| {});
            log(&format!(
                "lock screen: {t:?} → uid {uid}: {out:?} in {} ms",
                t0.elapsed().as_millis()
            ));
            core.record(uid, "lock-screen", &out, t0.elapsed());
            if let Outcome::Match { .. } = out {
                let r = zbus::block_on(conn.call_method(
                    Some(LOGIND),
                    &path,
                    Some(SESSION),
                    "Unlock",
                    &(),
                ));
                if let Err(e) = r {
                    log(&format!("lock screen: Unlock {}: {e}", path.as_str()));
                }
            }
        }
        // drop what queued up during the attempt, then rest a moment
        while rx.try_recv().is_ok() {}
        quiet_until = Instant::now() + COOLDOWN;
    }
}
