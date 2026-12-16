//! Realtime scheduling for the threads that make a frame, only while the camera is on.
//!
//! With every core busy a normal thread waits its turn several times in a frame: measured 16–21 fps and 52–62 ms added,
//! against 30 fps and 22–25 ms with realtime priority under the same load (nice −10 hardly helped).

/// Below every audio thread (browsers use 8, PipeWire 83 and more): sound comes first.
const PRIORITY: i32 = 5;

/// Make the calling thread realtime, or normal again. Needs RLIMIT_RTPRIO (the `realtime` group on Arch); without it
/// nothing changes and the camera works as before. Threads started from here are normal ones.
pub fn realtime(on: bool) -> bool {
    let (policy, priority) = match on {
        true => (libc::SCHED_RR, PRIORITY),
        false => (libc::SCHED_OTHER, 0),
    };
    // The flag stays in both: the kernel lets only root take it away.
    let policy = policy | libc::SCHED_RESET_ON_FORK;
    let p = libc::sched_param {
        sched_priority: priority,
    };
    // SAFETY: the calling thread and a valid parameter.
    unsafe { libc::sched_setscheduler(0, policy, &p) == 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_and_back() {
        // SAFETY: the calling thread.
        let policy = || unsafe { libc::sched_getscheduler(0) };
        if realtime(true) {
            assert_eq!(policy(), libc::SCHED_RR | libc::SCHED_RESET_ON_FORK);
            let child = std::thread::spawn(|| unsafe { libc::sched_getscheduler(0) });
            assert_eq!(child.join().unwrap(), libc::SCHED_OTHER);
        }
        realtime(false);
        assert_eq!(policy() & !libc::SCHED_RESET_ON_FORK, libc::SCHED_OTHER);
    }
}
