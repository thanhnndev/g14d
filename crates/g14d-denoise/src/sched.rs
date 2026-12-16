//! Realtime scheduling for the worker of [`crate::rt`], only while it processes hops.
//!
//! With every thread of the machine busy a normal thread waits its turn after each wakeup, longer than the 10 ms a hop
//! has. An NPU hop needs about 0.4 ms of CPU time, so this takes little from other programs.

/// Above the camera (5) and the browsers' audio threads (8), whose work can wait a little, below PipeWire (83 and more),
/// which must copy samples on time.
const PRIORITY: i32 = 10;

/// Make the calling thread realtime, or normal again. Needs RLIMIT_RTPRIO (the `realtime` group on Arch, or
/// PipeWire's own limits file); without it nothing changes. Threads started from here are normal ones.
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
