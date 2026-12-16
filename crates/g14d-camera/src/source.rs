//! Where frames come from: the webcam, or a folder of JPEG files played at the camera's rate (to measure and test
//! without turning the camera on).
use crate::v4l2::{self, Capture, Stamp};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub enum Source {
    Webcam(Capture),
    Files {
        files: Vec<PathBuf>,
        start: Duration,
        next: u32,
        fps: u32,
    },
}

impl Source {
    pub fn open(path: &Path, (w, h): (usize, usize), fps: u32) -> io::Result<Source> {
        if !path.is_dir() {
            return Capture::open(path, w, h, fps).map(Source::Webcam);
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "jpg"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(io::Error::other("no .jpg files"));
        }
        Ok(Source::Files {
            files,
            start: v4l2::now(),
            next: 0,
            fps,
        })
    }

    /// The newest frame's JPEG bytes into `out`.
    pub fn next(&mut self, out: &mut Vec<u8>, timeout: Duration) -> io::Result<Stamp> {
        match self {
            Source::Webcam(c) => c.next(out, timeout),
            Source::Files {
                files,
                start,
                next,
                fps,
            } => {
                let at = |n: u32| *start + Duration::from_secs(1) * n / *fps;
                let now = v4l2::now();
                // Like the camera: what nobody took in time is lost.
                while at(*next + 1) < now {
                    *next += 1;
                }
                std::thread::sleep(at(*next).saturating_sub(now));
                let stamp = Stamp {
                    time: at(*next),
                    sequence: *next,
                };
                *out = std::fs::read(&files[*next as usize % files.len()])?;
                *next += 1;
                Ok(stamp)
            }
        }
    }
}
