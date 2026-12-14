//! Raw kernel ABI: the structs and ioctl numbers we use from `include/uapi/drm/amdxdna_accel.h` and
//! `include/uapi/drm/drm.h` of the running 7.3 kernel (`/usr/src/linux-cachyos`). Sizes are checked at compile time.
#![allow(non_camel_case_types, dead_code)]

use std::io;
use std::os::fd::RawFd;

// ---- ioctl number encoding (asm-generic/ioctl.h) ----
const IOC_WRITE: u64 = 1;
const IOC_READ: u64 = 2;
const fn ioc(dir: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | ((b'd' as u64) << 8) | nr
}
const fn iowr<T>(nr: u64) -> u64 {
    ioc(IOC_READ | IOC_WRITE, nr, size_of::<T>())
}
const fn iow<T>(nr: u64) -> u64 {
    ioc(IOC_WRITE, nr, size_of::<T>())
}

pub const DRM_COMMAND_BASE: u64 = 0x40;

// ---- amdxdna_accel.h ----
pub const AMDXDNA_BO_SHARE: u32 = 1;
pub const AMDXDNA_BO_DEV_HEAP: u32 = 2;
pub const AMDXDNA_BO_DEV: u32 = 3;
pub const AMDXDNA_BO_CMD: u32 = 4;

pub const SYNC_DIRECT_TO_DEVICE: u32 = 0;
pub const SYNC_DIRECT_FROM_DEVICE: u32 = 1;

pub const AMDXDNA_CMD_SUBMIT_EXEC_BUF: u32 = 0;
pub const DRM_AMDXDNA_HWCTX_CONFIG_CU: u32 = 0;
pub const DRM_AMDXDNA_QUERY_AIE_METADATA: u32 = 1;
pub const DRM_AMDXDNA_BO_USAGE: u32 = 6;
pub const AMDXDNA_INVALID_ADDR: u64 = !0;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct amdxdna_qos_info {
    pub gops: u32,
    pub fps: u32,
    pub dma_bandwidth: u32,
    pub latency: u32,
    pub frame_exec_time: u32,
    pub priority: u32,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_create_hwctx {
    pub ext: u64,
    pub ext_flags: u64,
    pub qos_p: u64,
    pub umq_bo: u32,
    pub log_buf_bo: u32,
    pub max_opc: u32,
    pub num_tiles: u32,
    pub mem_size: u32,
    pub umq_doorbell: u32,
    pub handle: u32,
    pub syncobj_handle: u32,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_destroy_hwctx {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct amdxdna_cu_config {
    pub cu_bo: u32,
    pub cu_func: u8,
    pub pad: [u8; 3],
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_config_hwctx {
    pub handle: u32,
    pub param_type: u32,
    pub param_val: u64,
    pub param_val_size: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_create_bo {
    pub flags: u64,
    pub vaddr: u64,
    pub size: u64,
    pub type_: u32,
    pub handle: u32,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_get_bo_info {
    pub ext: u64,
    pub ext_flags: u64,
    pub handle: u32,
    pub pad: u32,
    pub map_offset: u64,
    pub vaddr: u64,
    pub xdna_addr: u64,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_sync_bo {
    pub handle: u32,
    pub direction: u32,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_exec_cmd {
    pub ext: u64,
    pub ext_flags: u64,
    pub hwctx: u32,
    pub type_: u32,
    pub cmd_handles: u64,
    pub args: u64,
    pub cmd_count: u32,
    pub arg_count: u32,
    pub seq: u64,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_get_info {
    pub param: u32,
    pub buffer_size: u32,
    pub buffer: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct amdxdna_drm_query_aie_tile_metadata {
    pub row_count: u16,
    pub row_start: u16,
    pub dma_channel_count: u16,
    pub lock_count: u16,
    pub event_reg_count: u16,
    pub pad: [u16; 3],
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct amdxdna_drm_query_aie_metadata {
    pub col_size: u32,
    pub cols: u16,
    pub rows: u16,
    pub version_major: u32,
    pub version_minor: u32,
    pub core: amdxdna_drm_query_aie_tile_metadata,
    pub mem: amdxdna_drm_query_aie_tile_metadata,
    pub shim: amdxdna_drm_query_aie_tile_metadata,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct amdxdna_drm_get_array {
    pub param: u32,
    pub element_size: u32,
    pub num_element: u32,
    pub pad: u32,
    pub buffer: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct amdxdna_drm_bo_usage {
    pub pid: i64,
    pub total_usage: u64,
    pub internal_usage: u64,
    pub heap_usage: u64,
}

pub const DRM_IOCTL_AMDXDNA_CREATE_HWCTX: u64 = iowr::<amdxdna_drm_create_hwctx>(DRM_COMMAND_BASE);
pub const DRM_IOCTL_AMDXDNA_DESTROY_HWCTX: u64 =
    iowr::<amdxdna_drm_destroy_hwctx>(DRM_COMMAND_BASE + 1);
pub const DRM_IOCTL_AMDXDNA_CONFIG_HWCTX: u64 =
    iowr::<amdxdna_drm_config_hwctx>(DRM_COMMAND_BASE + 2);
pub const DRM_IOCTL_AMDXDNA_CREATE_BO: u64 = iowr::<amdxdna_drm_create_bo>(DRM_COMMAND_BASE + 3);
pub const DRM_IOCTL_AMDXDNA_GET_BO_INFO: u64 =
    iowr::<amdxdna_drm_get_bo_info>(DRM_COMMAND_BASE + 4);
pub const DRM_IOCTL_AMDXDNA_SYNC_BO: u64 = iowr::<amdxdna_drm_sync_bo>(DRM_COMMAND_BASE + 5);
pub const DRM_IOCTL_AMDXDNA_EXEC_CMD: u64 = iowr::<amdxdna_drm_exec_cmd>(DRM_COMMAND_BASE + 6);
pub const DRM_IOCTL_AMDXDNA_GET_INFO: u64 = iowr::<amdxdna_drm_get_info>(DRM_COMMAND_BASE + 7);
// 7.3: SET_STATE = 8, WAIT_CMD = 9, GET_ARRAY = 10 (7.1 headers had GET_ARRAY = 10 too).
pub const DRM_IOCTL_AMDXDNA_GET_ARRAY: u64 = iowr::<amdxdna_drm_get_array>(DRM_COMMAND_BASE + 10);

// ---- drm.h ----
#[repr(C)]
#[derive(Default, Debug)]
pub struct drm_version {
    pub version_major: i32,
    pub version_minor: i32,
    pub version_patchlevel: i32,
    pub name_len: usize,
    pub name: u64,
    pub date_len: usize,
    pub date: u64,
    pub desc_len: usize,
    pub desc: u64,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct drm_gem_close {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct drm_syncobj_destroy {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Default, Debug)]
pub struct drm_syncobj_timeline_wait {
    pub handles: u64,
    pub points: u64,
    pub timeout_nsec: i64,
    pub count_handles: u32,
    pub flags: u32,
    pub first_signaled: u32,
    pub pad: u32,
    pub deadline_nsec: u64,
}

pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;

pub const DRM_IOCTL_VERSION: u64 = iowr::<drm_version>(0x00);
pub const DRM_IOCTL_GEM_CLOSE: u64 = iow::<drm_gem_close>(0x09);
pub const DRM_IOCTL_SYNCOBJ_DESTROY: u64 = iowr::<drm_syncobj_destroy>(0xC0);
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: u64 = iowr::<drm_syncobj_timeline_wait>(0xCA);

// Struct sizes of the 7.3 uapi (a mismatch here means the header moved under us).
const _: () = {
    assert!(size_of::<amdxdna_qos_info>() == 24);
    assert!(size_of::<amdxdna_drm_create_hwctx>() == 56);
    assert!(size_of::<amdxdna_drm_destroy_hwctx>() == 8);
    assert!(size_of::<amdxdna_cu_config>() == 8);
    assert!(size_of::<amdxdna_drm_config_hwctx>() == 24);
    assert!(size_of::<amdxdna_drm_create_bo>() == 32);
    assert!(size_of::<amdxdna_drm_get_bo_info>() == 48);
    assert!(size_of::<amdxdna_drm_sync_bo>() == 24);
    assert!(size_of::<amdxdna_drm_exec_cmd>() == 56);
    assert!(size_of::<amdxdna_drm_get_info>() == 16);
    assert!(size_of::<amdxdna_drm_query_aie_metadata>() == 64);
    assert!(size_of::<amdxdna_drm_get_array>() == 24);
    assert!(size_of::<amdxdna_drm_bo_usage>() == 32);
    assert!(size_of::<drm_version>() == 64);
    assert!(size_of::<drm_syncobj_timeline_wait>() == 48);
};

/// `ioctl(fd, req, arg)`, retried on EINTR. Not on EAGAIN (unlike libdrm's `drmIoctl`): `CREATE_BO` of a
/// `DEV` BO returns it when the device heap is full, and retrying would spin.
///
/// # Safety
/// `arg` must be the struct `req` encodes, valid for reads and writes.
pub unsafe fn ioctl<T>(fd: RawFd, req: u64, arg: &mut T) -> io::Result<()> {
    loop {
        let r = unsafe { libc::ioctl(fd, req as _, arg as *mut T) };
        if r != -1 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        match e.raw_os_error() {
            Some(libc::EINTR) => continue,
            _ => return Err(e),
        }
    }
}
