//! OS signal cancellation (`Ctrl+C` / `SIGTERM`), child process containment (Win32 Job Object with
//! non-fatal fallback), and RAII temporary-file tracking for zero orphan `ffmpeg` processes and
//! zero leftover `.ffbach.*.tmp.*` files.

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Child;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::atomic::{RenameRetryConfig, remove_file_best_effort, remove_file_blocking_best_effort};

/// Reason why cooperative batch cancellation was triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownReason {
    /// Terminal interrupt (`Ctrl+C` / `SIGINT`).
    CtrlC,
    /// POSIX termination signal (`SIGTERM`).
    SigTerm,
    /// Programmatic cancellation via [`ShutdownController::cancel`] or token cancellation.
    Manual,
}

/// Waits for the first OS termination signal (`Ctrl+C` on all platforms, plus `SIGTERM` on Unix).
pub async fn wait_for_shutdown_signal() -> io::Result<ShutdownReason> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};

        let mut sigterm = signal(SignalKind::terminate())?;
        tokio::select! {
            res = tokio::signal::ctrl_c() => {
                res?;
                Ok(ShutdownReason::CtrlC)
            }
            _ = sigterm.recv() => Ok(ShutdownReason::SigTerm),
        }
    }

    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await?;
        Ok(ShutdownReason::CtrlC)
    }
}

/// Cooperative shutdown coordinator bridging OS signals (`Ctrl+C`, `SIGTERM`) into a shared
/// [`CancellationToken`].
#[derive(Debug, Clone)]
pub struct ShutdownController {
    token: CancellationToken,
    reason: Arc<OnceLock<ShutdownReason>>,
}

impl Default for ShutdownController {
    fn default() -> Self {
        Self::new()
    }
}

impl ShutdownController {
    /// Creates a new shutdown controller backed by a fresh [`CancellationToken`].
    pub fn new() -> Self {
        Self::from_token(CancellationToken::new())
    }

    /// Creates a shutdown controller wrapping an existing [`CancellationToken`].
    pub fn from_token(token: CancellationToken) -> Self {
        Self {
            token,
            reason: Arc::new(OnceLock::new()),
        }
    }

    /// Returns a clone of the cooperative [`CancellationToken`].
    pub fn token(&self) -> CancellationToken {
        self.token.clone()
    }

    /// Returns `true` once cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    /// Returns the first recorded [`ShutdownReason`], if cancellation was triggered through this
    /// controller or its OS signal listener.
    pub fn reason(&self) -> Option<ShutdownReason> {
        self.reason.get().copied()
    }

    /// Triggers cancellation programmatically with [`ShutdownReason::Manual`].
    pub fn cancel(&self) {
        self.cancel_with(ShutdownReason::Manual);
    }

    /// Triggers cancellation and records `reason` if no earlier reason was recorded.
    pub fn cancel_with(&self, reason: ShutdownReason) {
        let _ = self.reason.set(reason);
        self.token.cancel();
    }

    /// Spawns a background Tokio task listening for OS termination signals (`Ctrl+C` and, on Unix,
    /// `SIGTERM`) and cancelling this controller's token when received.
    ///
    /// Dropping the returned [`ShutdownListenerGuard`] aborts the listener task cleanly.
    pub fn spawn_signal_listener(&self) -> ShutdownListenerGuard {
        let controller = self.clone();
        let token = self.token.clone();
        let handle = tokio::spawn(async move {
            tokio::select! {
                _ = token.cancelled() => {}
                res = wait_for_shutdown_signal() => {
                    if let Ok(reason) = res {
                        controller.cancel_with(reason);
                    }
                }
            }
        });
        ShutdownListenerGuard {
            handle: Some(handle),
        }
    }
}

/// RAII guard for a background OS signal listener spawned by
/// [`ShutdownController::spawn_signal_listener`].
#[derive(Debug)]
pub struct ShutdownListenerGuard {
    handle: Option<JoinHandle<()>>,
}

impl ShutdownListenerGuard {
    /// Stops the background signal listener immediately.
    pub fn stop(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

impl Drop for ShutdownListenerGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

/// Runtime status of OS-level child process containment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobObjectStatus {
    /// Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) is active.
    Active,
    /// Windows Job Object creation or child assignment failed; running in non-fatal fallback mode.
    Fallback { reason: String },
    /// Non-Windows platform where child lifecycle uses explicit `kill().await` + `kill_on_drop`.
    UnsupportedPlatform,
}

#[cfg(windows)]
mod win32_job {
    use std::collections::{HashSet, VecDeque};
    use std::io;
    use std::mem::{size_of, zeroed};
    use std::os::windows::io::RawHandle;
    use std::ptr::null;

    use windows_sys::Win32::Foundation::{
        CloseHandle, FALSE, HANDLE, INVALID_HANDLE_VALUE, STATUS_PENDING, WAIT_TIMEOUT,
    };
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject,
    };
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
        PROCESS_TERMINATE, TerminateProcess, WaitForSingleObject,
    };

    /// Owned Win32 Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    #[derive(Debug)]
    pub(super) struct Win32JobObject {
        handle: HANDLE,
    }

    // SAFETY: Win32 kernel Job Object handles are thread-safe kernel objects synchronized by the
    // Windows Object Manager. `CloseHandle` executes exclusively in `Drop` when the sole owning
    // `Win32JobObject` (inside `Arc<ProcessSupervisor>`) is dropped.
    unsafe impl Send for Win32JobObject {}

    // SAFETY: Shared `&Win32JobObject` only passes the immutable handle value to thread-safe Win32
    // Job Object APIs (`AssignProcessToJobObject`).
    unsafe impl Sync for Win32JobObject {}

    impl Win32JobObject {
        pub(super) fn create() -> Result<Self, String> {
            // SAFETY: Passing null security attributes and null name creates an anonymous Win32
            // Job Object with default security descriptor, returning null on failure.
            let handle = unsafe { CreateJobObjectW(null(), null()) };
            if handle.is_null() {
                let err = io::Error::last_os_error();
                return Err(format!("CreateJobObjectW failed: {err}"));
            }

            let job = Self { handle };

            // SAFETY: `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` is a C POD struct whose all-zero
            // bit pattern is valid before setting `BasicLimitInformation.LimitFlags`.
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            // SAFETY: `job.handle` is a valid Job Object handle created above, and `&info` points
            // to an initialized `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` matching the passed size.
            let ok = unsafe {
                SetInformationJobObject(
                    job.handle,
                    JobObjectExtendedLimitInformation,
                    (&raw const info).cast(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == FALSE {
                let err = io::Error::last_os_error();
                return Err(format!(
                    "SetInformationJobObject(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) failed: {err}"
                ));
            }

            Ok(job)
        }

        pub(super) fn assign_raw_handle(&self, process_handle: RawHandle) -> Result<(), String> {
            let proc_handle: HANDLE = process_handle.cast();
            // SAFETY: `self.handle` is an open Win32 Job Object owned by `self`, and `proc_handle`
            // is a valid process handle borrowed from a live `tokio::process::Child`.
            let ok = unsafe { AssignProcessToJobObject(self.handle, proc_handle) };
            if ok != FALSE {
                return Ok(());
            }

            let err = io::Error::last_os_error();

            // If the child exited in the narrow window between `spawn()` and
            // `AssignProcessToJobObject`, the failure is benign rather than a sandbox policy block.
            let mut exit_code: u32 = 0;
            // SAFETY: `proc_handle` is a valid process handle and `exit_code` is a writable `u32`.
            let got_code = unsafe { GetExitCodeProcess(proc_handle, &raw mut exit_code) };
            if got_code != FALSE && exit_code != STATUS_PENDING as u32 {
                return Ok(());
            }

            Err(format!("AssignProcessToJobObject failed: {err}"))
        }

        pub(super) fn terminate(&self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is a valid Win32 Job Object owned by `self`.
                // `TerminateJobObject` terminates every process currently in the job, including
                // grandchildren spawned through Windows package-manager shims (Chocolatey/Scoop).
                unsafe {
                    TerminateJobObject(self.handle, 1);
                }
            }
        }
    }

    impl Drop for Win32JobObject {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is uniquely owned by this `Win32JobObject` and closed once
                // on drop; `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` terminates any surviving children.
                unsafe {
                    CloseHandle(self.handle);
                }
            }
        }
    }

    pub(super) fn is_process_alive(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        // SAFETY: `OpenProcess` with read-only query/synchronize flags is safe for any PID and
        // returns null when the process no longer exists or cannot be opened.
        let handle = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                FALSE,
                pid,
            )
        };
        if handle.is_null() {
            return false;
        }

        // SAFETY: `handle` is a valid open process handle with `PROCESS_SYNCHRONIZE`.
        let wait_status = unsafe { WaitForSingleObject(handle, 0) };
        // SAFETY: `handle` was opened above and is closed exactly once before returning.
        unsafe {
            CloseHandle(handle);
        }

        wait_status == WAIT_TIMEOUT
    }

    fn snapshot_process_parents() -> Option<Vec<(u32, u32)>> {
        // SAFETY: `TH32CS_SNAPPROCESS` takes a read-only snapshot of running Win32 processes.
        let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snapshot.is_null() || snapshot == INVALID_HANDLE_VALUE {
            return None;
        }

        // SAFETY: `PROCESSENTRY32W` is a C POD struct whose all-zero bit pattern is valid before
        // setting `dwSize` to the exact struct byte size required by `Process32FirstW`.
        let mut entry: PROCESSENTRY32W = unsafe { zeroed() };
        entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;

        let mut pairs = Vec::new();
        // SAFETY: `snapshot` is a valid ToolHelp handle and `&raw mut entry` points to an
        // initialized `PROCESSENTRY32W` with `dwSize` set.
        let mut has_entry = unsafe { Process32FirstW(snapshot, &raw mut entry) };
        while has_entry != FALSE {
            pairs.push((entry.th32ProcessID, entry.th32ParentProcessID));
            // SAFETY: `snapshot` and `entry` remain valid for the duration of enumeration.
            has_entry = unsafe { Process32NextW(snapshot, &raw mut entry) };
        }

        // SAFETY: `snapshot` is uniquely owned by this function and closed once after enumeration.
        unsafe {
            CloseHandle(snapshot);
        }

        Some(pairs)
    }

    fn collect_tree_pids(root_pid: u32, pairs: &[(u32, u32)]) -> Vec<u32> {
        let self_pid = std::process::id();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        let mut result = Vec::new();

        visited.insert(root_pid);
        queue.push_back(root_pid);
        result.push(root_pid);

        while let Some(parent) = queue.pop_front() {
            for &(pid, ppid) in pairs {
                if ppid == parent && pid != 0 && pid != self_pid && visited.insert(pid) {
                    queue.push_back(pid);
                    result.push(pid);
                }
            }
        }

        result
    }

    fn terminate_and_wait_pids(pids: &[u32]) {
        const WAIT_TIMEOUT_MS: u32 = 2_000;
        let self_pid = std::process::id();
        let mut handles: Vec<HANDLE> = Vec::with_capacity(pids.len());

        for &pid in pids {
            if pid == 0 || pid == self_pid {
                continue;
            }
            // SAFETY: `OpenProcess` with `PROCESS_TERMINATE | PROCESS_SYNCHRONIZE` returns null if
            // the process already exited or cannot be opened.
            let handle =
                unsafe { OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, FALSE, pid) };
            if handle.is_null() {
                continue;
            }
            // SAFETY: `handle` is a valid open process handle with `PROCESS_TERMINATE`.
            unsafe {
                TerminateProcess(handle, 1);
            }
            handles.push(handle);
        }

        for handle in handles {
            // SAFETY: `handle` is a valid open process handle with `PROCESS_SYNCHRONIZE` and is
            // closed exactly once immediately after the bounded wait.
            unsafe {
                WaitForSingleObject(handle, WAIT_TIMEOUT_MS);
                CloseHandle(handle);
            }
        }
    }

    /// Terminates `root_pid` and all descendant processes (e.g. `ffmpeg.exe` spawned by a
    /// Chocolatey/Scoop shim) when Win32 Job Object containment is unavailable, waiting briefly
    /// for each terminated process so OS file handles on `.tmp` outputs are released before cleanup.
    pub(super) fn terminate_process_tree(root_pid: u32) {
        if root_pid == 0 || root_pid == std::process::id() {
            return;
        }

        // Pass 1: snapshot and terminate `root_pid` plus all currently visible descendants.
        let first_pids = match snapshot_process_parents() {
            Some(pairs) => collect_tree_pids(root_pid, &pairs),
            None => {
                terminate_and_wait_pids(&[root_pid]);
                return;
            }
        };
        terminate_and_wait_pids(&first_pids);

        // Pass 2: catch any descendant spawned in the narrow window before `root_pid` exited.
        if let Some(pairs) = snapshot_process_parents() {
            let remaining: Vec<u32> = collect_tree_pids(root_pid, &pairs)
                .into_iter()
                .filter(|&pid| pid != root_pid)
                .collect();
            if !remaining.is_empty() {
                terminate_and_wait_pids(&remaining);
            }
        }
    }
}

/// Returns `true` if the OS reports that a process with the given `pid` is still running.
pub fn is_process_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        win32_job::is_process_alive(pid)
    }

    #[cfg(unix)]
    {
        let Ok(raw_pid) = libc::pid_t::try_from(pid) else {
            return false;
        };
        if raw_pid <= 0 {
            return false;
        }
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some((_, rest)) = stat.rsplit_once(')')
        {
            return !rest.trim_start().starts_with('Z');
        }
        // SAFETY: `raw_pid` is strictly positive (`> 0`), and signal `0` performs only an
        // existence/permission check without delivering any signal to the target process.
        let rc = unsafe { libc::kill(raw_pid, 0) };
        if rc == 0 {
            true
        } else {
            io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
        }
    }

    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid;
        false
    }
}

/// Supervises active child processes and temporary `.ffbach.*.tmp.*` files for an engine instance.
///
/// On Windows, owns a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so that even forced
/// termination of the parent process cannot leave orphan `ffmpeg` processes behind. If the OS or a
/// sandbox blocks Job Object creation or assignment, degrades non-fatally to explicit child
/// termination and records the fallback reason for optional `--debug` diagnostics.
#[derive(Debug)]
pub struct ProcessSupervisor {
    fallback_reason: Mutex<Option<String>>,
    fallback_warning_emitted: AtomicBool,
    active_pids: Mutex<HashSet<u32>>,
    active_temps: Mutex<HashSet<PathBuf>>,
}

impl Default for ProcessSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessSupervisor {
    /// Creates a new supervisor, probing Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)
    /// availability on Windows and falling back non-fatally if creation is denied.
    pub fn new() -> Self {
        #[cfg(windows)]
        let fallback_reason = win32_job::Win32JobObject::create().err();

        #[cfg(not(windows))]
        let fallback_reason: Option<String> = None;

        Self {
            fallback_reason: Mutex::new(fallback_reason),
            fallback_warning_emitted: AtomicBool::new(false),
            active_pids: Mutex::new(HashSet::new()),
            active_temps: Mutex::new(HashSet::new()),
        }
    }

    /// Creates a supervisor with Job Object containment intentionally disabled to exercise the
    /// non-fatal fallback path (e.g. in tests or restricted sandbox environments).
    pub fn with_simulated_fallback(reason: impl Into<String>) -> Self {
        Self {
            fallback_reason: Mutex::new(Some(reason.into())),
            fallback_warning_emitted: AtomicBool::new(false),
            active_pids: Mutex::new(HashSet::new()),
            active_temps: Mutex::new(HashSet::new()),
        }
    }

    /// Returns the current status of the OS-level Job Object containment.
    pub fn job_object_status(&self) -> JobObjectStatus {
        if let Some(reason) = self
            .fallback_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return JobObjectStatus::Fallback { reason };
        }

        #[cfg(windows)]
        {
            JobObjectStatus::Active
        }

        #[cfg(not(windows))]
        {
            JobObjectStatus::UnsupportedPlatform
        }
    }

    /// Creates OS-level child process tree containment for `child`:
    ///
    /// - On **Windows**, creates a dedicated per-child Win32 Job Object
    ///   (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) and assigns `child` to it so cancelling or
    ///   aborting a single job terminates the entire child process tree (including shim-spawned
    ///   descendants such as Chocolatey/Scoop `ffmpeg` shims) without affecting sibling jobs,
    ///   while guaranteeing zero orphans if `ffbach` exits abruptly.
    /// - On **Unix**, records the child's process group ID (callers spawn with
    ///   `CommandExt::process_group(0)`) so cancelling or dropping the guard terminates the
    ///   entire process group (including wrapper-script descendants) via `SIGKILL`.
    ///
    /// Returns `Err(reason)` on Windows if Job Object containment is unavailable or blocked
    /// (recording the fallback reason for non-fatal `--debug` diagnostics).
    pub fn supervise_child(&self, child: &Child) -> Result<Option<ChildTreeGuard>, String> {
        if let Some(reason) = self
            .fallback_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return Err(reason);
        }

        #[cfg(windows)]
        {
            let job = match win32_job::Win32JobObject::create() {
                Ok(job) => job,
                Err(reason) => {
                    let mut guard = self
                        .fallback_reason
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(reason.clone());
                    }
                    return Err(reason);
                }
            };

            if let Some(raw_handle) = child.raw_handle()
                && let Err(reason) = job.assign_raw_handle(raw_handle)
            {
                let mut guard = self
                    .fallback_reason
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if guard.is_none() {
                    *guard = Some(reason.clone());
                }
                return Err(reason);
            }

            Ok(Some(ChildTreeGuard {
                job: Some(job),
                fallback_pid: None,
            }))
        }

        #[cfg(unix)]
        {
            let pgid = child.id().filter(|&pid| pid > 0);
            Ok(pgid.map(|pgid| ChildTreeGuard { pgid: Some(pgid) }))
        }

        #[cfg(not(any(windows, unix)))]
        {
            let _ = child;
            Ok(None)
        }
    }

    /// Formats a deduplicated diagnostic warning message the first time this supervisor reports a
    /// Job Object fallback, returning `None` on subsequent calls.
    pub(crate) fn take_fallback_warning_once(&self, reason: &str) -> Option<String> {
        if !self.fallback_warning_emitted.swap(true, Ordering::AcqRel) {
            Some(format!(
                "Win32 Job Object unavailable ({reason}); continuing with explicit child termination fallback"
            ))
        } else {
            None
        }
    }

    /// Registers a live child PID and returns an RAII guard that unregisters it on drop.
    pub(crate) fn track_child_pid(self: &Arc<Self>, pid: u32) -> ChildPidGuard {
        self.active_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(pid);
        ChildPidGuard {
            supervisor: Arc::clone(self),
            pid,
        }
    }

    /// Returns a sorted snapshot of currently tracked active child PIDs.
    pub fn active_child_pids(&self) -> Vec<u32> {
        let mut pids: Vec<u32> = self
            .active_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .collect();
        pids.sort_unstable();
        pids
    }

    /// Registers an in-flight temporary file path and returns an RAII [`TempFileGuard`].
    pub fn track_temp(self: &Arc<Self>, path: PathBuf) -> TempFileGuard {
        self.active_temps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(path.clone());
        TempFileGuard {
            supervisor: Arc::clone(self),
            path: Some(path),
        }
    }

    /// Returns a sorted snapshot of currently tracked in-flight temporary file paths.
    pub fn active_temp_paths(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = self
            .active_temps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect();
        paths.sort();
        paths
    }

    /// Best-effort asynchronous cleanup of every temporary path currently tracked by this
    /// supervisor (executed on `tokio::task::spawn_blocking`).
    pub async fn cleanup_tracked_temps(&self, retry: RenameRetryConfig) {
        let paths: Vec<PathBuf> = {
            let mut set = self.active_temps.lock().unwrap_or_else(|e| e.into_inner());
            set.drain().collect()
        };

        if paths.is_empty() {
            return;
        }

        let _ = tokio::task::spawn_blocking(move || {
            for path in paths {
                remove_file_blocking_best_effort(&path, retry);
            }
        })
        .await;
    }

    fn unregister_temp(&self, path: &Path) {
        self.active_temps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(path);
    }

    fn unregister_pid(&self, pid: u32) {
        self.active_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&pid);
    }
}

#[cfg(unix)]
fn kill_process_group(pgid: u32) {
    if let Ok(raw_pgid) = libc::pid_t::try_from(pgid)
        && raw_pgid > 0
    {
        // SAFETY: `raw_pgid` is strictly positive, so `-raw_pgid` is strictly negative and
        // targets only the dedicated child process group created with `process_group(0)` (never
        // `0` or `-1`). `libc::kill` is async-signal-safe and requires no heap allocations.
        unsafe {
            let _ = libc::kill(-raw_pgid, libc::SIGKILL);
        }
    }
}

/// RAII guard owning per-child OS process-tree containment (Win32 Job Object on Windows,
/// dedicated process group on Unix) so cancelling or aborting a job terminates both the direct
/// child and any shim/wrapper-spawned descendants.
#[derive(Debug)]
pub struct ChildTreeGuard {
    #[cfg(windows)]
    job: Option<win32_job::Win32JobObject>,
    #[cfg(windows)]
    fallback_pid: Option<u32>,
    #[cfg(unix)]
    pgid: Option<u32>,
}

impl ChildTreeGuard {
    /// Creates a fallback process-tree guard for `child` when OS Job Object containment is
    /// unavailable (Windows) or when tracking a child process group directly (Unix).
    pub fn fallback_for_child(child: &Child) -> Option<Self> {
        #[cfg(windows)]
        {
            child.id().filter(|&pid| pid > 0).map(|pid| Self {
                job: None,
                fallback_pid: Some(pid),
            })
        }
        #[cfg(unix)]
        {
            child
                .id()
                .filter(|&pid| pid > 0)
                .map(|pgid| Self { pgid: Some(pgid) })
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = child;
            None
        }
    }

    /// Creates OS-level per-child process-tree containment without a [`ProcessSupervisor`],
    /// allocating a dedicated Win32 Job Object on Windows (degrading non-fatally to
    /// [`Self::fallback_for_child`] when blocked by a sandbox) or tracking the child's process
    /// group on Unix.
    pub(crate) fn supervise_or_fallback(child: &Child) -> Option<Self> {
        #[cfg(windows)]
        {
            if let Some(raw_handle) = child.raw_handle()
                && let Ok(job) = win32_job::Win32JobObject::create()
                && job.assign_raw_handle(raw_handle).is_ok()
            {
                return Some(Self {
                    job: Some(job),
                    fallback_pid: None,
                });
            }
            Self::fallback_for_child(child)
        }
        #[cfg(unix)]
        {
            Self::fallback_for_child(child)
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = child;
            None
        }
    }

    /// Explicitly terminates every process in the child tree and releases OS containment state.
    pub fn terminate_and_close(mut self) {
        #[cfg(windows)]
        {
            if let Some(job) = self.job.take() {
                self.fallback_pid = None;
                job.terminate();
                drop(job);
            } else if let Some(pid) = self.fallback_pid.take() {
                win32_job::terminate_process_tree(pid);
            }
        }
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            kill_process_group(pgid);
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = &mut self;
        }
    }

    /// Disarms explicit termination on clean child exit while releasing OS containment state.
    pub fn disarm(mut self) {
        #[cfg(windows)]
        {
            self.fallback_pid = None;
            drop(self.job.take());
        }
        #[cfg(unix)]
        {
            self.pgid = None;
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = &mut self;
        }
    }
}

impl Drop for ChildTreeGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            if let Some(job) = self.job.take() {
                self.fallback_pid = None;
                job.terminate();
                drop(job);
            } else if let Some(pid) = self.fallback_pid.take() {
                win32_job::terminate_process_tree(pid);
            }
        }
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            kill_process_group(pgid);
        }
    }
}

/// Drains an async child pipe to EOF while retaining at most `max_bytes` in memory.
pub(crate) async fn drain_pipe_capped<R: AsyncRead + Unpin>(
    pipe: &mut Option<R>,
    max_bytes: usize,
) -> Vec<u8> {
    let Some(reader) = pipe.as_mut() else {
        return Vec::new();
    };
    let mut captured = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(captured.len());
                if remaining > 0 {
                    captured.extend_from_slice(&chunk[..n.min(remaining)]);
                }
            }
        }
    }
    captured
}

/// RAII guard unregistering a child PID from [`ProcessSupervisor`] when dropped.
#[derive(Debug)]
pub(crate) struct ChildPidGuard {
    supervisor: Arc<ProcessSupervisor>,
    pid: u32,
}

impl Drop for ChildPidGuard {
    fn drop(&mut self) {
        self.supervisor.unregister_pid(self.pid);
    }
}

/// RAII guard for an in-flight `.ffbach.*.tmp.*` file registered in a [`ProcessSupervisor`].
///
/// - Call [`TempFileGuard::disarm`] after an atomic `rename` commits the file.
/// - Call [`TempFileGuard::cleanup_async`] on normal cancellation/failure paths so deletion runs
///   on `tokio::task::spawn_blocking`.
/// - If dropped unexpectedly (for example on task abort), `Drop` removes the file best-effort as
///   a last-resort safety net so no `.tmp` file is left behind.
#[derive(Debug)]
pub struct TempFileGuard {
    supervisor: Arc<ProcessSupervisor>,
    path: Option<PathBuf>,
}

impl TempFileGuard {
    /// Returns the tracked temporary file path if still armed.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Disarms the guard without deleting the file (call after successful atomic commit).
    pub fn disarm(mut self) {
        if let Some(path) = self.path.take() {
            self.supervisor.unregister_temp(&path);
        }
    }

    /// Removes the tracked temporary file asynchronously on `spawn_blocking` and disarms the guard.
    pub async fn cleanup_async(mut self, retry: RenameRetryConfig) {
        if let Some(path) = self.path.take() {
            remove_file_best_effort(path.clone(), retry).await;
            self.supervisor.unregister_temp(&path);
        }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            remove_file_blocking_best_effort(&path, RenameRetryConfig::platform_default());
            self.supervisor.unregister_temp(&path);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn shutdown_controller_records_first_reason() {
        let controller = ShutdownController::new();
        assert!(!controller.is_cancelled());
        assert_eq!(controller.reason(), None);

        controller.cancel_with(ShutdownReason::CtrlC);
        assert!(controller.is_cancelled());
        assert!(controller.token().is_cancelled());
        assert_eq!(controller.reason(), Some(ShutdownReason::CtrlC));

        // Subsequent cancellations must keep the original triggering reason.
        controller.cancel_with(ShutdownReason::SigTerm);
        controller.cancel();
        assert_eq!(controller.reason(), Some(ShutdownReason::CtrlC));
    }

    #[test]
    fn temp_file_guard_disarm_and_drop_cleanup() {
        let dir = TempDir::new().expect("temp dir");
        let supervisor = Arc::new(ProcessSupervisor::new());

        let kept_path = dir.path().join(".ffbach.kept.1.1.tmp.wav");
        fs::write(&kept_path, b"committed").expect("write kept tmp");
        let kept_guard = supervisor.track_temp(kept_path.clone());
        assert_eq!(supervisor.active_temp_paths(), vec![kept_path.clone()]);
        kept_guard.disarm();
        assert!(supervisor.active_temp_paths().is_empty());
        assert!(kept_path.exists(), "disarmed guard must not delete file");

        let dropped_path = dir.path().join(".ffbach.aborted.1.2.tmp.wav");
        fs::write(&dropped_path, b"partial").expect("write dropped tmp");
        {
            let _guard = supervisor.track_temp(dropped_path.clone());
            assert_eq!(supervisor.active_temp_paths(), vec![dropped_path.clone()]);
        }
        assert!(supervisor.active_temp_paths().is_empty());
        assert!(
            !dropped_path.exists(),
            "unexpected drop must remove tracked temp file"
        );
    }

    #[tokio::test]
    async fn temp_file_guard_async_cleanup_and_signal_listener_guard() {
        let dir = TempDir::new().expect("temp dir");
        let supervisor = Arc::new(ProcessSupervisor::new());

        let tmp_path = dir.path().join(".ffbach.cancel.1.3.tmp.flac");
        fs::write(&tmp_path, b"partial").expect("write tmp");
        let guard = supervisor.track_temp(tmp_path.clone());
        guard
            .cleanup_async(RenameRetryConfig::platform_default())
            .await;
        assert!(!tmp_path.exists());
        assert!(supervisor.active_temp_paths().is_empty());

        let controller = ShutdownController::new();
        let listener = controller.spawn_signal_listener();
        controller.cancel_with(ShutdownReason::Manual);
        assert_eq!(controller.reason(), Some(ShutdownReason::Manual));
        listener.stop();
    }

    #[test]
    fn simulated_fallback_status_and_deduplicated_warning() {
        let supervisor = ProcessSupervisor::with_simulated_fallback("sandbox blocked job object");
        assert_eq!(
            supervisor.job_object_status(),
            JobObjectStatus::Fallback {
                reason: "sandbox blocked job object".to_string(),
            }
        );

        let first = supervisor.take_fallback_warning_once("sandbox blocked job object");
        assert!(first.is_some());
        assert!(first.unwrap().contains("sandbox blocked job object"));
        assert!(
            supervisor
                .take_fallback_warning_once("sandbox blocked job object")
                .is_none(),
            "fallback warning must be emitted at most once per supervisor"
        );
    }

    #[test]
    fn current_process_is_alive_and_invalid_pids_are_not() {
        assert!(is_process_alive(std::process::id()));
        assert!(!is_process_alive(0));
        assert!(!is_process_alive(u32::MAX));
    }

    #[test]
    fn supervisor_drop_guards_survive_poisoned_mutex_without_abort() {
        let dir = TempDir::new().expect("temp dir");
        let supervisor = Arc::new(ProcessSupervisor::new());

        let tmp_path = dir.path().join(".ffbach.poison.1.1.tmp.wav");
        fs::write(&tmp_path, b"partial").expect("write temp file");
        let temp_guard = supervisor.track_temp(tmp_path.clone());
        let pid_guard = supervisor.track_child_pid(42_424);

        // Deliberately poison both mutexes on a separate thread.
        let sup_temps = Arc::clone(&supervisor);
        let _ = std::thread::spawn(move || {
            let _lock = sup_temps.active_temps.lock().unwrap();
            panic!("intentional poison for active_temps");
        })
        .join();

        let sup_pids = Arc::clone(&supervisor);
        let _ = std::thread::spawn(move || {
            let _lock = sup_pids.active_pids.lock().unwrap();
            panic!("intentional poison for active_pids");
        })
        .join();

        assert!(supervisor.active_temps.is_poisoned());
        assert!(supervisor.active_pids.is_poisoned());

        // Dropping both RAII guards must still delete the temp file and unregister without
        // panicking or aborting.
        drop(temp_guard);
        drop(pid_guard);

        assert!(
            !tmp_path.exists(),
            "TempFileGuard::drop must still delete file even when mutex was poisoned"
        );
        assert!(supervisor.active_temp_paths().is_empty());
        assert!(supervisor.active_child_pids().is_empty());
    }
}
