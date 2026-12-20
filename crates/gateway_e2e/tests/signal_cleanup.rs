#![cfg(unix)]

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            fs::PermissionsExt,
            process::{CommandExt, ExitStatusExt},
        },
    },
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{mpsc, Mutex},
    thread,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use serde_json::json;

const HOST: &str = "127.0.0.1";
// Stand-in harnesses pick ports and leave them unbound until the test binds
// them from the FIFO; serialize cases so two harnesses cannot pick one port.
static SERIAL: Mutex<()> = Mutex::new(());

struct ChildGuard {
    harness: Child,
    pgid: i32,
    pids: Vec<i32>,
    reaped: bool,
}

impl ChildGuard {
    fn new(harness: Child) -> Result<Self> {
        let pgid = i32::try_from(harness.id())?;
        Ok(Self {
            harness,
            pgid,
            pids: Vec::new(),
            reaped: false,
        })
    }

    fn owns_alive(&self, pid: i32) -> bool {
        !self.reaped && process_group(pid) == Some(self.pgid)
    }

    fn wait_until_exited(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let pid = self.harness.id();
        loop {
            if has_exited(pid)? {
                return Ok(());
            }
            ensure!(
                Instant::now() < deadline,
                "gateway-e2e did not exit within {} s after signal",
                timeout.as_secs()
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn reap_clean(&mut self) -> Result<ExitStatus> {
        self.reaped = true;
        Ok(self.harness.wait()?)
    }

    fn kill_group_and_reap(&mut self) -> Result<ExitStatus> {
        if !self.reaped {
            let _ = send_signal(-self.pgid, libc::SIGKILL);
            self.reaped = true;
        }
        Ok(self.harness.wait()?)
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if !self.reaped {
            // `self.harness` is still unreaped, so `self.pgid` cannot have been
            // reused by any process outside this harness and its children.
            let _ = send_signal(-self.pgid, libc::SIGKILL);
            let _ = self.harness.wait();
            self.reaped = true;
        }
    }
}

#[expect(
    unsafe_code,
    reason = "tests send Unix signals to the harness and clean up its process group"
)]
fn send_signal(pid: i32, signal: i32) -> std::io::Result<()> {
    // SAFETY: kill(2) with a process id and signal number has no memory-safety preconditions.
    let rc = unsafe { libc::kill(pid, signal) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[expect(
    unsafe_code,
    reason = "tests verify a child pid still belongs to the harness process group"
)]
fn process_group(pid: i32) -> Option<i32> {
    // SAFETY: getpgid(2) is read-only and has no memory-safety preconditions.
    let pgid = unsafe { libc::getpgid(pid) };
    (pgid >= 0).then_some(pgid)
}

#[expect(
    unsafe_code,
    reason = "tests inspect harness exit with WNOWAIT so its process group stays reserved"
)]
fn has_exited(pid: u32) -> std::io::Result<bool> {
    loop {
        // SAFETY: siginfo_t is a plain C struct; zeroing it is required by POSIX for WNOHANG.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: waitid(2) writes to a valid siginfo_t pointer; WNOWAIT does not reap.
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                libc::id_t::from(pid),
                &raw mut info,
                libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
            )
        };
        if rc == 0 {
            return Ok(info.si_signo == libc::SIGCHLD);
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[expect(
    unsafe_code,
    reason = "tests put gateway-e2e in its own process group and reset inherited SIG_IGN before exec"
)]
fn spawn_harness(command: &mut Command) -> Result<Child> {
    // SAFETY: setpgid(2) and signal(2) with SIG_DFL are async-signal-safe and
    // have no memory-safety preconditions.
    unsafe {
        command.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::signal(libc::SIGTERM, libc::SIG_DFL);
            Ok(())
        });
    }
    command.spawn().context("spawning gateway-e2e")
}

fn port_after(words: &str, flag: &str) -> Result<u16> {
    let mut words = words.split_whitespace();
    words
        .find(|word| *word == flag)
        .with_context(|| format!("missing flag {flag}"))?;
    words
        .next()
        .with_context(|| format!("missing value after {flag}"))?
        .parse()
        .with_context(|| format!("parsing port after {flag}"))
}

fn json_response(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

fn serve_json(port: u16, body: String) -> Result<()> {
    let listener = TcpListener::bind((HOST, port))?;
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0_u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(json_response(&body).as_bytes());
        }
    });
    Ok(())
}

fn serve_gateway(port: u16, workers_body: String, mid_cell: mpsc::Sender<()>) -> Result<()> {
    let listener = TcpListener::bind((HOST, port))?;
    thread::spawn(move || {
        let mut notified = false;
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0_u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let request = String::from_utf8_lossy(&buf[..n]);
            if request.starts_with("GET /workers") {
                let _ = stream.write_all(json_response(&workers_body).as_bytes());
            } else {
                if !notified {
                    notified = true;
                    let _ = mid_cell.send(());
                }
                let answer = json!({
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]
                })
                .to_string();
                let _ = stream.write_all(json_response(&answer).as_bytes());
            }
        }
    });
    Ok(())
}

fn write_cells(root: &Path, names: &[&str], mutant: Option<&str>) -> Result<PathBuf> {
    let cells = root.join("cells");
    let mutant_block = mutant.map_or_else(String::new, |name| {
        format!(
            "mutants:\n\
             \x20 - name: {name}\n\
             \x20   spec:\n\
             \x20     apiVersion: v2\n"
        )
    });
    for name in names {
        let cell = cells.join(name);
        fs::create_dir_all(&cell)?;
        fs::write(
            cell.join("cell.yaml"),
            format!(
                "shows: Interrupt a running cell.\n\
                 workers:\n\
                 \x20 - name: a\n\
                 \x20 - name: b\n\
                 script:\n\
                 \x20 - send: {{ as: probe }}\n\
                 \x20 - wait: {{ ms: 60000 }}\n\
                 expect:\n\
                 \x20 - answers: {{ of: probe, status: 200 }}\n\
                 {mutant_block}"
            ),
        )?;
        fs::write(cell.join("spec.yaml"), "apiVersion: smg.policy/v1\n")?;
    }
    Ok(cells)
}

fn write_stand_in(root: &Path, fifo: &Path) -> Result<PathBuf> {
    let path = root.join("stand-in");
    fs::write(
        &path,
        format!(
            "#!/bin/sh\necho \"$$ $*\" >> '{}'\nexec sleep 60\n",
            fifo.display()
        ),
    )?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755))?;
    Ok(path)
}

fn read_pid_file(path: &Path) -> Result<i32> {
    let mode = fs::metadata(path)?.permissions().mode();
    ensure!(mode & 0o077 == 0, "{} is not owner-only", path.display());
    fs::read_to_string(path)?
        .trim()
        .parse()
        .with_context(|| format!("parsing {}", path.display()))
}

fn start_mid_cell(
    root: &Path,
    cell_names: &[&str],
) -> Result<(ChildGuard, PathBuf, BTreeMap<PathBuf, i32>)> {
    start_mid_command(root, "run", cell_names, None)
}

fn start_mid_command(
    root: &Path,
    subcommand: &str,
    cell_names: &[&str],
    mutant: Option<&str>,
) -> Result<(ChildGuard, PathBuf, BTreeMap<PathBuf, i32>)> {
    let cells = write_cells(root, cell_names, mutant)?;
    let out = root.join("out");
    let fifo = root.join("started");
    ensure!(Command::new("mkfifo").arg(&fifo).status()?.success());
    let stand_in = write_stand_in(root, &fifo)?;

    let expected_programs = cell_names.len() * 3;
    let (tx, rx) = mpsc::channel();
    // Opening the FIFO once for both reading and writing prevents EOF gaps between
    // stand-in writes, which could drop a startup line or kill a stand-in with SIGPIPE.
    let fifo_file = fs::OpenOptions::new().read(true).write(true).open(&fifo)?;
    thread::spawn(move || {
        let lines = BufReader::new(fifo_file).lines().map_while(Result::ok);
        for line in lines
            .filter(|line| !line.is_empty())
            .take(expected_programs)
        {
            let _ = tx.send(line);
        }
    });

    let mut command = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"));
    command
        .args([
            subcommand,
            "--jobs",
            &cell_names.len().to_string(),
            "--cells",
        ])
        .arg(&cells)
        .arg("--out")
        .arg(&out)
        .arg("--gateway-bin")
        .arg(&stand_in)
        .arg("--mock-worker-bin")
        .arg(&stand_in)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let harness = spawn_harness(&mut command)?;
    let mut guard = ChildGuard::new(harness)?;

    let (mid_tx, mid_rx) = mpsc::channel();
    let mut gateways_seen = 0;
    for _ in 0..expected_programs {
        let line = rx.recv_timeout(Duration::from_secs(15))?;
        let (pid, args) = line
            .split_once(' ')
            .with_context(|| format!("unexpected fifo line: {line:?}"))?;
        let pid: i32 = pid.parse()?;
        guard.pids.push(pid);
        if args.starts_with("launch ") {
            let gateway_port = port_after(args, "--port")?;
            let workers: Vec<&str> = args
                .split_whitespace()
                .skip_while(|word| *word != "--worker-urls")
                .skip(1)
                .take_while(|word| !word.starts_with("--"))
                .collect();
            let workers_body = json!({
                "workers": workers
                    .iter()
                    .map(|url| json!({ "url": url, "is_healthy": true }))
                    .collect::<Vec<_>>()
            })
            .to_string();
            serve_gateway(gateway_port, workers_body, mid_tx.clone())?;
            gateways_seen += 1;
        } else {
            let worker_port = port_after(args, "--http-base-port")?;
            let admin_port = port_after(args, "--admin-port")?;
            let ops =
                json!({ "workers": [{ "worker": format!("http:{worker_port}") }] }).to_string();
            serve_json(admin_port, ops)?;
            serve_json(worker_port, "{}".to_string())?;
        }
    }
    ensure!(gateways_seen == cell_names.len());

    for _ in 0..cell_names.len() {
        mid_rx
            .recv_timeout(Duration::from_secs(15))
            .context("cell never reached its script")?;
    }

    let mut pid_files = BTreeMap::new();
    for name in cell_names {
        let dir = match mutant {
            Some(mutant) => out.join(name).join(mutant),
            None => out.join(name),
        };
        for program in ["worker-a", "worker-b", "gateway"] {
            let path = dir.join(format!("{program}.pid"));
            let recorded = read_pid_file(&path)?;
            ensure!(
                guard.pids.contains(&recorded),
                "{} recorded {recorded}, not in {:?}",
                path.display(),
                guard.pids
            );
            pid_files.insert(path, recorded);
        }
    }
    ensure!(pid_files.len() == expected_programs);

    for &pid in &guard.pids {
        ensure!(guard.owns_alive(pid), "child {pid} died before the signal");
    }

    Ok((guard, out, pid_files))
}

fn assert_signal_ends_every_child(
    cell_names: &[&str],
    signal: i32,
    signal_name: &str,
    expected_code: i32,
) -> Result<()> {
    assert_signal_ends_every_child_for("run", cell_names, None, signal, signal_name, expected_code)
}

fn assert_signal_ends_every_child_for(
    subcommand: &str,
    cell_names: &[&str],
    mutant: Option<&str>,
    signal: i32,
    signal_name: &str,
    expected_code: i32,
) -> Result<()> {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = tempfile::tempdir()?;
    let (mut guard, out, pid_files) =
        start_mid_command(root.path(), subcommand, cell_names, mutant)?;

    send_signal(guard.pgid, signal)?;
    guard.wait_until_exited(Duration::from_secs(10))?;

    let survivors: Vec<i32> = guard
        .pids
        .iter()
        .copied()
        .filter(|&pid| guard.owns_alive(pid))
        .collect();
    if !survivors.is_empty() {
        bail!("signal {signal} left child processes running: {survivors:?}");
    }

    let status = guard.reap_clean()?;
    ensure!(
        status.code() == Some(expected_code),
        "unexpected exit status after {signal_name}: {status}"
    );

    let mut stdout = String::new();
    let mut stderr = String::new();
    guard
        .harness
        .stdout
        .take()
        .context("missing stdout pipe")?
        .read_to_string(&mut stdout)?;
    guard
        .harness
        .stderr
        .take()
        .context("missing stderr pipe")?
        .read_to_string(&mut stderr)?;
    ensure!(
        stderr.contains(&format!("interrupted by {signal_name}")),
        "stderr did not name {signal_name}: {stderr:?}"
    );
    ensure!(
        stdout.contains("the run folder is kept:"),
        "stdout did not note kept run folder: {stdout:?}"
    );
    ensure!(out.is_dir());

    for path in pid_files.keys() {
        ensure!(
            !path.exists(),
            "pid file {} remained after clean stop",
            path.display()
        );
    }
    Ok(())
}

#[test]
fn sigint_mid_cell_ends_every_child() -> Result<()> {
    assert_signal_ends_every_child(&["signal/mid-cell"], libc::SIGINT, "SIGINT", 130)
}

#[test]
fn sigterm_mid_cell_ends_every_child() -> Result<()> {
    assert_signal_ends_every_child(&["signal/mid-cell"], libc::SIGTERM, "SIGTERM", 143)
}

#[test]
fn sigint_ends_every_child_across_concurrent_cells() -> Result<()> {
    assert_signal_ends_every_child(
        &["signal/first", "signal/second"],
        libc::SIGINT,
        "SIGINT",
        130,
    )
}

#[test]
fn sigkill_leaves_pid_files_for_surviving_children() -> Result<()> {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = tempfile::tempdir()?;
    let (mut guard, _out, pid_files) = start_mid_cell(root.path(), &["signal/mid-cell"])?;

    send_signal(guard.pgid, libc::SIGKILL)?;
    guard.wait_until_exited(Duration::from_secs(10))?;

    for (path, pid) in &pid_files {
        ensure!(read_pid_file(path)? == *pid);
        ensure!(
            guard.owns_alive(*pid),
            "child {pid} did not survive SIGKILL"
        );
    }

    let status = guard.kill_group_and_reap()?;
    ensure!(status.signal() == Some(libc::SIGKILL));
    Ok(())
}

#[test]
fn reusing_out_refuses_while_surviving_pid_files_are_live() -> Result<()> {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = tempfile::tempdir()?;
    let (mut guard, out, pid_files) = start_mid_cell(root.path(), &["signal/mid-cell"])?;

    send_signal(guard.pgid, libc::SIGKILL)?;
    guard.wait_until_exited(Duration::from_secs(10))?;

    let fail_bin = root.path().join("fail-bin");
    fs::write(&fail_bin, "#!/bin/sh\nexit 1\n")?;
    fs::set_permissions(&fail_bin, fs::Permissions::from_mode(0o755))?;
    let rerun = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"))
        .args(["run", "--cells"])
        .arg(root.path().join("cells"))
        .arg("--out")
        .arg(&out)
        .arg("--gateway-bin")
        .arg(&fail_bin)
        .arg("--mock-worker-bin")
        .arg(&fail_bin)
        .output()?;
    ensure!(
        rerun.status.code() == Some(2),
        "reusing --out with live pid files exited {}: {}",
        rerun.status,
        String::from_utf8_lossy(&rerun.stderr)
    );
    let stderr = String::from_utf8_lossy(&rerun.stderr);
    ensure!(
        stderr.contains("live process"),
        "stderr did not report a live recorded process: {stderr:?}"
    );
    for (path, pid) in &pid_files {
        ensure!(
            path.is_file(),
            "rerun removed live pid file {}",
            path.display()
        );
        ensure!(read_pid_file(path)? == *pid);
    }

    let status = guard.kill_group_and_reap()?;
    ensure!(status.signal() == Some(libc::SIGKILL));
    Ok(())
}

#[test]
fn sigint_with_closed_output_pipes_still_exits_130() -> Result<()> {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = tempfile::tempdir()?;
    let (mut guard, out, pid_files) = start_mid_cell(root.path(), &["signal/mid-cell"])?;

    drop(guard.harness.stdout.take());
    drop(guard.harness.stderr.take());

    send_signal(guard.pgid, libc::SIGINT)?;
    guard.wait_until_exited(Duration::from_secs(10))?;

    let survivors: Vec<i32> = guard
        .pids
        .iter()
        .copied()
        .filter(|&pid| guard.owns_alive(pid))
        .collect();
    ensure!(
        survivors.is_empty(),
        "SIGINT with closed pipes left child processes running: {survivors:?}"
    );

    let status = guard.reap_clean()?;
    ensure!(
        status.code() == Some(130),
        "unexpected exit status with closed pipes after SIGINT: {status}"
    );
    ensure!(out.is_dir());
    for path in pid_files.keys() {
        ensure!(
            !path.exists(),
            "pid file {} remained after clean stop",
            path.display()
        );
    }
    Ok(())
}

#[expect(
    unsafe_code,
    reason = "tests create a Unix pipe with FD_CLOEXEC to block stdout reporting after bed teardown"
)]
fn create_pipe() -> std::io::Result<(File, File)> {
    let mut fds = [0_i32; 2];
    // SAFETY: `fds` is a valid two-element array initialized by pipe(2).
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: pipe(2) succeeded and returned two newly opened owned file descriptors.
    let pair = unsafe { (File::from_raw_fd(fds[0]), File::from_raw_fd(fds[1])) };
    for fd in [pair.0.as_raw_fd(), pair.1.as_raw_fd()] {
        // SAFETY: fcntl(F_SETFD, FD_CLOEXEC) operates on a valid open file descriptor.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(pair)
}

#[expect(
    unsafe_code,
    reason = "tests temporarily set O_NONBLOCK to fill the shared pipe buffer then restore blocking mode"
)]
fn fill_pipe_preserving_blocking(writer: &mut File) -> Result<()> {
    let fd = writer.as_raw_fd();
    // SAFETY: fcntl(F_GETFL/F_SETFL) operates on a valid open file descriptor.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    ensure!(
        flags >= 0,
        "fcntl(F_GETFL): {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: `fd` is open and `flags | O_NONBLOCK` is a valid status mask.
    ensure!(
        unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } == 0,
        "fcntl(F_SETFL, O_NONBLOCK): {}",
        std::io::Error::last_os_error()
    );
    let fill = (|| -> std::io::Result<()> {
        let chunk = [b'x'; 4096];
        for buf in [chunk.as_slice(), b"x"] {
            loop {
                match writer.write(buf) {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(())
    })();
    // SAFETY: restore the original file status flags so the child's stdout blocks on write.
    let restore = unsafe { libc::fcntl(fd, libc::F_SETFL, flags) };
    fill?;
    ensure!(
        restore == 0,
        "fcntl(F_SETFL, restore): {}",
        std::io::Error::last_os_error()
    );
    Ok(())
}

#[expect(
    unsafe_code,
    reason = "tests poll the banner pipe with a deadline so early harness exit cannot hang"
)]
fn read_line_with_timeout(
    reader: &mut File,
    harness_pid: u32,
    timeout: Duration,
) -> Result<String> {
    let deadline = Instant::now() + timeout;
    let mut bytes = Vec::new();
    let mut byte = [0_u8; 1];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            bail!(
                "timed out waiting for banner line (partial: {:?})",
                String::from_utf8_lossy(&bytes)
            );
        }
        let wait_ms = i32::try_from(remaining.as_millis().clamp(1, 50)).unwrap_or(50);
        let mut pollfd = libc::pollfd {
            fd: reader.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pollfd` points to one valid `libc::pollfd` for the open pipe reader.
        let ready = unsafe { libc::poll(&raw mut pollfd, 1, wait_ms) };
        if ready < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error.into());
        }
        if ready == 0 {
            if has_exited(harness_pid)? {
                bail!(
                    "harness exited before printing banner (partial: {:?})",
                    String::from_utf8_lossy(&bytes)
                );
            }
            continue;
        }
        match reader.read(&mut byte) {
            Ok(0) => bail!("EOF before newline: {:?}", String::from_utf8_lossy(&bytes)),
            Ok(_) => {
                bytes.push(byte[0]);
                if byte[0] == b'\n' {
                    return Ok(String::from_utf8(bytes)?);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.into()),
        }
    }
}

fn assert_signal_interrupts_blocked_report(
    subcommand: &str,
    mutant: Option<&str>,
    signal: i32,
    expected_code: i32,
) -> Result<()> {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = tempfile::tempdir()?;
    let cells = root.path().join("cells");
    let cell = cells.join("signal/blocked");
    fs::create_dir_all(&cell)?;
    let mutant_block = mutant.map_or_else(String::new, |name| {
        format!(
            "mutants:\n\
             \x20 - name: {name}\n\
             \x20   spec:\n\
             \x20     apiVersion: v2\n"
        )
    });
    fs::write(
        cell.join("cell.yaml"),
        format!(
            "shows: Interrupt a blocked report.\n\
             workers:\n\
             \x20 - name: a\n\
             script:\n\
             \x20 - send: {{ as: probe }}\n\
             expect:\n\
             \x20 - answers: {{ of: probe, status: 200 }}\n\
             {mutant_block}"
        ),
    )?;
    fs::write(cell.join("spec.yaml"), "apiVersion: smg.policy/v1\n")?;

    let out = root.path().join("out");
    let started_fifo = root.path().join("started");
    let release_fifo = root.path().join("release");
    ensure!(Command::new("mkfifo")
        .arg(&started_fifo)
        .status()?
        .success());
    ensure!(Command::new("mkfifo")
        .arg(&release_fifo)
        .status()?
        .success());

    let stand_in = root.path().join("stand-in");
    fs::write(
        &stand_in,
        format!(
            "#!/bin/sh\necho \"$$\" >> '{}'\nread _ < '{}'\nexit 1\n",
            started_fifo.display(),
            release_fifo.display()
        ),
    )?;
    fs::set_permissions(&stand_in, fs::Permissions::from_mode(0o755))?;

    let started_file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&started_fifo)?;
    let mut release_file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&release_fifo)?;
    let (started_tx, started_rx) = mpsc::channel();
    thread::spawn(move || {
        let mut line = String::new();
        if BufReader::new(started_file).read_line(&mut line).is_ok() {
            let _ = started_tx.send(line);
        }
    });

    let (mut pipe_read, mut pipe_write) = create_pipe()?;
    let child_stdout = pipe_write.try_clone()?;

    let mut guard = {
        let mut command = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"));
        command
            .args([subcommand, "--jobs", "1", "--cells"])
            .arg(&cells)
            .arg("--out")
            .arg(&out)
            .arg("--gateway-bin")
            .arg(&stand_in)
            .arg("--mock-worker-bin")
            .arg(&stand_in)
            .stdout(Stdio::from(child_stdout))
            .stderr(Stdio::piped());
        ChildGuard::new(spawn_harness(&mut command)?)?
    };
    let mut harness_stderr = guard.harness.stderr.take().context("missing stderr")?;

    // Drain the banner line so the harness is inside the signal-installed run.
    let banner =
        read_line_with_timeout(&mut pipe_read, guard.harness.id(), Duration::from_secs(15))?;
    ensure!(
        banner.contains("the run folder:"),
        "unexpected banner: {banner:?}"
    );

    let worker_pid: i32 = started_rx
        .recv_timeout(Duration::from_secs(15))
        .context("stand-in worker never started")?
        .trim()
        .parse()?;
    guard.pids.push(worker_pid);

    // Fill stdout completely while keeping blocking mode, then release the stand-in
    // so bed teardown finishes and reporting blocks on the undrained pipe.
    fill_pipe_preserving_blocking(&mut pipe_write)?;
    drop(pipe_write);
    writeln!(release_file, "go")?;
    release_file.flush()?;

    let pid_file = match mutant {
        Some(name) => out.join("signal/blocked").join(name).join("worker-a.pid"),
        None => out.join("signal/blocked/worker-a.pid"),
    };
    let teardown_deadline = Instant::now() + Duration::from_secs(10);
    while guard.owns_alive(worker_pid) || pid_file.exists() {
        ensure!(
            Instant::now() < teardown_deadline,
            "bed did not finish tearing down before reporting"
        );
        thread::sleep(Duration::from_millis(20));
    }
    thread::sleep(Duration::from_millis(100));
    ensure!(
        !has_exited(guard.harness.id())?,
        "harness exited instead of blocking on the full stdout pipe"
    );

    send_signal(guard.pgid, signal)?;
    if let Err(error) = guard.wait_until_exited(Duration::from_secs(5)) {
        let _ = guard.kill_group_and_reap();
        let mut stderr = String::new();
        let _ = harness_stderr.read_to_string(&mut stderr);
        bail!("{error} (stderr: {stderr:?})");
    }
    let status = guard.reap_clean()?;
    drop(pipe_read);
    let mut stderr = String::new();
    harness_stderr.read_to_string(&mut stderr)?;
    ensure!(
        status.code() == Some(expected_code),
        "unexpected exit status interrupting blocked {subcommand} report: {status} (stderr: {stderr:?})"
    );
    ensure!(
        !stderr.contains("interrupted by"),
        "signal stopped the suite before reporting started (stderr: {stderr:?})"
    );
    Ok(())
}

#[test]
fn sigint_interrupts_blocked_run_report() -> Result<()> {
    assert_signal_interrupts_blocked_report("run", None, libc::SIGINT, 130)
}

#[test]
fn sigterm_interrupts_blocked_run_report() -> Result<()> {
    assert_signal_interrupts_blocked_report("run", None, libc::SIGTERM, 143)
}

#[test]
fn sigint_interrupts_blocked_mutant_report() -> Result<()> {
    assert_signal_interrupts_blocked_report("mutants", Some("break-v"), libc::SIGINT, 130)
}

#[test]
fn sigterm_interrupts_blocked_mutant_report() -> Result<()> {
    assert_signal_interrupts_blocked_report("mutants", Some("break-v"), libc::SIGTERM, 143)
}

fn assert_single_signal_exits_with_full_stdout(
    subcommand: &str,
    mutant: Option<&str>,
    signal: i32,
    signal_name: &str,
    expected_code: i32,
) -> Result<()> {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = tempfile::tempdir()?;
    let cells = root.path().join("cells");
    let cell = cells.join("signal/blocked-stop");
    fs::create_dir_all(&cell)?;
    let mutant_block = mutant.map_or_else(String::new, |name| {
        format!(
            "mutants:\n\
             \x20 - name: {name}\n\
             \x20   spec:\n\
             \x20     apiVersion: v2\n"
        )
    });
    fs::write(
        cell.join("cell.yaml"),
        format!(
            "shows: Stop cleanly when stdout is full.\n\
             workers:\n\
             \x20 - name: a\n\
             script:\n\
             \x20 - send: {{ as: probe }}\n\
             expect:\n\
             \x20 - answers: {{ of: probe, status: 200 }}\n\
             {mutant_block}"
        ),
    )?;
    fs::write(cell.join("spec.yaml"), "apiVersion: smg.policy/v1\n")?;

    let out = root.path().join("out");
    let started_fifo = root.path().join("started");
    ensure!(Command::new("mkfifo")
        .arg(&started_fifo)
        .status()?
        .success());

    let stand_in = root.path().join("stand-in");
    fs::write(
        &stand_in,
        format!(
            "#!/bin/sh\necho \"$$\" >> '{}'\nexec sleep 60\n",
            started_fifo.display()
        ),
    )?;
    fs::set_permissions(&stand_in, fs::Permissions::from_mode(0o755))?;

    let started_file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&started_fifo)?;
    let (started_tx, started_rx) = mpsc::channel();
    thread::spawn(move || {
        let mut line = String::new();
        if BufReader::new(started_file).read_line(&mut line).is_ok() {
            let _ = started_tx.send(line);
        }
    });

    let (mut pipe_read, mut pipe_write) = create_pipe()?;
    let child_stdout = pipe_write.try_clone()?;

    let mut guard = {
        let mut command = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"));
        command
            .args([subcommand, "--jobs", "1", "--cells"])
            .arg(&cells)
            .arg("--out")
            .arg(&out)
            .arg("--gateway-bin")
            .arg(&stand_in)
            .arg("--mock-worker-bin")
            .arg(&stand_in)
            .stdout(Stdio::from(child_stdout))
            .stderr(Stdio::piped());
        ChildGuard::new(spawn_harness(&mut command)?)?
    };
    let mut harness_stderr = guard.harness.stderr.take().context("missing stderr")?;

    let banner =
        read_line_with_timeout(&mut pipe_read, guard.harness.id(), Duration::from_secs(15))?;
    ensure!(
        banner.contains("the run folder:"),
        "unexpected banner: {banner:?}"
    );

    let worker_pid: i32 = started_rx
        .recv_timeout(Duration::from_secs(15))
        .context("stand-in worker never started")?
        .trim()
        .parse()?;
    guard.pids.push(worker_pid);

    let pid_file = match mutant {
        Some(name) => out
            .join("signal/blocked-stop")
            .join(name)
            .join("worker-a.pid"),
        None => out.join("signal/blocked-stop/worker-a.pid"),
    };
    let pid_deadline = Instant::now() + Duration::from_secs(15);
    while !pid_file.is_file() {
        ensure!(
            Instant::now() < pid_deadline,
            "pid file {} was never written",
            pid_file.display()
        );
        thread::sleep(Duration::from_millis(20));
    }
    ensure!(read_pid_file(&pid_file)? == worker_pid);
    ensure!(
        guard.owns_alive(worker_pid),
        "stand-in worker {worker_pid} died before the signal"
    );

    fill_pipe_preserving_blocking(&mut pipe_write)?;
    drop(pipe_write);

    send_signal(guard.pgid, signal)?;
    if let Err(error) = guard.wait_until_exited(Duration::from_secs(5)) {
        let _ = guard.kill_group_and_reap();
        let mut stderr = String::new();
        let _ = harness_stderr.read_to_string(&mut stderr);
        bail!("{error} (stderr: {stderr:?})");
    }
    ensure!(
        !guard.owns_alive(worker_pid),
        "{signal_name} left stand-in worker {worker_pid} running"
    );
    ensure!(
        !pid_file.exists(),
        "pid file {} remained after clean stop",
        pid_file.display()
    );

    let status = guard.reap_clean()?;
    drop(pipe_read);
    let mut stderr = String::new();
    harness_stderr.read_to_string(&mut stderr)?;
    ensure!(
        status.code() == Some(expected_code),
        "unexpected exit status for stopped {subcommand} with full stdout: {status} (stderr: {stderr:?})"
    );
    ensure!(
        stderr.contains(&format!("interrupted by {signal_name}")),
        "stderr did not name {signal_name}: {stderr:?}"
    );
    ensure!(out.is_dir(), "run folder was not kept: {}", out.display());
    Ok(())
}

#[test]
fn sigint_with_full_stdout_exits_after_grace_for_run() -> Result<()> {
    assert_single_signal_exits_with_full_stdout("run", None, libc::SIGINT, "SIGINT", 130)
}

#[test]
fn sigterm_with_full_stdout_exits_after_grace_for_run() -> Result<()> {
    assert_single_signal_exits_with_full_stdout("run", None, libc::SIGTERM, "SIGTERM", 143)
}

#[test]
fn sigint_with_full_stdout_exits_after_grace_for_mutants() -> Result<()> {
    assert_single_signal_exits_with_full_stdout(
        "mutants",
        Some("break-v"),
        libc::SIGINT,
        "SIGINT",
        130,
    )
}

#[test]
fn sigterm_with_full_stdout_exits_after_grace_for_mutants() -> Result<()> {
    assert_single_signal_exits_with_full_stdout(
        "mutants",
        Some("break-v"),
        libc::SIGTERM,
        "SIGTERM",
        143,
    )
}

#[test]
fn run_fails_when_stdout_is_full() -> Result<()> {
    let dev_full = Path::new("/dev/full");
    if !dev_full.exists() {
        return Ok(());
    }
    let root = tempfile::tempdir()?;
    let cells = write_cells(root.path(), &["plans/full"], None)?;
    let out = root.path().join("out");
    let stand_in = root.path().join("stand-in");
    fs::write(&stand_in, "#!/bin/sh\nexit 0\n")?;
    fs::set_permissions(&stand_in, fs::Permissions::from_mode(0o755))?;
    let stdout = fs::OpenOptions::new().write(true).open(dev_full)?;
    let output = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"))
        .args(["run", "--cells"])
        .arg(&cells)
        .arg("--out")
        .arg(&out)
        .arg("--gateway-bin")
        .arg(&stand_in)
        .arg("--mock-worker-bin")
        .arg(&stand_in)
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::piped())
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure!(
        output.status.code() == Some(2),
        "expected exit 2 writing run output to /dev/full, got {} (stderr: {stderr:?})",
        output.status
    );
    ensure!(
        !stderr.trim().is_empty(),
        "expected write error on stderr when stdout is /dev/full"
    );
    Ok(())
}

#[test]
fn documents_report_write_error_names_kept_folder() -> Result<()> {
    let dev_full = Path::new("/dev/full");
    if !dev_full.exists() {
        return Ok(());
    }
    let root = tempfile::tempdir()?;
    let out = root.path().join("out");
    let stand_in = root.path().join("stand-in");
    fs::write(
        &stand_in,
        "#!/bin/sh\necho 'profiles.main.filters: unknown field `filters`' >&2\nexit 1\n",
    )?;
    fs::set_permissions(&stand_in, fs::Permissions::from_mode(0o755))?;
    let stdout = fs::OpenOptions::new().write(true).open(dev_full)?;
    let output = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"))
        .args(["documents", "--out"])
        .arg(&out)
        .arg("--gateway-bin")
        .arg(&stand_in)
        .arg("syntax/unknown-key")
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::piped())
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure!(
        output.status.code() == Some(2),
        "expected exit 2 writing documents report to /dev/full, got {} (stderr: {stderr:?})",
        output.status
    );
    ensure!(
        stderr.contains("the run folder is kept:") && stderr.contains(&out.display().to_string()),
        "stderr did not name retained documents run folder:\n{stderr}"
    );
    Ok(())
}

#[test]
fn sigint_mid_mutant_ends_every_child() -> Result<()> {
    assert_signal_ends_every_child_for(
        "mutants",
        &["signal/mid-mutant"],
        Some("break-v"),
        libc::SIGINT,
        "SIGINT",
        130,
    )
}

#[test]
fn sigterm_mid_mutant_ends_every_child() -> Result<()> {
    assert_signal_ends_every_child_for(
        "mutants",
        &["signal/mid-mutant"],
        Some("break-v"),
        libc::SIGTERM,
        "SIGTERM",
        143,
    )
}

#[test]
fn mutants_empty_plan_fails_when_stdout_is_full() -> Result<()> {
    let dev_full = Path::new("/dev/full");
    if !dev_full.exists() {
        return Ok(());
    }
    let root = tempfile::tempdir()?;
    let cells = write_cells(root.path(), &["plans/unmutated"], None)?;
    let stdout = fs::OpenOptions::new().write(true).open(dev_full)?;
    let output = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"))
        .args(["mutants", "--cells"])
        .arg(&cells)
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::piped())
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure!(
        output.status.code() == Some(2),
        "expected exit 2 writing empty mutant report to /dev/full, got {} (stderr: {stderr:?})",
        output.status
    );
    ensure!(
        stderr.contains("writing report"),
        "expected report write error on stderr when stdout is /dev/full, got {stderr:?}"
    );
    Ok(())
}

#[test]
fn mutants_fails_when_stdout_is_full() -> Result<()> {
    let dev_full = Path::new("/dev/full");
    if !dev_full.exists() {
        return Ok(());
    }
    let root = tempfile::tempdir()?;
    let cells = write_cells(root.path(), &["plans/full"], Some("break-v"))?;
    let out = root.path().join("out");
    let stand_in = root.path().join("stand-in");
    fs::write(&stand_in, "#!/bin/sh\nexit 0\n")?;
    fs::set_permissions(&stand_in, fs::Permissions::from_mode(0o755))?;
    let stdout = fs::OpenOptions::new().write(true).open(dev_full)?;
    let output = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"))
        .args(["mutants", "--cells"])
        .arg(&cells)
        .arg("--out")
        .arg(&out)
        .arg("--gateway-bin")
        .arg(&stand_in)
        .arg("--mock-worker-bin")
        .arg(&stand_in)
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::piped())
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure!(
        output.status.code() == Some(2),
        "expected exit 2 writing mutant output to /dev/full, got {} (stderr: {stderr:?})",
        output.status
    );
    ensure!(
        stderr.contains("writing run banner"),
        "expected banner write error on stderr when stdout is /dev/full, got {stderr:?}"
    );
    Ok(())
}

#[test]
fn mutants_banner_ignores_broken_pipe() -> Result<()> {
    let root = tempfile::tempdir()?;
    let cells = write_cells(root.path(), &["plans/closed"], Some("break-v"))?;
    let out = root.path().join("out");
    let stand_in = root.path().join("stand-in");
    fs::write(&stand_in, "#!/bin/sh\nexit 1\n")?;
    fs::set_permissions(&stand_in, fs::Permissions::from_mode(0o755))?;
    let (pipe_read, pipe_write) = create_pipe()?;
    drop(pipe_read);
    let output = Command::new(env!("CARGO_BIN_EXE_gateway-e2e"))
        .args(["mutants", "--cells"])
        .arg(&cells)
        .arg("--out")
        .arg(&out)
        .arg("--gateway-bin")
        .arg(&stand_in)
        .arg("--mock-worker-bin")
        .arg(&stand_in)
        .stdout(Stdio::from(pipe_write))
        .stderr(Stdio::piped())
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure!(
        output.status.code() == Some(1),
        "expected exit 1 (no panic) with closed stdout pipe, got {} (stderr: {stderr:?})",
        output.status
    );
    ensure!(
        stderr.trim().is_empty(),
        "unexpected stderr on broken pipe: {stderr:?}"
    );
    Ok(())
}

#[test]
fn child_guard_drop_does_not_kill_unrelated_process() -> Result<()> {
    let mut unrelated = Command::new("sleep").arg("60").spawn()?;
    let unrelated_pid = i32::try_from(unrelated.id())?;
    let outcome = (|| -> Result<()> {
        // Clean teardown: reap_clean marks the guard finished so Drop sends no signal.
        let mut clean = ChildGuard::new(spawn_harness(&mut Command::new("true"))?)?;
        clean.pids.push(unrelated_pid);
        clean.wait_until_exited(Duration::from_secs(5))?;
        let _ = clean.reap_clean()?;
        drop(clean);

        // Unclean drop: kills only the harness's process group, never unrelated pids.
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "sleep 60 >/dev/null & echo $!; wait"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut unclean = ChildGuard::new(spawn_harness(&mut cmd)?)?;
        let stdout = unclean.harness.stdout.take().context("missing stdout")?;
        let mut stderr = unclean.harness.stderr.take().context("missing stderr")?;
        let mut line = String::new();
        BufReader::new(stdout).read_line(&mut line)?;
        let child_pid: i32 = line.trim().parse()?;
        ensure!(unclean.owns_alive(child_pid));
        ensure!(!unclean.owns_alive(unrelated_pid));
        unclean.pids.push(unrelated_pid);
        drop(unclean);

        let (eof_tx, eof_rx) = mpsc::channel();
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr.read_to_end(&mut buf);
            let _ = eof_tx.send(());
        });
        eof_rx
            .recv_timeout(Duration::from_secs(5))
            .context("harness child process group did not exit on drop")?;

        thread::sleep(Duration::from_millis(50));
        let exited = unrelated.try_wait()?;
        ensure!(
            exited.is_none(),
            "ChildGuard::drop killed unrelated process {unrelated_pid}: {exited:?}"
        );
        Ok(())
    })();
    let _ = unrelated.kill();
    let _ = unrelated.wait();
    outcome
}
