mod gpu;
mod protocol;

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand};
use gpu::Gpu;
use protocol::{
    check_chunk, read_status, send_status, Frame, Header, Mode, FRAME_SIZE, HASH_SIZE, HEADER_SIZE,
};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(
    version,
    about,
    long_about = "Batch file bytes into RGBA-like GPU pixels and carry them over TCP. For trusted LAN links only."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Accept one connection and publish one verified file.
    Receive {
        #[arg(long, default_value = "127.0.0.1:7800")]
        listen: SocketAddr,
        #[arg(long, value_enum, default_value_t = Mode::Gpu)]
        mode: Mode,
        #[arg(long)]
        output: PathBuf,
        /// Case-insensitive GPU name substring (GPU mode only).
        #[arg(long)]
        gpu_match: Option<String>,
    },
    /// Send a regular file and wait for the receiver's verified SHA-256.
    Send {
        #[arg(long)]
        to: SocketAddr,
        #[arg(long, value_enum, default_value_t = Mode::Gpu)]
        mode: Mode,
        #[arg(long)]
        input: PathBuf,
        /// Original payload per frame in MiB, from 1 to 32.
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=32))]
        chunk_mib: u32,
        #[arg(long)]
        gpu_match: Option<String>,
        /// Diagnostic only. Damage the first encoded pixel; receiver must reject.
        #[arg(long)]
        corrupt_first_pixel: bool,
    },
    /// Compare the real GPU to a CPU oracle and test parity fault detection.
    SelfTest {
        #[arg(long)]
        gpu_match: Option<String>,
    },
}

#[derive(Default)]
struct Stats {
    file_io: Duration,
    gpu: Duration,
    integrity: Duration,
    socket: Duration,
    sync: Duration,
    logical: u64,
    wire: u128,
    frames: u64,
}

impl Stats {
    fn record(&mut self, original: usize, wire: usize) {
        self.logical += original as u64;
        self.wire += wire as u128;
        self.frames += 1;
    }

    fn report(&self, role: &str, mode: Mode, elapsed: Duration, digest: &[u8], path: &Path) {
        let seconds = elapsed.as_secs_f64().max(f64::MIN_POSITIVE);
        let rate = |n: f64| n / seconds / 1_000_000.0;
        let expansion = if self.logical == 0 {
            0.0
        } else {
            100.0 * (self.wire as f64 / self.logical as f64 - 1.0)
        };
        let app_bytes = self.wire
            + u128::from(self.frames) * FRAME_SIZE as u128
            + (HEADER_SIZE + HASH_SIZE) as u128;
        println!(
            "RESULT role={role} mode={} original_bytes={} pixel_or_tcp_payload_bytes={} application_forward_bytes={app_bytes} frames={} elapsed_s={seconds:.6} file_MB_s={:.2} wire_payload_MB_s={:.2} payload_growth_pct={expansion:.2}",
            mode.name(), self.logical, self.wire, self.frames, rate(self.logical as f64), rate(self.wire as f64),
        );
        println!(
            "STAGES role={role} gpu_upload_dispatch_readback_s={:.6} file_io_s={:.6} crc_sha_s={:.6} socket_io_s={:.6} publish_sync_s={:.6}",
            self.gpu.as_secs_f64(), self.file_io.as_secs_f64(), self.integrity.as_secs_f64(),
            self.socket.as_secs_f64(), self.sync.as_secs_f64(),
        );
        println!("SHA256 {}  {}", hex(digest), path.display());
    }
}

fn hex(bytes: &[u8]) -> String {
    let hex_chars = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(hex_chars[(b >> 4) as usize] as char);
        out.push(hex_chars[(b & 15) as usize] as char);
    }
    out
}

fn maybe_gpu(mode: Mode, chunk: usize, name: Option<&str>) -> Result<Option<Gpu>> {
    if mode == Mode::Tcp {
        ensure!(name.is_none(), "--gpu-match cannot be used in TCP mode");
        return Ok(None);
    }
    let gpu = Gpu::new(chunk, name)?;
    let adapter = gpu.adapter();
    eprintln!(
        "GPU: {} ({:?}, {:?})",
        adapter.name, adapter.backend, adapter.device_type
    );
    Ok(Some(gpu))
}

fn tune(socket: &TcpStream) -> Result<()> {
    socket.set_nodelay(true)?;
    socket.set_read_timeout(Some(Duration::from_secs(120)))?;
    socket.set_write_timeout(Some(Duration::from_secs(120)))?;
    Ok(())
}

fn send(
    to: SocketAddr,
    path: &Path,
    mode: Mode,
    chunk: usize,
    name: Option<&str>,
    corrupt: bool,
) -> Result<()> {
    check_chunk(chunk)?;
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let initial = file.metadata().context("stat initial input")?;
    ensure!(initial.is_file(), "--input must be a regular file");
    let total = initial.len();
    ensure!(
        !corrupt || (mode == Mode::Gpu && total > 0),
        "--corrupt-first-pixel needs a nonempty GPU transfer"
    );
    let mut gpu = maybe_gpu(mode, chunk, name)?;
    let mut socket = TcpStream::connect_timeout(&to, Duration::from_secs(10))
        .with_context(|| format!("connect to {to}"))?;
    tune(&socket)?;

    Header { mode, chunk, total }.send(&mut socket)?;
    ensure!(
        read_status(&mut socket)?.is_empty(),
        "unexpected handshake payload"
    );
    let started = Instant::now();
    let mut stats = Stats::default();
    let mut digest = Sha256::new();
    let mut raw = vec![0; chunk];
    let mut pixels = Vec::new();
    let mut remaining = total;
    while remaining > 0 {
        let n = remaining.min(chunk as u64) as usize;
        let r = &mut raw[..n];
        let t = Instant::now();
        file.read_exact(r)
            .with_context(|| format!("read source frame {}", stats.frames))?;
        stats.file_io += t.elapsed();

        let t = Instant::now();
        digest.update(&*r);
        let crc = crc32fast::hash(r);
        stats.integrity += t.elapsed();

        let body = if let Some(gpu) = gpu.as_mut() {
            let t = Instant::now();
            gpu.pack(r, &mut pixels)
                .with_context(|| format!("GPU pack frame {}", stats.frames))?;
            stats.gpu += t.elapsed();
            if corrupt && stats.frames == 0 {
                pixels[0] ^= 1;
            }
            &pixels[..]
        } else {
            &*r
        };
        let t = Instant::now();
        Frame {
            seq: stats.frames,
            raw: n,
            wire: body.len(),
            crc,
        }
        .send(&mut socket)?;
        socket
            .write_all(body)
            .with_context(|| format!("send body of frame {}", stats.frames))?;
        stats.socket += t.elapsed();
        stats.record(n, body.len());
        remaining -= n as u64;
    }
    let after = file.metadata().context("stat input after transfer")?;
    ensure!(
        after.len() == total && initial.modified().ok() == after.modified().ok(),
        "input changed during transfer; receiver will discard it"
    );
    let hash = digest.finalize();
    let t = Instant::now();
    socket.write_all(&hash).context("send final SHA-256")?;
    socket
        .shutdown(Shutdown::Write)
        .context("close sender write half")?;
    let ack = read_status(&mut socket).context("wait for receiver verification")?;
    ensure!(
        ack == hash.as_slice(),
        "receiver acknowledgement SHA-256 mismatch"
    );
    stats.socket += t.elapsed();
    stats.report("sender", mode, started.elapsed(), &hash, path);
    Ok(())
}

struct Output {
    file: File,
    staging: PathBuf,
}

impl Output {
    fn new(target: &Path) -> Result<Self> {
        ensure!(target.file_name().is_some(), "--output must name a file");
        match fs::symlink_metadata(target) {
            Ok(_) => bail!("destination already exists: {}", target.display()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| format!("check destination {}", target.display()))
            }
        }
        let parent = target
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let staging = parent.join(format!(".gpumodem-{}-{stamp}.part", std::process::id()));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)
            .with_context(|| {
                format!(
                    "create staging file {} (parent must already exist)",
                    staging.display()
                )
            })?;
        Ok(Self { file, staging })
    }

    fn publish(&self, target: &Path) -> Result<()> {
        self.file.sync_all().context("sync verified output")?;
        fs::hard_link(&self.staging, target).with_context(|| {
            format!(
                "publish {} without overwriting (requires hard links in that directory)",
                target.display()
            )
        })
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.staging);
    }
}

fn receive_connection(
    socket: &mut TcpStream,
    path: &Path,
    mode: Mode,
    name: Option<&str>,
) -> Result<()> {
    let header = Header::read(socket)?;
    ensure!(
        header.mode == mode,
        "mode mismatch: sender used {}, receiver expects {}",
        header.mode.name(),
        mode.name()
    );
    let mut output = Output::new(path)?;
    let mut gpu = maybe_gpu(mode, header.chunk, name)?;
    let mut pixels = Vec::new();
    let mut raw = Vec::new();
    let mut digest = Sha256::new();
    send_status(socket, true, b"")?;
    let started = Instant::now();
    let mut stats = Stats::default();
    let mut remaining = header.total;
    while remaining > 0 {
        let expected = remaining.min(header.chunk as u64) as usize;
        let t = Instant::now();
        let frame = Frame::read(socket)?;
        frame.validate(stats.frames, expected, mode)?;
        // Untrusted lengths are compared against the bounded negotiated length before allocation.
        pixels.resize(frame.wire, 0);
        socket
            .read_exact(&mut pixels)
            .with_context(|| format!("read body of frame {}", stats.frames))?;
        stats.socket += t.elapsed();

        let recovered = if let Some(gpu) = gpu.as_mut() {
            let t = Instant::now();
            gpu.unpack(&pixels, expected, &mut raw)
                .with_context(|| format!("GPU unpack frame {}", stats.frames))?;
            stats.gpu += t.elapsed();
            &raw[..]
        } else {
            &pixels[..]
        };
        let t = Instant::now();
        frame.check_crc(recovered)?;
        digest.update(recovered);
        stats.integrity += t.elapsed();

        let t = Instant::now();
        output
            .file
            .write_all(recovered)
            .context("write verified frame to staging")?;
        stats.file_io += t.elapsed();
        stats.record(expected, frame.wire);
        remaining -= expected as u64;
    }
    let t = Instant::now();
    let mut peer_hash = [0u8; HASH_SIZE];
    socket
        .read_exact(&mut peer_hash)
        .context("read sender SHA-256")?;
    let mut extra = [0u8; 1];
    ensure!(
        socket.read(&mut extra).context("wait for sender EOF")? == 0,
        "unexpected data after final SHA-256"
    );
    stats.socket += t.elapsed();

    let hash = digest.finalize();
    ensure!(
        hash.as_slice() == peer_hash,
        "file SHA-256 mismatch: sender {}, received {}",
        hex(&peer_hash),
        hex(&hash)
    );
    let t = Instant::now();
    output.publish(path)?;
    stats.sync += t.elapsed();
    // Once published, failure to send the acknowledgement is a transport error,
    // not a reason to delete an already verified, complete output file.
    send_status(socket, true, &hash).context("file published but sending verification failed")?;
    stats.report("receiver", mode, started.elapsed(), &hash, path);
    Ok(())
}

fn receive(listen: SocketAddr, path: &Path, mode: Mode, name: Option<&str>) -> Result<()> {
    ensure!(
        mode != Mode::Tcp || name.is_none(),
        "--gpu-match cannot be used in TCP mode"
    );
    let listener = TcpListener::bind(listen).with_context(|| format!("bind {listen}"))?;
    eprintln!(
        "Listening on {} for one {} transfer",
        listener.local_addr()?,
        mode.name()
    );
    let (mut socket, peer) = listener.accept().context("accept TCP connection")?;
    eprintln!("Connected from {peer}");
    tune(&socket)?;
    let result = receive_connection(&mut socket, path, mode, name);
    if let Err(e) = &result {
        let _ = send_status(&mut socket, false, format!("{e:#}").as_bytes());
    }
    result
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Action::Receive {
            listen,
            mode,
            output,
            gpu_match,
        } => receive(listen, &output, mode, gpu_match.as_deref()),
        Action::Send {
            to,
            mode,
            input,
            chunk_mib,
            gpu_match,
            corrupt_first_pixel,
        } => send(
            to,
            &input,
            mode,
            chunk_mib as usize * 1024 * 1024,
            gpu_match.as_deref(),
            corrupt_first_pixel,
        ),
        Action::SelfTest { gpu_match } => gpu::self_test(gpu_match.as_deref()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha_known_answer() {
        assert_eq!(
            hex(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
