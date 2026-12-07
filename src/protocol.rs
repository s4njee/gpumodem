use anyhow::{bail, ensure, Context, Result};
use clap::ValueEnum;
use std::io::{Read, Write};

pub const HEADER_SIZE: usize = 24;
pub const FRAME_SIZE: usize = 20;
pub const HASH_SIZE: usize = 32;
pub const MAX_CHUNK: usize = 32 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"GPMODEM1";
const MAX_STATUS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Mode {
    Gpu,
    Tcp,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Tcp => "tcp",
        }
    }

    fn byte(self) -> u8 {
        match self {
            Self::Gpu => 1,
            Self::Tcp => 2,
        }
    }

    pub fn wire_size(self, raw: usize) -> usize {
        match self {
            Self::Gpu => groups(raw) * 16,
            Self::Tcp => raw,
        }
    }
}

pub fn groups(raw: usize) -> usize {
    raw.div_ceil(12)
}

pub fn check_chunk(bytes: usize) -> Result<()> {
    ensure!(
        (1..=MAX_CHUNK).contains(&bytes),
        "chunk size must be between 1 and {MAX_CHUNK} bytes"
    );
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub mode: Mode,
    pub chunk: usize,
    pub total: u64,
}

impl Header {
    pub fn send(self, writer: &mut impl Write) -> Result<()> {
        check_chunk(self.chunk)?;
        let mut b = [0u8; HEADER_SIZE];
        b[..8].copy_from_slice(MAGIC);
        b[8] = self.mode.byte();
        b[12..16].copy_from_slice(&(self.chunk as u32).to_be_bytes());
        b[16..24].copy_from_slice(&self.total.to_be_bytes());
        writer.write_all(&b).context("send transfer header")
    }

    pub fn read(reader: &mut impl Read) -> Result<Self> {
        let mut b = [0u8; HEADER_SIZE];
        reader.read_exact(&mut b).context("read transfer header")?;
        ensure!(&b[..8] == MAGIC, "unrecognized protocol magic or version");
        ensure!(b[9..12] == [0, 0, 0], "unsupported transfer flags");
        let mode = match b[8] {
            1 => Mode::Gpu,
            2 => Mode::Tcp,
            x => bail!("unsupported transfer mode {x}"),
        };
        let chunk = u32::from_be_bytes(b[12..16].try_into().unwrap()) as usize;
        check_chunk(chunk)?;
        Ok(Self {
            mode,
            chunk,
            total: u64::from_be_bytes(b[16..24].try_into().unwrap()),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    pub seq: u64,
    pub raw: usize,
    pub wire: usize,
    pub crc: u32,
}

impl Frame {
    pub fn send(self, writer: &mut impl Write) -> Result<()> {
        let mut b = [0u8; FRAME_SIZE];
        b[..8].copy_from_slice(&self.seq.to_be_bytes());
        b[8..12].copy_from_slice(&(self.raw as u32).to_be_bytes());
        b[12..16].copy_from_slice(&(self.wire as u32).to_be_bytes());
        b[16..20].copy_from_slice(&self.crc.to_be_bytes());
        writer.write_all(&b).context("send frame header")
    }

    pub fn read(reader: &mut impl Read) -> Result<Self> {
        let mut b = [0u8; FRAME_SIZE];
        reader.read_exact(&mut b).context("read frame header")?;
        Ok(Self {
            seq: u64::from_be_bytes(b[..8].try_into().unwrap()),
            raw: u32::from_be_bytes(b[8..12].try_into().unwrap()) as usize,
            wire: u32::from_be_bytes(b[12..16].try_into().unwrap()) as usize,
            crc: u32::from_be_bytes(b[16..20].try_into().unwrap()),
        })
    }

    pub fn validate(self, expected_seq: u64, expected_raw: usize, mode: Mode) -> Result<()> {
        ensure!(
            self.seq == expected_seq,
            "frame sequence mismatch: got {}, expected {expected_seq}",
            self.seq
        );
        ensure!(
            self.raw == expected_raw && self.raw > 0,
            "frame {} has invalid original length {} (expected {expected_raw})",
            self.seq,
            self.raw
        );
        ensure!(
            self.wire == mode.wire_size(expected_raw),
            "frame {} has invalid wire length {} (expected {})",
            self.seq,
            self.wire,
            mode.wire_size(expected_raw)
        );
        Ok(())
    }

    pub fn check_crc(self, bytes: &[u8]) -> Result<()> {
        ensure!(
            crc32fast::hash(bytes) == self.crc,
            "frame {} CRC32 mismatch after decoding",
            self.seq
        );
        Ok(())
    }
}

pub fn send_status(writer: &mut impl Write, ok: bool, message: &[u8]) -> Result<()> {
    let msg = &message[..message.len().min(MAX_STATUS)];
    let mut prefix = [0u8; 3];
    prefix[0] = if ok { 0 } else { 1 };
    prefix[1..].copy_from_slice(&(msg.len() as u16).to_be_bytes());
    writer.write_all(&prefix).context("send status header")?;
    writer.write_all(msg).context("send status body")?;
    Ok(())
}

pub fn read_status(reader: &mut impl Read) -> Result<Vec<u8>> {
    let mut prefix = [0u8; 3];
    reader
        .read_exact(&mut prefix)
        .context("read receiver status")?;
    ensure!(prefix[0] <= 1, "invalid receiver status");
    let n = u16::from_be_bytes(prefix[1..].try_into().unwrap()) as usize;
    ensure!(n <= MAX_STATUS, "receiver status exceeds protocol limit");
    let mut msg = vec![0; n];
    reader
        .read_exact(&mut msg)
        .context("read receiver status body")?;
    if prefix[0] == 1 {
        bail!(
            "receiver rejected transfer: {}",
            String::from_utf8_lossy(&msg)
        );
    }
    Ok(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip_and_limits() {
        let h = Header {
            mode: Mode::Gpu,
            chunk: 21,
            total: u64::MAX,
        };
        let mut b = Vec::new();
        h.send(&mut b).unwrap();
        assert_eq!(Header::read(&mut &b[..]).unwrap(), h);
        assert!(Header::read(&mut &b[..11]).is_err());
        b[9] = 1;
        assert!(Header::read(&mut &b[..]).is_err());
        b[9] = 0;
        b[12..16].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(Header::read(&mut &b[..]).is_err());
    }

    #[test]
    fn frame_bounds_and_crc() {
        let data = b"non-multiple-of-twelve";
        let f = Frame {
            seq: 35,
            raw: data.len(),
            wire: 32,
            crc: crc32fast::hash(data),
        };
        let mut b = Vec::new();
        f.send(&mut b).unwrap();
        assert_eq!(Frame::read(&mut &b[..]).unwrap(), f);
        assert!(f.validate(35, data.len(), Mode::Gpu).is_ok());
        assert!(f.validate(34, data.len(), Mode::Gpu).is_err());
        assert!(f.validate(35, data.len(), Mode::Tcp).is_err());
        assert!(f.validate(35, 0, Mode::Gpu).is_err());
        assert!(f.check_crc(data).is_ok());
        assert!(f.check_crc(b"wrong bytes").is_err());
    }

    #[test]
    fn gpu_padding_and_status() {
        for (n, expected) in [
            (0, 0),
            (1, 16),
            (3, 16),
            (12, 16),
            (13, 32),
            (24, 32),
            (25, 48),
        ] {
            assert_eq!(Mode::Gpu.wire_size(n), expected);
            assert_eq!(Mode::Tcp.wire_size(n), n);
        }
        let mut b = Vec::new();
        send_status(&mut b, true, b"done").unwrap();
        assert_eq!(read_status(&mut &b[..]).unwrap(), b"done");
        b.clear();
        send_status(&mut b, false, b"bad CRC").unwrap();
        assert!(read_status(&mut &b[..])
            .unwrap_err()
            .to_string()
            .contains("bad CRC"));
    }
}
