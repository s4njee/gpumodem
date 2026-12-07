# GPU Pixel Modem

A Rust prototype that moves a file from a **Linux PC with a Radeon RX 9070 XT** to an **Apple M1 Max MacBook Pro**. Each file byte is encoded into GPU "pixels" and decoded back to the exact original bytes on the other end. The same WGSL compute kernels run through Vulkan (RADV) on Linux and Metal on macOS.

Version 0.1 sends the pixel words over a **direct Ethernet link (TCP)**. The end goal is to drop the network and send the pixels as a real video signal: the Radeon's **HDMI output** goes into a **capture device** on the Mac. Section 8 covers the hardware and engineering needed to get there.

```text
GPU mode : file ─► SHA-256/CRC ─► Radeon pack (Vulkan) ─► TCP ─► Apple GPU unpack (Metal) ─► CRC/SHA-256 ─► publish
TCP mode : file ─► SHA-256/CRC ─────────────────────────► TCP ─────────────────────────────► CRC/SHA-256 ─► publish
Future   : file ─► GPU encode + FEC ─► KMS scan-out ─► HDMI cable ─► capture device ─► GPU decode ─► verify ─► publish
```

Contents

1. [Theory](#1-theory)
2. [What the code does](#2-what-the-code-does)
3. [Hardware required](#3-hardware-required)
4. [Hardware in use right now](#4-hardware-in-use-right-now)
5. [What hardware costs](#5-what-hardware-costs)
6. [Build, connect, transfer, benchmark](#6-build-connect-transfer-benchmark)
7. [Measured results so far](#7-measured-results-so-far)
8. [Discussion: replacing Ethernet with HDMI out and a capture device](#8-discussion-replacing-ethernet-with-hdmi-out-and-a-capture-device)
9. [Discussion: compressing the data with a codec](#9-discussion-compressing-the-data-with-a-codec)
10. [Sources](#10-sources)

All rates use **decimal units**: 1 MB/s = 10⁶ bytes/s and 1 Gb/s = 10⁹ bits/s. Prices are approximate US retail prices found in early December 2026 and change often. Check them before buying.

---

## 1. Theory

### 1.1 What the "modem" is

A modem turns digital data into a signal that a physical channel can carry, then turns it back again. Here the "signal" is a stream of **pixels**. A pixel is just a few bytes, so if nothing changes those bytes in transit, a pixel can hold arbitrary data. The project tests two things:

1. Can a GPU do the byte ⇄ pixel conversion **bit-exactly** on two different vendors' hardware and APIs (AMD/Vulkan and Apple/Metal) from **one shared shader source**?
2. What does that conversion cost compared with sending the raw bytes?

Question 2 has an obvious answer for Ethernet: the conversion only adds work and bytes. The experiment matters because of where it leads. A display output is a very fast, one-way, pixel-only channel, and the GPU is the only device that can drive it. On a video link, the GPU is the transmitter itself, not an optional helper.

### 1.2 Pixel format used in v0.1

Every 12 file bytes become four 32-bit RGBA8 words:

```text
file bytes : b0  b1  b2 | b3  b4  b5 | b6  b7  b8 | b9  b10 b11
pixel 0    : R=b0  G=b1  B=b2  A=b0^b1^b2
pixel 1    : R=b3  G=b4  B=b5  A=b3^b4^b5
pixel 2    : R=b6  G=b7  B=b8  A=b6^b7^b8
pixel 3    : R=b9  G=b10 B=b11 A=b9^b10^b11
```

* **Little-endian, R in the least significant byte.** One shader invocation owns one 12-byte / 4-pixel group. Each invocation reads three `u32`s and writes four, or the reverse, so no two invocations write the same word and no atomics are needed. The only exception is a single error counter.
* **A = XOR parity** of R, G and B. Flipping any single bit in a pixel breaks its parity. The receiver's GPU counts bad pixels with one atomic and rejects the chunk if the count is not zero. Parity is a cheap first check, not security. Two errors in the same bit position of one pixel cancel out, which is why every frame also carries a CRC32 and the whole file a SHA-256.
* **Size cost:** 4 bytes on the wire for every 3 bytes of data is a **+33.3 %** expansion. The last group is zero-padded, and the receiver drops the padding using the declared length. GPU mode can therefore reach at most **75 %** of the link's payload rate.
* The words are carried in **storage buffers**, never in textures or framebuffers. That means no gamma, sRGB conversion, colour management, scaling, chroma subsampling or video codec ever touches them. Section 8 is mostly about what happens once that guarantee is gone.

### 1.3 Integrity layers

| Layer | Checked by | Catches |
|---|---|---|
| Per-pixel XOR parity | Receiver GPU (`unpack`) | Corrupted pixel channels, such as a bad colour conversion or bit flips |
| Per-frame CRC32 of original bytes | Receiver CPU | Errors in decoded data, padding mistakes, logic bugs |
| Frame sequence + length checks | Receiver CPU, **before** allocating memory | Reordering, truncation, oversized or malicious lengths |
| Whole-file SHA-256, compared both ways | Both peers | Anything else; this is what decides whether the file is published |
| Staged write + `fsync` + hard-link publish | Receiver | A partial or failed transfer never appears at the destination path |

### 1.4 Ethernet theory: where the bytes go

The line rate is not the speed a file arrives at. Standard 1500-byte frames carry 1448 bytes of TCP payload (with TCP timestamps) in 1538 bytes of wire time, counting preamble, header, FCS and inter-frame gap. That is **94.1 %** efficiency. Jumbo 9000-byte frames reach about 99 %.

| Link | Line rate | Best-case TCP payload | GPU-mode file ceiling (× 0.75) |
|---|---:|---:|---:|
| 1 GbE | 125 MB/s | ~117.6 MB/s | ~88 MB/s |
| 2.5 GbE | 312.5 MB/s | ~294 MB/s | ~220 MB/s |
| 10 GbE | 1250 MB/s | ~1176 MB/s | ~882 MB/s |

Real results will be a little lower because of the USB adapter on the Mac, checksums, disk I/O and the final `fsync`.

### 1.5 GPU cost theory

* **Compute is not the bottleneck.** The kernels are a few shifts and XORs per word, so both GPUs can process tens of GB/s.
* **Data movement is.** On the Radeon, every chunk crosses PCIe twice: upload the file bytes, then read back the pixel words for the socket. On this board the card's host link runs at PCIe 4.0 x16, about 31.5 GB/s per direction in theory. The real per-chunk cost comes from *latency and synchronisation*: map, submit, wait, read back, all done synchronously per chunk.
* **The M1 Max has unified memory** (about 400 GB/s), so "upload" and "readback" are mostly cache maintenance rather than a bus transfer.
* On Ethernet, the GPU's work is pure overhead that sits next to the link time. On HDMI the readback step **disappears**: the encoded frame stays in VRAM and the display engine scans it straight out to the cable (see §8.3).

---

## 2. What the code does

| File | Purpose |
|---|---|
| [src/modem.wgsl](src/modem.wgsl) | `pack` and `unpack` compute entry points (workgroup size 128) plus the parity helper. |
| [src/gpu.rs](src/gpu.rs) | wgpu wrapper. Selects the adapter (prefers a discrete GPU, refuses CPU/software adapters), reuses buffers, runs the self-test against a CPU oracle. |
| [src/protocol.rs](src/protocol.rs) | Versioned header, frame header (sequence, original length, wire length, CRC32), status messages, size limits. |
| [src/main.rs](src/main.rs) | CLI (`send`, `receive`, `self-test`), the transfer loops, per-stage timing, safe publishing. |
| [tests/smoke.py](tests/smoke.py) | Loopback regression suite and optional benchmark. |

Protocol summary:

1. Sender connects and sends a header: magic, version, mode (`gpu`/`tcp`), chunk size, total bytes. The receiver rejects a mode mismatch and replies "ready".
2. Sender streams frames. Each one is read from disk, hashed, CRC'd, packed on the GPU (GPU mode), then written to the socket.
3. Receiver validates each frame header, reads the frame, unpacks it on the GPU, checks parity and CRC, hashes it and appends it to a hidden `.gpumodem-*.part` file in the destination directory.
4. Sender sends its SHA-256 and closes its write half. The receiver compares digests, `fsync`s, and hard-links the staging file to the destination. The hard link fails if the destination already exists, so the receiver never overwrites a file, even if a race creates the destination mid-transfer. The receiver then replies with its digest, which the sender verifies.

The prototype has no authentication, encryption, resume, discovery or parallel streams. Use it only on a private, trusted link.

---

## 3. Hardware required

### 3.1 Minimum for the current Ethernet prototype

| Item | Requirement | Why |
|---|---|---|
| Sender | Any x86-64 Linux machine with a Vulkan 1.1+ **hardware** GPU | wgpu Vulkan backend. Software rasterisers (llvmpipe/lavapipe) are rejected on purpose. |
| Receiver | Apple Silicon Mac, macOS 12+ | wgpu Metal backend. An Intel Mac with Metal would probably work but has not been tested. |
| Network | One NIC per machine plus a Cat5e/Cat6 cable | A direct cable needs no switch. Auto-MDI-X handles crossover. |
| Toolchain | Rust ≥ 1.88 (stable). Xcode Command Line Tools on the Mac. Mesa RADV on Linux | `cargo build --release --locked` |
| Disk | Enough free space on the **receiver's** output filesystem for the file, plus a filesystem that supports hard links (APFS, ext4, XFS, ZFS, btrfs) | Staging and publishing happen in the destination directory |

Any GPU works for correctness, since the kernels are trivial. The RX 9070 XT is simply the GPU this machine has.

### 3.2 Recommended for meaningful 2.5 GbE numbers

* A **2.5GBASE-T** port on the PC (already present: Realtek RTL8125, see §4).
* A **2.5 GbE USB-C adapter** on the Mac, preferably with a Realtek **RTL8156B**, which macOS supports without a driver. Use a USB 3 (5 Gb/s) or faster port.
* A **direct cable** between the two. Any switch in the path must support 2.5 GbE, or the link falls back to 1 GbE (which is happening right now, see §4).
* Source and destination on **SSD/NVMe**, so that disk speed doesn't limit the result.

### 3.3 For the HDMI version

Section 8 explains each item:

* The Radeon's **native HDMI port**. Use the HDMI connector itself, not a DP→HDMI adapter.
* A capture device that delivers **bit-exact 8-bit RGB 4:4:4** to macOS, connects over Thunderbolt, and accepts 1080p60 or 2160p60.
* An HDMI cable rated for the mode: Premium High Speed (18 Gb/s) for 2160p60.
* Optionally a low-speed **back channel**, because HDMI is one-way.

---

## 4. Hardware in use right now

### 4.1 Linux sender (inspected on this machine)

| Component | Detail |
|---|---|
| CPU | AMD Ryzen 9 7950X, 16 cores / 32 threads |
| RAM | 64 GB (61.9 GiB visible to the OS) |
| Motherboard | MSI PRO B650-VC WIFI (MS-7D78), AM5, B650 chipset |
| **GPU (modem)** | **AMD Radeon RX 9070 XT** (Navi 48, RDNA 4, gfx1201), **16 GB** VRAM, PCIe slot at 03:00.0. The GPU runs at 32 GT/s to the card's own PCIe switch, but that switch's upstream port links to the B650 slot at **PCIe 4.0 x16 (16 GT/s)**, so host bandwidth is about 31.5 GB/s per direction. |
| GPU outputs | `card1`: DP-1, DP-2, **DP-3 (monitor connected)**, **HDMI-A-1 (free, disabled)** ← the future modem port |
| iGPU | Radeon 610M (Raphael) in the CPU, `card0`. Motherboard HDMI-A-2 and DP outputs are free. |
| Vulkan | Mesa **26.3.1** RADV, Vulkan 1.4.363. wgpu selects "AMD Radeon RX 9070 XT (RADV GFX1201)". |
| OS / kernel | CachyOS (Arch), Linux 7.3.7-2-cachyos |
| **NIC** | **Realtek RTL8125 2.5GbE** (`enp18s0`, driver `r8169`) on a chipset PCIe 2.0 x1 lane (5 GT/s). That leaves enough headroom for 2.5 Gb/s, but not for 10 Gb/s. |
| NIC link | Connected **directly** to the Mac's 2.5 GbE adapter, it negotiates **2500 Mb/s full duplex**, and iperf3 measures 2.347 Gb/s with zero retransmissions (§7). When it is plugged into the house network instead, the other end only advertises 1000BASE-T and the link drops to 1 Gb/s. |
| Wi-Fi | MediaTek MT7922 (Wi-Fi 6E). Leave it up for Internet access. |
| Storage | SK hynix P31 2 TB NVMe and Solidigm P41 Plus 2 TB NVMe (DRAM-less). 9 × 6 TB HGST SAS/SATA HDDs on two LSI SAS3008 HBAs behind a PLX PEX8724 switch. ASMedia ASM1064 SATA. |
| `/home` filesystem | ZFS, **98 % full (~44 GB free)**. Keep benchmark files small or point `bench/` at a different dataset. |

### 4.2 Mac receiver (not inspected from here)

| Component | Detail (M1 Max MacBook Pro, 2021 14"/16") |
|---|---|
| SoC | Apple M1 Max, 24- or 32-core GPU, unified memory (about 400 GB/s) |
| Ports | 3 × Thunderbolt 4 / USB4 (40 Gb/s), **HDMI 2.0 output only**, SDXC, MagSafe |
| Ethernet | **None built in.** Needs a USB-C/Thunderbolt adapter. |
| HDMI input | **None.** No Mac has video input, so any HDMI design needs an external capture device. |
| Capture dongle attached | MacroSilicon MS2109 USB 2.0 HDMI dongle (`534d:2109`), probed in §8.8 |

### 4.3 Verification status

| What | Status |
|---|---|
| Linux build, unit tests, GPU self-test on the RX 9070 XT (Vulkan) | ✅ Done on this machine |
| Both modes end-to-end over loopback, plus all fault-injection tests | ✅ Done (see §7) |
| `cargo check --target aarch64-apple-darwin` (Metal build compiles) | ✅ Done |
| Native build and Metal unpack on the M1 Max | ✅ Done (two-host run, §7.2) |
| Two-host transfer over a direct 2.5 GbE cable, both modes, SHA-256 match | ✅ Done: 4 verified transfers plus 1 rejected corrupted transfer (§7.2) |
| HDMI channel probe with a $20 MS2109 dongle (iGPU HDMI → Mac) | ✅ Measured (§8.8) |
| Bit-exact RGB HDMI capture / data transfer over HDMI | ❌ Design only (§8) |

---

## 5. What hardware costs

These are approximate US prices from early December 2026, before tax. "Found" means a current retail listing was found while writing this, with the source in §9. "Est." is a ballpark estimate that was not checked against a listing.

### 5.1 Already owned

| Item | Reference cost |
|---|---:|
| Radeon RX 9070 XT | US$599 launch MSRP (est.); any Vulkan GPU would do |
| M1 Max MacBook Pro | Already owned |
| RTL8125 2.5 GbE on the motherboard | $0 (built in) |

### 5.2 Network options (the current transport)

| Option | Parts | Approx. cost | Expected file rate (TCP / GPU mode) |
|---|---|---:|---|
| Existing NIC via a 1 GbE switch/router | Nothing to buy | $0 | ~110 / ~85 MB/s (estimate) |
| **2.5 GbE direct** (the plan) | USB-C 2.5 GbE adapter: UGREEN CM648 **$26** or Plugable USBC-E2500 **$29** (found) + Cat6 cable ~$10 (est.) | **~$36–40** | **232 / 157 MB/s measured** (§7.2); ~290 / ~220 MB/s once the receiver bottleneck is fixed |
| **10 GbE direct** | Mac: OWC TB4 10GbE **$165–170** or Sonnet Solo10G **$200** (found). PC: 10GBASE-T PCIe x4 NIC (Intel X550 / Marvell AQC113 class) ~$90–150 new, ~$40 used (est.). Cat6a ~$15 (est.) | **~$270–365** | ~1100 / ~800 MB/s, *if* disks and the GPU path keep up. Needs a free x4 slot on the PC. |

### 5.3 HDMI capture options for the Mac (receiver side)

| Device | Interface | Bit-exact RGB 4:4:4 on macOS? | Max useful mode | Approx. cost |
|---|---|---|---|---:|
| Generic "MS2130/MS2109" USB HDMI dongle | USB 3.0 / 2.0 UVC | **No.** MJPEG or YUY2 4:2:2, lossy. The MS2109 measured ~6 MB/s error-free (§8.8) | 1080p60 (compressed) | ~$15–30 (est.) |
| Elgato 4K S | USB, UVC | Unlikely (vendor YUV/NV12 pipeline) | 4K60 in, compressed/subsampled out | $160 MSRP (found) |
| Elgato 4K X | USB 3.2 Gen 2, UVC | **Unverified.** Users report NV12 (4:2:0) on Apple Silicon. HDR capture is Windows-only. | HDMI 2.1 in (4K144) | ~$229–250 (found) |
| Blackmagic UltraStudio Recorder 3G | Thunderbolt 3 | Unverified (the UltraStudio family does 10-bit YUV / 12-bit RGB; this model not confirmed) | 1080p60 | ~$149 (found) |
| **Blackmagic UltraStudio Mini Recorder 12G** | **Thunderbolt 3/4** | **Yes. Spec lists 8/10/12-bit RGB 4:4:4 over HDMI 2.0**, native on Apple Silicon | **2160p60** (HDMI 2.0) | **$445** US (Adorama), £309, €385 (found) |
| Magewell USB Capture HDMI 4K Plus | USB 3.0 | Accepts RGB 4:4:4 up to 4K60 at the input. Whether macOS exposes an RGB output format needs verifying. | 4K60 in, limited by USB 5 Gb/s out | **$545–754** (found) |

### 5.4 Reverse-direction capture (Mac sends, the PC captures over PCIe)

| Device | Interface | RGB 4:4:4 | Approx. cost |
|---|---|---|---:|
| Blackmagic DeckLink Mini Recorder 4K | PCIe x4 low-profile, Linux driver available | Unconfirmed for RGB on its HDMI input | ~$195–229 (found, sources disagree) |
| Magewell Pro Capture HDMI 4K Plus | PCIe x4 low-profile, Linux driver | Yes: RGB / YCbCr 4:4:4, 8/10/12-bit | Price not found. Older Pro Capture HDMI 4K models list several hundred dollars. |

### 5.5 Small parts

| Item | Approx. cost (est.) |
|---|---:|
| Premium High Speed / Ultra High Speed certified HDMI cable, ≤ 2 m | $10–25 |
| 2 × USB-to-UART adapters (FT232/CP2102) with jumper wires, as a crossed **back channel** | $10–20 |
| Thunderbolt-to-PCIe enclosure, only for a PCIe capture card on a Mac (not recommended) | $250–400 |

### 5.6 Build totals

| Build | Total extra spend |
|---|---:|
| Finish the v0.1 plan properly (2.5 GbE direct) | **~$40** |
| 10 GbE upgrade | **~$270–365** |
| **HDMI modem, recommended** (UltraStudio Mini Recorder 12G + HDMI cable + UART back channel) | **~$470–490** |
| HDMI modem, cheap experiment (USB dongle + cable) | ~$25–55, but lossy (see §8.6) |

---

## 6. Build, connect, transfer, benchmark

### 6.1 Build on both hosts

Copy this directory to both machines, keeping `Cargo.toml`, `Cargo.lock` and `src/` together. On the Mac, install Apple's command-line tools first if needed (`xcode-select --install`).

```bash
cargo build --release --locked
```

```bash
./target/release/gpumodem self-test --gpu-match '9070 XT'
```

On the Mac, run the self-test without a filter (`./target/release/gpumodem self-test`). It should print the Apple GPU with the `Metal` backend. The self-test checks edge sizes against a CPU oracle and confirms that a deliberately corrupted pixel is caught.

### 6.2 Connect the 2.5 GbE link

Connect the PC's `enp18s0` port **directly** to the Mac's 2.5 GbE adapter. Assign static addresses with no gateway. The examples use `192.168.77.1/24` (Linux) and `192.168.77.2/24` (Mac).

**Linux** (temporary; adds an address alongside any existing one):

```bash
sudo ip addr add 192.168.77.1/24 dev enp18s0
```

```bash
ethtool enp18s0 | grep -E 'Speed|Link partner advertised link modes' -A1
```

`Speed` must read `2500Mb/s`. If it shows `1000Mb/s`, the other end or a switch in between is gigabit-only. To undo the address later: `sudo ip addr del 192.168.77.1/24 dev enp18s0`.

**Mac:** go to System Settings → Network → *the USB adapter* → Details → TCP/IP. Set IPv4 to Manually, address `192.168.77.2`, mask `255.255.255.0`, Router blank. Alternatively, find the adapter's `enN` with `networksetup -listallhardwareports`, then run `sudo ifconfig enN inet 192.168.77.2 netmask 255.255.255.0 alias`.

Check that the link works from Linux:

```bash
ping -c 2 192.168.77.2
```

Optionally, measure the raw link first so you know the ceiling. Run `iperf3 -s -B 192.168.77.2` on the Mac, then on Linux:

```bash
iperf3 -c 192.168.77.2 -B 192.168.77.1 -t 20
```

If macOS asks whether to accept incoming connections for `gpumodem` or `iperf3`, allow it. The receiver binds to `127.0.0.1` by default, so always pass the wired address explicitly.

### 6.3 Transfer

Use the **same input file** and `--chunk-mib` for both modes, a fresh output name each run, and start the **Mac receiver first**. Outputs are never overwritten.

Make a test file on Linux (512 MiB; mind the free space on `/home`):

```bash
mkdir -p bench && dd if=/dev/urandom of=bench/input.bin bs=1M count=512 status=progress
```

**GPU mode.** On the Mac:

```bash
mkdir -p bench && ./target/release/gpumodem receive --listen 192.168.77.2:7800 --mode gpu --output bench/gpu.bin
```

Then on Linux:

```bash
./target/release/gpumodem send --to 192.168.77.2:7800 --mode gpu --gpu-match '9070 XT' --chunk-mib 4 --input bench/input.bin | tee bench/gpu.log
```

**Plain TCP mode.** On the Mac:

```bash
./target/release/gpumodem receive --listen 192.168.77.2:7800 --mode tcp --output bench/tcp.bin
```

Then on Linux:

```bash
./target/release/gpumodem send --to 192.168.77.2:7800 --mode tcp --chunk-mib 4 --input bench/input.bin | tee bench/tcp.log
```

### 6.4 Verify independently

The tool already compares SHA-256 on both sides before publishing. As an independent check, the hashes must match. On Linux:

```bash
sha256sum bench/input.bin
```

On the Mac:

```bash
shasum -a 256 bench/gpu.bin bench/tcp.bin && cmp bench/gpu.bin bench/tcp.bin
```

### 6.5 Read the numbers

Each side prints `RESULT`, `STAGES` and `SHA256` lines:

* `file_MB_s` is **original file bytes per second**, from receiver-ready to the verified acknowledgement. It includes disk I/O, checksums and the receiver's final `fsync`, and excludes GPU setup and TCP connect. **This is the number to compare.**
* `wire_payload_MB_s` counts encoded payload bytes, so it is 4/3 of `file_MB_s` in GPU mode. It excludes headers and Ethernet/TCP overhead.
* `payload_growth_pct` should be about 33.33 in GPU mode and 0 in TCP mode.
* `gpu_upload_dispatch_readback_s` in `STAGES` is the total GPU time, including buffer transfers, not just kernel time.

To compare both runs:

```bash
grep -h '^RESULT ' bench/tcp.log bench/gpu.log | awk '{for(i=2;i<=NF;i++){split($i,kv,"="); if(kv[1]=="mode")m=kv[2]; if(kv[1]=="file_MB_s")r[m]=kv[2]}} END{printf "TCP %.1f MB/s | GPU %.1f MB/s | GPU/TCP %.3fx\n", r["tcp"], r["gpu"], r["gpu"]/r["tcp"]}'
```

Repeat each mode several times, alternate the order to cancel out page-cache effects, and use new output names each time. If you force-kill a process, a hidden `.gpumodem-*.part` file may be left behind. A partial destination file is never published.

### 6.6 Fault-injection demo and local tests

```bash
./target/release/gpumodem send --to 192.168.77.2:7800 --mode gpu --corrupt-first-pixel --input some-small-file
```

This flips one bit of the first encoded pixel. The receiver must report a parity failure and publish nothing.

```bash
cargo test --release --locked
```

```bash
python3 tests/smoke.py --benchmark-mib 256
```

The smoke test uses loopback only. It covers empty and partial-tail files, multi-frame files, no-clobber including a publish race, mode mismatch, bad lengths, truncation, CRC and SHA-256 rejection, and pixel corruption.

---

## 7. Measured results so far

### 7.1 Loopback (one machine)

Both ends ran on the Linux PC over **loopback** (`tests/smoke.py --benchmark-mib 512`, 4 MiB chunks, 128 frames, Mesa 26.3.1 RADV, RX 9070 XT, 7 Dec 2026):

| Mode | Original bytes | Payload bytes | Elapsed | File rate | Payload rate |
|---|---:|---:|---:|---:|---:|
| Plain TCP | 536,870,912 | 536,870,912 | 0.646 s | **831 MB/s** | 831 MB/s |
| GPU pixels | 536,870,912 | 715,829,248 (+33.33 %) | 0.831 s | **646 MB/s** | 861 MB/s |

GPU/TCP = 0.78×, with one GPU doing both pack and unpack. All regression and fault-injection checks passed.

### 7.2 Two hosts over direct 2.5 GbE (RX 9070 XT → M1 Max)

**Link:** `enp18s0` ↔ the Mac's USB-C adapter, negotiated **2500 Mb/s full duplex**. iperf3 measured **2.347 Gb/s (293.4 MB/s)** with **0 TCP retransmissions**.

**Transfers:** the same 512 MiB random file (536,870,912 bytes), 4 MiB chunks, 128 frames, two runs per mode in alternating order (GPU, TCP, TCP, GPU). Sender: Radeon RX 9070 XT (Vulkan). Receiver: Apple M1 Max (Metal).

| Mode | Run 1 | Run 2 | **Median file rate** | Elapsed | Payload on wire |
|---|---:|---:|---:|---:|---:|
| Plain TCP | 238.23 MB/s | 226.05 MB/s | **232.14 MB/s** | 2.25–2.38 s | 536,870,912 B |
| GPU pixel modem | 155.78 MB/s | 158.84 MB/s | **157.31 MB/s** | 3.38–3.45 s | 715,829,248 B (+33.33 %), 208–212 MB/s |

* All four received files match the source SHA-256 `b0ecbe04…baaa25`, checked both by the tool and independently.
* A separate run with `--corrupt-first-pixel` was **rejected** by the Mac's GPU parity check, and no file was published.
* **GPU mode was 32 % slower than plain TCP** (0.68×). The prediction had been 0.75×, with both modes near the link limit (~280 vs ~210 MB/s). Neither mode reached the link limit.

**Where the time went:** per-stage times from the `STAGES` lines, in seconds, mean of the two runs:

| Stage | TCP sender | TCP receiver | GPU sender | GPU receiver |
|---|---:|---:|---:|---:|
| GPU upload + dispatch + readback | — | — | 0.23 | 0.32 |
| File I/O | 0.14 | 0.08 | 0.20 | 0.08 |
| **CRC32 + SHA-256** | 0.22 | **1.54** | 0.25 | **1.53** |
| Socket I/O (includes waiting for the peer) | 1.96 | 0.68 | 2.74 | 1.45 |
| Publish `fsync` + link | — | 0.02 | — | 0.02 |
| **Elapsed** | 2.31 | 2.31 | 3.41 | 3.41 |

What this shows:

1. **The receiver is the bottleneck, not the cable or the GPU.** The receiver handles one frame at a time (read, unpack, check, hash, write), and its stage times add up to the whole elapsed time. Every stage it spends time on directly delays the transfer.
2. **SHA-256 on the Mac costs 1.54 s per transfer, about 350 MB/s.** The same work takes 0.22 s (about 2.5 GB/s) on the Ryzen. The cause is in the build: `sha2` 0.10 uses Apple's SHA-256 hardware instructions only when its `asm` feature is enabled, and this project's `Cargo.toml` does not enable it, so the Mac falls back to the software implementation. On x86 the crate detects SHA-NI without that feature. On its own, this takes 67 % of plain-TCP time and 45 % of GPU-mode time.
3. **GPU mode's extra 1.1 s splits into two parts.** About 0.6 s is the extra 179 MB of pixel parity at roughly 293 MB/s. About 0.3 s is GPU upload, dispatch and readback on the Mac, which happens in sequence with everything else. The Radeon's 0.23 s mostly overlaps with the network.
4. The GPU kernels are not the problem. The cost is the synchronous move into and out of GPU buffers for each 4 MiB chunk.

**Fixes that should come next** (expected effect, not yet measured):

* Enable hardware SHA-256 on aarch64 only: `[target.'cfg(target_arch = "aarch64")'.dependencies] sha2 = { version = "0.10", features = ["asm"] }`. Software SHA should drop from ~1.5 s to a few tenths of a second.
* Pipeline the receiver: socket reads on one thread, GPU unpack and CRC on a second, SHA-256 and the file write on a third, with two or three chunk buffers. The socket would then stay busy all the time.
* With both changes, plain TCP should approach the iperf3 ceiling (~290 MB/s), and GPU mode should approach 0.75 × that (~220 MB/s), which is the limit set by the pixel parity overhead.

The raw results are in `gpumodem-ethernet-results.json`. That file was produced during the benchmark session and is not part of this repo.

---

## 8. Discussion: replacing Ethernet with HDMI out and a capture device

### 8.1 Why it's worth trying

An HDMI port is a fast one-way pipe. It carries 24 bits of payload per pixel, the clock is generated by the GPU, and no packet stack sits in the way.

| Mode (CEA timing) | Pixel clock | TMDS wire rate | Raw active payload (8-bit RGB, all 3 bytes data) | After ~15 % framing + FEC | Comparable to |
|---|---:|---:|---:|---:|---|
| 1080p60 | 148.5 MHz | 4.46 Gb/s | **373 MB/s** | ~317 MB/s | 2.5 GbE line rate |
| 1080p60, 10-bit RGB | 148.5 MHz (185.6 MHz TMDS) | 5.57 Gb/s | 467 MB/s | ~397 MB/s | — |
| 2160p30 | 297 MHz | 8.91 Gb/s | **746 MB/s** | ~635 MB/s | ~5 GbE |
| 2160p60 | 594 MHz | 17.82 Gb/s | **1493 MB/s** | ~1269 MB/s | **10 GbE** |

Even at 1080p60 the HDMI link matches 2.5 GbE. At 2160p60 it matches 10 GbE, and it needs no NIC and no TCP stack. The 2160p60 row is the ceiling for HDMI 2.0 capture hardware. The Radeon's HDMI 2.1 FRL mode could go further, but it is only useful if the capture device accepts FRL *and* delivers uncompressed RGB to the host, and that combination does not exist at a sensible price.

Note the change in pixel format. Video has no alpha channel. The v0.1 layout spends 1 of 4 bytes on parity, so it does **not** carry over to HDMI. The HDMI format uses all 3 bytes per pixel for data and protects whole lines and frames with CRC and forward error correction (FEC) instead.

### 8.2 Hardware recommendation

**Keep the direction as it is: Radeon HDMI out → capture → Mac.** The capture device should be a **Blackmagic UltraStudio Mini Recorder 12G (~$445)**, connected over Thunderbolt.

The reasons:

1. **Bit-exact RGB is the one feature you can't do without.** Blackmagic lists 8/10/12-bit **RGB 4:4:4** capture on the HDMI 2.0 input. RGB stays RGB; only YUV 4:4:4 input is converted to 4:2:2. Its Desktop Video SDK on macOS delivers frames as `8BitBGRA` / `10BitRGB` buffers, with no codec and no UVC conversion layer.
2. **Thunderbolt has headroom.** 2160p60 RGB is about 12 Gb/s of payload, well within Thunderbolt 3/4's 40 Gb/s. USB 3.0 devices cannot carry 4K60 RGB uncompressed (5 Gb/s), which is why consumer capture devices compress or subsample.
3. **Linux is the better sender.** On Linux you can drive the HDMI connector through KMS with full control over bit depth, colour space, dithering and VRR. A Mac sending over HDMI goes through ColorSync, may choose YCbCr on its own, and offers much less control over the signal.
4. **The M1 Max is a good receiver.** Captured frames land in unified memory, and Metal can wrap a page-aligned capture buffer without copying it (`newBufferWithBytesNoCopy`). The decode kernel then reads it directly.

Also buy: a certified **Premium High Speed HDMI cable** (≤ 2 m), and optionally **two USB-UART adapters** cross-wired (TX↔RX, GND↔GND) as a back channel.

Cheaper alternatives and their trade-offs:

* **Magewell USB Capture HDMI 4K Plus ($545+)** accepts RGB 4:4:4 at the input. First confirm that macOS (AVFoundation/UVC) exposes an RGB24/RGB32 format and not only NV12/YUY2. Its USB 3.0 link limits uncompressed RGB to roughly 1080p60 anyway.
* **UltraStudio Recorder 3G (~$149)** is the cheapest Thunderbolt option and tops out at 1080p60. Confirm RGB 4:4:4 capture before relying on it. If it only delivers 4:2:2, use the luma-only coding in §8.6.
* **Elgato 4K X / 4K S and USB dongles** are built for gameplay video. They deliver NV12/MJPEG through UVC on macOS, so treat them as lossy channels (§8.6).
* **Reverse direction**: the Mac's HDMI 2.0 output goes into a **PCIe capture card in the PC** (DeckLink Mini Recorder 4K ~$229 or Magewell Pro Capture HDMI 4K Plus). Linux has proper drivers, and PCIe needs no Thunderbolt. The PC's chipset has unused PCIe downstream ports, but the SAS HBAs already take slots, so check that a free x4 (or x1 at reduced rate) slot is physically available. The catch is that the *Mac* becomes the sender, with less control over its output colour pipeline. This is the cheaper path if you are happy to reverse the experiment.

### 8.3 Sender architecture on Linux

```text
file ─► chunk ─► GPU: CRC/FEC encode + byte→RGB888 frame (in VRAM)
                    └─► KMS plane on HDMI-A-1 ─► page flip each vblank ─► cable
```

* **Output path.** Do not draw into a normal desktop window: the compositor may scale it, colour-manage it, tone-map it or skip frames. Use one of these instead:
  * a **DRM lease** of `HDMI-A-1` from the Wayland compositor (`wp_drm_lease_device_v1`, the same mechanism VR headsets use);
  * Vulkan `VK_KHR_display` / `VK_EXT_acquire_drm_display`. wgpu exposes a DRM surface target for Vulkan; check its API in the wgpu 27 version pinned here;
  * plain KMS dumb or GBM buffers on a VT with no compositor.

  `HDMI-A-1` on `card1` is currently free, while the desktop stays on DP-3.
* **Zero readback.** The encoded frame is rendered or computed straight into the scan-out buffer in VRAM. The PCIe readback that costs time in v0.1 is gone: the GPU only *uploads* file bytes (about 1.5 GB/s for 2160p60, a tiny fraction of the link) and the display engine streams pixels to the cable.
* **Connector properties to pin.** Set `max bpc` = 8 (or 10 for 10-bit mode), `vrr_enabled` = 0, `Colorspace` = Default (RGB), and keep HDR off. Use an **exact CEA mode** that the capture device lists: 1920×1080@60.00 or 3840×2160@60.00, matching its 59.94 vs 60.00 setting exactly. A mismatched rate causes a dropped or duplicated frame every few seconds.
* **Pacing.** Use one new frame per vblank with FIFO presentation and no tearing. Put a frame sequence number in the frame header, never rely on timing alone.

### 8.4 Receiver architecture on the Mac

```text
UltraStudio ─TB─► Desktop Video SDK callback (BGRA/RGB frame in host RAM)
              ─► Metal: check line CRCs, FEC-decode, RGB888→bytes ─► SHA-256 ─► stage ─► publish
```

* Capture with the Blackmagic Desktop Video SDK in RGB. The device advertises an EDID to the Radeon, so check that the mode Linux chooses is the one you intended.
* Drop duplicate frames (same sequence number) and record missing ones. The GPU checks CRCs and corrects errors; the CPU only does bookkeeping and the final hash.
* Keep the existing safe publishing rules: staging file, verify, `fsync`, hard-link, never overwrite.

### 8.5 The hard parts, and how to handle them

| Problem | What goes wrong | Fix |
|---|---|---|
| **No return path** | HDMI is one-way, so the receiver can't send "ready", NAKs or the final digest to the sender | (a) **Fountain code** (RaptorQ, RFC 6330): the sender keeps transmitting encoded symbols, and the receiver can rebuild the file from *any* slightly-more-than-N symbols, so drops need no retransmit. (b) A **UART back channel** (~$15, about 300 KB/s at 3 Mbaud) for ready, NAK ranges and the digest. (c) Show the SHA-256 on both screens and compare by eye. |
| **Limited-range RGB** | CEA modes such as 1080p60 often default to limited range (16–235), which crushes the values 0–15 and 236–255 | Force full range on the sink and source. Detect it with a calibration frame (below) and refuse to start if values are compressed. |
| **YCbCr / chroma subsampling** | The source or sink negotiates 4:2:2 or 4:2:0, which averages neighbouring pixels | Force RGB 4:4:4 output and an RGB capture format. Calibration detects the problem. |
| **Dithering / colour management** | The driver adds temporal dither when it reduces bit depth. A compositor applies ICC or HDR transforms | Match framebuffer and link bit depth (`max bpc`), bypass the compositor (§8.3), and calibrate. |
| **Dropped or duplicated frames** | Clock mismatch or capture-buffer overruns | Sequence numbers, plus fountain coding or NAK resend. Match the mode exactly. |
| **Bit errors** | Long or cheap cables, marginal TMDS | Per-line CRC32 and Reed-Solomon or LDPC within each frame, sized from measured error rates. Use a certified cable. |
| **HDCP** | Capture devices refuse HDCP-protected signals | A plain KMS framebuffer is not HDCP-encrypted. Don't play DRM video on that output. |
| **Overscan/scaling** | Sink or driver crops or scales the image | Use the exact native mode with no scaling, and check with the calibration frame's corner markers. |

**Calibration frame:** before sending any data, transmit a known frame with every value 0–255 in each channel at known coordinates, corner and edge markers, and gradients. The receiver compares it **bit for bit** and reports the exact distortion: range compression, swapped channels, subsampling, dithering noise, a cropped edge. Only start the transfer once it matches exactly. This is the HDMI equivalent of the current `self-test`.

### 8.6 If the capture path isn't bit-exact (cheap devices)

You can still send data through a lossy 4:2:0/MJPEG path. It works like a radio modem: use fewer, more robust symbols.

| Coding | Bits per pixel | 1080p60 raw rate | Notes |
|---|---:|---:|---|
| Exact RGB888 (recommended hardware) | 24 | 373 MB/s | Needs bit-exact capture |
| Luma only, 8 bits, on a 4:2:2 path | 8 | 124 MB/s | Fails if the RGB↔YCbCr round trip isn't exact |
| Luma, 4 levels (2 bits) per 2×2 block | 0.5 | ~7.8 MB/s | Survives mild compression |
| 16-level symbols per 4×4 block + strong FEC | 0.25 | ~3.9 MB/s | Robust to MJPEG artefacts |

A ~$20 USB dongle can therefore work as a demonstration, but it can't compete with 2.5 GbE. Only an RGB 4:4:4 capture device makes HDMI faster than the Ethernet link.

### 8.7 Suggested milestone plan for the HDMI version

1. Buy the UltraStudio Mini Recorder 12G and an HDMI cable. Install Desktop Video on the Mac and capture the Linux desktop at 1080p60 RGB to confirm the signal chain.
2. Add a `calibrate` subcommand: the sender shows the calibration frame through KMS on `HDMI-A-1`, and the receiver checks it bit for bit. Iterate on driver properties until it matches.
3. Define the video frame format: header (magic, version, sequence, payload length, file offset), 3 bytes per pixel of data, a CRC per line, and FEC per frame. Port `pack`/`unpack` to it in WGSL.
4. Make the protocol one-way: fountain coding (or a UART back channel) and the digest carried in the final frames.
5. Benchmark 1080p60, then 2160p30, then 2160p60 against the 2.5 GbE results from §6, using the same files, the same `file_MB_s` definition and the same verification.

### 8.8 Measured: a $20 USB dongle (MacroSilicon MS2109)

Before buying an RGB-exact capture device, a cheap dongle was probed end to end with the tools in [`tools/hdmiprobe/`](tools/hdmiprobe/). The tools characterise a channel: they show known patterns on an HDMI output, capture them on the Mac, and measure what came back.

**Setup (7 Dec 2026)**

```text
Linux probe.py (PySide6 full-screen) ─► motherboard HDMI (iGPU, HDMI-A-2) ─► MS2109 dongle ─USB 2.0─► MacBook
        ▲                                                                                     │
        └──────────── raw frames over the 2.5 GbE link ◄── capture_server.py + avcap ◄────────┘
```

* **Dongle:** MacroSilicon MS2109 (`534d:2109`), USB **2.0** at 480 Mb/s, UVC.
  * Its EDID prefers 720p60 and accepts 1080p60 and 2160p30. Maximum TMDS clock is 300 MHz.
  * It advertises YCbCr 4:4:4 and 4:2:2 support, but **no** RGB quantization-range control.
* **Capture formats macOS offers:**
  * `yuvs` (uncompressed YUYV 4:2:2): 1920×1080 at **5 fps** max, 1280×720 at 10 fps, 640×480 at 30 fps.
  * `420v` (the dongle's MJPEG, decoded by macOS to NV12 video range): up to 1080p at a nominal 60 fps.
* **Capture tool:** `avcap.swift` selects the exact device format and requests the same pixel format on output, so macOS performs no conversion. It also records presentation timestamps.

  ffmpeg's AVFoundation input was tried first and was not used, for two reasons: its default constant-frame-rate output duplicated frames, and macOS silently converted from whichever device format was active. Also, the format has to be set again *after* `startRunning()`, or AVFoundation falls back to 25 fps.
* **Why not the Radeon's HDMI port:** KWin could not enable `HDMI-A-1` in any mode. The kernel logged an order-3 `GFP_ATOMIC` **page allocation failure** inside `dc_create_stream_for_sink`, so amdgpu could not get 32 KB of contiguous memory to create the display stream. RAM was almost full: ZFS ARC held ~29 GB and under 1 GB was free. The motherboard (iGPU) HDMI port worked. The suggested fix for the Radeon port is untested: drop caches and compact memory, or cap `zfs_arc_max`.
* Each probe shows seven patterns:
  * alignment squares;
  * 256-patch grey, red, green and blue ramps;
  * 1–8 px stripe patterns;
  * a grid of random symbols with block sizes 1, 2, 4 and 8 px and 2, 4, 16 or 256 grey levels.

**What the channel does to the pixels.** Y is the captured luma code. The KWin settings were `RgbRange` and colour resolution.

| HDMI RGB range (KWin) | Capture path | Black → Y | White → Y | Distinct levels out of 256 | Flat-patch noise (Y σ) | Edge overshoot |
|---|---|---:|---:|---:|---:|---:|
| Automatic or Limited | YUYV 4:2:2, 5 fps | 7 | 255 | 216 | 0.53 | +2.8 % |
| Full | YUYV 4:2:2, 5 fps | 0 | 255 | 221 | 0.29 | none |
| Automatic or Limited | MJPEG → NV12, 30 fps | 22 | 235 | 186 | 0.09 | +2.6 % |
| Full | MJPEG → NV12, 30 fps | 16 | 235 | 195 | 0.01 | none |

* **No setting passes all 256 levels.**
  * *Automatic* produced exactly the same captures as *Limited*, so for this CEA mode KWin sends limited-range RGB (16–235).
  * With *Full*, the dongle clips both ends and stretches the middle (fit slope 1.12, up to 22 codes off a straight line). That fits a device that assumes limited-range input.
  * Colour resolution 8 vs 10 bpc made no difference.
* **The channel is deterministic.** Successive frames of a static pattern were bit-identical (temporal noise 0.0). The errors come from a fixed mapping, spatial filtering and dithering, not from random noise. A decoder calibrated to each pixel's neighbourhood could therefore do better than the nearest-level decoding used here.
* **MJPEG at 1080p is not 30 fps for data.** Static patterns captured at 30.0 fps, but random symbol frames dropped to **22.8–23.1 fps**. Hard-to-compress frames overrun the USB 2.0 link.

**How much data gets through.** SER is the symbol error rate on a single captured frame, after decoding to the nearest calibrated level. Rates are computed at the *measured* frame rate.

| Path | Coding | SER | Raw rate | Notes |
|---|---|---:|---:|---|
| YUYV, 5 fps | 1 px, 2 levels (1 bit/px) | **0** | **1.30 MB/s** | error-free in all range settings |
| YUYV, 5 fps | 2×2 px, 4 levels | 0 (Limited) | 0.65 MB/s | 3 % SER with Full range |
| YUYV, 5 fps | 4×4 px, 16 levels | 0 (Limited) | 0.32 MB/s | |
| MJPEG, ~23 fps | **1 px, 2 levels (1 bit/px)** | **0** | **~6.0 MB/s** | best result: binary pixels survive the JPEG step intact |
| MJPEG, ~23 fps | 2×2 px, 4 levels | 0.5 % | ~2.9 MB/s | |
| MJPEG, ~23 fps | 1 px, 4 levels | 14–18 % | — | 1-px multi-level symbols don't survive |
| Upper bound (mutual information, 1 px, 256 levels) | | | YUYV ~2.7 MB/s; MJPEG ~11.6 MB/s | the most any coding scheme could extract from these two captures |

**Verdict:** a $20 MS2109 carries about **6 MB/s error-free** using 1 bit per pixel through its MJPEG mode, with an upper bound of ~12 MB/s. Compare that with **232 MB/s** measured over 2.5 GbE and **373 MB/s** for bit-exact RGB at 1080p60. Counter-intuitively, the *compressed* path beats the uncompressed one by about 4.6×, because USB 2.0 limits uncompressed 1080p to 5 fps. The dongle is good for developing the one-way protocol (frame sequence numbers, FEC, fountain coding). It is not a transport. Next probes worth running: an animated frame-counter pattern to measure dropped and duplicated frames between the 60 Hz output and the ~23–30 fps capture, and binary coding with Reed-Solomon error correction to confirm sustained error-free transfer.

**Reproduce:**

On the Mac (once), copy the three server files and build the capture tool:

```bash
scp tools/hdmiprobe/avcap.swift tools/hdmiprobe/capture_server.py tools/hdmiprobe/capture_server.command 192.168.2.1:hdmiprobe/
```

```bash
ssh 192.168.2.1 'cd ~/hdmiprobe && swiftc -O avcap.swift -o avcap && open -a Terminal capture_server.command'
```

The server must run inside **Terminal**, because macOS refuses camera access to SSH sessions. The first time, click *Allow* on the camera prompt.

On Linux, enable the HDMI output at 1920×1080, 60 Hz, scale 1. Keep the main monitor as priority 1, otherwise Plasma moves the panel to the new screen. Then run the probe:

```bash
kscreen-doctor output.HDMI-A-2.enable output.HDMI-A-2.mode.1920x1080@60 output.HDMI-A-2.scale.1 output.HDMI-A-2.position.2560,0 output.DP-3.priority.1 output.HDMI-A-2.priority.2
```

```bash
python3 tools/hdmiprobe/probe.py run --screen HDMI-A-2 --label full --note "RgbRange full"
```

`probe.py analyze bench/hdmiprobe/<run>` re-analyses a saved run. It writes `report.json` and greyscale PNG previews of the captured frames.

---

## 9. Discussion: compressing the data with a codec

The idea: since the data is now pixels, use a modern video or image codec in **lossless** mode to shrink it before it reaches the link. It has to be lossless, because a single wrong bit fails the SHA-256. The idea is reasonable, but it turns out to be the wrong tool. A general-purpose compressor applied to the **bytes**, *before* they become pixels, does far better.

### 9.1 Why video codecs don't help here

A lossless video codec (FFV1, H.264 High 4:4:4 at QP 0, HEVC lossless, lossless AV1, JPEG XL, PNG) is a **predictor plus an entropy coder** tuned for natural images. It guesses each pixel from its neighbours (left, above, the previous frame) and stores only the difference. That works because real images are smooth and move gradually.

File bytes packed into pixels look nothing like that. Neighbouring "pixels" are unrelated bytes, and redundancy in files is long-range: a repeated word, a struct layout, a block of zeros a megabyte later. Data compressors (LZ77-family: zstd, LZ4, xz) find those repeats with match search over a large window. Image predictors can't. If the data is random, encrypted or already compressed (video, JPEG, ZIP, most game assets, the `/dev/urandom` test file), **nothing** can compress it, and a codec only adds its own overhead.

### 9.2 Measured on this machine

Three 62.2 MB inputs, each laid out as ten 1920×1080 RGB24 frames, exactly as the HDMI format in §8 would carry them:

* *random*: `/dev/urandom`, the same kind of data as the benchmark file.
* *text*: Rust source code from `~/.cargo/registry`.
* *binary*: shared libraries from `/usr/lib`.

Each codec was decoded back and SHA-256-compared. All except AV1 were bit-exact.

| Method (applied to) | random | text | binary | Encode speed (approx.) |
|---|---:|---:|---:|---:|
| Uncompressed pixels | 100 % | 100 % | 100 % | — |
| FFV1 level 3, 16 threads (pixels) | 111.3 % | 90.4 % | 108.7 % | ~330–390 MB/s |
| H.264 lossless `libx264rgb -qp 0`, ultrafast (pixels) | **156.5 %** | 123.3 % | 153.0 % | — |
| H.264 lossless `libx264rgb -qp 0`, medium (pixels) | 100.6 % | 99.3 % | 98.2 % | ~110–170 MB/s |
| HEVC lossless `libx265`, fast, GBR (pixels) | 133.1 % | 104.9 % | 130.6 % | ~60 MB/s |
| PNG, level 1 (pixels) | 105.8 % | 87.3 % | 93.9 % | — |
| JPEG XL lossless, effort 1 (pixels) | 112.1 % | 94.7 % | 110.5 % | ~680–860 MB/s |
| AV1 `libaom -lossless 1` (pixels) | 49.1 % ⚠ | 32.2 % ⚠ | 47.8 % ⚠ | **not bit-exact**, see below |
| **zstd -1, 1 thread (bytes)** | 100.0 % | **21.1 %** | **38.5 %** | ~620–660 MB/s (2 GB/s on random) |
| zstd -3, 16 threads (bytes) | 100.0 % | 18.9 % | 33.9 % | ~1.2–1.7 GB/s |
| zstd -19, 16 threads (bytes) | 100.0 % | 13.7 % | 27.6 % | slow (archival) |
| **LZ4 -1 (bytes)** | 100.0 % | 30.3 % | 51.1 % | ~2.1–2.7 GB/s; decode ~2.8–3.0 GB/s |

Sizes are output as a percentage of input; lower is better. Speeds are single wall-clock runs on the Ryzen 9 7950X, including process start-up, so treat them as rough. Decoders ran at roughly 200–430 MB/s for FFV1 and H.264, ~80 MB/s for HEVC, and 1.4–1.9 GB/s for zstd -1 on one thread.

What the table shows:

* **The best lossless video codec saved about 10 % on text and made random data 0.6–57 % *bigger*.** The test file is random, so every codec would have slowed the benchmark down.
* **zstd on the raw bytes saved 79 % on text and 62 % on binaries** on a single core, and stored incompressible data at about 2 GB/s with only 1.4 kB of overhead per 62 MB. It never expands data in a way that matters.
* **"Lossless" mode is not a guarantee.** AV1 encoded with libaom's `-lossless 1` produced files *half the size of random data*. That is impossible for a lossless coder, and decoding confirmed the output was not bit-exact. The cause wasn't investigated. The lesson: any codec in the path must be checked end-to-end against the original. The existing SHA-256 would catch this, but as a failed transfer, not a correct one.

### 9.3 Hardware codecs don't change this

The RX 9070 XT (VCN) and the M1 Max media engine have fast fixed-function H.264, HEVC and AV1 blocks. They are designed for lossy, chroma-subsampled video. Neither vendor documents a lossless H.264/HEVC/AV1 encode mode on the Radeon paired with a matching hardware lossless decode on the Mac; verify before planning around one. Even if they had one, §9.2 shows a lossless video codec gains almost nothing on file data. The same goes for "visually lossless" formats that sound related: ProRes 4444 and **Display Stream Compression (DSC)** on DP/HDMI 2.1 are *lossy*. DSC must stay **off** on the HDMI modem link, and the capture device's compressed modes (MJPEG/H.264) are exactly what §8.6 warns about.

### 9.4 The right design: compress bytes, then modulate

```text
file ─► chunk ─► zstd/LZ4 (CPU, multi-threaded) ─► CRC over ORIGINAL bytes ─► GPU pack ─► link
link ─► GPU unpack ─► decompress ─► CRC + SHA-256 over original bytes ─► publish
```

* **Per-chunk and adaptive.** Compress each 4 MiB chunk. If the result isn't smaller, send the chunk as stored, with a flag in the frame header, so random or media data costs essentially nothing.
* **Checksums stay on the original bytes**, so compression bugs are caught exactly like link errors.
* **Use LZ4 or zstd -1…-3.** At 2.5 GbE (~290 MB/s on the wire), text at zstd -1 ratios would arrive at an effective **~1.3 GB/s of original file data**. One compression thread (~650 MB/s) would then be the limit, so use 2–4 threads. Over HDMI at 2160p60 (~1.27 GB/s payload), compressible data could reach several GB/s, but only with multi-threaded zstd or LZ4 on both ends.
* **The CPU is the right place for it.** The Ryzen has 16 mostly idle cores and the M1 Max has 8 performance cores. Portable GPU LZ compression in WGSL is not a mature option, while zstd and LZ4 on CPU are fast enough to stay ahead of 2.5 GbE and close to 10 GbE.
* **Benchmark honestly.** `file_MB_s` already counts *original* bytes, so compression will show up directly in it. Report the compression ratio next to it, and benchmark random, text and binary inputs separately. On the current random test file, compression should be a no-op.

**Bottom line:** compression helps whenever the data is compressible, on either transport. It belongs *before* the pixel modem, as zstd/LZ4 on bytes, not inside it as a video codec. A codec on the link is the thing to avoid: it either does nothing (lossless) or destroys the data (lossy).

Reproduce one row of the experiment:

```bash
ffmpeg -f rawvideo -pix_fmt rgb24 -s 1920x1080 -r 60 -i input.raw -c:v ffv1 -level 3 -slices 24 out.mkv && ffmpeg -i out.mkv -f rawvideo -pix_fmt rgb24 - | sha256sum && sha256sum input.raw
```

---

## 10. Sources

Prices and capture-device specs used in §5 and §8 (checked December 2026; prices change):

* Blackmagic UltraStudio Mini Recorder 12G, HDMI RGB 4:4:4 and price: [Blackmagic tech specs](https://www.blackmagicdesign.com/products/ultrastudiomini/techspecs), [Adorama](https://www.adorama.com/blackmagic-design-ultrastudio-mini-recorder-12g/p/bmdbdlrec12g), [Thomann](https://www.thomann.de/be/blackmagic_design_ultrastudio_mini_recorder_12g.htm)
* Blackmagic UltraStudio Recorder 3G price: [Newegg](https://www.newegg.com/p/2CX-001K-00023)
* Blackmagic DeckLink Mini Recorder 4K: [Blackmagic DeckLink models](https://blackmagicdesign.com/products/decklink/models)
* Magewell USB Capture HDMI 4K Plus: [Magewell specs](https://www.magewell.com/tech-specs/usb-capture-hdmi-4k-plus), [Best Buy](https://www.bestbuy.com/product/magewell-usb-capture-hdmi-4k-plus-black/B2YGQ994SG), [Newegg](https://www.newegg.com/p/3C6-01X6-000X1)
* Magewell Pro Capture HDMI 4K Plus (PCIe): [PB Tech](https://www.pbtech.co.nz/product/TAAMGW1032/Magewell-Pro-MG-11150-Capture-HDMI-4K-Plus), [Adorama](https://www.adorama.com/ma11152.html)
* Elgato 4K X / 4K S: [Elgato comparison](https://www.elgato.com/explorer/products/capture/whats-the-difference-between-4k-s-and-4k-x/), [Windows Central review](https://www.windowscentral.com/accessories/elgato-4k-x-2024-review), [OBS forum on Apple Silicon formats](https://obsproject.com/forum/threads/questions-for-obs-about-problems-with-the-obs-and-the-elgato-4k-x-on-apple-silicon-m1-max-and-m1-socs.175069/), [Elgato specs](https://help.elgato.com/hc/en-us/articles/23658118721421)
* 2.5 GbE USB-C adapters: [Plugable USBC-E2500](https://www.plugable.com/products/usbc-e2500), [Plugable USBC-E2500PD](https://plugable.com/products/USBC-E2500PD), [UGREEN at Best Buy](https://www.bestbuy.com/product/ugreen-usb-c-to-ethernet-adapter-2-5g-network-adapter-for-macbook-pc-laptops-space-gray/J3R8Z937J4)
* Thunderbolt 10 GbE adapters: [Sonnet Solo10G T5](https://www.newsshooter.com/2026/09/25/sonnet-solo10g-t5/), [Sonnet Solo10G TB3 at Adorama](https://www.adorama.com/snsolo10gtb3.html), [OWC TB4 10GbE at Adorama](https://www.adorama.com/owctb4adp10g.html), [OWC TB3 10G](https://eshop.macsales.com/item/OWC/TB3ADP10GBE)
