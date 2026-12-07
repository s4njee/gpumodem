# GPU Pixel Modem — prototype plan

## Outcome

Move a file from a Linux PC with a Radeon RX 9070 XT to an Apple M1 Max MacBook Pro over a direct 2.5 GbE link. On the Radeon, a GPU compute shader turns bytes into integer pixel words. On the Mac, the same portable shader code unpacks those pixel words. Verify that the published output is byte-for-byte identical, and measure the performance cost against a plain TCP transfer using the same file and integrity checks.

The first version is a **pixel representation over TCP**, not an HDMI transceiver or GPU-direct networking. Ethernet does not carry an HDMI signal. The GPU does the reversible byte/pixel mapping, while host code moves bytes across the socket and reads and writes the files. A raw 2.5 Gb/s link is 312.5 MB/s before overhead. Throughput is expected to be lower than that and may be lower than the plain baseline, especially on the discrete Radeon where buffer readback costs a PCIe transfer.

## Targets and assumptions

- Sender is Linux on x86-64 with a working Vulkan driver for the RX 9070 XT.
- Receiver is arm64 macOS on an M1 Max with a working Metal driver.
- Rust source and WGSL kernels are shared. Build a native binary on each endpoint.
- The Mac has a macOS-compatible USB-C/Thunderbolt 2.5 GbE adapter or dock. Use a direct Ethernet cable and assign unused static addresses. No router, new switch, or HDMI capture device is required.
- The project tests on trusted, private Ethernet. This prototype does not implement authentication, encryption, resume, parallel connections, discovery, NAT traversal, or a GUI.
- Native HDMI signal generation, capture, chroma conversion, frame-loss recovery, and GPU-direct NIC DMA are follow-on experiments. No benchmark here measures HDMI capacity.
- The primary comparison is end-to-end **original file bytes per second**. Raw wire pixel bytes and local GPU timings are reported separately. Neither should be mislabeled as file goodput.

## Architecture

```text
Linux sender                                          Mac receiver
file -> SHA-256/CRC -> wgpu pack -> TCP -> wgpu unpack -> CRC/SHA-256 -> temporary file
                             Vulkan         Metal                           |
                                                                publish on verification
```

Plain TCP mode uses the same application framing and SHA-256/CRC checks, without creating a GPU or expanding the bytes into pixels. Both modes report write and read bytes at the application layer and use the same file sizes and chunk size in a benchmark.

### Pixel representation

Each group of 12 file bytes occupies four RGBA8-like integer words. R, G, and B carry three consecutive original bytes. A is their XOR, reserved for cheap per-pixel integrity checking. The layout is little-endian and independent of display scaling, gamma, RGB range, chroma, and video codecs. The final partial group is padded with zeros. The receiver verifies parity, removes padding using the declared byte count, and verifies a CRC of the recovered original payload. Wire-size growth is about 4/3, plus a bounded amount of final-group padding and application framing. Pixel words are carried in storage buffers so there is no framebuffer color processing. The alpha byte is not a security feature and cannot substitute for full-frame integrity checks or the final SHA-256.

One GPU invocation processes a complete group of four pixels. This makes both pack and unpack write to nonoverlapping u32 words. A shared WGSL module contains both entry points. Keep buffers reusable, allow bounded configurable chunks, and make timing account for host upload, dispatch, and readback. Report the selected adapter and backend at startup. Do not silently use a CPU Vulkan implementation as a GPU benchmark.

### Transport and publication model

- A versioned transfer header identifies GPU-pixel or plain mode, chunk capacity, and total input bytes. The receiver validates the header and replies when it is ready.
- TCP frames contain a monotonic sequence, original length, wire length and CRC32 of the original bytes. The receiver checks lengths and the expected sequence before allocating/reading the frame, then checks recovered CRC.
- Sender and receiver compute SHA-256 independently. Sender supplies its digest after the last frame and closes its write half. Receiver checks the digest and only then publishes the file. Sender waits for acceptance and verifies the receiver's digest.
- Never derive a filesystem destination from input received over the network. Receiver takes an explicit local output path and refuses to overwrite an existing file. Stage on the same filesystem and publish only after verification.
- Explicitly report unknown protocol or mode, truncated connection, invalid frame sequence or size, damaged pixels, checksum mismatch, backend initialization failure, and file I/O errors.
- Limit GPU memory and allocation sizes by the configured chunk cap. Do not load an entire large file into RAM or VRAM.
- Include metadata necessary to repeat the benchmark (mode, selected GPU/backend, bytes, elapsed time, and wire overhead).

## Epics and user stories

### Epic 1 — Reproducible cross-platform tools

| Story | As a… I want… | Acceptance criteria |
|---|---|---|
| E1.1 | Linux tester, to compile one CLI for the Radeon | A locked Cargo build succeeds; GPU mode reports the Vulkan adapter and its device type; CPU mode does not require an adapter. |
| E1.2 | Mac tester, to compile the same source for the M1 Max | Metal is the native backend on macOS; the same WGSL is used; docs identify any platform verification that could not be performed. |
| E1.3 | Operator, to select roles and modes explicitly | CLI help gives send and receive arguments, GPU and TCP modes, bind/target addresses, output and chunk options. Both endpoints reject a mode mismatch. |

### Epic 2 — GPU modem and pixel format

| Story | As a… I want… | Acceptance criteria |
|---|---|---|
| E2.1 | Researcher, to make traceable pixels | A known 12-byte block maps to expected channel bytes, verified against a CPU reference. Every output word has parity matching its three data bytes. |
| E2.2 | Receiver, to recover all original bytes | Single-byte inputs, exact block boundaries, and partial final groups round-trip correctly; generated padding never enters the output file. |
| E2.3 | Researcher, to detect bad pixel data | A deliberate single-channel corruption triggers a GPU parity failure. The port reports an error and publishes no damaged file. |
| E2.4 | Benchmarker, to learn where time goes | Collect duration for GPU upload, dispatch and readback as one stage, separate from end-to-end file goodput. Expose the padding/pixel wire expansion. |

### Epic 3 — Direct Ethernet transport

| Story | As a… I want… | Acceptance criteria |
|---|---|---|
| E3.1 | Operator, to set up an isolated two-machine link | README gives example static IPv4 addresses, no default route required for that Ethernet interface, and exact build/run commands for both ends. |
| E3.2 | Sender, to know whether receipt succeeded | A ready/status exchange ends in success only if the receiver verifies and publishes the file. Connection or protocol errors exit nonzero. |
| E3.3 | Operator, to transfer files larger than GPU memory | Input is read in bounded chunks and sequence/lengths are checked. Validate empty files and files spanning multiple chunks. |

### Epic 4 — Integrity and safe outputs

| Story | As a… I want… | Acceptance criteria |
|---|---|---|
| E4.1 | Receiver, to keep invalid data out of the destination | An interrupted, truncated, corrupted, or failed transfer leaves no published destination and removes staging on handled errors. Force-killing a process may leave its temporary file, never a partial destination. |
| E4.2 | Operator, to protect existing output | Publication fails if the configured destination already exists, including a race at publish time. Existing content is unchanged. |
| E4.3 | Operator, to independently verify the final file | Both peers print the same SHA-256 on success. README gives Linux `sha256sum` and macOS `shasum -a 256` commands. |

### Epic 5 — Fair baseline and useful measurements

| Story | As a… I want… | Acceptance criteria |
|---|---|---|
| E5.1 | Benchmarker, to compare transport modes fairly | Plain mode uses the same chunk size, TCP path, CRC32 and SHA-256. GPU mode's pixel expansion is reported, not subtracted or hidden. |
| E5.2 | Benchmarker, to tell link limits from compute overhead | A run reports original bytes/s, wire bytes/s and elapsed time. README includes a link-only iperf3 baseline, advises same input and fresh outputs, and explains warm-cache/storage effects. |
| E5.3 | Operator, to interpret results without ambiguity | State decimal units, exclude startup/initialization when timing transfer, include final receiver verification in sender completion time, separate chunk GPU time from overall throughput, and report which benchmarks ran on real hardware. |

### Epic 6 — Validation and handoff

| Story | As a… I want… | Acceptance criteria |
|---|---|---|
| E6.1 | Maintainer, to have fast regression tests | Automated checks exercise protocol lengths and headers, padding/size calculations, CPU oracle vectors, and digest/CRC behavior. |
| E6.2 | Maintainer, to trust an actual GPU round trip | Run shader parity and round-trip tests on an available native GPU where possible; run end-to-end GPU and TCP transfers and externally compare file hashes. |
| E6.3 | Operator, to reproduce the final demo | README documents preparation, Mac receiver first, Linux sender second, alternate output names, bench repetitions, and troubleshoot steps. Never claim the actual Mac or cable was tested unless observed. |

## Build sequence and exit criteria

1. Save this plan before implementation. Verify the project directory is the user's requested path.
2. Set up Cargo manifest, Rust CLI, protocol structs, checksums, and unit tests. Make a plain transfer work first.
3. Implement the pack/unpack WGSL and native wgpu wrapper. Compare GPU output to known CPU vectors and inject a test corruption.
4. Integrate GPU framing with send/receive. Verify blank/tail data, multi-frame transfer, checksum failures, and no-clobber publication.
5. Exercise a real local GPU if exposed, verify both modes via independent hashes, and measure loopback only as a smoke test.
6. Document the direct link and commands, report remaining Mac/2.5 GbE verification, and hand back the source path.

The prototype is complete when it builds, can perform both modes on the local setup, and produces a repeatable two-host recipe even if the second host is not available during development.
