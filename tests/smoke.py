#!/usr/bin/env python3
"""Local loopback regression and optional throughput demo. No remote services."""
import argparse
import hashlib
from pathlib import Path
import random
import re
import socket
import struct
import subprocess
import tempfile
import zlib


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def start(binary, mode, target):
    proc = subprocess.Popen(
        [binary, "receive", "--listen", "127.0.0.1:0", "--mode", mode, "--output", target],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    first = proc.stdout.readline()
    match = re.search(r"Listening on (127\.0\.0\.1):(\d+)", first)
    if not match:
        proc.kill()
        proc.communicate()
        raise RuntimeError(f"receiver did not start: {first}")
    return proc, match.group(0).split(" on ", 1)[1], (match[1], int(match[2]))


def finish(proc):
    try:
        remainder = proc.communicate(timeout=30)[0]
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    return proc.returncode, remainder


def transfer(binary, mode, original, output, *, fault=False, failure=None):
    receiver, address, _ = start(binary, mode, output)
    with receiver:
        try:
            sent = subprocess.run(
                [binary, "send", "--to", address, "--mode", mode, "--chunk-mib", "4",
                 "--input", original] + (["--corrupt-first-pixel"] if fault else []),
                capture_output=True, text=True, timeout=90,
            )
            code, log = finish(receiver)
        finally:
            if receiver.poll() is None:
                receiver.kill()
                receiver.communicate()
    if failure is not None:
        assert sent.returncode != 0 and code != 0 and failure in log, (sent.stderr, log)
        return
    assert sent.returncode == 0 and code == 0, (sent.stderr, log)
    actual = digest(original)
    assert actual == digest(output)
    assert f"SHA256 {actual}" in sent.stdout and f"SHA256 {actual}" in log
    assert not list(output.parent.glob(".gpumodem-*.part")), "staging leaked"
    return next(line for line in sent.stdout.splitlines() if line.startswith("RESULT "))


def expect_invalid(binary, target, reason, send_data, expected_old=None):
    receiver, _, addr = start(binary, "tcp", target)
    try:
        with socket.create_connection(addr, timeout=5) as s:
            s.settimeout(5)
            send_data(s)
        code, log = finish(receiver)
    finally:
        if receiver.poll() is None:
            receiver.kill()
            receiver.communicate()
    assert code != 0 and reason in log, log
    if expected_old is None:
        assert not target.exists()
    else:
        assert target.read_bytes() == expected_old
    assert not list(target.parent.glob(".gpumodem-*.part")), "staging leaked"


def hello(s, payload, *, mode=2):
    s.sendall(struct.pack("!8sB3xIQ", b"GPMODEM1", mode, 1024, len(payload)))
    if mode == 2:
        with s.makefile("rb") as reader:
            assert reader.read(3) == b"\x00\x00\x00"


def frames(s, payload, *, crc=None):
    crc = zlib.crc32(payload) if crc is None else crc
    s.sendall(struct.pack("!QIII", 0, len(payload), len(payload), crc) + payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, default=Path("target/release/gpumodem"))
    ap.add_argument("--scratch", type=Path, default=Path("bench"))
    ap.add_argument("--tcp-only", action="store_true")
    ap.add_argument("--benchmark-mib", type=int, default=0)
    args = ap.parse_args()
    binary = args.binary.resolve()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gpumodem-test-", dir=args.scratch) as temp:
        root = Path(temp)
        ran = ["tcp"] if args.tcp_only else ["tcp", "gpu"]
        prng = random.Random(9070)
        original = root / "source.bin"
        original.write_bytes(prng.randbytes(4 * 1024 * 1024 + 17))
        empty = root / "empty.bin"
        empty.touch()
        for mode in ran:
            transfer(binary, mode, original, root / f"{mode}.bin")
            transfer(binary, mode, empty, root / f"empty-{mode}.bin")
        target = root / "existing.bin"
        target.write_bytes(b"must never be overwritten")
        transfer(binary, "tcp", original, target, failure="destination already exists")
        assert target.read_bytes() == b"must never be overwritten"
        if not args.tcp_only:
            damaged = root / "damaged.bin"
            tiny = root / "tiny.bin"
            tiny.write_bytes(b"pixel integrity test")
            transfer(binary, "gpu", tiny, damaged, fault=True, failure="GPU pixel parity failed")
            assert not damaged.exists()
            assert not list(root.glob(".gpumodem-*.part"))

        def wrong_digest(s):
            data = b"correct bytes but wrong final digest"
            hello(s, data)
            frames(s, data)
            s.sendall(bytes(32))
            s.shutdown(socket.SHUT_WR)

        def wrong_crc(s):
            data = b"wrong CRC"
            hello(s, data)
            frames(s, data, crc=0)
            s.shutdown(socket.SHUT_WR)

        def truncated(s):
            data = b"this is missing"
            hello(s, data)
            s.sendall(struct.pack("!QIII", 0, len(data), len(data), 1) + b"partial")
            s.shutdown(socket.SHUT_WR)

        def wrong_size(s):
            hello(s, b"x")
            s.sendall(struct.pack("!QIII", 0, 1, 0xFFFFFFFF, 0))
            s.shutdown(socket.SHUT_WR)

        def race(s):
            data = b"valid data but destination already appeared"
            hello(s, data)
            late.write_bytes(b"manual file appeared during transfer")
            frames(s, data)
            s.sendall(hashlib.sha256(data).digest())
            s.shutdown(socket.SHUT_WR)

        expect_invalid(binary, root / "bad-digest", "SHA-256 mismatch", wrong_digest)
        expect_invalid(binary, root / "bad-crc", "CRC32 mismatch", wrong_crc)
        expect_invalid(binary, root / "truncated", "read body of frame", truncated)
        expect_invalid(binary, root / "bad-length", "invalid wire length", wrong_size)
        expect_invalid(binary, root / "bad-mode", "mode mismatch", lambda s: hello(s, b"x", mode=1))
        late = root / "late-file"
        expect_invalid(binary, late, "without overwriting", race, b"manual file appeared during transfer")
        print("Loopback verified:", " / ".join(ran), "empty and two-frame files, no-clobber (including race), mode checks, CRC/SHA rejection, truncation, and bounded lengths.")
        if not args.tcp_only:
            print("GPU fault test verified: single-bit pixel corruption rejected; nothing published.")
        if args.benchmark_mib:
            path = root / "throughput.bin"
            with path.open("wb") as f:
                for _ in range(args.benchmark_mib):
                    f.write(prng.randbytes(1024 * 1024))
            # Warm input once, then keep both modes on the same source and
            # destination filesystem. This is loopback, not a NIC benchmark.
            digest(path)
            for mode in ran:
                target = root / f"throughput-{mode}.bin"
                print(transfer(binary, mode, path, target))
                target.unlink()


if __name__ == "__main__":
    main()
