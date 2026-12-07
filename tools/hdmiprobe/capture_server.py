#!/usr/bin/env python3
"""HDMI probe capture server (runs on the Mac, standard library only).

Listens on the wired link. Each request asks for N raw frames from the USB HDMI
capture device in a given pixel format, size and frame rate. The server runs
avcap (avcap.swift: native AVFoundation capture in the device's own format, no
conversion), discards a few warm-up frames, and returns the raw frames plus a
JSON header with the frames' presentation timestamps and measured frame rate.

macOS only grants camera access to processes started from an app the user has
approved, so start this from Terminal (see capture_server.command), not from
an SSH session.

Protocol (one request per connection):
  client -> {"pixel_format": "yuyv422"|"nv12", "size": "1920x1080", "fps": 5,
             "frames": 3, "skip": 5}\\n
  server -> {"ok": true, "frame_bytes": ..., "frames": ..., "fps_measured": ...}\\n
            followed by frames * frame_bytes raw bytes
            or {"ok": false, "error": "..."}\\n
"""
import argparse
import json
import socket
import subprocess
import time
from pathlib import Path

BYTES_PER_PIXEL = {"yuyv422": 2.0, "nv12": 1.5}


def read_exact(stream, n):
    chunks = []
    while n:
        b = stream.read(n)
        if not b:
            return None
        chunks.append(b)
        n -= len(b)
    return b"".join(chunks)


FOURCC = {"yuyv422": "yuvs", "nv12": "420v"}


def capture(req, device, avcap):
    """Run avcap (native AVFoundation capture, no pixel-format conversion)."""
    fmt = req["pixel_format"]
    if fmt not in BYTES_PER_PIXEL:
        raise ValueError(f"unsupported pixel_format {fmt}")
    w, h = (int(v) for v in req["size"].split("x"))
    n = int(req["frames"])
    skip = int(req.get("skip", 5))
    if not (1 <= n <= 600 and 0 <= skip <= 120):
        raise ValueError("frames must be 1..600 and skip 0..120")
    frame_bytes = int(w * h * BYTES_PER_PIXEL[fmt])
    cmd = [avcap, FOURCC[fmt], str(w), str(h), str(req["fps"]), str(n), str(skip), device]
    started = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, timeout=90)
    err = proc.stderr.decode(errors="replace").strip().splitlines()
    info = json.loads(err[-1]) if err and err[-1].startswith("{") else {}
    if proc.returncode or len(proc.stdout) != n * frame_bytes:
        raise RuntimeError(f"avcap rc={proc.returncode}, {len(proc.stdout)} bytes: {' '.join(err)[-600:]}")
    pts = info.get("pts", [])
    fps = (len(pts) - 1) / (pts[-1] - pts[0]) if len(pts) > 1 and pts[-1] > pts[0] else None
    header = {
        "ok": True, "pixel_format": fmt, "fourcc": FOURCC[fmt], "size": req["size"],
        "fps_requested": req["fps"], "frames": n, "frame_bytes": frame_bytes,
        "fps_measured": fps, "active_format": info.get("active"), "pts": pts, "seconds_total": time.monotonic() - started,
    }
    return header, proc.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default="192.168.2.1:7900", help="address:port on the wired link")
    ap.add_argument("--device", default="USB Video", help="AVFoundation video device name")
    ap.add_argument("--avcap", default=str(Path(__file__).with_name("avcap")))
    args = ap.parse_args()
    host, port = args.listen.rsplit(":", 1)
    srv = socket.create_server((host, int(port)), reuse_port=False)
    print(f"hdmiprobe capture server on {args.listen}, device {args.device!r}", flush=True)
    while True:
        conn, peer = srv.accept()
        with conn:
            try:
                line = conn.makefile("rb").readline(4096)
                req = json.loads(line)
                print(f"{time.strftime('%H:%M:%S')} {peer[0]} {req}", flush=True)
                header, data = capture(req, args.device, args.avcap)
                conn.sendall((json.dumps(header) + "\n").encode())
                conn.sendall(data)
                print(f"  sent {header['frames']} frames, {header['fps_measured']} fps", flush=True)
            except Exception as exc:  # report every failure to the client
                print(f"  error: {exc}", flush=True)
                try:
                    conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode())
                except OSError:
                    pass


if __name__ == "__main__":
    main()
