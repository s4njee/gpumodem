#!/usr/bin/env python3
"""HDMI loopback probe for gpumodem.

Measures what an HDMI output -> capture-device path does to pixels, as a first
step towards carrying data over HDMI.

  run      Show calibration and symbol patterns full-screen on an HDMI output
           (PySide6), ask the Mac capture server to grab raw frames over the
           wired link, and save them under bench/hdmiprobe/<label>-<time>/.
  analyze  Read a saved run and report alignment, the grey-level transfer
           curve, noise, colour matrix, fine-detail contrast and symbol error
           rates and channel capacity for several block sizes and level counts.

Example:
  python3 tools/hdmiprobe/probe.py run --mac 192.168.2.1:7900 --screen HDMI-A-1 --label full
  python3 tools/hdmiprobe/probe.py analyze bench/hdmiprobe/full-20261207-1500
"""
import argparse
import json
import math
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

W, H = 1920, 1080
GRID = 16                      # 16 x 16 ramp patches = 256 values
PATCH_W, PATCH_H = 112, 60     # patches cover 1792 x 960, centred
PATCH_X0, PATCH_Y0 = (W - GRID * PATCH_W) // 2, (H - GRID * PATCH_H) // 2
ALIGN_SQ = 16
ALIGN_CENTRES = [(40, 40), (W - 40, 40), (40, H - 40), (W - 40, H - 40)]
DETAIL_PERIODS = [2, 4, 8, 16]
SYM_BLOCKS = [1, 2, 4, 8]       # rows of the symbol pattern
SYM_LEVELS = [2, 4, 16, 256]    # columns of the symbol pattern
REG_W, REG_H = W // len(SYM_LEVELS), H // len(SYM_BLOCKS)

# (pixel format, size, nominal fps, frames to keep)
MODES = [
    ("yuyv422", "1920x1080", 5, 4),   # uncompressed YUYV 4:2:2 (MS2109: 5 fps at 1080p)
    ("nv12", "1920x1080", 30, 10),    # MJPEG decoded by macOS to 4:2:0 video range
]


# ---------------------------------------------------------------- patterns

def pattern_align():
    img = np.zeros((H, W, 3), np.uint8)
    for cx, cy in ALIGN_CENTRES:
        img[cy - ALIGN_SQ // 2:cy + ALIGN_SQ // 2, cx - ALIGN_SQ // 2:cx + ALIGN_SQ // 2] = 255
    return img


def patch_box(v):
    r, c = divmod(v, GRID)
    x0, y0 = PATCH_X0 + c * PATCH_W, PATCH_Y0 + r * PATCH_H
    return x0, y0, x0 + PATCH_W, y0 + PATCH_H


def pattern_ramp(channel):
    img = np.zeros((H, W, 3), np.uint8)
    chans = {"gray": (0, 1, 2), "red": (0,), "green": (1,), "blue": (2,)}[channel]
    for v in range(256):
        x0, y0, x1, y1 = patch_box(v)
        for ch in chans:
            img[y0:y1, x0:x1, ch] = v
    return img


def pattern_detail():
    """Left half: vertical stripes; right half: horizontal stripes. One band per period."""
    img = np.zeros((H, W, 3), np.uint8)
    band = H // len(DETAIL_PERIODS)
    for i, p in enumerate(DETAIL_PERIODS):
        y0, y1 = i * band, (i + 1) * band
        x = np.arange(W // 2)
        img[y0:y1, :W // 2] = np.where((x // (p // 2)) % 2 == 0, 255, 0)[None, :, None]
        y = np.arange(y0, y1)
        img[y0:y1, W // 2:] = np.where(((y - y0) // (p // 2)) % 2 == 0, 255, 0)[:, None, None]
    return img


def symbols(b, levels):
    rng = np.random.default_rng(1000 * b + levels)
    return rng.integers(0, levels, size=(REG_H // b, REG_W // b))


def level_value(s, levels):
    return np.round(s * 255.0 / (levels - 1)).astype(np.uint8)


def pattern_symbols():
    img = np.zeros((H, W, 3), np.uint8)
    for ri, b in enumerate(SYM_BLOCKS):
        for ci, levels in enumerate(SYM_LEVELS):
            s = symbols(b, levels)
            g = level_value(s, levels).repeat(b, 0).repeat(b, 1)
            y0, x0 = ri * REG_H, ci * REG_W
            img[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:, :, None]
    return img


PATTERNS = {
    "align": pattern_align,
    "gray": lambda: pattern_ramp("gray"),
    "red": lambda: pattern_ramp("red"),
    "green": lambda: pattern_ramp("green"),
    "blue": lambda: pattern_ramp("blue"),
    "detail": pattern_detail,
    "symbols": pattern_symbols,
}


# ---------------------------------------------------------------- capture client

def read_line(sock):
    buf = bytearray()
    while not buf.endswith(b"\n"):
        b = sock.recv(1)
        if not b:
            raise ConnectionError("server closed connection")
        buf += b
    return json.loads(buf)


def capture(addr, fmt, size, fps, frames, skip):
    host, port = addr.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=180) as s:
        s.sendall((json.dumps({"pixel_format": fmt, "size": size, "fps": fps,
                               "frames": frames, "skip": skip}) + "\n").encode())
        hdr = read_line(s)
        if not hdr.get("ok"):
            raise RuntimeError(hdr.get("error"))
        need = hdr["frames"] * hdr["frame_bytes"]
        data = bytearray()
        while len(data) < need:
            chunk = s.recv(min(1 << 20, need - len(data)))
            if not chunk:
                raise ConnectionError("short frame data")
            data += chunk
    return hdr, bytes(data)


# ---------------------------------------------------------------- run

def cmd_run(args):
    from PySide6.QtCore import QObject, Qt, Signal
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtWidgets import QApplication, QWidget

    out = Path(args.out) / f"{args.label}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    app = QApplication(sys.argv[:1])
    screens = {s.name(): s for s in QGuiApplication.screens()}
    screen = screens.get(args.screen)
    if screen is None:
        sys.exit(f"screen {args.screen!r} not found; available: {list(screens)}")
    geo, dpr = screen.geometry(), screen.devicePixelRatio()
    if (geo.width() * dpr, geo.height() * dpr) != (W, H) or dpr != 1:
        sys.exit(f"{args.screen} is {geo.width()}x{geo.height()} at scale {dpr}; set 1920x1080, scale 1")

    class Shower(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
            self.setCursor(Qt.BlankCursor)
            self.arr = np.zeros((H, W, 3), np.uint8)
            self.img = None

        def show_pattern(self, name):
            self.arr = np.ascontiguousarray(PATTERNS[name]())
            self.img = QImage(self.arr.data, W, H, 3 * W, QImage.Format_RGB888)
            self.update()

        def paintEvent(self, _):
            p = QPainter(self)
            p.fillRect(self.rect(), Qt.black)
            if self.img is not None:
                p.drawImage(0, 0, self.img)
            p.end()

    class Bridge(QObject):
        show = Signal(str)
        done = Signal()

    win = Shower()
    win.setScreen(screen)
    win.setGeometry(geo)
    win.showFullScreen()
    bridge = Bridge()
    bridge.show.connect(win.show_pattern)
    bridge.done.connect(app.quit)
    meta = {"label": args.label, "screen": args.screen, "mac": args.mac, "started": time.ctime(),
            "note": args.note, "patterns": list(PATTERNS), "modes": MODES, "captures": {}}
    failure = []

    def worker():
        try:
            time.sleep(2.0)
            for name in PATTERNS:
                bridge.show.emit(name)
                time.sleep(args.settle)
                for fmt, size, fps, frames in MODES:
                    hdr, data = capture(args.mac, fmt, size, fps, frames, args.skip)
                    path = out / f"{name}.{fmt}.raw"
                    path.write_bytes(data)
                    hdr.pop("ffmpeg_stderr", None)
                    meta["captures"][f"{name}.{fmt}"] = hdr
                    print(f"{name:8s} {fmt:8s} {hdr['frames']} frames, measured {hdr['fps_measured']} fps", flush=True)
        except Exception as exc:
            failure.append(exc)
        finally:
            bridge.done.emit()

    threading.Thread(target=worker, daemon=True).start()
    app.exec()
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if failure:
        sys.exit(f"run failed: {failure[0]}")
    print(f"saved {out}")
    if not args.no_analyze:
        analyze(out)


# ---------------------------------------------------------------- analysis

def load(run, name, fmt):
    raw = np.frombuffer((run / f"{name}.{fmt}.raw").read_bytes(), np.uint8)
    if fmt == "yuyv422":
        f = raw.reshape(-1, H, W * 2)
        y = f[:, :, 0::2].astype(np.float32)
        cb = f[:, :, 1::4].astype(np.float32).repeat(2, axis=2)
        cr = f[:, :, 3::4].astype(np.float32).repeat(2, axis=2)
    else:  # nv12
        f = raw.reshape(-1, H * 3 // 2, W)
        y = f[:, :H].astype(np.float32)
        uv = f[:, H:].reshape(-1, H // 2, W // 2, 2).astype(np.float32)
        cb = uv[..., 0].repeat(2, axis=1).repeat(2, axis=2)
        cr = uv[..., 1].repeat(2, axis=1).repeat(2, axis=2)
    return y, cb, cr


def centre(a, x0, y0, x1, y1, frac=0.5):
    mx, my = int((x1 - x0) * (1 - frac) / 2), int((y1 - y0) * (1 - frac) / 2)
    return a[..., y0 + my:y1 - my, x0 + mx:x1 - mx]


def analyze_mode(run, fmt):
    rep = {}
    # alignment
    y, _, _ = load(run, "align", fmt)
    ym = y.mean(0)
    found = []
    for cx, cy in ALIGN_CENTRES:
        win = ym[cy - 40:cy + 40, cx - 40:cx + 40]
        m = win > (win.max() + win.min()) / 2
        yy, xx = np.nonzero(m)
        found.append((float(xx.mean() + cx - 40 + 0.5), float(yy.mean() + cy - 40 + 0.5)) if len(xx) else None)
    rep["align_found"] = found
    if all(found):
        sx = ((found[1][0] - found[0][0]) + (found[3][0] - found[2][0])) / 2 / (ALIGN_CENTRES[1][0] - ALIGN_CENTRES[0][0])
        sy = ((found[2][1] - found[0][1]) + (found[3][1] - found[1][1])) / 2 / (ALIGN_CENTRES[2][1] - ALIGN_CENTRES[0][1])
        rep["align_scale"] = [round(sx, 5), round(sy, 5)]
        rep["align_offset_px"] = [round(found[0][0] - ALIGN_CENTRES[0][0], 2), round(found[0][1] - ALIGN_CENTRES[0][1], 2)]

    # grey transfer curve and noise
    y, cb, cr = load(run, "gray", fmt)
    ym = y.mean(0)
    curve, spatial, temporal = [], [], []
    for v in range(256):
        box = patch_box(v)
        c = centre(ym, *box)
        curve.append(float(np.median(c)))
        spatial.append(float(c.std()))
        temporal.append(float(centre(y, *box).std(0).mean()) if y.shape[0] > 1 else 0.0)
    curve = np.array(curve)
    rep["gray_Y_at"] = {str(v): round(curve[v], 2) for v in (0, 1, 2, 16, 64, 128, 192, 235, 253, 254, 255)}
    rep["gray_Y_min_max"] = [round(curve.min(), 2), round(curve.max(), 2)]
    rep["gray_distinct_output_levels"] = int(len(np.unique(np.round(curve))))
    rep["gray_monotonic"] = bool(np.all(np.diff(curve) >= -0.5))
    rep["gray_noise_spatial_mean"] = round(float(np.mean(spatial)), 3)
    rep["gray_noise_temporal_mean"] = round(float(np.mean(temporal)), 3)
    lin = np.polyfit(np.arange(256), curve, 1)
    rep["gray_linear_fit"] = {"slope": round(lin[0], 4), "offset": round(lin[1], 2),
                              "max_dev": round(float(np.abs(np.polyval(lin, np.arange(256)) - curve).max()), 2)}
    rep["gray_chroma_mean"] = [round(float(cb.mean()), 2), round(float(cr.mean()), 2)]
    # exactness: does Y equal the expected value for full or limited range?
    full = np.arange(256)
    limited = np.round(16 + full * 219 / 255)
    rep["gray_exact_full_range_patches"] = int(np.sum(np.abs(curve - full) < 0.5))
    rep["gray_exact_limited_range_patches"] = int(np.sum(np.abs(curve - limited) < 0.5))

    # colour matrix from pure R, G, B ramps at value 255
    mat = {}
    for ch in ("red", "green", "blue"):
        y, cb, cr = load(run, ch, fmt)
        box = patch_box(255)
        mat[ch] = [round(float(np.median(centre(a.mean(0), *box))), 1) for a in (y, cb, cr)]
    rep["primary_YCbCr_at_255"] = mat
    yr, yg, yb = (mat[c][0] - curve[0] for c in ("red", "green", "blue"))
    tot = yr + yg + yb
    if tot > 0:
        rep["luma_weights_measured"] = [round(float(w / tot), 4) for w in (yr, yg, yb)]
        rep["luma_weights_ref"] = {"BT.601": [0.299, 0.587, 0.114], "BT.709": [0.2126, 0.7152, 0.0722]}

    # fine detail contrast (modulation retained)
    y, _, _ = load(run, "detail", fmt)
    ym = y.mean(0)
    span = max(curve[255] - curve[0], 1)
    band = H // len(DETAIL_PERIODS)
    det = {}
    for i, p in enumerate(DETAIL_PERIODS):
        y0, y1 = i * band + 8, (i + 1) * band - 8
        x = np.arange(16, W // 2 - 16)
        on = (x // (p // 2)) % 2 == 0
        reg = ym[y0:y1, 16:W // 2 - 16]
        v_mod = (reg[:, on].mean() - reg[:, ~on].mean()) / span
        yy = np.arange(y0, y1)
        onh = ((yy - i * band) // (p // 2)) % 2 == 0
        regh = ym[y0:y1, W // 2 + 16:W - 16]
        h_mod = (regh[onh].mean() - regh[~onh].mean()) / span
        det[f"period_{p}px"] = {"vertical_stripes": round(float(v_mod), 3), "horizontal_stripes": round(float(h_mod), 3)}
    rep["detail_contrast"] = det

    # symbol error rates and capacity
    y, _, _ = load(run, "symbols", fmt)
    ym = y.mean(0)
    ys = y[0]  # single frame: what one transmitted frame would give
    fps_nominal = next(m[2] for m in MODES if m[0] == fmt)
    sym = {}
    for ri, b in enumerate(SYM_BLOCKS):
        for ci, levels in enumerate(SYM_LEVELS):
            s = symbols(b, levels)
            expected_y = np.interp(level_value(np.arange(levels), levels).astype(float), np.arange(256), curve)
            y0, x0 = ri * REG_H, ci * REG_W
            reg = ys[y0:y0 + s.shape[0] * b, x0:x0 + s.shape[1] * b]
            blocks = reg.reshape(s.shape[0], b, s.shape[1], b)
            if b >= 4:
                blocks = blocks[:, 1:-1, :, 1:-1]
            meas = blocks.mean(axis=(1, 3))
            # leave out the outer ring of blocks: region edges see the neighbour region
            inner = (slice(2, -2), slice(2, -2))
            s_in, m_in = s[inner], meas[inner]
            dec = np.abs(m_in[..., None] - expected_y[None, None, :]).argmin(-1)
            ser = float(np.mean(dec != s_in))
            conf = np.zeros((levels, levels))
            np.add.at(conf, (s_in.ravel(), dec.ravel()), 1)
            pj = conf / conf.sum()
            px, py = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
            nz = pj > 0
            mi = float(np.sum(pj[nz] * np.log2(pj[nz] / (px @ py)[nz])))
            blocks_per_frame = (W // b) * (H // b)
            sym[f"b{b}_L{levels}"] = {
                "symbol_error_rate": round(ser, 6),
                "bits_per_symbol_raw": math.log2(levels),
                "mutual_info_bits_per_symbol": round(mi, 4),
                "raw_MB_s_at_nominal_fps": round(blocks_per_frame * math.log2(levels) * fps_nominal / 8e6, 3),
                "capacity_MB_s_at_nominal_fps": round(blocks_per_frame * mi * fps_nominal / 8e6, 3),
            }
    rep["symbols"] = sym
    return rep


def analyze(run):
    run = Path(run)
    meta = json.loads((run / "meta.json").read_text())
    report = {"run": str(run), "label": meta.get("label"), "note": meta.get("note"), "modes": {}}
    for fmt, size, fps, _ in MODES:
        if not (run / f"gray.{fmt}.raw").exists():
            continue
        rep = analyze_mode(run, fmt)
        cap = meta["captures"].get(f"symbols.{fmt}", {})
        rep["fps_nominal"] = fps
        rep["fps_measured"] = cap.get("fps_measured")
        report["modes"][fmt] = rep
    (run / "report.json").write_text(json.dumps(report, indent=2))
    try:
        from PIL import Image
        for fmt, *_ in MODES:
            for name in ("gray", "symbols", "detail"):
                if (run / f"{name}.{fmt}.raw").exists():
                    y, _, _ = load(run, name, fmt)
                    Image.fromarray(y[0].clip(0, 255).astype(np.uint8)).save(run / f"{name}.{fmt}.Y.png")
    except ImportError:
        pass
    print_summary(report)
    return report


def print_summary(report):
    print(f"\n== {report['run']}  ({report.get('label')}; {report.get('note') or ''})")
    for fmt, r in report["modes"].items():
        print(f"\n-- {fmt}: nominal {r['fps_nominal']} fps, measured {r['fps_measured']}")
        print(f"   alignment offset {r.get('align_offset_px')} scale {r.get('align_scale')}")
        print(f"   grey 0->Y {r['gray_Y_at']['0']}, 255->Y {r['gray_Y_at']['255']}, distinct levels {r['gray_distinct_output_levels']}, "
              f"monotonic {r['gray_monotonic']}, fit slope {r['gray_linear_fit']['slope']} max dev {r['gray_linear_fit']['max_dev']}")
        print(f"   exact patches: full-range {r['gray_exact_full_range_patches']}/256, limited-range {r['gray_exact_limited_range_patches']}/256")
        print(f"   noise: spatial {r['gray_noise_spatial_mean']}, temporal {r['gray_noise_temporal_mean']} (Y codes)")
        print(f"   luma weights {r.get('luma_weights_measured')}  (601 = .299/.587/.114, 709 = .2126/.7152/.0722)")
        print("   detail contrast: " + ", ".join(f"{k}: V {v['vertical_stripes']} H {v['horizontal_stripes']}" for k, v in r["detail_contrast"].items()))
        print("   symbols (SER / capacity MB/s at nominal fps):")
        for b in SYM_BLOCKS:
            cells = []
            for levels in SYM_LEVELS:
                s = r["symbols"][f"b{b}_L{levels}"]
                cells.append(f"L{levels:<3} {s['symbol_error_rate']:.4f}/{s['capacity_MB_s_at_nominal_fps']:7.3f}")
            print(f"     {b}x{b}px: " + " | ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mac", default="192.168.2.1:7900")
    r.add_argument("--screen", default="HDMI-A-1")
    r.add_argument("--label", default="probe")
    r.add_argument("--note", default="", help="free text stored in meta.json, e.g. the RGB range setting")
    r.add_argument("--out", default="bench/hdmiprobe")
    r.add_argument("--settle", type=float, default=1.0, help="seconds to wait after showing a pattern")
    r.add_argument("--skip", type=int, default=5, help="warm-up frames discarded per capture")
    r.add_argument("--no-analyze", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("run")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    else:
        analyze(args.run)


if __name__ == "__main__":
    main()
