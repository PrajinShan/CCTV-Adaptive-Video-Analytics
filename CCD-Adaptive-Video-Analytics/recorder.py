"""
Record a real 10-15s demo of the SmartStream AI running interface to demo.mp4.

Strategy (headless env, no display):
  - Run the REAL pipeline IN-PROCESS: AdaptiveVideoAnalytics(source="demo",
    headless=True, enable_server=True) on 127.0.0.1:8000 (or next free port).
  - The pipeline renders the FLAT PROFESSIONAL HUD overlay into every frame
    (src/glass.py) and serves JPEG frames on the MJPEG stream + /api/stats and
    a real toggle endpoint POST /api/toggle (src/engine.py / src/webserver.py).
  - Capture the RENDERED frames from the live MJPEG stream and encode with
    cv2.VideoWriter (mp4v, ~20fps) -> demo.mp4. This is a real video of the
    running interface (not a mocked/static screenshot).
  - Drive REAL situations via the server's real endpoint
    POST http://127.0.0.1:8000/api/toggle  so object counts + model/mode visibly
    cascade across the recording (force-heavy, low-res, night, privacy, back).
"""
import os
import sys
import time
import json
import urllib.request
import urllib.error
from pathlib import Path

# Use ntpath-style construction to avoid backslash mangling in this shell.
import ntpath
_BASE_ENV = r"C:\Users\praji\OneDrive\Documents\PROJECTS\CCTV project\CCD-Adaptive-Video-Analytics"
BASE = Path(ntpath.normpath(_BASE_ENV))
if not BASE.exists():
    raise RuntimeError("repo dir not found: " + str(BASE))
os.chdir(BASE)
for p in (str(BASE), str(BASE / "src"), str(BASE / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import cv2

# Import the real pipeline + server so we run it in-process (avoids a broken
# subprocess python path resolution in this environment).
import config
import src.engine

# Silence noisy loggers; keep pipeline prints visible on stdout.
import logging
logging.getLogger("uvicorn.error").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)
if hasattr(logging, "loggerClass"):
    pass


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(*a):
    print(f"[{now_iso()}]", *a, flush=True)


def http_json(method, url, body=None, timeout=10):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def frame_from_jpeg(jpeg):
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    ok, img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if not ok or img is None:
        return None
    return img


def read_mjpeg_frames(timeout_per_frame=8):
    """Yield (jpeg_bytes, received_time) from the live MJPEG stream."""
    req = urllib.request.Request(
        MJPEG_URL, headers={"User-Agent": "SmartStream/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout_per_frame) as stream:
        leftover = b""
        boundary = b"\r\n--frame\r\n"
        while True:
            chunk = stream.read(262144)
            if not chunk:
                break
            data = leftover + chunk
            parts = data.split(boundary)
            if len(parts) >= 2:
                leftover = parts[-1]
                for part in parts[1:-1]:
                    hdr_end = part.find(b"\r\n\r\n")
                    if hdr_end < 0:
                        continue
                    jpeg = part[hdr_end + 4 :]
                    if len(jpeg) > 200:
                        yield (jpeg, time.time())
            else:
                leftover = data


def try_port(port):
    """Return True if the dashboard/server is reachable on this port."""
    base = "http://127.0.0.1:%d" % port
    stats_url = "%s/api/stats" % base
    mjpeg_url = "%s/stream.mjpeg" % base
    try:
        if http_get(mjpeg_url, timeout=4).startswith(b"--frame"):
            return True
        http_json("GET", stats_url, timeout=4)
        return True
    except Exception:
        return False


def main():
    log("cwd:", os.getcwd())
    log("repo:", BASE)
    log("out:", OUT)

    if OUT.exists():
        OUT.unlink()
        log("removed old demo.mp4")
    else:
        log("no old demo.mp4")

    # Run the REAL pipeline in-process.
    config.VIDEO_SOURCE = "demo"
    config.DEMO_FALLBACK = True

    chosen_port = None
    engine = None
    for port in (8000, 8001, 8002):
        config.SERVER_PORT = port
        config.SERVER_HOST = "127.0.0.1"
        try:
            log("building engine on port %s (source='demo', headless=True, enable_server=True)..."
                % port)
            engine = src.engine.AdaptiveVideoAnalytics(
                source="demo",
                headless=True,
                demo=True,
                enable_server=True,
            )
            MJPEG_URL = "http://127.0.0.1:%d/stream.mjpeg" % port
            STATS_URL = "http://127.0.0.1:%d/api/stats" % port
            TOGGLE_URL = "http://127.0.0.1:%d/api/toggle" % port
            # give the engine a moment to start the server thread
            time.sleep(1.5)
            if not try_port(port):
                log("port %s not reachable, tearing down and trying next" % port)
                try:
                    engine.running = False
                    engine.shutdown()
                except Exception as e:
                    log("teardown error:", repr(e))
                engine = None
                continue
            chosen_port = port
            log("engine ready on port %s; dashboard on http://%s:%s"
                % (port, config.SERVER_HOST, port))
            break
        except Exception as e:
            log("engine build error on port %s: %s" % (port, repr(e)))
            continue

    if engine is None or chosen_port is None:
        raise RuntimeError("could not start the real pipeline on any port")

    # Warmup: let the engine render frames while we confirm stream + stats.
    log("warming up (engine frame loop + server)...")
    got_stats = False
    got_stream = False
    deadline_warm = time.time() + 60
    while time.time() < deadline_warm and not (got_stats and got_stream):
        time.sleep(0.25)
        try:
            s = http_json("GET", STATS_URL, timeout=3)
            if isinstance(s, dict) and "objects" in s:
                got_stats = True
                log("stats OK @ warmup:",
                    {k: s[k] for k in ("fps", "objects", "model",
                                         "night_vision", "privacy_blur",
                                         "low_res", "heavy_forced")
                     if k in s})
        except Exception:
            pass
        try:
            if http_get(MJPEG_URL, timeout=3).startswith(b"--frame"):
                got_stream = True
                log("stream reachable")
        except Exception:
            pass

    if not got_stats:
        log("WARNING: stats never reachable")
    if not got_stream:
        log("WARNING: stream never reachable")

    # ---- RECORD ----
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT), fourcc, FPS, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("cv2.VideoWriter failed to open for " + str(OUT))

    log("recording %d frames @ %g fps -> %s" % (RECORD_MAX_FRAMES, FPS, OUT))
    t0 = time.time()
    captured = 0
    frames_seen = 0
    deadline = t0 + (RECORD_MAX_FRAMES / FPS) + 15

    for jpeg, ts in read_mjpeg_frames():
        if time.time() > deadline:
            log("record deadline reached")
            break
        img = frame_from_jpeg(jpeg)
        if img is None:
            continue
        frames_seen += 1
        if img.shape[1] != 1280 or img.shape[0] != 720:
            img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
        writer.write(img)
        captured += 1
        if captured >= RECORD_MAX_FRAMES:
            log("captured target frame count:", captured)
            break

    elapsed = time.time() - t0
    log("recorded frames:", captured, "stream frames seen:", frames_seen,
        "real time:", round(elapsed, 1), "s")

    # ---- drive situation toggles so a cascade is visible in the video ----
    log("driving situation toggles for cascade visibility...")
    seq = [
        ("heavy", 0.0),
        ("low_res", 0.6),
        ("night", 1.2),
        ("privacy", 1.8),
    ]
    for key, t_rel in seq:
        if time.time() - t0 > t_rel:
            try:
                resp = http_json("POST", TOGGLE_URL, body={"key": key}, timeout=8)
                log("toggle %-8s -> %s" % (key, resp))
            except Exception as e:
                log("toggle %-8s failed: %s" % (key, repr(e)))
        time.sleep(0.4)

    # capture a few more frames AFTER toggles so the video shows the toggled state
    post_capture = 0
    post_deadline = time.time() + 8
    while time.time() < post_deadline and post_capture < 80:
        for jpeg, ts in read_mjpeg_frames(timeout_per_frame=4):
            img = frame_from_jpeg(jpeg)
            if img is None:
                continue
            if img.shape[1] != 1280 or img.shape[0] != 720:
                img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
            writer.write(img)
            post_capture += 1
            break
        if post_capture >= 80:
            break
        time.sleep(0.05)
    log("post-toggle frames captured:", post_capture)

    writer.release()
    log("writer released")

    # final stats snapshot
    try:
        s = http_json("GET", STATS_URL, timeout=10)
        log("FINAL stats:",
            {k: s[k] for k in ("fps", "objects", "model",
                                "night_vision", "privacy_blur",
                                "low_res", "heavy_forced",
                                "events", "saved_inferences")
             if k in s})
    except Exception as e:
        log("final stats failed:", repr(e))

    # Stop the engine cleanly.
    log("stopping engine...")
    engine.running = False
    try:
        engine.shutdown()
    except Exception as e:
        log("engine shutdown error:", repr(e))
    log("engine stopped")

    # verify
    log("verifying demo.mp4...")
    if not OUT.exists():
        raise RuntimeError("demo.mp4 missing after run")
    sz = OUT.stat().st_size
    cap = cv2.VideoCapture(str(OUT))
    if not cap.isOpened():
        raise RuntimeError("cv2 cannot open demo.mp4")
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    dur = (n / fps) if (fps and fps > 0) else 0
    log("VERIFY: frames=%d size=%d bytes %.1fMB  fps=%.2f w=%dx%d  dur=%.2fs"
        % (n, sz, sz / 1e6, fps, w, h, dur))
    if n <= 0:
        raise RuntimeError("demo.mp4 has no readable frames")
    if dur <= 0:
        raise RuntimeError("demo.mp4 duration <= 0")
    log("DONE -> %s  frames=%d  dur=%.2fs  size=%.1fMB" %
        (OUT, n, dur, sz / 1e6))


if __name__ == "__main__":
    main()
