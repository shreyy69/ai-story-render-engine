"""Camera moves, whip-pan bridge, atmosphere, subtitles."""
import json, os, random, subprocess, wave, cv2, numpy as np

OVERSCAN = 0.14


def fit_cover(img, tw, th):
    h, w = img.shape[:2]
    if w <= 0 or h <= 0:
        return np.zeros((th, tw, 3), dtype=np.uint8)
    scale = max(tw / float(w), th / float(h))
    nw = max(tw, int(round(w * scale)))
    nh = max(th, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return resized[y0:y0 + th, x0:x0 + tw]


def prepare_overscan(img, W, H, overscan=OVERSCAN):
    ow = max(W, int(round(W * (1.0 + overscan))))
    oh = max(H, int(round(H * (1.0 + overscan))))
    return fit_cover(img, ow, oh), ow, oh


def _ease(t):
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def camera_transform(motion, t):
    e = _ease(t)
    if motion == "slow_push_in":
        zoom = 1.0 + 0.16 * e
        pan_x = 8.0 * e
        pan_y = 5.0 * e
    elif motion == "dramatic_pull_back":
        zoom = 1.11 - 0.11 * e
        pan_x = -6.0 * e
        pan_y = -4.0 * e
    elif motion == "pan_left_to_right":
        zoom = 1.04
        pan_x = -24.0 + 48.0 * e
        pan_y = 2.0 * np.sin(2 * np.pi * t)
    elif motion == "pan_right_to_left":
        zoom = 1.04
        pan_x = 24.0 - 48.0 * e
        pan_y = 2.0 * np.sin(2 * np.pi * t)
    elif motion == "handheld_suspense":
        zoom = 1.0 + 0.08 * e
        pan_x = 4.0 * np.sin(2 * np.pi * t * 1.7)
        pan_y = 4.0 * np.sin(2 * np.pi * t * 1.3 + 0.7)
    elif motion == "dutch_tilt":
        zoom = 1.06
        pan_x = 4.0 * e
        pan_y = 2.0 * e
    elif motion in ("dolly_zoom", "dolly_zoom_shock"):
        # Hold foreground scale constant; background stretches 1.00 -> 1.16 (handled in parallax).
        zoom = 1.0 + 0.16 * e
        pan_x = 0.0
        pan_y = 0.0
    elif motion == "track_action_arc":
        zoom = 1.04
        pan_x = -12.0 + 24.0 * e
        pan_y = -6.0 + 12.0 * e
    else:
        zoom = 1.0 + 0.06 * e
        pan_x = 0.0
        pan_y = 0.0
    return float(zoom), float(pan_x), float(pan_y)


def dutch_angle(frame, angle_deg):
    if abs(angle_deg) < 0.01:
        return frame
    h, w = frame.shape[:2]
    pre = 1.10
    nw, nh = int(w * pre), int(h * pre)
    big = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle_deg, 1.0)
    rot = cv2.warpAffine(big, M, (nw, nh), borderMode=cv2.BORDER_REFLECT)
    x0 = (nw - w) // 2
    y0 = (nh - h) // 2
    return rot[y0:y0 + h, x0:x0 + w]


def whip_pan_bridge(frames_out, frames_in, direction="left", fps=30):
    # returns list of blended frames for hidden cut
    out = []
    n = 4
    # outgoing slides out
    h, w = frames_out[0].shape[:2]
    for i in range(n):
        t = (i + 1) / (n + 1)
        # cubic-bezier(0.7,0,0.3,1)
        tt = t * t * (3 - 2 * t)  # smootherstep approx
        px = int(w * tt)
        if direction == "left":
            # slide left: outgoing moves left, incoming from right
            canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)
            # outgoing
            o = frames_out[min(i, len(frames_out) - 1)]
            in_ = frames_in[min(i, len(frames_in) - 1)]
            # place
            x_o = -px
            x_i = w - px
            # bounds
            # simple: blur horizontally
            L = max(1, int(px / 2)) if px > 0 else 1
            o_b = cv2.blur(o, (L, 1))
            in_b = cv2.blur(in_, (L, 1))
            # compose side by side then crop center
            canvas[:, :w] = o_b
            canvas[:, w:] = in_b
            crop_x = (w * 2 - w) // 2 + ( -px if direction == "left" else px)
            crop_x = max(0, min(w, crop_x))
            frame = canvas[:, crop_x:crop_x + w]
            if frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h))
            out.append(frame)
        else:
            o = frames_out[min(i, len(frames_out) - 1)]
            in_ = frames_in[min(i, len(frames_in) - 1)]
            px = int(w * tt)
            L = max(1, int(px / 2)) if px > 0 else 1
            o_b = cv2.blur(o, (L, 1))
            in_b = cv2.blur(in_, (L, 1))
            canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)
            canvas[:, :w] = o_b
            canvas[:, w:] = in_b
            crop_x = max(0, min(w, px))
            frame = canvas[:, crop_x:crop_x + w]
            if frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h))
            out.append(frame)
    # landing hold
    hold = max(1, int(0.3 * fps))
    for _ in range(min(hold, 3)):
        out.append(frames_in[0].copy() if frames_in else frames_out[-1].copy())
    return out


def mist_overlay(H, W, i):
    # Ultra-smooth low-frequency 2D drifting atmospheric fog (no grid/stripes).
    small_h = max(2, H // 10)
    small_w = max(2, W // 10)
    rng = np.random.default_rng(7000 + i)
    base = rng.normal(0.0, 1.0, (small_h, small_w)).astype(np.float32)
    # layered smooth noise
    for _ in range(3):
        base = cv2.GaussianBlur(base, (0, 0), 3.0)
    fog_small = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    # normalize to 0..1
    lo = float(fog_small.min()); hi = float(fog_small.max())
    fog = (fog_small - lo) / (hi - lo + 1e-9)
    # soft vertical fade ending below bottom 26%
    ys = np.arange(H, dtype=np.float32)
    fade = np.clip((ys - H * 0.74) / (H * 0.26 + 1e-9), 0.0, 1.0)
    # drift
    drift = 0.5 + 0.5 * np.sin(ys / 90.0 + i * 0.012)
    veil = (fog * fade[:, None] * drift[:, None]).astype(np.float32)
    veil = np.clip(veil, 0.0, 0.11).astype(np.float32)
    return veil


def dust_motes(H, W, n=40, seed=2026):
    rng = np.random.default_rng(seed)
    motes = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(n):
        x = int(rng.integers(0, W))
        y = int(rng.integers(0, H))
        r = int(rng.integers(1, 3))
        cv2.circle(motes, (x, y), r, (200, 200, 200), -1, lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(motes, (3, 3), 0)


def vignette(H, W):
    vign = np.zeros((H, W), dtype=np.float32)
    cv2.circle(vign, (W // 2, H // 2), int(min(W, H) * 0.6), 1.0, -1, lineType=cv2.LINE_AA)
    vign = cv2.GaussianBlur(vign, (0, 0), 40)
    vign = (vign * 0.3 + 0.7).astype(np.float32)
    return vign


def particles_list(H, W, n=28, seed=9000):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(n):
        parts.append({
            "x": float(rng.uniform(0, W)),
            "y": float(rng.uniform(0, H)),
            "vx": float(rng.uniform(-0.4, 0.4)),
            "vy": float(rng.uniform(-0.6, -0.1)),
            "r": int(rng.integers(1, 3)),
            "phase": float(rng.uniform(0, 2 * np.pi)),
        })
    return parts, rng


def subtitle_layout(W, H):
    if H > W:
        return {"font_size": 28, "margin_l": 56, "margin_r": 56, "margin_v": 145, "max_chars": 22}
    return {"font_size": 24, "margin_l": 80, "margin_r": 80, "margin_v": 24, "max_chars": 36}


def burn_subtitles_filter(srt_path, W, H):
    path = srt_path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    lay = subtitle_layout(W, H)
    style = (
        "FontName=Noto Sans Devanagari,FontSize=%d,Bold=0,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H00000000,"
        "BorderStyle=1,Outline=1.8,Shadow=0.8,Alignment=2,"
        "MarginL=%d,MarginR=%d,MarginV=%d,WrapStyle=2"
        % (lay["font_size"], lay["margin_l"], lay["margin_r"], lay["margin_v"])
    )
    return "subtitles=filename='%s':force_style='%s'" % (path, style)


def wrap_text(text, max_chars, max_lines=2):
    """Wrap on spaces only (never splits Devanagari conjuncts), max 2 lines."""
    clean = " ".join(str(text or "").split())
    if not clean:
        return ""
    max_chars = max(1, int(max_chars))
    max_lines = max(1, int(max_lines))
    if len(clean) <= max_chars or max_lines == 1:
        return clean
    words = clean.split(" ")
    lines = []
    cur = ""
    for w in words:
        cand = w if not cur else (cur + " " + w)
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) <= max_lines:
        return "\n".join(lines)
    # Hard limit: keep at most max_lines lines, each already <= max_chars.
    lines = lines[:max_lines]
    if len(lines[-1]) + 1 <= max_chars:
        lines[-1] = lines[-1] + "…"
    return "\n".join(lines)


def subtitle_max_chars(W, H):
    return subtitle_layout(W, H)["max_chars"]


def _as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def should_draw_rain(is_indoor, visual_fx):
    """Rain streaks only for outdoor beats whose visual_fx requests rain/storm."""
    if _as_bool(is_indoor):
        return False
    fx = str(visual_fx or "").strip().lower()
    if not fx or fx == "none":
        return False
    return any(tok in fx for tok in ("rain", "storm", "monsoon", "thunder", "tempest"))


def apply_transition_in(frame, prev_frame, t_norm, transition_in):
    """Apply beat-entry transition (whip_pan_left, whip_pan_right, match_cut, dissolve)."""
    kind = str(transition_in or "cut").strip().lower()
    if prev_frame is None or kind in ("", "none", "cut"):
        return frame
    t = max(0.0, min(1.0, float(t_norm)))
    if t >= 1.0:
        return frame
    h, w = frame.shape[:2]
    prev = prev_frame if prev_frame.shape[:2] == (h, w) else fit_cover(prev_frame, w, h)
    e = _ease(t)
    if kind == "dissolve":
        return cv2.addWeighted(prev, 1.0 - e, frame, e, 0)
    if kind == "match_cut":
        blended = prev.astype(np.float32) * (1.0 - e) + frame.astype(np.float32) * e
        return np.clip(blended, 0, 255).astype(np.uint8)
    if kind in ("whip_pan_left", "whip_pan_right"):
        # speed-proportional horizontal directional blur
        px_moved = w * e
        L = max(1, min(115, int(px_moved * 0.85)))
        tt = t * t * (3 - 2 * t)
        shift = int(round(w * tt))
        prev_b = cv2.GaussianBlur(prev, (L | 1, 1), 0) if L > 1 else prev
        cur_b = cv2.GaussianBlur(frame, (L | 1, 1), 0) if L > 1 else frame
        # 32px overlap feather band across splice
        overlap = min(32, w // 4)
        out = np.zeros((h, w, 3), dtype=np.float32)
        if kind == "whip_pan_left":
            for x in range(w):
                po = max(0, min(w - 1, x + shift))
                co = max(0, min(w - 1, x - max(1, w - shift)))
                # feather in overlap region near splice
                base = prev_b[:, po].astype(np.float32) * (1.0 - tt) + cur_b[:, co].astype(np.float32) * tt
                # extra feather within 32px band around center splice
                if abs(x - (w // 2)) < overlap:
                    f = 0.5 + 0.5 * np.cos(np.pi * (x - (w // 2)) / overlap)
                    base = base * f + (prev_b[:, po].astype(np.float32) * 0.5 + cur_b[:, co].astype(np.float32) * 0.5) * (1 - f)
                out[:, x] = base
        else:
            for x in range(w):
                po = max(0, min(w - 1, x - shift))
                co = max(0, min(w - 1, x + max(1, w - shift)))
                base = cur_b[:, co].astype(np.float32) * (1.0 - tt) + prev_b[:, po].astype(np.float32) * tt
                if abs(x - (w // 2)) < overlap:
                    f = 0.5 + 0.5 * np.cos(np.pi * (x - (w // 2)) / overlap)
                    base = base * f + (cur_b[:, co].astype(np.float32) * 0.5 + prev_b[:, po].astype(np.float32) * 0.5) * (1 - f)
                out[:, x] = base
        out = cv2.GaussianBlur(out.astype(np.uint8), (L | 1, 1), 0) if L > 1 else out.astype(np.uint8)
        return np.clip(out, 0, 255).astype(np.uint8)
    return frame


def apply_visual_fx(frame, t_sec, visual_fx):
    """Apply subtle atmospheric visual FX (lantern_flicker, lightning_flash, heartbeat_vignette)."""
    fx = str(visual_fx or "none").strip().lower()
    if fx in ("", "none"):
        return frame
    t = float(t_sec)
    if fx == "lantern_flicker":
        flick = (
            1.0
            + 0.08 * np.sin(2.0 * np.pi * 6.5 * t)
            + 0.05 * np.sin(2.0 * np.pi * 13.7 * t + 1.1)
        )
        out = frame.astype(np.float32)
        out[:, :, 0] *= max(0.75, flick - 0.05)  # B slightly cooler dim
        out[:, :, 1] *= flick                     # G
        out[:, :, 2] *= min(1.22, flick + 0.08)  # R warm lantern glow
        return np.clip(out, 0, 255).astype(np.uint8)
    if fx == "lightning_flash":
        # Crisp 2-frame localized highlight pulse (<= +25% luminance), gamma-protected.
        frame_idx = int(t * 30.0) if t >= 0 else 0
        local = frame_idx % 30
        flash = 0.0
        if local in (0, 1):
            flash = 0.25
        if flash <= 0.001:
            return frame
        out = frame.astype(np.float32)
        # gamma-protected boost: apply in gamma space
        gamma = 2.2
        base = np.power(np.clip(out / 255.0, 0.0, 1.0), 1.0 / gamma)
        boosted = np.clip(base * (1.0 + flash), 0.0, 1.0)
        out = np.power(boosted, gamma) * 255.0
        return np.clip(out, 0, 255).astype(np.uint8)
    if fx == "heartbeat_vignette":
        beat = (t * 1.15) % 1.0
        pulse = float(np.exp(-((beat - 0.15) / 0.06) ** 2) + 0.65 * np.exp(-((beat - 0.32) / 0.07) ** 2))
        pulse = min(1.0, pulse)
        h, w = frame.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        ny = (yy - h * 0.5) / max(1.0, h * 0.5)
        nx = (xx - w * 0.5) / max(1.0, w * 0.5)
        dist = np.clip((nx * nx + ny * ny) * 0.85, 0.0, 1.0).astype(np.float32)
        darken = 1.0 - (0.38 * pulse * dist)
        out = frame.astype(np.float32) * darken[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)
    return frame


def pad_wav_to_frames(wav_path, target_samples, sample_rate=48000):
    """Pad or trim a 16-bit PCM WAV to exact sample length BEFORE ffmpeg mux."""
    with wave.open(wav_path, "rb") as r:
        ch = r.getnchannels()
        raw = r.readframes(r.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1).astype(np.int16)
    target = max(1, int(target_samples))
    if len(arr) < target:
        arr = np.concatenate([arr, np.zeros(target - len(arr), dtype=np.int16)])
    elif len(arr) > target:
        arr = arr[:target]
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(arr.tobytes())
    return target


def probe_media_metrics(out_path):
    """Measure real stream metadata and A/V durations from out_path via ffprobe."""
    pv = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,pix_fmt,r_frame_rate,width,height,duration",
         "-of", "json", out_path],
        capture_output=True, text=True, check=True,
    )
    pa = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name,duration",
         "-of", "json", out_path],
        capture_output=True, text=True, check=True,
    )
    v_info = (json.loads(pv.stdout or "{}").get("streams") or [{}])[0]
    a_info = (json.loads(pa.stdout or "{}").get("streams") or [{}])[0]
    fmt_dur = None
    if not v_info.get("duration") or not a_info.get("duration"):
        pf = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", out_path],
            capture_output=True, text=True, check=True,
        )
        fmt_dur = float((pf.stdout or "0").strip() or 0.0)
    video_ms = float(v_info.get("duration") or fmt_dur or 0.0) * 1000.0
    audio_ms = float(a_info.get("duration") or fmt_dur or 0.0) * 1000.0
    delta_ms = abs(video_ms - audio_ms)
    return v_info, a_info, video_ms, audio_ms, delta_ms
