"""48 kHz float32 audio master for Cinema 2.5D renderer."""
import os, wave, subprocess, shutil, sys
import numpy as np

SR24 = 24000
SR48 = 48000
FPS = 30
SPF48 = 1600
INTER_BEAT_SILENCE_MS = 350
BEAT_FADE_MS = 5

VOICE_GAIN = {
    "whisper": 0.55,
    "low_tense": 0.8,
    "normal": 1.0,
    "intense_loud": 1.25,
    "panic_shout": 1.5,
}


def read_wav_24(path):
    with wave.open(path, "rb") as w:
        ch = w.getnchannels(); width = w.getsampwidth()
        rate = w.getframerate(); frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("expected 16-bit wav")
    arr = np.frombuffer(frames, dtype=np.int16)
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if rate != SR24:
        out_len = max(1, int(round(len(arr) * SR24 / float(rate))))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr.astype(np.float32)).astype(np.int16)
    return arr


def resample_24_to_48(arr):
    arr = np.asarray(arr, dtype=np.float32)
    out_len = max(1, int(round(len(arr) * SR48 / float(SR24))))
    x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def trim_silence(samples, sr=SR48, min_ms=30):
    s = np.asarray(samples, dtype=np.float32)
    if s.size == 0:
        return s
    thr = 0.01 * (np.max(np.abs(s)) + 1e-9)
    mask = np.abs(s) > thr
    if not mask.any():
        return s
    i0 = int(np.argmax(mask))
    i1 = len(s) - int(np.argmax(mask[::-1]))
    return s[i0:i1]


def apply_voice_intensity(samples, intensity):
    g = VOICE_GAIN.get(str(intensity or "normal"), 1.0)
    s = np.asarray(samples, dtype=np.float32) * float(g)
    mag = np.abs(s)
    mask = mag > 0.3
    s[mask] = np.sign(s[mask]) * (0.3 + (mag[mask] - 0.3) / 3.0)
    return np.clip(s, -1.0, 1.0).astype(np.float32)


def hpf_80(samples, sr=SR48):
    rc = 1.0 / (2 * np.pi * 80.0)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    s = np.asarray(samples, dtype=np.float32)
    out = np.zeros_like(s)
    prev_x = 0.0
    prev_y = 0.0
    for i in range(len(s)):
        out[i] = alpha * (prev_y + s[i] - prev_x)
        prev_x = s[i]
        prev_y = out[i]
    return out


def normalize_master(master):
    master = np.asarray(master, dtype=np.float32)
    peak = np.max(np.abs(master)) + 1e-9
    target_peak = 0.891
    if peak > 0:
        master = master * (target_peak / peak)
    rms = np.sqrt(np.mean(master ** 2) + 1e-12)
    target_rms = 0.2
    if rms > 0:
        master = master * (target_rms / rms)
    peak2 = np.max(np.abs(master)) + 1e-9
    if peak2 > target_peak:
        master = master * (target_peak / peak2)
    return np.clip(master, -1.0, 1.0).astype(np.float32)


def room_tone(n, sr=SR48, seed=7):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    k = 63
    kernel = np.ones(k, dtype=np.float32) / k
    rt = np.convolve(noise, kernel, mode="same")
    rt = rt / (np.max(np.abs(rt)) + 1e-9)
    level = 10 ** (-31.0 / 20.0)
    return (rt * level).astype(np.float32)


def _lowpass(samples, cutoff, sr=SR48):
    # simple moving-average lowpass
    n = max(1, int(sr / max(1.0, cutoff)))
    kernel = np.ones(n, dtype=np.float32) / n
    return np.convolve(samples, kernel, mode="same").astype(np.float32)


def _highpass(samples, cutoff, sr=SR48):
    return (samples - _lowpass(samples, cutoff, sr)).astype(np.float32)


def _bandpass(samples, lo, hi, sr=SR48):
    return _lowpass(_highpass(samples, lo, sr), hi, sr)


def _pink_noise(n, seed=1):
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, n).astype(np.float32)
    # 1/f-ish via cumulative-ish filter
    b = np.zeros(n, dtype=np.float32)
    acc = 0.0
    for i in range(n):
        acc = 0.99 * acc + white[i]
        b[i] = acc
    b = b / (np.max(np.abs(b)) + 1e-9)
    return b


def synth_bgm(mode, n, sr=SR48, volume="low", seed=2027):
    mode = (mode or "cinematic_dark").strip().lower()
    if mode in ("off",) or volume == "off":
        return None
    t = np.arange(n, dtype=np.float32) / float(sr)
    if mode == "cinematic_dark":
        # deeply low-passed warm dark sub-drone + slow 0.05 Hz swell, zero high-mid
        sub = (0.22 * np.sin(2 * np.pi * 48.0 * t)
               + 0.12 * np.sin(2 * np.pi * 62.0 * t))
        bed = _lowpass(sub, 300.0, sr)
        swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * t)
        bed = bed * (0.7 + 0.3 * swell)
    elif mode == "mystery_rain":
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        # brown-ish
        brown = np.cumsum(noise).astype(np.float32)
        brown = brown / (np.max(np.abs(brown)) + 1e-9)
        bed = _lowpass(brown, 900.0, sr) * 0.18
        # slow drift envelope
        drift = 0.6 + 0.4 * np.sin(2 * np.pi * 0.03 * t)
        bed = bed * drift
    elif mode == "emotional_soft":
        sub = (0.18 * np.sin(2 * np.pi * 55.0 * t)
               + 0.10 * np.sin(2 * np.pi * 73.0 * t))
        bed = _lowpass(sub, 380.0, sr)
        swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.04 * t)
        bed = bed * (0.75 + 0.25 * swell)
    elif mode == "custom":
        return None  # handled by caller with bgm_url
    else:
        # default cinematic_dark
        sub = (0.22 * np.sin(2 * np.pi * 48.0 * t)
               + 0.12 * np.sin(2 * np.pi * 62.0 * t))
        bed = _lowpass(sub, 300.0, sr)
        swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * t)
        bed = bed * (0.7 + 0.3 * swell)
    bed = np.asarray(bed, dtype=np.float32)
    peak = np.max(np.abs(bed)) + 1e-9
    if peak > 0.5:
        bed = bed * (0.5 / peak)
    return bed.astype(np.float32)


def _decode_custom_bgm(bgm_url, total48, sr=SR48):
    # returns np array or None
    try:
        if not bgm_url:
            return None
        if os.path.exists(str(bgm_url)):
            path = str(bgm_url)
        else:
            # download to temp
            import tempfile, urllib.request
            fd, path = tempfile.mkstemp(suffix=".audio")
            os.close(fd)
            urllib.request.urlretrieve(str(bgm_url), path)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path,
                              "-f", "s16le", "-acodec", "pcm_s16le",
                              "-ar", str(sr), "-ac", "1", "pipe:1"],
                             check=True, capture_output=True).stdout
        bgm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if len(bgm) == 0:
            return None
        # seamless loop with 3.0s crossfade
        cross = int(sr * 3.0)
        if len(bgm) > cross * 2:
            head = bgm[:cross].copy()
            tail = bgm[-cross:].copy()
            blend = tail * np.linspace(1.0, 0.0, cross) + head * np.linspace(0.0, 1.0, cross)
            body = bgm[cross:-cross] if len(bgm) > 2 * cross else bgm
            bgm = np.concatenate([body, blend])
        reps = int(np.ceil(total48 / float(len(bgm)))) if len(bgm) else 1
        bgm = np.tile(bgm, reps)[:total48]
        return bgm.astype(np.float32)
    except Exception:
        return None


def sfx_for_cue(cue, sr=SR48, n=0):
    if cue == "none":
        return np.zeros(0, dtype=np.float32)
    if cue == "whip_whoosh":
        m = int(sr * 0.22)
        rng = np.random.default_rng(1)
        noise = rng.normal(0.0, 1.0, m).astype(np.float32)
        bp = _bandpass(noise, 220.0, 1200.0, sr)
        env = np.linspace(1.0, 0.0, m, dtype=np.float32) ** 1.5
        return (bp * env * 0.35).astype(np.float32)
    if cue in ("bass_boom", "heartbeat_rise"):
        m = int(sr * 0.4)
        t = np.arange(m, dtype=np.float32) / sr
        return (np.sin(2 * np.pi * 60.0 * t) * np.exp(-t * 6) * 0.6).astype(np.float32)
    if cue in ("impact", "reveal"):
        m = int(sr * 0.35)
        t = np.arange(m, dtype=np.float32) / sr
        thud = np.sin(2 * np.pi * 60.0 * t) * np.exp(-t * 8)
        noise = np.random.default_rng(2).normal(0.0, 1.0, m).astype(np.float32)
        thud = thud + _lowpass(noise, 110.0, sr) * 0.15
        return (thud * 0.6).astype(np.float32)
    if cue == "riser":
        m = int(sr * 0.5)
        t = np.arange(m, dtype=np.float32) / sr
        sub = np.sin(2 * np.pi * 60.0 * t) * np.linspace(0.2, 1.0, m)
        wind = np.random.default_rng(3).normal(0.0, 1.0, m).astype(np.float32)
        wind = _lowpass(wind, 400.0, sr) * np.linspace(0.1, 0.6, m)
        return ((sub + wind) * 0.4).astype(np.float32)
    # tension_sting: low sub rumble only
    m = int(sr * 0.4)
    t = np.arange(m, dtype=np.float32) / sr
    return (np.sin(2 * np.pi * 55.0 * t) * np.exp(-t * 6) * 0.4).astype(np.float32)


def frame_rms_48(path, spf, sr=SR48):
    try:
        with wave.open(str(path), "rb") as w:
            raw = w.readframes(w.getnframes())
            ch = w.getnchannels()
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        arr = arr / 32768.0
    except Exception:
        return []
    n_frames = len(arr) // spf
    out = []
    for i in range(n_frames):
        seg = arr[i * spf:(i + 1) * spf]
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12)) if seg.size else 0.0
        out.append(rms)
    return out


def _beat_duration_ms(beat):
    try:
        return max(1.0, float(beat.get("duration_ms", 1516)))
    except (TypeError, ValueError):
        return 1516.0


def build_master_wav(beats, out_path, enable_ambient=True, bgm_path=None,
                     voice_intensity_default="normal", bgm_mode="cinematic_dark",
                     bgm_volume="low", bgm_url=None):
    gap24 = int(SR24 * INTER_BEAT_SILENCE_MS / 1000.0)
    total24 = 0
    beat_samples24 = []
    speech_spans48 = []
    beat_starts48 = []
    for beat in beats:
        dur_ms = _beat_duration_ms(beat)
        n24 = max(1, int(SR24 * dur_ms / 1000.0))
        beat_samples24.append(n24)
        total24 += n24 + gap24
    total48 = total24 * 2
    master = np.zeros(total48, dtype=np.float32)

    cursor48 = 0
    for idx, beat in enumerate(beats):
        beat_starts48.append(cursor48)
        audio_path = beat.get("audio_path") or beat.get("audio")
        if audio_path and os.path.exists(str(audio_path)):
            try:
                arr24 = read_wav_24(str(audio_path))
            except Exception:
                n = max(1, int(SR24 * _beat_duration_ms(beat) / 1000.0))
                t = np.arange(n) / SR24
                arr24 = (np.sin(2 * np.pi * 440.0 * t) * 8000).astype(np.int16)
        else:
            n = max(1, int(SR24 * _beat_duration_ms(beat) / 1000.0))
            t = np.arange(n) / SR24
            arr24 = (np.sin(2 * np.pi * 440.0 * t) * 8000).astype(np.int16)
        f32 = (arr24.astype(np.float32) / 32768.0)
        f32 = resample_24_to_48(f32)
        f32 = trim_silence(f32, SR48, 30)
        vi = beat.get("voice_intensity", voice_intensity_default)
        f32 = apply_voice_intensity(f32, vi)
        fade = int(SR48 * 0.005)
        if len(f32) > 2 * fade:
            f32[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            f32[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        ae = beat.get("audio_edit") or {}
        j_lead = 0
        l_trail = 0
        try:
            j_lead = int(ae.get("j_cut_lead_ms", 0))
        except (TypeError, ValueError):
            j_lead = 0
        try:
            l_trail = int(ae.get("l_cut_trail_ms", 0))
        except (TypeError, ValueError):
            l_trail = 0
        j_lead = max(0, min(500, j_lead))
        l_trail = max(0, min(500, l_trail))
        dur48 = int(SR48 * _beat_duration_ms(beat) / 1000.0)
        gap48 = int(SR48 * INTER_BEAT_SILENCE_MS / 1000.0)
        nominal_end = cursor48 + dur48
        lead_samples = int(SR48 * j_lead / 1000.0)
        trail_samples = int(SR48 * l_trail / 1000.0)
        start = max(0, cursor48 - lead_samples)
        max_end = min(total48, nominal_end + trail_samples)
        end = min(max_end, start + len(f32))
        seg = f32[:max(0, end - start)].copy()
        if seg.size > 0 and trail_samples > 0 and end > nominal_end:
            tail_fade = min(len(seg), max(1, end - nominal_end))
            seg[-tail_fade:] *= np.linspace(1.0, 0.0, tail_fade, dtype=np.float32)
        if seg.size > 0:
            mix_end = min(total48, start + len(seg))
            master[start:mix_end] += seg[:mix_end - start]
        # l-cut trail: bleed tail audio into the gap
        if trail_samples > 0:
            tail_len = min(trail_samples, len(f32), total48 - nominal_end)
            if tail_len > 0:
                tail_seg = f32[-tail_len:].copy() if len(f32) >= tail_len else f32.copy()
                if len(tail_seg) < tail_len:
                    tail_seg = np.pad(tail_seg, (tail_len - len(tail_seg), 0))
                fade_n = min(tail_len, int(SR48 * 0.1))
                if fade_n > 1:
                    tail_seg[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                te = min(total48, nominal_end + tail_len)
                master[nominal_end:te] += tail_seg[:te - nominal_end] * 0.6
        speech_spans48.append((start, end))
        cursor48 += dur48 + gap48

    master = master + room_tone(total48, SR48, 7)

    # BGM
    bgm = None
    effective_mode = bgm_mode or "cinematic_dark"
    if bgm_volume == "off" or effective_mode == "off":
        bgm = None
    elif effective_mode == "custom":
        url = bgm_url or bgm_path
        bgm = _decode_custom_bgm(url, total48, SR48)
        if bgm is None:
            bgm = synth_bgm("cinematic_dark", total48, SR48, "low", 2027)
    else:
        if enable_ambient is False or str(enable_ambient).lower() in ("false", "0", "no", "off"):
            bgm = None
        else:
            bgm = synth_bgm(effective_mode, total48, SR48, bgm_volume, 2027)

    if bgm is not None:
        # ducking envelope with 250ms attack/release
        pause_level = {"low": 10 ** (-16 / 20.0), "medium": 10 ** (-12 / 20.0)}.get(bgm_volume, 0.158)
        speech_level = {"low": 10 ** (-24 / 20.0), "medium": 10 ** (-18 / 20.0)}.get(bgm_volume, 0.063)
        if bgm_volume == "off":
            pause_level = 0.0
            speech_level = 0.0
        gain = np.full(total48, pause_level, dtype=np.float32)
        for s, e in speech_spans48:
            s = max(0, min(total48, s)); e = max(s, min(total48, e))
            gain[s:e] = speech_level
        # smooth 250ms
        win = max(1, int(SR48 * 0.25))
        kernel = np.ones(win, dtype=np.float32) / win
        gain = np.convolve(gain, kernel, mode="same").astype(np.float32)
        master = master + bgm * gain

    # sfx placement (none added here; cues handled by caller if needed)

    # SFX mixing
    for idx, beat in enumerate(beats):
        cue = beat.get("sfx_cue", "none")
        if cue and cue != "none":
            sfx = sfx_for_cue(cue, SR48)
            if sfx.size == 0:
                continue
            pos = max(0, beat_starts48[idx] - 2 * SPF48)
            end = min(total48, pos + len(sfx))
            if end > pos:
                seg = (sfx[:end - pos] * 0.45).astype(np.float32)
                sfade = min(len(seg), int(SR48 * 0.01))
                if sfade > 1:
                    seg[:sfade] *= np.linspace(0.0, 1.0, sfade, dtype=np.float32)
                    seg[-sfade:] *= np.linspace(1.0, 0.0, sfade, dtype=np.float32)
                master[pos:end] += seg

    master = hpf_80(master, SR48)
    master = normalize_master(master)

    pcm = np.clip(master * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR48)
        w.writeframes(pcm.tobytes())
    return out_path, total48, total24, beat_samples24, speech_spans48