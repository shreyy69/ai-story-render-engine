#!/usr/bin/env python3
"""Off-phone 2.5D render engine orchestrator."""
import argparse, json, os, shutil, subprocess, sys, tempfile, wave
import cv2, numpy as np

import audio_master as am
import cinema_fx as cx
import rack_focus as rf

SAMPLE_RATE = 24000
FPS = 30
SAMPLES_PER_FRAME = 800
INTER_BEAT_SILENCE_MS = 350
DISSOLVE_FRAMES = 8
OVERSCAN = 0.14

ASPECT_DIMENSIONS = {"16:9": (1280, 720), "9:16": (720, 1280)}
DEFAULT_ASPECT = "16:9"

LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"
VIDEO_ENCODE_ARGS = [
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
    "-maxrate", "3500k", "-bufsize", "7000k",
    "-pix_fmt", "yuv420p", "-g", "60",
]

MOTION_CYCLE = ["slow_push_in", "dramatic_pull_back", "pan_left_to_right",
                "pan_right_to_left", "handheld_suspense"]


def read_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_aspect_ratio(value, default=DEFAULT_ASPECT):
    raw = str(value or "").strip().lower()
    if raw in ("9:16", "9x16", "vertical", "portrait"):
        return "9:16"
    if raw in ("16:9", "16x9", "landscape", "horizontal"):
        return "16:9"
    return default


def resolve_aspect_ratio(manifest, cli_aspect=None):
    if cli_aspect:
        return normalize_aspect_ratio(cli_aspect)
    return normalize_aspect_ratio(manifest.get("aspect_ratio"), DEFAULT_ASPECT)


def resolve_dimensions(aspect_ratio):
    w, h = ASPECT_DIMENSIONS.get(normalize_aspect_ratio(aspect_ratio), ASPECT_DIMENSIONS[DEFAULT_ASPECT])
    return int(w // 2 * 2), int(h // 2 * 2)


def _beat_duration_ms(beat):
    try:
        return max(1.0, float(beat.get("duration_ms", 1516)))
    except (TypeError, ValueError):
        return 1516.0


def silence_samples():
    return int(SAMPLE_RATE * INTER_BEAT_SILENCE_MS / 1000.0)


def read_wav_mono_24k(path):
    return am.read_wav_24(path)


def write_wav_mono_24k(path, samples):
    arr = np.asarray(samples, dtype=np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
        w.writeframes(arr.tobytes())
    return path


def assemble_audio(beats, out_path):
    # keep 24k assembly for timeline compat
    chunks = []; beat_samples = []; speech_spans = []; gap = silence_samples(); cursor = 0
    for beat in beats:
        audio_path = beat.get("audio_path") or beat.get("audio")
        if audio_path and os.path.exists(str(audio_path)):
            try:
                arr = am.read_wav_24(str(audio_path))
            except Exception:
                arr = _synth_beat(beat)
        else:
            arr = _synth_beat(beat)
        if len(arr) == 0:
            arr = np.zeros(1, dtype=np.int16)
        beat_samples.append(len(arr))
        speech_spans.append((cursor, cursor + len(arr)))
        chunks.append(arr)
        chunks.append(np.zeros(gap, dtype=np.int16))
        cursor += len(arr) + gap
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    write_wav_mono_24k(out_path, audio)
    return out_path, len(audio), beat_samples, speech_spans


def _synth_beat(beat):
    n = max(1, int(SAMPLE_RATE * _beat_duration_ms(beat) / 1000.0))
    t = np.arange(n) / float(SAMPLE_RATE)
    return (np.sin(2 * np.pi * 440.0 * t) * 8000).astype(np.int16)


def compute_beat_timeline(beat_samples, gap_samples=None):
    gap = silence_samples() if gap_samples is None else int(gap_samples)
    starts = []; ends = []; cursor = 0
    for n in beat_samples:
        n = int(n)
        starts.append(cursor); cursor += n; ends.append(cursor); cursor += gap
    return starts, ends, cursor


def cumulative_frame_clock(sample_counts, samples_per_frame=SAMPLES_PER_FRAME):
    cum = 0; prev = 0; out = []
    for count in sample_counts:
        cum += int(count)
        fb = int(round(cum / float(samples_per_frame)))
        if fb <= prev and count > 0:
            fb = prev + 1
        out.append(fb - prev); prev = fb
    return out


def srt_timestamp(ms):
    ms = max(0, int(round(ms)))
    hours = ms // 3600000; ms %= 3600000
    minutes = ms // 60000; ms %= 60000
    seconds = ms // 1000; millis = ms % 1000
    return "%02d:%02d:%02d,%03d" % (hours, minutes, seconds, millis)


def build_srt(beat_texts, starts_samples, ends_samples, max_chars=None, max_lines=2):
    lines = []; index = 1
    for i, text in enumerate(beat_texts):
        clean = " ".join(str(text or "").split())
        if not clean:
            continue
        if max_chars:
            clean = cx.wrap_text(clean, max_chars, max_lines)
        start_ms = starts_samples[i] * 1000.0 / SAMPLE_RATE
        end_ms = ends_samples[i] * 1000.0 / SAMPLE_RATE
        if end_ms <= start_ms:
            end_ms = start_ms + 1000.0 / FPS
        lines.append(str(index))
        lines.append("%s --> %s" % (srt_timestamp(start_ms), srt_timestamp(end_ms)))
        lines.append(clean); lines.append(""); index += 1
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


def subtitle_text_for_beat(beat):
    return str(beat.get("subtitle_text") or beat.get("hindi_narration") or "").strip()


def fit_cover(img, target_w, target_h):
    return cx.fit_cover(img, target_w, target_h)


def prepare_overscan_frame(img, W, H, overscan=OVERSCAN):
    over, ow, oh = cx.prepare_overscan(img, W, H, overscan)
    return over, ow, oh


def _camera_transform(motion, t):
    return cx.camera_transform(motion, t)


def _mist_overlay(H, W, i):
    return cx.mist_overlay(H, W, i)


def _vignette(H, W):
    return cx.vignette(H, W)


def _dust_motes(H, W, n=40):
    return cx.dust_motes(H, W, n)


def iter_beat_frames(img, W, H, n_frames, mode="cinematic_fast", depth_model_path=None,
                     beat_index=0, camera_motion=None, beat=None, rms_values=None,
                     prev_frame=None):
    if n_frames <= 0:
        return
    over, over_w, over_h = prepare_overscan_frame(img, W, H)
    vign = _vignette(H, W)
    dust = _dust_motes(H, W)
    depth = rf.compute_depth(over, depth_model_path) if mode == "ultra_25d" else None
    motion = camera_motion or MOTION_CYCLE[beat_index % len(MOTION_CYCLE)]
    rng = np.random.default_rng(9000 + beat_index)
    parts, _ = cx.particles_list(H, W, 60, 9000 + beat_index)
    for p in parts:
        p["vx"] *= 6.0; p["vy"] *= 6.0; p["r"] = max(3, p["r"] + 2)
    if depth is not None:
        d_fg = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR)
        fg_mask = np.clip((d_fg - 0.55) / 0.35, 0.0, 1.0).astype(np.float32)
    else:
        fg_mask = np.zeros((H, W), dtype=np.float32)
        cv2.ellipse(fg_mask, (W // 2, int(H * 0.6)), (int(W * 0.18), int(H * 0.32)), 0, 0, 360, 1.0, -1)
    fg_mask = cv2.GaussianBlur(fg_mask, (0, 0), 8)
    rms_seq = rms_values or [0.0] * n_frames
    fc = beat.get("focus_cue") if beat else None
    vfx = beat.get("visual_fx") if beat else None
    trans_in = beat.get("transition_in") if beat else None
    is_indoor = cx._as_bool(beat.get("is_indoor", False)) if beat else False
    draw_rain = (beat is not None) and cx.should_draw_rain(is_indoor, vfx)
    trans_frames = min(DISSOLVE_FRAMES, n_frames)
    for i in range(n_frames):
        t = i / float(max(1, n_frames - 1))
        zoom, pan_x, pan_y = _camera_transform(motion, t)
        if mode == "ultra_25d" and depth is not None:
            amp_x = 12.0 * float(np.sin(2.0 * np.pi * t * 0.5))
            amp_y = 6.0 * float(np.sin(2.0 * np.pi * t * 0.3))
            d = depth if depth.shape[:2] == (over_h, over_w) else cv2.resize(depth, (over_w, over_h))
            bx, by = np.meshgrid(np.arange(over_w, dtype=np.float32), np.arange(over_h, dtype=np.float32))
            warped = cv2.remap(over, np.clip(bx + d * amp_x, 0, over_w - 1).astype(np.float32),
                               np.clip(by + d * amp_y, 0, over_h - 1).astype(np.float32),
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        else:
            warped = over.copy()
        if mode == "ultra_25d" and depth is not None and fc in ("rack_fg_to_bg", "rack_bg_to_fg"):
            focus = (0.8 * t) if fc == "rack_fg_to_bg" else (1.0 - 0.8 * t)
            warped, _ = rf.apply_rack_focus_frame(warped, cv2.resize(depth, (over_w, over_h)), focus)
        cw = max(1.0, over_w / zoom); ch = max(1.0, over_h / zoom)
        cx_ = max(0.0, min(over_w - cw, over_w / 2.0 + pan_x - cw / 2.0))
        cy_ = max(0.0, min(over_h - ch, over_h / 2.0 + pan_y - ch / 2.0))
        x0i, y0i = int(round(cx_)), int(round(cy_))
        x1i, y1i = min(over_w, max(x0i + 1, int(round(cx_ + cw)))), min(over_h, max(y0i + 1, int(round(cy_ + ch))))
        frame = cv2.resize(warped[y0i:y1i, x0i:x1i], (W, H), interpolation=cv2.INTER_LINEAR)
        if motion == "dutch_tilt":
            frame = cx.dutch_angle(frame, 6.0)
        frame = (frame.astype(np.float32) * vign[:, :, None]).astype(np.uint8)
        mist = cx.mist_overlay(H, W, i)
        frame_f = frame.astype(np.float32)
        for c, mc in enumerate((180.0, 190.0, 200.0)):
            frame_f[:, :, c] = frame_f[:, :, c] * (1.0 - mist) + mc * mist
        frame = np.clip(frame_f, 0, 255).astype(np.uint8)
        if draw_rain:
            p_layer = np.zeros_like(frame)
            for p in parts:
                glow = 0.55 + 0.35 * np.sin(2 * np.pi * (i / max(1, n_frames)) + p["phase"])
                x = int(p["x"]) % W
                y = int(p["y"]) % H
                x2 = int(round(x - p["vx"] * 1.6))
                y2 = int(round(y - p["vy"] * 2.2))
                cv2.line(p_layer, (x, y), (x2, y2),
                         (int(205 * glow), int(195 * glow), int(175 * glow)), 1, lineType=cv2.LINE_AA)
                p["x"] += p["vx"]; p["y"] += p["vy"]
                if p["y"] >= H:
                    p["y"] = 0.0; p["x"] = float(rng.uniform(0, W))
            frame = cv2.addWeighted(frame, 1.0, p_layer, 0.55, 0)
        frame = cv2.addWeighted(frame, 1.0, dust, 0.06, 0)
        grain = np.random.default_rng(1000 + beat_index * 100 + i).normal(0, 12, (H, W, 3)).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + grain, 0, 255).astype(np.uint8)
        if beat is not None:
            frame = rf.foreground_micro_act(frame, fg_mask, rms_seq[i] if i < len(rms_seq) else 0.0, t * n_frames / FPS)
        if vfx:
            frame = cx.apply_visual_fx(frame, i / float(FPS), vfx)
        if prev_frame is not None and trans_in and i < trans_frames:
            frame = cx.apply_transition_in(frame, prev_frame, i / float(max(1, trans_frames - 1)), trans_in)
        yield frame


def _subtitle_filter(srt_path, W, H):
    return cx.burn_subtitles_filter(srt_path, W, H)


def render_story(manifest, out_path, mode="cinematic_fast", cli_aspect=None, depth_model_path=None):
    aspect = resolve_aspect_ratio(manifest, cli_aspect)
    W, H = resolve_dimensions(aspect)
    beats = manifest.get("beats") or []
    images = manifest.get("images") or []
    if not beats:
        beats = [{"duration_ms": 1516} for _ in range(5)]
    if not images:
        images = [None] * len(beats)

    tmpdir = tempfile.mkdtemp(prefix="parallax_render_")
    try:
        raw_audio = os.path.join(tmpdir, "master_raw.wav")
        _, total_samples, beat_samples, speech_spans = assemble_audio(beats, raw_audio)

        bgm_path = manifest.get("bgm_path") or manifest.get("bgm_url")
        bgm_mode = manifest.get("bgm_mode", "cinematic_dark")
        bgm_volume = manifest.get("bgm_volume", "low")
        bgm_url = manifest.get("bgm_url") or manifest.get("bgm_path")
        enable_ambient = manifest.get("enable_ambient_bgm", True)
        ambient_enabled = not (enable_ambient is False or str(enable_ambient).lower() in ("false", "0", "no", "off"))

        # build 48k master via audio_master
        final_audio_48 = os.path.join(tmpdir, "master_48.wav")
        try:
            am.build_master_wav(beats, final_audio_48,
                                enable_ambient=ambient_enabled,
                                bgm_path=bgm_path,
                                bgm_mode=bgm_mode,
                                bgm_volume=bgm_volume,
                                bgm_url=bgm_url)
        except Exception as exc:
            print("WARNING audio_master failed, fallback 24k:", exc, file=sys.stderr)
            # fallback: upsample 24k
            arr24 = am.read_wav_24(raw_audio)
            arr48 = am.resample_24_to_48(arr24.astype(np.float32) / 32768.0)
            pcm = np.clip(arr48 * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(final_audio_48, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(am.SR48)
                w.writeframes(pcm.tobytes())
        final_audio = final_audio_48

        starts, ends, _ = compute_beat_timeline(beat_samples)
        texts = [subtitle_text_for_beat(b) for b in beats]
        srt_path = os.path.splitext(out_path)[0] + ".srt"
        if any(texts):
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(build_srt(texts, starts, ends, max_chars=cx.subtitle_max_chars(W, H), max_lines=2))
        else:
            srt_path = None

        manifest_burn = manifest.get("burn_subtitles", None)
        if manifest_burn is None:
            burn_subtitles = any(texts)
        else:
            burn_subtitles = bool(manifest_burn)

        sample_counts = [n + silence_samples() for n in beat_samples]
        frame_counts = cumulative_frame_clock(sample_counts)
        expected_frames = sum(frame_counts) if frame_counts else int(round(total_samples / float(SAMPLES_PER_FRAME)))
        cx.pad_wav_to_frames(final_audio, expected_frames * am.SPF48, am.SR48)
        master_rms = am.frame_rms_48(final_audio, am.SPF48)

        ffmpeg_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
            "-i", "pipe:0",
            "-i", final_audio,
        ]
        if burn_subtitles and srt_path and os.path.exists(srt_path):
            ffmpeg_cmd += ["-vf", _subtitle_filter(srt_path, W, H)]
        ffmpeg_cmd += list(VIDEO_ENCODE_ARGS) + [
            "-r", str(FPS), "-fps_mode", "cfr",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(am.SR48),
            "-movflags", "+faststart",
            out_path,
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        written_frames = 0
        prev_frame = None
        global_frame = 0
        try:
            for idx, beat in enumerate(beats):
                frame_count = frame_counts[idx] if idx < len(frame_counts) else 0
                if frame_count <= 0:
                    continue
                rms_slice = master_rms[global_frame:global_frame + frame_count]
                if len(rms_slice) < frame_count:
                    rms_slice = list(rms_slice) + [0.0] * (frame_count - len(rms_slice))
                global_frame += frame_count
                img_path = beat.get("image") or beat.get("image_path")
                if not img_path and idx < len(images):
                    img_path = images[idx]
                img = cv2.imread(str(img_path)) if img_path and os.path.exists(str(img_path)) else None
                if img is None:
                    img = np.zeros((H, W, 3), dtype=np.uint8)
                    img[:] = (40, 40, 60)
                camera_motion = beat.get("camera_motion") or beat.get("motion")
                last_frame = None
                for frame in iter_beat_frames(img, W, H, frame_count, mode,
                                             depth_model_path, beat_index=idx,
                                             camera_motion=camera_motion, beat=beat,
                                             rms_values=rms_slice,
                                             prev_frame=prev_frame):
                    proc.stdin.write(frame.tobytes())
                    last_frame = frame
                    written_frames += 1
                if last_frame is not None:
                    prev_frame = last_frame
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", "replace")
            rc = proc.wait()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            raise
        if rc != 0:
            print("ffmpeg failed (%s): %s" % (rc, stderr), file=sys.stderr)
            raise SystemExit(1)

        # Real ffprobe-measured stream metadata & A/V sync delta
        stream_info, audio_info, video_ms, audio_ms, delta = cx.probe_media_metrics(out_path)
        v_fps = stream_info.get("r_frame_rate", "")
        if v_fps != "30/1":
            raise RuntimeError("CFR mismatch: %s" % v_fps)
        if stream_info.get("codec_name") != "h264" or stream_info.get("pix_fmt") != "yuv420p":
            raise RuntimeError("Unexpected video codec: %s" % stream_info)
        if int(stream_info.get("width", 0)) != W or int(stream_info.get("height", 0)) != H:
            raise RuntimeError("Unexpected dimensions: %s" % stream_info)
        if audio_info.get("codec_name") != "aac":
            raise RuntimeError("Unexpected audio codec: %s" % audio_info.get("codec_name"))
        if delta > 34.0:
            raise RuntimeError("A/V delta %.2fms > 34ms" % delta)

        print("rendered", out_path)
        print("aspect", aspect, "size", "%dx%d" % (W, H),
              "frames", written_frames, "expected_frames", expected_frames,
              "audio_ms", round(audio_ms, 2), "video_ms", round(video_ms, 2),
              "delta_ms", round(delta, 2))
        if srt_path:
            print("srt", srt_path)
        return {"out": out_path, "srt": srt_path, "width": W, "height": H,
                "frames": written_frames, "audio_ms": audio_ms, "video_ms": video_ms}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="cinematic_fast", choices=["ultra_25d", "cinematic_fast"])
    ap.add_argument("--depth-model", default=None)
    ap.add_argument("--aspect-ratio", default=None, choices=["16:9", "9:16"])
    args = ap.parse_args()
    manifest = read_manifest(args.manifest)
    render_story(manifest, args.out, mode=args.mode, cli_aspect=args.aspect_ratio,
                 depth_model_path=args.depth_model)


if __name__ == "__main__":
    main()
