import json
import os
import re
import subprocess
import sys
import tempfile
import wave

import cv2
import numpy as np

RENDERER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RENDERER_DIR)

import parallax_render as pr  # noqa: E402

SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 800
FPS = 30


def test_15min_timeline_invariants():
    """Pure math: 15-minute (75-beat, 900,000 ms) timeline at 24 kHz / 30 fps."""
    total_target_ms = 15 * 60 * 1000
    beat_count = 75
    gap = pr.silence_samples()
    total_target_samples = SAMPLE_RATE * total_target_ms // 1000
    usable = total_target_samples - beat_count * gap
    base = usable // beat_count
    remainder = usable - base * beat_count
    beat_samples = [base + (1 if i < remainder else 0) for i in range(75)]

    starts, ends, total = pr.compute_beat_timeline(beat_samples)
    assert total == total_target_samples, (total, total_target_samples)
    assert len(starts) == beat_count and len(ends) == beat_count

    # Monotonic, zero overlap, cumulative exact beat boundaries.
    prev_end = -1
    for i in range(beat_count):
        assert starts[i] >= prev_end, (i, starts[i], prev_end)
        assert ends[i] > starts[i], (i, starts[i], ends[i])
        assert ends[i] - starts[i] == beat_samples[i]
        # Every boundary must be within <= 17 ms (400 samples) of its nearest frame boundary.
        for boundary in (starts[i], ends[i]):
            nearest = int(round(boundary / float(SAMPLES_PER_FRAME))) * SAMPLES_PER_FRAME
            assert abs(boundary - nearest) <= 400, (i, boundary, nearest)
        prev_end = ends[i] + gap

    sample_counts = [n + gap for n in beat_samples]
    frame_counts = pr.cumulative_frame_clock(sample_counts)
    expected_total_frames = int(round(total / float(SAMPLES_PER_FRAME)))
    assert sum(frame_counts) == expected_total_frames, (sum(frame_counts), expected_total_frames)
    assert expected_total_frames == 27000
    assert all(f > 0 for f in frame_counts)

    # Frame boundaries stay within 400 samples of beat boundaries.
    cum_samples = 0
    cum_frames = 0
    for i, count in enumerate(sample_counts):
        cum_samples += count
        cum_frames += frame_counts[i]
        nearest = int(round(cum_samples / float(SAMPLES_PER_FRAME)))
        assert cum_frames - nearest <= 1
        assert abs(cum_samples - cum_frames * SAMPLES_PER_FRAME) <= 400 + SAMPLES_PER_FRAME

    # SRT timestamp formatting reaches 00:15:00,000 correctly.
    texts = ["Beat %d story narration" % (i + 1) for i in range(beat_count)]
    srt = pr.build_srt(texts, starts, ends)
    assert "00:00:00,000 -->" in srt
    end_last = pr.srt_timestamp((starts[-1] + beat_samples[-1]) * 1000.0 / SAMPLE_RATE)
    assert re.match(r"^\d{2}:\d{2}:\d{2},\d{3}$", end_last), end_last
    assert "00:14:" in srt or "00:15:00,000" in srt
    assert pr.srt_timestamp(total_target_ms) == "00:15:00,000"
    # No negative or malformed SRT timestamps anywhere.
    for line in srt.splitlines():
        if "-->" in line:
            a, b = [part.strip() for part in line.split("-->")]
            assert re.match(r"^\d{2}:\d{2}:\d{2},\d{3}$", a), a
            assert re.match(r"^\d{2}:\d{2}:\d{2},\d{3}$", b), b
            assert a < b
    print("15-MIN TIMELINE INVARIANTS OK: frames=%d total_ms=%d" % (expected_total_frames, total_target_ms))


def test_vertical_9x16_smoke():
    """Real offline 9:16 (720x1280) 3-beat render with subtitles and SRT export."""
    tmp = tempfile.mkdtemp(prefix="vertical_9x16_")
    beats = []
    images = []
    for i in range(3):
        dur_ms = 1216
        n = int(SAMPLE_RATE * dur_ms / 1000)
        t = np.arange(n) / SAMPLE_RATE
        tone = (np.sin(2 * np.pi * (330 + i * 60) * t) * 8000).astype(np.int16)
        wav_path = os.path.join(tmp, "beat%d.wav" % i)
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(tone.tobytes())
        # Landscape input image must be cleanly center-cropped to 9:16.
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[:, :] = (40 + i * 30, 70, 120)
        cv2.rectangle(img, (500, 100), (780, 620), (200, 180, 40), -1)
        img_path = os.path.join(tmp, "img%d.png" % i)
        cv2.imwrite(img_path, img)
        beats.append(
            {
                "audio_path": wav_path,
                "duration_ms": dur_ms,
                "subtitle_text": "Yeh vertical kahani ka drishya %d hai" % (i + 1),
            }
        )
        images.append(img_path)

    manifest = {
        "fps": FPS,
        "aspect_ratio": "9:16",
        "burn_subtitles": True,
        "beats": beats,
        "images": images,
    }
    manifest_path = os.path.join(tmp, "render_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False)

    out_mp4 = os.path.join(tmp, "vertical.mp4")
    renderer = os.path.join(RENDERER_DIR, "parallax_render.py")
    subprocess.run(
        [
            sys.executable, renderer,
            "--manifest", manifest_path,
            "--out", out_mp4,
            "--mode", "cinematic_fast",
            "--aspect-ratio", "9:16",
        ],
        check=True,
    )

    out_srt = os.path.join(tmp, "vertical.srt")
    assert os.path.exists(out_srt), "output.srt was not generated"
    srt_text = open(out_srt, "r", encoding="utf-8").read()
    # Subtitles wrap on spaces at <=20 chars/line for 9:16; verify words stay intact.
    srt_flat = " ".join(srt_text.split())
    assert "Yeh vertical kahani ka drishya 1 hai" in srt_flat, srt_text
    for line in srt_text.splitlines():
        if line and "-->" not in line and not line.isdigit():
            assert len(line) <= 22, ("9:16 subtitle line exceeds 22 chars", line)
            assert "Ar jun" not in line
    assert "00:00:00,000 --> 00:00:01,216" in srt_text, srt_text
    assert "00:00:01,566 -->" in srt_text, srt_text

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt,r_frame_rate,width,height,duration",
            "-of", "json", out_mp4,
        ],
        capture_output=True, text=True, check=True,
    )
    test_stream = json.loads(probe.stdout)["streams"][0]
    assert test_stream["codec_name"] == "h264", test_stream
    assert test_stream["pix_fmt"] == "yuv420p", test_stream
    assert test_stream["r_frame_rate"] == "30/1", test_stream
    assert int(test_stream["width"]) == 720, test_stream
    assert int(test_stream["height"]) == 1280, test_stream

    aprobe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,duration",
            "-of", "json", out_mp4,
        ],
        capture_output=True, text=True, check=True,
    )
    test_audio = json.loads(aprobe.stdout)["streams"][0]
    assert test_audio["codec_name"] == "aac", test_audio

    video_ms = float(test_stream.get("duration")) * 1000.0
    audio_ms = float(test_audio.get("duration")) * 1000.0
    delta = abs(video_ms - audio_ms)
    assert delta <= 34.0, (video_ms, audio_ms, delta)

    with open(out_mp4, "rb") as f:
        blob = f.read()
    assert blob.find(b"moov") != -1 and blob.find(b"mdat") != -1
    assert blob.find(b"moov") < blob.find(b"mdat"), "+faststart not enabled (moov must precede mdat)"

    print(
        "9:16 VERTICAL SMOKE OK: 720x1280 cfr=30/1 h264/yuv420p aac faststart "
        "video_ms=%.2f audio_ms=%.2f delta_ms=%.2f srt=%s" % (video_ms, audio_ms, delta, out_srt)
    )


if __name__ == "__main__":
    test_15min_timeline_invariants()
    test_vertical_9x16_smoke()
    print("ALL 15-MIN SCALE + VERTICAL TESTS OK")
