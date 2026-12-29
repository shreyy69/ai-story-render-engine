import os
import subprocess
import sys
import tempfile
import wave
import json
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SAMPLE_RATE = 24000


def main():
    tmp = tempfile.mkdtemp()
    beats = []
    images = []
    for i in range(5):
        dur_ms = 1516
        n = int(SAMPLE_RATE * dur_ms / 1000)
        t = np.arange(n) / SAMPLE_RATE
        tone = (np.sin(2 * np.pi * (440 + i * 50) * t) * 8000).astype(np.int16)
        wav_path = os.path.join(tmp, f"beat{i}.wav")
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(tone.tobytes())
        beats.append({"audio_path": wav_path, "duration_ms": dur_ms})
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[:] = (50 + i * 20, 80, 120)
        img_path = os.path.join(tmp, f"img{i}.png")
        cv2.imwrite(img_path, img)
        images.append(img_path)

    manifest = {"beats": beats, "images": images}
    manifest_path = os.path.join(tmp, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)

    out_mp4 = os.path.join(tmp, "story.mp4")
    renderer = os.path.join(os.path.dirname(__file__), "..", "parallax_render.py")
    subprocess.run([sys.executable, renderer, "--manifest", manifest_path, "--out", out_mp4, "--mode", "ultra_25d"], check=True)

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt,r_frame_rate", "-of", "json", out_mp4],
        capture_output=True, text=True, check=True,
    )
    import json as _json
    info = _json.loads(probe.stdout)
    st = info["streams"][0]
    assert st["codec_name"] == "h264", st
    assert st["pix_fmt"] == "yuv420p", st
    assert st["r_frame_rate"] == "30/1", st

    probe2 = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "json", out_mp4],
        capture_output=True, text=True, check=True,
    )
    ainfo = _json.loads(probe2.stdout)
    assert ainfo["streams"][0]["codec_name"] == "aac", ainfo

    with open(out_mp4, "rb") as f:
        data = f.read(1024 * 1024)
    assert b"moov" in data

    probe3 = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", out_mp4],
        capture_output=True, text=True, check=True,
    )
    video_ms = float(probe3.stdout.strip()) * 1000.0
    audio_ms = 5 * 1516 + 5 * 350
    delta = abs(video_ms - audio_ms)
    assert delta <= 34.0, (delta, video_ms, audio_ms)

    print("SMOKE OK")
    print("output:", out_mp4)


if __name__ == "__main__":
    main()
