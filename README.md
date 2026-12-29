# 2.5D Parallax Video Renderer

Headless Python video rendering engine powered by OpenCV, NumPy, ONNX Runtime, and FFmpeg.

## Capabilities

- Deterministic 30 fps CFR H.264/AAC encoding
- Procedural and optional ONNX-guided 2.5D parallax camera motion
- Depth-aware rack focus, atmospheric lighting effects, and frame transitions
- 48 kHz audio mastering with ambient beds, J-cut/L-cut timing, and peak limiting
- Subtitle rendering with Noto Sans Devanagari font support

## Local Verification

```bash
python3 -m pip install -r renderer/requirements.txt
python3 renderer/tests/ci_smoke_render.py
python3 renderer/tests/test_15min_scale_and_vertical.py
python3 renderer/tests/test_cinema_sync_and_motion.py
```
