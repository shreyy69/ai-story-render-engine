"""Zero-halo 2.5D depth rack-focus helpers."""
import os, cv2, numpy as np

_DEPTH_CACHE = {}


def _fallback_depth(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad = grad / (grad.max() + 1e-9)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    center = np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * (min(w, h) * 0.35) ** 2))
    d = 0.6 * grad + 0.4 * center
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    d = (d - lo) / (hi - lo + 1e-9)
    return np.clip(d, 0.0, 1.0).astype(np.float32)


def _guided_filter_gray(guide, src, radius, eps=2e-4):
    """Pure cv2.boxFilter grayscale guided filter (no opencv-contrib needed)."""
    r = max(1, int(radius))
    ksize = (2 * r + 1, 2 * r + 1)
    I = guide.astype(np.float32)
    if I.size and float(I.max()) > 1.5:
        I = I / 255.0
    p = src.astype(np.float32)
    if p.ndim == 3:
        return np.stack([_guided_filter_gray(I, p[:, :, c], r, eps) for c in range(p.shape[2])], axis=2)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, ksize)
    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * I + mean_b


def compute_depth(img, model_path=None):
    key = None
    try:
        key = (img.shape, img.tobytes()[:64])
    except Exception:
        key = id(img)
    if key in _DEPTH_CACHE:
        return _DEPTH_CACHE[key]
    d = None
    if model_path and os.path.exists(model_path):
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            inp = cv2.resize(img, (256, 256)).astype(np.float32) / 255.0
            inp = np.transpose(inp, (2, 0, 1))[None, ...]
            out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
            d = np.squeeze(out).astype(np.float32)
            d = cv2.resize(d, (img.shape[1], img.shape[0]))
        except Exception:
            d = None
    if d is None:
        d = _fallback_depth(img)
    guide = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    d = _guided_filter_gray(guide, d, 8, 2e-4)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    d = (d - lo) / (hi - lo + 1e-9)
    d = np.clip(d, 0.0, 1.0).astype(np.float32)
    _DEPTH_CACHE[key] = d
    return d


def split_layers(depth):
    q1, q2, q3 = np.percentile(depth, [25, 50, 75])
    m0 = depth <= q1
    m1 = (depth > q1) & (depth <= q2)
    m2 = (depth > q2) & (depth <= q3)
    m3 = depth > q3
    layers = [m.astype(np.float32) for m in (m0, m1, m2, m3)]
    return layers, [q1, q2, q3, float(np.median(depth))]


def _guided_blur(img, sigma):
    if sigma <= 0.01:
        return img.copy()
    guide = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = max(1, int(sigma * 2))
    out = _guided_filter_gray(guide, img, r, 2e-4)
    return np.clip(out, 0, 255).astype(img.dtype)


def rack_focus_blend(img, depth, focus=0.5, fg_mask=None):
    imgf = img.astype(np.float32)
    dist = np.abs(depth - focus).astype(np.float32)
    distn = dist / (dist.max() + 1e-9)
    dead = (np.abs(depth - focus) < 0.05).astype(np.float32)
    alpha = np.clip(distn * 1.5, 0.0, 1.0) * (1.0 - dead)
    # edge protection
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1)
    edge = (gx * gx + gy * gy) > 0.001
    kernel = np.ones((7, 7), np.uint8)
    edge_zone = cv2.dilate(edge.astype(np.uint8), kernel, iterations=1).astype(bool)
    alpha[edge_zone] = 0.0
    alpha = alpha[:, :, None]
    sigma = 3.5
    blurred = _guided_blur(img, sigma)
    out = imgf * (1.0 - alpha) + blurred.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_rack_focus_frame(img, depth, focus, fg_mask=None):
    scale = 1.0
    if focus > 0.5:
        scale = 1.0 + 0.012 * (focus - 0.5) * 2
    h, w = img.shape[:2]
    if scale != 1.0:
        nw, nh = int(w * scale), int(h * scale)
        img2 = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = (nw - w) // 2; y0 = (nh - h) // 2
        img = img2[y0:y0 + h, x0:x0 + w]
        depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_LINEAR)[y0:y0 + h, x0:x0 + w]
    return rack_focus_blend(img, depth, focus, fg_mask), depth


def foreground_micro_act(img, fg_mask, rms, t, breath_phase=0.0):
    """Subtle 0.28 Hz breathing + RMS emphasis (<=2.0 px) locked to foreground mask only."""
    h, w = img.shape[:2]
    if fg_mask is None:
        return img
    mask = np.clip(fg_mask.astype(np.float32), 0.0, 1.0)
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    if mask.ndim == 2:
        mask = mask[:, :, None]
    mask = cv2.GaussianBlur(mask, (0, 0), 6)
    if mask.ndim == 2:
        mask = mask[:, :, None]
    rms_val = max(0.0, min(1.0, float(rms or 0.0)))
    breath_wave = float(np.sin(2.0 * np.pi * 0.28 * float(t) + float(breath_phase or 0.0)))
    breath_px = 0.6 * (0.5 + 0.5 * breath_wave)
    rms_px = min(1.1, rms_val * 2.2)
    total_px = min(2.0, breath_px + rms_px)
    tilt_deg = max(-0.18, min(0.18, rms_val * 0.35 * (1.0 if breath_wave >= 0 else -1.0)))
    scale = 1.0 + 0.003 * (0.5 + 0.5 * breath_wave)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.62), tilt_deg, scale)
    M[1, 2] += -total_px
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m3 = mask if mask.shape[2] == 1 else mask[:, :, :1]
    m3b = np.broadcast_to(m3, (h, w, 3)).astype(np.float32)
    base = img.astype(np.float32)
    out = base * (1.0 - m3b) + warped.astype(np.float32) * m3b
    return np.clip(out, 0, 255).astype(np.uint8)


def edge_bleed_mean(img, depth):
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1)
    edge = (gx * gx + gy * gy) > 0.008
    if not edge.any():
        return 0.0
    vals = img[edge]
    return float(np.std(vals) / 255.0 * 2.0)
