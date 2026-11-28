"""Draw 3D-anchored labels and a HUD on captured frames (PIL). Used for screenshots and GIFs,
because viewport captures contain only the rendered image, not omni.ui overlays."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Usd, UsdGeom


def _font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def world_to_pixels(stage, cam_path, pts, W, H):
    cam = UsdGeom.Camera(stage.GetPrimAtPath(cam_path)).GetCamera(Usd.TimeCode.Default())
    fr = cam.frustum
    # Kit fits the horizontal aperture to the image and derives the vertical one from the aspect
    win = fr.GetWindow()
    w = win.GetMax()[0] - win.GetMin()[0]
    cx = 0.5 * (win.GetMax()[1] + win.GetMin()[1])
    h = w * H / W
    fr.SetWindow(Gf.Range2d(Gf.Vec2d(win.GetMin()[0], cx - h / 2), Gf.Vec2d(win.GetMax()[0], cx + h / 2)))
    M = fr.ComputeViewMatrix() * fr.ComputeProjectionMatrix()
    out = []
    for p in pts:
        v = Gf.Vec4d(p[0], p[1], p[2], 1.0) * M
        if v[3] <= 0:
            out.append(None)
            continue
        x, y = v[0] / v[3], v[1] / v[3]
        out.append(((x + 1) * 0.5 * W, (1 - y) * 0.5 * H))
    return out


def project_labels(stage, cam_path, labels, W, H):
    """labels [(text, xyz)] -> [(text, (px, py))] for the CURRENT camera pose"""
    px = world_to_pixels(stage, cam_path, [p for _, p in labels], W, H)
    return [(t, q) for (t, _), q in zip(labels, px) if q is not None]


def annotate(img: Image.Image, stage, cam_path, labels, hud_lines=(), title=None, colorbar=None):
    W, H = img.size
    return annotate_px(img, project_labels(stage, cam_path, labels, W, H), hud_lines, title, colorbar)


def annotate_px(img: Image.Image, labels_px, hud_lines=(), title=None, colorbar=None, ref_size=None):
    """draw labels given in pixel coords of an image of size ref_size (default: img.size)"""
    W, H = img.size
    sx, sy = (W / ref_size[0], H / ref_size[1]) if ref_size else (1.0, 1.0)
    d = ImageDraw.Draw(img, "RGBA")
    fs = max(11, W // 95)
    f = _font(fs)
    for text, (x, y) in labels_px:
        x, y = x * sx, y * sy
        bb = d.textbbox((x, y), text, font=f, anchor="mm")
        d.rounded_rectangle((bb[0] - 5, bb[1] - 3, bb[2] + 5, bb[3] + 3), 5, fill=(10, 12, 18, 175))
        d.text((x, y), text, font=f, fill=(240, 240, 240, 255), anchor="mm")
    if title:
        ft = _font(int(fs * 1.25))
        d.rounded_rectangle((10, 8, 20 + d.textlength(title, font=ft), 16 + fs * 1.6), 6, fill=(10, 12, 18, 190))
        d.text((15, 12), title, font=ft, fill=(255, 255, 255, 255))
    if hud_lines:
        fh = _font(int(fs * 0.95))
        lh = int(fs * 1.3)
        wmax = max(d.textlength(t, font=fh) for t, _ in hud_lines)
        y0 = H - 12 - lh * len(hud_lines)
        d.rounded_rectangle((10, y0 - 8, 24 + wmax, H - 8), 6, fill=(10, 12, 18, 190))
        for i, (t, col) in enumerate(hud_lines):
            d.text((17, y0 + i * lh), t, font=fh, fill=col)
    if colorbar is not None:
        lut, lo_txt, hi_txt, name = colorbar
        bw, bh = W // 5, max(10, H // 60)
        x0, y0 = W - bw - 25, H - bh - 30
        for i in range(bw):
            c = lut[int(i / (bw - 1) * 255)]
            d.line([(x0 + i, y0), (x0 + i, y0 + bh)], fill=tuple(int(255 * v) for v in c) + (255,))
        fc = _font(int(fs * 0.85))
        d.text((x0, y0 - 4), name, font=fc, fill=(255, 255, 255, 255), anchor="ls")
        d.text((x0, y0 + bh + 3), lo_txt, font=fc, fill=(230, 230, 230, 255), anchor="lt")
        d.text((x0 + bw, y0 + bh + 3), hi_txt, font=fc, fill=(230, 230, 230, 255), anchor="rt")
    return img
