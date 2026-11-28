"""Viewport -> GIF recorder. Shared by the scripted --gif mode and the GUI Start/Stop button.

Frames are captured as PNGs (async Kit capture) together with their overlay (labels already
projected for the camera pose at capture time); stop() composes and writes the GIF."""
from __future__ import annotations

import os
import shutil
import tempfile

from PIL import Image

import overlay


class GifRecorder:
    def __init__(self, fps=12, width=960):
        self.fps, self.width = fps, width
        self.frames = []          # (png path, overlay kwargs)
        self.tmp = None
        self.active = False

    def start(self):
        self.tmp = tempfile.mkdtemp(prefix="gambl_gif_")
        self.frames = []
        self.active = True

    def capture(self, labels_px, ref_size, **overlay_kw):
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        path = os.path.join(self.tmp, f"f{len(self.frames):05d}.png")
        capture_viewport_to_file(get_active_viewport(), path)
        self.frames.append((path, dict(labels_px=labels_px, ref_size=ref_size, **overlay_kw)))

    def stop(self, out_path, keep_raw=None):
        """call after a few more app.update()s so the last captures are on disk"""
        self.active = False
        rgb = []
        for path, kw in self.frames:
            if not os.path.exists(path):
                continue
            im = Image.open(path).convert("RGB")
            h = int(im.height * self.width / im.width)
            im = im.resize((self.width, h), Image.LANCZOS)
            overlay.annotate_px(im, **kw)
            rgb.append(im)
        # ONE global palette for the whole clip (per-frame palettes re-band the smooth
        # background differently every frame -> flicker). No dithering, so pixels that do
        # not change between frames map to exactly the same palette entry.
        imgs = []
        if rgb:
            step = max(1, len(rgb) // 12)
            sample = rgb[::step]
            W, H = sample[0].size
            sheet = Image.new("RGB", (W, H * len(sample)))
            for k, im in enumerate(sample):
                sheet.paste(im, (0, k * H))
            pal = sheet.quantize(colors=256, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)
            imgs = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in rgb]
        if imgs:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            imgs[0].save(out_path, save_all=True, append_images=imgs[1:], loop=0,
                         duration=int(1000 / self.fps), optimize=True, disposal=1)
        if keep_raw:
            shutil.rmtree(keep_raw, ignore_errors=True)
            shutil.move(self.tmp, keep_raw)
        else:
            shutil.rmtree(self.tmp, ignore_errors=True)
        return len(imgs)
