"""High-craft procedural motion graphics & Ken Burns MP4 renderer.

Renders RGB24 frames using Pillow/NumPy and pipes directly into FFmpeg H.264/AAC
so virtually any audio clip becomes a crisp, audio-reactive video with moving
illustrations, photos, transitions, and karaoke kinetic subtitles.
"""

from __future__ import annotations

import math
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

THEMES: dict[str, dict[str, tuple[int, int, int]]] = {
    "obsidian_brass": {
        "bg": (15, 17, 20),
        "bg_alt": (26, 30, 36),
        "accent": (224, 164, 78),
        "accent_2": (64, 174, 168),
        "text": (244, 240, 232),
        "muted": (158, 162, 168),
        "card": (22, 25, 30),
        "on_accent": (18, 16, 12),
    },
    "editorial_cream": {
        "bg": (243, 237, 226),
        "bg_alt": (231, 222, 206),
        "accent": (196, 86, 52),
        "accent_2": (44, 96, 94),
        "text": (30, 27, 24),
        "muted": (106, 98, 90),
        "card": (250, 246, 238),
        "on_accent": (250, 246, 238),
    },
    "midnight_cyan": {
        "bg": (10, 18, 28),
        "bg_alt": (18, 32, 46),
        "accent": (72, 198, 212),
        "accent_2": (236, 178, 92),
        "text": (238, 244, 248),
        "muted": (136, 158, 176),
        "card": (16, 26, 38),
        "on_accent": (10, 18, 28),
    },
    "terracotta_film": {
        "bg": (24, 18, 16),
        "bg_alt": (40, 28, 24),
        "accent": (224, 114, 74),
        "accent_2": (232, 190, 124),
        "text": (248, 240, 232),
        "muted": (176, 152, 140),
        "card": (32, 24, 21),
        "on_accent": (24, 18, 16),
    },
    "emerald_signal": {
        "bg": (12, 20, 18),
        "bg_alt": (20, 34, 30),
        "accent": (74, 196, 142),
        "accent_2": (228, 178, 86),
        "text": (238, 246, 242),
        "muted": (140, 164, 154),
        "card": (17, 28, 25),
        "on_accent": (12, 20, 18),
    },
}

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (960, 960),
}

FONT_CANDIDATES_BOLD = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
FONT_CANDIDATES_REG = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FONT_CANDIDATES_MONO = [
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]


@lru_cache(maxsize=64)
def load_font(size: int, weight: str = "bold") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = FONT_CANDIDATES_BOLD
    if weight == "regular":
        candidates = FONT_CANDIDATES_REG
    elif weight == "mono":
        candidates = FONT_CANDIDATES_MONO
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _rgba(rgb: tuple[int, int, int], alpha: int) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], max(0, min(255, int(alpha))))


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _ease_in_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _cover_crop(img: Image.Image, target_w: int, target_h: int, zoom: float, pan_x: float, pan_y: float) -> Image.Image:
    """Scale and crop image with smooth Ken Burns zoom and pan."""
    iw, ih = img.size
    target_ratio = target_w / float(target_h)
    img_ratio = iw / float(ih)
    if img_ratio > target_ratio:
        base_h = ih
        base_w = ih * target_ratio
    else:
        base_w = iw
        base_h = iw / target_ratio

    crop_w = base_w / max(1.0, zoom)
    crop_h = base_h / max(1.0, zoom)
    max_dx = max(0.0, iw - crop_w)
    max_dy = max(0.0, ih - crop_h)
    left = max_dx * max(0.0, min(1.0, 0.5 + pan_x * 0.45))
    top = max_dy * max(0.0, min(1.0, 0.5 + pan_y * 0.45))
    cropped = img.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((target_w, target_h), Image.Resampling.BILINEAR)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = w if not cur else f"{cur} {w}"
        bbox = draw.textbbox((0, 0), test, font=font)
        if (bbox[2] - bbox[0]) <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _make_base_gradient(w: int, h: int, theme: dict[str, tuple[int, int, int]]) -> Image.Image:
    """Precompute smooth diagonal gradient background with soft ambient glow."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w)
    yn = yy / float(h)
    blend = np.clip(0.65 * yn + 0.35 * xn, 0.0, 1.0)

    c0 = np.array(theme["bg"], dtype=np.float32)
    c1 = np.array(theme["bg_alt"], dtype=np.float32)
    acc = np.array(theme["accent"], dtype=np.float32)
    acc2 = np.array(theme["accent_2"], dtype=np.float32)

    img = c0[None, None, :] * (1.0 - blend[:, :, None]) + c1[None, None, :] * blend[:, :, None]

    # Subtle ambient corner glows (no neon borders!)
    g1 = np.exp(-(((xn - 0.80) ** 2) / 0.16 + ((yn - 0.24) ** 2) / 0.20)) * 0.16
    g2 = np.exp(-(((xn - 0.18) ** 2) / 0.18 + ((yn - 0.78) ** 2) / 0.22)) * 0.12
    img += g1[:, :, None] * (acc - c0) + g2[:, :, None] * (acc2 - c0)

    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB")


def _draw_floating_motes(draw: ImageDraw.ImageDraw, w: int, h: int, t: float, rms: float, theme: dict[str, tuple[int, int, int]]) -> None:
    acc = theme["accent"]
    acc2 = theme["accent_2"]
    for i in range(18):
        seed = i * 1.713
        x = ((math.sin(seed * 3.1) * 0.5 + 0.5) + 0.025 * math.sin(t * (0.35 + (i % 4) * 0.12) + seed)) * w
        y = (((math.cos(seed * 2.3) * 0.5 + 0.5) - (t * (0.014 + (i % 5) * 0.005))) % 1.0) * h
        r = 1.5 + (i % 4) * 1.1 + rms * 1.8
        col = acc if i % 2 == 0 else acc2
        alpha = int(38 + (i % 3) * 20 + rms * 35)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=_rgba(col, alpha))


def _draw_motion_graphic(
    draw: ImageDraw.ImageDraw,
    graphic: str,
    cx: float,
    cy: float,
    size: float,
    local_t: float,
    progress: float,
    rms: float,
    theme: dict[str, tuple[int, int, int]],
    stat: str = "",
) -> None:
    """Render an animated vector-style motion graphic icon/chart centered at (cx, cy)."""
    acc = theme["accent"]
    acc2 = theme["accent_2"]
    txt = theme["text"]
    muted = theme["muted"]
    card = theme["card"]
    enter = _ease_out_cubic(min(1.0, local_t / 0.75))
    pulse = 1.0 + 0.055 * rms + 0.02 * math.sin(local_t * 3.1)
    s = size * (0.82 + 0.18 * enter) * pulse

    # Soft backing halo
    halo_r = s * 0.88
    draw.ellipse((cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r), fill=_rgba(card, 165))
    draw.ellipse((cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r), outline=_rgba(acc, int(70 + 60 * rms)), width=2)

    # Outer rotating orbit ring
    orbit_r = s * 1.04
    ang_start = (local_t * 48) % 360
    draw.arc((cx - orbit_r, cy - orbit_r, cx + orbit_r, cy + orbit_r), ang_start, ang_start + 82, fill=_rgba(acc2, 165), width=3)
    draw.arc((cx - orbit_r, cy - orbit_r, cx + orbit_r, cy + orbit_r), ang_start + 180, ang_start + 245, fill=_rgba(acc, 185), width=3)

    if graphic == "growth_chart":
        bars = [0.34, 0.50, 0.44, 0.68, 0.88, 1.0]
        bw = s * 0.15
        gap = s * 0.065
        total_w = len(bars) * bw + (len(bars) - 1) * gap
        bx0 = cx - total_w / 2
        by_base = cy + s * 0.42
        max_h = s * 0.78
        draw.line((bx0 - 12, by_base, bx0 + total_w + 12, by_base), fill=_rgba(muted, 180), width=3)
        pts = []
        for idx, val in enumerate(bars):
            grow = _ease_out_cubic(min(1.0, max(0.0, (local_t - idx * 0.08) / 0.55)))
            h_val = max_h * val * grow * (0.94 + 0.1 * rms * math.sin(local_t * 6 + idx))
            x0 = bx0 + idx * (bw + gap)
            col = acc if idx >= 4 else acc2
            draw.rounded_rectangle((x0, by_base - h_val, x0 + bw, by_base), radius=6, fill=_rgba(col, 235))
            pts.append((x0 + bw / 2, by_base - h_val - 12))
        if len(pts) >= 2:
            draw.line(pts, fill=_rgba(txt, 220), width=4)
            px, py = pts[-1]
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=_rgba(acc, 255))

    elif graphic == "money_stack":
        # Animated stacked coins + rising spark arrow
        for i in range(4):
            lift = _ease_out_cubic(min(1.0, max(0.0, (local_t - i * 0.10) / 0.45)))
            y_off = cy + s * (0.34 - i * 0.17 * lift) + math.sin(local_t * 3 + i) * 3
            rx, ry = s * 0.42, s * 0.12
            draw.ellipse((cx - rx, y_off - ry + 10, cx + rx, y_off + ry + 10), fill=_rgba((130, 88, 32), 230))
            draw.ellipse((cx - rx, y_off - ry, cx + rx, y_off + ry), fill=_rgba(acc if i % 2 == 0 else acc2, 240), outline=_rgba(txt, 140), width=2)
        coin_txt = stat if stat else "$"
        f = load_font(max(18, int(s * 0.30)), "bold")
        bbox = draw.textbbox((0, 0), coin_txt, font=f)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((cx - tw / 2, cy - s * 0.56 - th / 2), coin_txt, font=f, fill=_rgba(txt, 255))

    elif graphic == "rocket_launch":
        bob = math.sin(local_t * 5.0) * 6 - enter * 8
        rx, ry = cx, cy + bob
        # Exhaust flame
        flame_len = s * (0.28 + 0.18 * rms + 0.08 * math.sin(local_t * 18))
        draw.polygon([(rx - s * 0.12, ry + s * 0.24), (rx + s * 0.12, ry + s * 0.24), (rx, ry + s * 0.24 + flame_len)], fill=_rgba(acc, 240))
        draw.polygon([(rx - s * 0.06, ry + s * 0.24), (rx + s * 0.06, ry + s * 0.24), (rx, ry + s * 0.24 + flame_len * 0.65)], fill=_rgba(txt, 255))
        # Rocket body & fins
        draw.polygon([(rx - s * 0.16, ry + s * 0.04), (rx - s * 0.34, ry + s * 0.30), (rx - s * 0.12, ry + s * 0.24)], fill=_rgba(acc2, 240))
        draw.polygon([(rx + s * 0.16, ry + s * 0.04), (rx + s * 0.34, ry + s * 0.30), (rx + s * 0.12, ry + s * 0.24)], fill=_rgba(acc2, 240))
        draw.ellipse((rx - s * 0.18, ry - s * 0.48, rx + s * 0.18, ry + s * 0.32), fill=_rgba(txt, 250))
        draw.rectangle((rx - s * 0.16, ry + s * 0.16, rx + s * 0.16, ry + s * 0.28), fill=_rgba(acc, 250))
        draw.ellipse((rx - s * 0.08, ry - s * 0.18, rx + s * 0.08, ry - s * 0.02), fill=_rgba(acc2, 255), outline=_rgba(card, 200), width=3)

    elif graphic == "globe_orbit":
        r = s * 0.46
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=_rgba(acc2, 235), width=4)
        draw.line((cx - r, cy, cx + r, cy), fill=_rgba(acc2, 160), width=2)
        phase = (local_t * 0.9) % math.pi
        meridian_rx = max(6.0, abs(math.cos(phase)) * r)
        draw.ellipse((cx - meridian_rx, cy - r, cx + meridian_rx, cy + r), outline=_rgba(acc, 210), width=3)
        lat_y = r * 0.48
        draw.arc((cx - r * 0.88, cy - lat_y - r * 0.2, cx + r * 0.88, cy - lat_y + r * 0.2), 0, 180, fill=_rgba(muted, 180), width=2)
        draw.arc((cx - r * 0.88, cy + lat_y - r * 0.2, cx + r * 0.88, cy + lat_y + r * 0.2), 180, 360, fill=_rgba(muted, 180), width=2)
        # Orbiting node
        ox = cx + math.cos(local_t * 1.9) * (r * 1.24)
        oy = cy + math.sin(local_t * 1.9) * (r * 0.42)
        draw.ellipse((ox - 9, oy - 9, ox + 9, oy + 9), fill=_rgba(acc, 255))

    elif graphic == "clock_timer":
        r = s * 0.48
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=_rgba(txt, 220), width=5)
        for tick in range(12):
            ang = math.radians(tick * 30 - 90)
            p0 = (cx + math.cos(ang) * r * 0.80, cy + math.sin(ang) * r * 0.80)
            p1 = (cx + math.cos(ang) * r * 0.92, cy + math.sin(ang) * r * 0.92)
            draw.line([p0, p1], fill=_rgba(muted, 210), width=3)
        sec_ang = local_t * 2.2 - math.pi / 2
        min_ang = local_t * 0.35 - math.pi / 2
        draw.line((cx, cy, cx + math.cos(min_ang) * r * 0.50, cy + math.sin(min_ang) * r * 0.50), fill=_rgba(txt, 245), width=6)
        draw.line((cx, cy, cx + math.cos(sec_ang) * r * 0.72, cy + math.sin(sec_ang) * r * 0.72), fill=_rgba(acc, 255), width=4)
        draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=_rgba(acc2, 255))

    elif graphic == "lightbulb_idea":
        # Radiating rays
        for k in range(8):
            ang = math.radians(k * 45 + local_t * 12)
            inner = s * 0.46
            outer = s * (0.60 + 0.08 * math.sin(local_t * 5 + k) + 0.08 * rms)
            draw.line(
                (cx + math.cos(ang) * inner, cy - s * 0.06 + math.sin(ang) * inner,
                 cx + math.cos(ang) * outer, cy - s * 0.06 + math.sin(ang) * outer),
                fill=_rgba(acc, 220),
                width=4,
            )
        draw.ellipse((cx - s * 0.30, cy - s * 0.38, cx + s * 0.30, cy + s * 0.22), fill=_rgba(acc, 230))
        draw.rounded_rectangle((cx - s * 0.14, cy + s * 0.18, cx + s * 0.14, cy + s * 0.40), radius=6, fill=_rgba(txt, 240))
        draw.line((cx - s * 0.08, cy + s * 0.04, cx, cy - s * 0.14, cx + s * 0.08, cy + s * 0.04), fill=_rgba(card, 230), width=4)

    elif graphic == "shield_trust":
        pts = [
            (cx, cy - s * 0.50),
            (cx + s * 0.42, cy - s * 0.34),
            (cx + s * 0.34, cy + s * 0.14),
            (cx, cy + s * 0.52),
            (cx - s * 0.34, cy + s * 0.14),
            (cx - s * 0.42, cy - s * 0.34),
        ]
        draw.polygon(pts, fill=_rgba(acc2, 210), outline=_rgba(txt, 245))
        draw.line(pts + [pts[0]], fill=_rgba(txt, 245), width=4)
        # Checkmark
        draw.line([(cx - s * 0.18, cy + s * 0.02), (cx - s * 0.03, cy + s * 0.18), (cx + s * 0.22, cy - s * 0.14)], fill=_rgba(card, 255), width=8)

    elif graphic == "code_terminal":
        box = (cx - s * 0.54, cy - s * 0.36, cx + s * 0.54, cy + s * 0.36)
        draw.rounded_rectangle(box, radius=16, fill=_rgba(card, 240), outline=_rgba(acc2, 230), width=4)
        for idx, col in enumerate([acc, acc2, muted]):
            draw.ellipse((box[0] + 18 + idx * 18, box[1] + 16, box[0] + 29 + idx * 18, box[1] + 27), fill=_rgba(col, 240))
        lines = [0.68, 0.48, 0.78, 0.38]
        for idx, ln in enumerate(lines):
            reveal = max(0.1, min(1.0, (local_t * 1.4 - idx * 0.25)))
            y = box[1] + 50 + idx * s * 0.13
            draw.rounded_rectangle(
                (box[0] + 24, y, box[0] + 24 + (box[2] - box[0] - 48) * ln * reveal, y + 9),
                radius=4,
                fill=_rgba(acc if idx % 2 == 0 else txt, 225),
            )

    elif graphic == "heart_pulse":
        # Stylized beating ECG line over rounded badge
        beat = 1.0 + 0.12 * (math.sin(local_t * 6.0) ** 6) + 0.10 * rms
        pts = [
            (cx - s * 0.56, cy),
            (cx - s * 0.28, cy),
            (cx - s * 0.16, cy - s * 0.24 * beat),
            (cx - s * 0.02, cy + s * 0.30 * beat),
            (cx + s * 0.12, cy - s * 0.42 * beat),
            (cx + s * 0.24, cy + s * 0.12 * beat),
            (cx + s * 0.32, cy),
            (cx + s * 0.56, cy),
        ]
        draw.line(pts, fill=_rgba(acc, 255), width=7)
        # Pulse dot sweeping across
        idx_f = (local_t * 1.8) % 1.0
        px = cx - s * 0.56 + idx_f * s * 1.12
        draw.ellipse((px - 8, cy - 8, px + 8, cy + 8), fill=_rgba(acc2, 240))

    elif graphic == "megaphone":
        cone = [
            (cx - s * 0.32, cy - s * 0.12),
            (cx + s * 0.16, cy - s * 0.36),
            (cx + s * 0.16, cy + s * 0.36),
            (cx - s * 0.32, cy + s * 0.12),
        ]
        draw.polygon(cone, fill=_rgba(acc, 240))
        draw.rounded_rectangle((cx - s * 0.46, cy - s * 0.14, cx - s * 0.26, cy + s * 0.14), radius=6, fill=_rgba(txt, 245))
        draw.rounded_rectangle((cx - s * 0.24, cy + s * 0.10, cx - s * 0.12, cy + s * 0.34), radius=5, fill=_rgba(acc2, 240))
        # Animated sound arcs
        for w_i in range(3):
            wave_p = (local_t * 1.6 + w_i * 0.33) % 1.0
            wr = s * (0.20 + wave_p * 0.38)
            al = int((1.0 - wave_p) * 230)
            draw.arc((cx + s * 0.10 - wr, cy - wr, cx + s * 0.10 + wr, cy + wr), -42, 42, fill=_rgba(txt, al), width=4)

    elif graphic == "target_goal":
        for rad, col in [(0.52, acc2), (0.34, txt), (0.16, acc)]:
            rr = s * rad
            draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=_rgba(col, 235))
        # Sliding arrow dart hitting center
        slide = _ease_out_cubic(min(1.0, local_t / 0.6))
        dx = cx + s * (0.58 * (1.0 - slide) + 0.04)
        dy = cy - s * (0.48 * (1.0 - slide) + 0.04)
        draw.line((dx, dy, dx + s * 0.32, dy - s * 0.32), fill=_rgba(txt, 255), width=6)
        draw.polygon([(dx, dy), (dx + 18, dy - 4), (dx + 4, dy - 18)], fill=_rgba(acc, 255))

    elif graphic == "mic_podcast":
        draw.rounded_rectangle((cx - s * 0.18, cy - s * 0.44, cx + s * 0.18, cy + s * 0.10), radius=int(s * 0.18), fill=_rgba(txt, 248))
        for g_y in range(-2, 2):
            yy = cy - s * 0.18 + g_y * s * 0.09
            draw.line((cx - s * 0.10, yy, cx + s * 0.10, yy), fill=_rgba(card, 190), width=3)
        draw.arc((cx - s * 0.30, cy - s * 0.24, cx + s * 0.30, cy + s * 0.26), 0, 180, fill=_rgba(acc, 245), width=6)
        draw.line((cx, cy + s * 0.26, cx, cy + s * 0.44), fill=_rgba(acc, 245), width=6)
        draw.line((cx - s * 0.20, cy + s * 0.44, cx + s * 0.20, cy + s * 0.44), fill=_rgba(acc2, 245), width=6)

    else:
        # hero_wave: concentric audio-reactive waveform rings + vertical equalizer emblem
        num_bars = 9
        bw = s * 0.075
        gap = s * 0.045
        total_w = num_bars * bw + (num_bars - 1) * gap
        bx0 = cx - total_w / 2
        for i in range(num_bars):
            dist = abs(i - (num_bars - 1) / 2.0) / 4.5
            wave = 0.35 + 0.65 * abs(math.sin(local_t * 4.5 + i * 0.7))
            bh = s * (0.24 + (1.0 - dist * 0.55) * 0.62 * wave * (0.55 + 0.75 * rms))
            x0 = bx0 + i * (bw + gap)
            col = acc if i % 2 == 0 else acc2
            draw.rounded_rectangle((x0, cy - bh / 2, x0 + bw, cy + bh / 2), radius=int(bw / 2), fill=_rgba(col, 245))


def _draw_audio_bars(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    bands: list[float],
    theme: dict[str, tuple[int, int, int]],
    y_bottom: int,
    max_bar_h: int,
) -> None:
    acc = theme["accent"]
    acc2 = theme["accent_2"]
    count = len(bands)
    margin = int(w * 0.07)
    usable_w = w - margin * 2
    gap = max(3, int(usable_w * 0.008))
    bar_w = max(4, (usable_w - gap * (count - 1)) / float(count))
    for i, val in enumerate(bands):
        bh = max(4, int(val * max_bar_h))
        x0 = margin + i * (bar_w + gap)
        blend = i / max(1, count - 1)
        col = (
            int(acc[0] * (1.0 - blend) + acc2[0] * blend),
            int(acc[1] * (1.0 - blend) + acc2[1] * blend),
            int(acc[2] * (1.0 - blend) + acc2[2] * blend),
        )
        draw.rounded_rectangle((x0, y_bottom - bh, x0 + bar_w, y_bottom), radius=3, fill=_rgba(col, 205))


def _draw_captions(
    draw: ImageDraw.ImageDraw,
    scene: dict[str, Any],
    t: float,
    w: int,
    h: int,
    theme: dict[str, tuple[int, int, int]],
    is_vertical: bool,
) -> None:
    words = scene.get("words") or []
    if not words:
        return
    txt_col = theme["text"]
    acc = theme["accent"]
    on_acc = theme["on_accent"]
    card = theme["card"]

    font_size = int(min(w, h) * (0.046 if is_vertical else 0.040))
    font = load_font(max(20, font_size), "bold")

    # Show a focused rolling window of words so captions stay crisp & punchy
    active_idx = 0
    for idx, wt in enumerate(words):
        if t >= float(wt["start"]):
            active_idx = idx
    window_size = 7 if is_vertical else 10
    chunk_start = (active_idx // window_size) * window_size
    chunk = words[chunk_start: chunk_start + window_size]

    max_w = int(w * 0.84)
    # Build line-wrapped word rows
    rows: list[list[tuple[int, dict[str, Any], int]]] = []
    cur_row: list[tuple[int, dict[str, Any], int]] = []
    cur_w = 0
    space_w = int(draw.textlength(" ", font=font))
    for offset, wt in enumerate(chunk):
        abs_idx = chunk_start + offset
        word_w = int(draw.textlength(wt["word"], font=font))
        if cur_row and cur_w + space_w + word_w > max_w:
            rows.append(cur_row)
            cur_row = [(abs_idx, wt, word_w)]
            cur_w = word_w
        else:
            cur_row.append((abs_idx, wt, word_w))
            cur_w = cur_w + (space_w if len(cur_row) > 1 else 0) + word_w
    if cur_row:
        rows.append(cur_row)

    line_h = int(font_size * 1.48)
    total_h = len(rows) * line_h
    y_start = int(h * (0.70 if is_vertical else 0.72)) - total_h // 2

    # Soft translucent backing bar for high contrast on photos
    pad_x, pad_y = 26, 16
    row_widths = [sum(item[2] for item in r) + max(0, len(r) - 1) * space_w for r in rows]
    box_w = min(w - 40, max(row_widths) + pad_x * 2)
    bx0 = (w - box_w) // 2
    by0 = y_start - pad_y
    draw.rounded_rectangle((bx0, by0, bx0 + box_w, by0 + total_h + pad_y * 2 - 4), radius=18, fill=_rgba(card, 198))

    for r_idx, row in enumerate(rows):
        rw = row_widths[r_idx]
        x = (w - rw) / 2.0
        y = y_start + r_idx * line_h
        for abs_idx, wt, word_w in row:
            is_active = abs_idx == active_idx
            is_past = abs_idx < active_idx
            if is_active:
                bbox = draw.textbbox((x, y), wt["word"], font=font)
                draw.rounded_rectangle((bbox[0] - 6, bbox[1] - 5, bbox[2] + 6, bbox[3] + 5), radius=7, fill=_rgba(acc, 245))
                draw.text((x, y), wt["word"], font=font, fill=_rgba(on_acc, 255))
            else:
                alpha = 240 if is_past else 165
                draw.text((x, y), wt["word"], font=font, fill=_rgba(txt_col, alpha))
            x += word_w + space_w


def _render_scene_frame(
    scene: dict[str, Any],
    scene_image: Image.Image | None,
    base_bg: Image.Image,
    w: int,
    h: int,
    t: float,
    total_duration: float,
    rms: float,
    bands: list[float],
    theme: dict[str, tuple[int, int, int]],
    show_captions: bool,
    show_bars: bool,
    show_progress: bool,
    project_title: str,
) -> Image.Image:
    is_vertical = h > w
    start = float(scene["start"])
    end = max(start + 0.2, float(scene["end"]))
    local_t = max(0.0, t - start)
    progress = max(0.0, min(1.0, local_t / (end - start)))
    enter = _ease_out_cubic(min(1.0, local_t / 0.55))

    # 1. Background layer (Ken Burns image or editorial gradient)
    if scene_image is not None:
        zoom = 1.04 + 0.10 * _ease_in_out(progress) + 0.015 * rms
        pan_dir = 1.0 if scene.get("index", 1) % 2 == 0 else -1.0
        pan_x = pan_dir * (progress - 0.5) * 0.65
        pan_y = (progress - 0.5) * 0.25
        frame = _cover_crop(scene_image, w, h, zoom=zoom, pan_x=pan_x, pan_y=pan_y).convert("RGBA")
        # Editorial dark/light scrim so text & motion graphics pop effortlessly
        scrim_col = theme["bg"]
        scrim_alpha = 152 if theme["bg"][0] < 120 else 188
        scrim = Image.new("RGBA", (w, h), _rgba(scrim_col, scrim_alpha))
        frame = Image.alpha_composite(frame, scrim)
    else:
        frame = base_bg.convert("RGBA")

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # Subtle ambient moving motes
    _draw_floating_motes(draw, w, h, t, rms, theme)

    # Top metadata strip
    pad = int(min(w, h) * 0.065)
    mono = load_font(max(13, int(min(w, h) * 0.020)), "mono")
    badge_text = str(scene.get("badge", "MOTION SCENE")).upper()
    bw = int(draw.textlength(badge_text, font=mono)) + 28
    draw.rounded_rectangle((pad, pad, pad + bw, pad + 34), radius=17, fill=_rgba(theme["accent"], 235))
    draw.text((pad + 14, pad + 8), badge_text, font=mono, fill=_rgba(theme["on_accent"], 255))

    # Project title top-right
    if project_title and not is_vertical:
        tw = int(draw.textlength(project_title[:28], font=mono))
        draw.text((w - pad - tw, pad + 8), project_title[:28], font=mono, fill=_rgba(theme["muted"], 210))

    # 2. Layout: graphic stage + headline + optional stat
    headline = str(scene.get("headline", "")).strip()
    stat = str(scene.get("stat", "")).strip()
    graphic = str(scene.get("graphic", "hero_wave"))
    keywords = scene.get("keywords") or []

    if is_vertical:
        gx, gy, gsize = w * 0.5, h * 0.30, w * 0.31
        _draw_motion_graphic(draw, graphic, gx, gy, gsize, local_t, progress, rms, theme, stat=stat)
        hl_font = load_font(max(30, int(w * 0.072)), "bold")
        lines = _wrap_text(draw, headline, hl_font, int(w * 0.84))[:3]
        hy = int(h * 0.49) - int((1.0 - enter) * 18)
        for idx, line in enumerate(lines):
            lw = draw.textlength(line, font=hl_font)
            draw.text(((w - lw) / 2, hy + idx * int(w * 0.088)), line, font=hl_font, fill=_rgba(theme["text"], int(255 * enter)))
    else:
        # Landscape / Square split hero layout
        gx = w * 0.72
        gy = h * 0.39
        gsize = min(w, h) * 0.27
        _draw_motion_graphic(draw, graphic, gx, gy, gsize, local_t, progress, rms, theme, stat=stat)

        left_max_w = int(w * 0.48)
        hl_font = load_font(max(30, int(w * 0.044)), "bold")
        lines = _wrap_text(draw, headline, hl_font, left_max_w)[:3]
        hy = int(h * 0.25) - int((1.0 - enter) * 20)
        for idx, line in enumerate(lines):
            draw.text((pad, hy + idx * int(w * 0.052)), line, font=hl_font, fill=_rgba(theme["text"], int(255 * enter)))

        kw_y = hy + len(lines) * int(w * 0.052) + 18
        if stat:
            stat_font = load_font(max(34, int(w * 0.055)), "bold")
            draw.text((pad, kw_y), stat, font=stat_font, fill=_rgba(theme["accent"], int(255 * enter)))
            kw_y += int(w * 0.064)

        if keywords:
            kf = load_font(max(13, int(min(w, h) * 0.022)), "mono")
            kx = pad
            for kw in keywords[:3]:
                kw_txt = f"#{kw.upper()}"
                kw_w = int(draw.textlength(kw_txt, font=kf)) + 20
                draw.rounded_rectangle((kx, kw_y, kx + kw_w, kw_y + 30), radius=8, fill=_rgba(theme["card"], 190), outline=_rgba(theme["accent_2"], 130), width=1)
                draw.text((kx + 10, kw_y + 6), kw_txt, font=kf, fill=_rgba(theme["accent_2"], 235))
                kx += kw_w + 10

    # 3. Karaoke kinetic captions
    if show_captions:
        _draw_captions(draw, scene, t, w, h, theme, is_vertical=is_vertical)

    # 4. Audio-reactive equalizer bars
    if show_bars:
        _draw_audio_bars(draw, w, h, bands, theme, y_bottom=h - 24, max_bar_h=int(h * 0.095))

    # 5. Subtle progress rail
    if show_progress:
        p_ratio = max(0.0, min(1.0, t / max(0.1, total_duration)))
        draw.rectangle((0, h - 7, w, h), fill=_rgba(theme["muted"], 60))
        draw.rectangle((0, h - 7, int(w * p_ratio), h), fill=_rgba(theme["accent"], 245))

    return Image.alpha_composite(frame, overlay).convert("RGB")


def render_project_video(
    audio_wav: Path,
    output_mp4: Path,
    scenes: list[dict[str, Any]],
    envelope: dict[str, Any],
    resolve_image_path: Callable[[str], Path | None],
    theme_name: str = "obsidian_brass",
    aspect_ratio: str = "16:9",
    fps: int = 24,
    show_captions: bool = True,
    show_bars: bool = True,
    show_progress: bool = True,
    project_title: str = "Audio Studio",
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Render the full storyboard + normalized audio into a web-ready H.264/AAC MP4."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    w, h = ASPECT_DIMENSIONS.get(aspect_ratio, (1280, 720))
    theme = THEMES.get(theme_name, THEMES["obsidian_brass"])
    duration = float(envelope["duration"])
    rms_list: list[float] = envelope["rms"]
    bands_list: list[list[float]] = envelope["bands"]
    env_fps = int(envelope.get("fps", fps))

    total_frames = max(1, int(math.ceil(duration * fps)))
    base_bg = _make_base_gradient(w, h, theme)

    # Preload scene images once
    image_cache: dict[str, Image.Image | None] = {}
    for s in scenes:
        url = str(s.get("image_url") or "").strip()
        if url:
            img_path = resolve_image_path(url)
            if img_path and img_path.exists():
                try:
                    image_cache[s["id"]] = Image.open(img_path).convert("RGB")
                except Exception:
                    image_cache[s["id"]] = None
            else:
                image_cache[s["id"]] = None
        else:
            image_cache[s["id"]] = None

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "-",
        "-i", str(audio_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "21",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(output_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    trans_dur = 0.42
    try:
        for f_idx in range(total_frames):
            t = f_idx / float(fps)
            env_idx = min(len(rms_list) - 1, max(0, int(round(t * env_fps))))
            rms = float(rms_list[env_idx])
            bands = bands_list[env_idx]

            # Find active scene
            cur_i = len(scenes) - 1
            for i, s in enumerate(scenes):
                if float(s["start"]) <= t <= float(s["end"]):
                    cur_i = i
                    break
            scene = scenes[cur_i]

            frame = _render_scene_frame(
                scene=scene,
                scene_image=image_cache.get(scene["id"]),
                base_bg=base_bg,
                w=w,
                h=h,
                t=t,
                total_duration=duration,
                rms=rms,
                bands=bands,
                theme=theme,
                show_captions=show_captions,
                show_bars=show_bars,
                show_progress=show_progress,
                project_title=project_title,
            )

            # Smooth crossfade transition from previous scene
            local_t = t - float(scene["start"])
            if cur_i > 0 and 0.0 <= local_t < trans_dur:
                prev_scene = scenes[cur_i - 1]
                prev_frame = _render_scene_frame(
                    scene=prev_scene,
                    scene_image=image_cache.get(prev_scene["id"]),
                    base_bg=base_bg,
                    w=w,
                    h=h,
                    t=t,
                    total_duration=duration,
                    rms=rms,
                    bands=bands,
                    theme=theme,
                    show_captions=False,
                    show_bars=show_bars,
                    show_progress=show_progress,
                    project_title=project_title,
                )
                alpha = _ease_in_out(local_t / trans_dur)
                frame = Image.blend(prev_frame, frame, alpha)

            proc.stdin.write(frame.tobytes())

            if progress_cb and (f_idx % 8 == 0 or f_idx == total_frames - 1):
                pct = 5.0 + 90.0 * ((f_idx + 1) / float(total_frames))
                progress_cb(pct, f"Rendering frame {f_idx + 1}/{total_frames}")

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encode failed (code {ret}): {stderr_out[-400:]}")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        raise

    if progress_cb:
        progress_cb(100.0, "Video ready")
    return output_mp4
