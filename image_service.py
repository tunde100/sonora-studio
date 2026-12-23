"""Scene picture generation and asset management.

Supports:
1. OpenAI Images API (when OPENAI_API_KEY is configured)
2. Pollinations.ai (zero-key AI image endpoint when internet access is available)
3. Curated local studio artwork fallback so video generation never stalls offline.
"""

from __future__ import annotations

import base64
import hashlib
import os
import urllib.parse
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFilter


def generate_scene_image(
    prompt: str,
    output_dir: Path,
    scene_id: str,
    width: int = 1280,
    height: int = 720,
    provider: str = "auto",
) -> Path | None:
    """Generate a picture for a storyboard scene and save it locally."""
    output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f"{scene_id}:{prompt}".encode("utf-8")).hexdigest()[:10]
    out_path = output_dir / f"{scene_id}_{digest}.jpg"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path

    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    # 1. OpenAI Images API if configured
    if provider in ("auto", "openai") and api_key:
        try:
            size = "1024x1024"
            if width > height:
                size = "1536x1024"
            elif height > width:
                size = "1024x1536"
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(
                    "https://api.openai.com/v1/images/generations",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1"),
                        "prompt": prompt,
                        "size": size,
                        "n": 1,
                    },
                )
            if resp.status_code == 200:
                item = resp.json()["data"][0]
                if item.get("b64_json"):
                    raw = base64.b64decode(item["b64_json"])
                    out_path.write_bytes(raw)
                    return out_path
                if item.get("url"):
                    img_resp = httpx.get(item["url"], timeout=60.0)
                    if img_resp.status_code == 200:
                        out_path.write_bytes(img_resp.content)
                        return out_path
        except Exception:
            pass

    # 2. Pollinations.ai free endpoint
    if provider in ("auto", "pollinations"):
        try:
            encoded = urllib.parse.quote(prompt)
            url = (
                f"https://image.pollinations.ai/prompt/{encoded}"
                f"?width={min(width, 1280)}&height={min(height, 720)}&nologo=true&enhance=true"
            )
            with httpx.Client(timeout=45.0, follow_redirects=True) as client:
                resp = client.get(url)
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image"):
                out_path.write_bytes(resp.content)
                return out_path
        except Exception:
            pass

    # 3. Synthesize a tasteful textured editorial backdrop locally so the scene always has artwork
    return synthesize_editorial_backdrop(out_path, seed_text=prompt, width=width, height=height)


def synthesize_editorial_backdrop(
    out_path: Path,
    seed_text: str,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Create a rich, atmospheric studio gradient + bokeh artwork frame locally (works offline)."""
    h = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)
    palettes = [
        ((16, 20, 24), (214, 134, 70), (36, 130, 128)),
        ((18, 22, 29), (219, 174, 88), (48, 108, 136)),
        ((20, 18, 17), (205, 96, 62), (76, 120, 104)),
        ((14, 24, 22), (74, 178, 134), (214, 158, 76)),
    ]
    bg, warm, cool = palettes[h % len(palettes)]

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img, "RGBA")

    # Layered soft lighting blooms
    for i in range(6):
        ang = ((h >> (i * 3)) & 31) / 31.0
        cx = int(width * (0.15 + 0.7 * ((i * 0.27 + ang) % 1.0)))
        cy = int(height * (0.18 + 0.64 * ((i * 0.43 + ang * 0.6) % 1.0)))
        rad = int(min(width, height) * (0.28 + 0.16 * (i % 3)))
        col = warm if i % 2 == 0 else cool
        alpha = 52 + (i % 3) * 14
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(col[0], col[1], col[2], alpha))

    img = img.filter(ImageFilter.GaussianBlur(radius=max(32, min(width, height) // 12)))

    # Crisp diagonal glass planes for tactile depth
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    for k in range(3):
        offset = ((h >> (k * 4)) % 140) - 70
        x0 = int(width * (0.1 + k * 0.28)) + offset
        pts = [
            (x0, 0),
            (x0 + int(width * 0.14), 0),
            (x0 + int(width * 0.02), height),
            (x0 - int(width * 0.12), height),
        ]
        od.polygon(pts, fill=(255, 255, 255, 10 + k * 4))

    combined = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    combined.save(out_path, format="JPEG", quality=88)
    return out_path
