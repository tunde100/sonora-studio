"""Transcript-to-storyboard planner that converts spoken text into timed visual scenes.

Detects topics, stats, keywords, mood, motion graphic archetypes, transitions,
and rich AI image prompts. Uses OpenAI GPT automatically when OPENAI_API_KEY is set,
and always includes a fast, zero-dependency local semantic planner.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

GRAPHIC_KEYWORDS: dict[str, list[str]] = {
    "money_stack": [
        "money", "income", "profit", "revenue", "price", "dollar", "naira", "sales",
        "earn", "wealth", "cash", "pay", "client", "budget", "invest", "salary",
        "subscription", "monetize", "sell", "business", "finance", "bank", "cost",
    ],
    "growth_chart": [
        "growth", "grow", "scale", "increase", "percent", "%", "metric", "data",
        "result", "profit", "double", "triple", "chart", "analytics", "traffic",
        "reach", "compound", "progress", "success", "milestone", "rise", "boost",
    ],
    "rocket_launch": [
        "launch", "start", "build", "ship", "fast", "future", "momentum", "action",
        "speed", "startup", "deploy", "takeoff", "breakthrough", "next level", "go live",
    ],
    "globe_orbit": [
        "world", "global", "remote", "anywhere", "online", "internet", "audience",
        "country", "africa", "lagos", "network", "market", "everyone", "platform",
        "social", "youtube", "tiktok", "instagram", "reach", "scale",
    ],
    "lightbulb_idea": [
        "idea", "creative", "think", "concept", "insight", "learn", "strategy",
        "secret", "tip", "lesson", "mind", "smart", "solution", "imagine", "vision",
        "story", "hook", "create",
    ],
    "clock_timer": [
        "time", "hour", "minute", "day", "week", "month", "year", "daily", "habit",
        "consistency", "schedule", "fast", "second", "save time", "automate", "routine",
    ],
    "shield_trust": [
        "trust", "safe", "security", "protect", "verified", "guarantee", "quality",
        "proof", "reliable", "truth", "privacy", "secure", "confidence", "rule",
    ],
    "mic_podcast": [
        "audio", "voice", "podcast", "sound", "speak", "record", "music", "song",
        "listen", "sermon", "talk", "episode", "interview", "say", "said", "words",
    ],
    "code_terminal": [
        "app", "software", "code", "ai", "tool", "system", "api", "automate",
        "automation", "website", "video", "generator", "render", "digital", "tech",
        "algorithm", "workflow", "bot", "script", "engine",
    ],
    "heart_pulse": [
        "love", "health", "life", "feel", "emotion", "passion", "people", "care",
        "community", "energy", "wellness", "family", "joy", "hope", "inspire", "heart",
    ],
    "megaphone": [
        "announce", "share", "post", "publish", "viral", "attention", "message",
        "brand", "marketing", "content", "audience", "promote", "news", "headline",
    ],
    "target_goal": [
        "goal", "focus", "plan", "step", "mission", "win", "achieve", "target",
        "dream", "purpose", "priority", "execute", "finish", "clear", "simple",
    ],
}

TRANSITIONS = ["fade", "slide_up", "zoom_in", "wipe"]

LABEL_MAP = {
    "money_stack": "REVENUE SIGNAL",
    "growth_chart": "MOMENTUM METRIC",
    "rocket_launch": "LAUNCH PHASE",
    "globe_orbit": "GLOBAL REACH",
    "lightbulb_idea": "KEY INSIGHT",
    "clock_timer": "TIME ADVANTAGE",
    "shield_trust": "CORE PRINCIPLE",
    "mic_podcast": "VOICE STORY",
    "code_terminal": "SYSTEM BUILD",
    "heart_pulse": "HUMAN IMPACT",
    "megaphone": "BROADCAST",
    "target_goal": "ACTION FOCUS",
    "photo_feature": "VISUAL SCENE",
    "hero_wave": "SOUND STAGE",
}


def transcribe_with_openai(audio_path: PathLike) -> dict[str, Any] | None:
    """Optionally transcribe audio with OpenAI Whisper API when OPENAI_API_KEY is set."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        with open(audio_path, "rb") as fh:
            files = {"file": (os.path.basename(str(audio_path)), fh, "audio/mpeg")}
            data = {
                "model": os.getenv("OPENAI_WHISPER_MODEL", "whisper-1"),
                "response_format": "verbose_json",
                "timestamp_granularities[]": "segment",
            }
            headers = {"Authorization": f"Bearer {api_key}"}
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers=headers,
                    data=data,
                    files=files,
                )
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


def _split_into_chunks(text: str, duration: float, pause_points: list[float] | None = None) -> list[str]:
    """Split a script into punchy visual beats sized comfortably for video duration."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        target_beats = max(3, min(6, int(round(duration / 4.5))))
        defaults = [
            "Every sound tells a story worth seeing in motion.",
            "Turn voice notes, podcasts, and songs into crisp visual narratives.",
            "Dynamic scenes, glowing captions, and moving artwork follow your rhythm.",
            "Built for reels, YouTube, ads, and client storytelling in one click.",
            "Export clean high-definition video ready to publish anywhere.",
            "Your audio just became an unforgettable visual experience.",
        ]
        return defaults[:target_beats]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if s.strip()]
    beats: list[str] = []
    for sent in sentences:
        words = sent.split()
        if len(words) <= 15:
            beats.append(sent)
        else:
            # Break long sentences cleanly on commas or ~11-word groups
            clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
            buf: list[str] = []
            for clause in clauses:
                cw = clause.split()
                if buf and len(buf) + len(cw) > 14:
                    beats.append(" ".join(buf))
                    buf = cw
                else:
                    buf.extend(cw)
                while len(buf) > 16:
                    beats.append(" ".join(buf[:11]))
                    buf = buf[11:]
            if buf:
                beats.append(" ".join(buf))

    max_beats = max(2, min(28, int(duration / 2.4)))
    while len(beats) > max_beats:
        merged: list[str] = []
        i = 0
        while i < len(beats):
            if i + 1 < len(beats) and len((beats[i] + " " + beats[i + 1]).split()) <= 20:
                merged.append(beats[i] + " " + beats[i + 1])
                i += 2
            else:
                merged.append(beats[i])
                i += 1
        if len(merged) == len(beats):
            break
        beats = merged

    return beats or [clean]


def _pick_graphic(text: str, idx: int, used: list[str]) -> str:
    low = text.lower()
    best_type = None
    best_score = 0
    for gtype, kw_list in GRAPHIC_KEYWORDS.items():
        score = sum(2 if kw in low.split() else 1 for kw in kw_list if kw in low)
        if gtype in used[-2:]:
            score -= 1
        if score > best_score:
            best_score = score
            best_type = gtype

    if best_type:
        return best_type

    fallback_cycle = [
        "hero_wave", "lightbulb_idea", "growth_chart", "globe_orbit",
        "rocket_launch", "target_goal", "mic_podcast", "megaphone",
    ]
    return fallback_cycle[idx % len(fallback_cycle)]


def _extract_stat(text: str) -> str:
    match = re.search(
        r"(\$|₦|£|€)?\d+(?:[.,]\d+)?(?:\s?(?:%|x|X|k|K|m|M|b|B|\+))?",
        text,
    )
    if match:
        token = match.group(0).strip()
        if len(token) >= 2 or token.isdigit():
            return token
    return ""


def _extract_keywords(text: str, count: int = 3) -> list[str]:
    stop = {
        "the", "and", "for", "that", "with", "this", "from", "your", "into",
        "have", "will", "just", "make", "more", "what", "when", "they", "them",
        "about", "every", "been", "were", "like", "then", "than", "also", "turn",
        "turns", "turns", "over", "only", "can", "are", "you", "our", "out",
    }
    words = re.findall(r"[A-Za-z][A-Za-z'-]{3,}", text)
    seen: list[str] = []
    for w in words:
        lw = w.lower()
        if lw not in stop and lw not in [s.lower() for s in seen]:
            seen.append(w.capitalize())
        if len(seen) >= count:
            break
    return seen


def _make_headline(text: str) -> str:
    words = re.findall(r"[A-Za-z0-9$₦£€%+'-]+", text)
    if not words:
        return "SOUND IN MOTION"
    trailing_stop = {"and", "or", "the", "a", "an", "to", "of", "with", "for", "when", "that", "in", "on", "your", "our", "is", "are", "but", "by"}
    headline_words = words[:5]
    while len(headline_words) > 2 and headline_words[-1].lower().strip(",.;:") in trailing_stop:
        headline_words.pop()
    return " ".join(headline_words).rstrip(",.;:").upper()


def _make_image_prompt(text: str, graphic: str) -> str:
    visual_hints = {
        "money_stack": "minimalist editorial finance studio still life, brushed gold coins, warm dark slate desk",
        "growth_chart": "sleek modern glass architecture rising toward golden dusk sky, calm reflective water",
        "rocket_launch": "cinematic night launch glow across clear desert horizon, clean editorial photography",
        "globe_orbit": "luminous world connections photographed from orbit at twilight, amber and teal lights",
        "lightbulb_idea": "warm filament bulb glowing in quiet architectural studio, soft dramatic shadows",
        "clock_timer": "macro shot of brushed brass mechanical watch gears in soft warm studio light",
        "shield_trust": "clean minimalist geometric stone arch illuminated by calm morning light",
        "mic_podcast": "condenser microphone on sunlit wooden creator desk with subtle soundwave display",
        "code_terminal": "dark matte designer workstation displaying clean amber and teal visual geometry",
        "heart_pulse": "warm golden sunrise shining through atmospheric coastal mist, uplifting editorial tone",
        "megaphone": "stylized studio acoustic horn and frosted glass waves in warm directional light",
        "target_goal": "minimalist desert ridge path leading straight toward crisp golden sunrise",
        "hero_wave": "flowing brushed brass and teal frosted glass acoustic ribbons on deep obsidian backdrop",
    }
    base = visual_hints.get(graphic, visual_hints["hero_wave"])
    kws = ", ".join(_extract_keywords(text, 3)).lower()
    if kws:
        return f"{base}, subtle visual metaphor for {kws}, no text, no watermark, film grain, 16:9 editorial"
    return f"{base}, no text, no watermark, film grain, 16:9 editorial"


def build_word_timings(text: str, start: float, end: float) -> list[dict[str, Any]]:
    words = [w for w in text.strip().split() if w]
    if not words:
        return []
    span = max(0.3, end - start)
    weights = [max(2.0, len(re.sub(r"[^A-Za-z0-9]", "", w))) + (2.0 if w[-1] in ",.;:!?" else 0.0) for w in words]
    total_w = sum(weights) or float(len(words))
    cursor = start
    timings: list[dict[str, Any]] = []
    for w, wt in zip(words, weights):
        dur = span * (wt / total_w)
        timings.append({
            "word": w,
            "start": round(cursor, 3),
            "end": round(min(end, cursor + dur), 3),
        })
        cursor += dur
    return timings


def plan_scenes_from_segments(
    segments: list[dict[str, Any]],
    duration: float,
    demo_images: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build scenes from Whisper timestamped segments."""
    scenes: list[dict[str, Any]] = []
    used_graphics: list[str] = []
    demo_imgs = demo_images or []

    for idx, seg in enumerate(segments):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = max(0.0, float(seg.get("start", 0.0)))
        end = min(duration, float(seg.get("end", start + 3.0)))
        if end <= start:
            end = min(duration, start + 2.5)
        graphic = _pick_graphic(text, idx, used_graphics)
        used_graphics.append(graphic)
        stat = _extract_stat(text)
        image_url = demo_imgs[idx % len(demo_imgs)] if demo_imgs and idx % 2 == 0 else ""

        scenes.append({
            "id": f"scene-{idx + 1}",
            "index": idx + 1,
            "start": round(start, 2),
            "end": round(end, 2),
            "text": text,
            "headline": _make_headline(text),
            "badge": LABEL_MAP.get(graphic, "MOTION SCENE"),
            "stat": stat,
            "keywords": _extract_keywords(text, 3),
            "graphic": graphic,
            "layout": "photo_blend" if image_url else ("stat_hero" if stat else "motion_stage"),
            "transition": TRANSITIONS[idx % len(TRANSITIONS)],
            "image_url": image_url,
            "image_prompt": _make_image_prompt(text, graphic),
            "words": build_word_timings(text, start, end),
        })

    if scenes:
        scenes[0]["start"] = 0.0
        scenes[-1]["end"] = round(duration, 2)
    return scenes


def plan_scenes(
    transcript: str,
    duration: float,
    pause_points: list[float] | None = None,
    whisper_segments: list[dict[str, Any]] | None = None,
    demo_images: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Create a timed visual storyboard covering the entire audio duration."""
    if whisper_segments:
        scenes = plan_scenes_from_segments(whisper_segments, duration, demo_images=demo_images)
        if scenes:
            return scenes

    beats = _split_into_chunks(transcript, duration, pause_points=pause_points)
    word_counts = [max(4, len(b.split())) for b in beats]
    total_words = sum(word_counts) or len(beats)

    cursor = 0.0
    scenes: list[dict[str, Any]] = []
    used_graphics: list[str] = []
    demo_imgs = demo_images or []

    for idx, beat in enumerate(beats):
        proportion = word_counts[idx] / float(total_words)
        seg_dur = duration * proportion
        start = cursor
        end = duration if idx == len(beats) - 1 else min(duration, cursor + seg_dur)
        # Snap gently to a nearby silence point if within 0.65s
        if pause_points and idx < len(beats) - 1:
            nearest = min(pause_points, key=lambda p: abs(p - end))
            if abs(nearest - end) <= 0.65 and nearest > start + 1.4:
                end = nearest
        cursor = end

        graphic = _pick_graphic(beat, idx, used_graphics)
        used_graphics.append(graphic)
        stat = _extract_stat(beat)
        image_url = demo_imgs[idx % len(demo_imgs)] if demo_imgs and (idx == 0 or idx % 2 == 1) else ""

        scenes.append({
            "id": f"scene-{idx + 1}",
            "index": idx + 1,
            "start": round(start, 2),
            "end": round(end, 2),
            "text": beat,
            "headline": _make_headline(beat),
            "badge": LABEL_MAP.get(graphic, "MOTION SCENE"),
            "stat": stat,
            "keywords": _extract_keywords(beat, 3),
            "graphic": graphic,
            "layout": "photo_blend" if image_url else ("stat_hero" if stat else "motion_stage"),
            "transition": TRANSITIONS[idx % len(TRANSITIONS)],
            "image_url": image_url,
            "image_prompt": _make_image_prompt(beat, graphic),
            "words": build_word_timings(beat, start, end),
        })

    return scenes


def enhance_scenes_with_openai(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Optionally polish headlines, graphic choices, and image prompts via OpenAI GPT."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or not scenes:
        return scenes

    allowed_graphics = list(GRAPHIC_KEYWORDS.keys()) + ["hero_wave"]
    compact = [
        {"id": s["id"], "text": s["text"], "graphic": s["graphic"], "headline": s["headline"]}
        for s in scenes
    ]
    prompt = (
        "You are a motion graphics creative director. For each scene below, return a JSON object "
        '{"scenes":[{"id":"...","headline":"2-5 punchy uppercase words","badge":"2 words",'
        f'"graphic":"one of {allowed_graphics}","image_prompt":"rich cinematic editorial visual description, no text"}}]}} '
        f"Scenes: {json.dumps(compact)}"
    )
    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.4,
                },
            )
        if resp.status_code != 200:
            return scenes
        data = resp.json()
        parsed = json.loads(data["choices"][0]["message"]["content"])
        by_id = {item["id"]: item for item in parsed.get("scenes", []) if "id" in item}
        for s in scenes:
            upd = by_id.get(s["id"])
            if not upd:
                continue
            if upd.get("headline"):
                s["headline"] = str(upd["headline"]).upper()[:42]
            if upd.get("badge"):
                s["badge"] = str(upd["badge"]).upper()[:22]
            if upd.get("graphic") in allowed_graphics:
                s["graphic"] = upd["graphic"]
            if upd.get("image_prompt"):
                s["image_prompt"] = str(upd["image_prompt"])
    except Exception:
        return scenes
    return scenes


# Type hint import kept at end to avoid clutter
import os as _os  # noqa: E402,F401
PathLike = str | os.PathLike[str]
