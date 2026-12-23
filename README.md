# Sonora Studio — All-Format Audio to Motion-Graphics Video App

Convert virtually **any audio format** (MP3, WAV, M4A, AAC, OGG, Opus, FLAC, WMA, AMR, AIFF, WebM, M4B, 3GP, AC3) into crisp **H.264/AAC MP4 videos** featuring:

- **Automatic audio normalization & spectral analysis** via FFmpeg (`ffprobe` + `loudnorm` + FFT energy bands)
- **Automatic scene storyboard planning** from speech-to-text (OpenAI Whisper when `OPENAI_API_KEY` is set) or pasted/editable scripts
- **13 animated motion-graphics archetypes** (`growth_chart`, `money_stack`, `rocket_launch`, `globe_orbit`, `lightbulb_idea`, `clock_timer`, `shield_trust`, `mic_podcast`, `code_terminal`, `heart_pulse`, `megaphone`, `target_goal`, `hero_wave`)
- **Moving pictures (Ken Burns zoom & pan)** with AI-generated artwork (OpenAI Images API or Pollinations.ai fallback), custom uploads, or offline editorial backdrops
- **Real-time audio-reactive equalizer bars** & **karaoke word-by-word kinetic captions**
- **5 curated studio themes** & **3 export formats**: `16:9` (YouTube), `9:16` (TikTok/Reels/Shorts), `1:1` (Square)

## Quick Start

```bash
# 1. Install FFmpeg (Ubuntu/Debian)
sudo apt-get update && sudo apt-get install -y ffmpeg fonts-liberation

# 2. Install Python packages
pip install -r requirements.txt

# 3. (Optional) Add OPENAI_API_KEY for Whisper transcription + GPT direction + AI images
cp .env.example .env

# 4. Run the studio server
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in your browser.

## Monetization Hooks

- Free tier: watermark/badge, 720p, 60s max duration, local motion graphics
- Pro tier: Paystack / Flutterwave / Stripe checkout gating `OPENAI_API_KEY` Whisper auto-transcription, AI scene imagery, 1080p export, and client brand presets
