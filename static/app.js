(() => {
  const THEMES = {
    obsidian_brass: {
      name: "Obsidian Brass",
      bg: "#0f1114", bgAlt: "#1a1e24", accent: "#e0a44e", accent2: "#40aea8",
      text: "#f4f0e8", muted: "#9ea2a8", card: "#16191e", onAccent: "#12100c", isLight: false
    },
    editorial_cream: {
      name: "Editorial Cream",
      bg: "#f3ede2", bgAlt: "#e7dece", accent: "#c45634", accent2: "#2c605e",
      text: "#1e1b18", muted: "#6a625a", card: "#faf6ee", onAccent: "#faf6ee", isLight: true
    },
    midnight_cyan: {
      name: "Midnight Cyan",
      bg: "#0a121c", bgAlt: "#12202e", accent: "#48c6d4", accent2: "#ecb25c",
      text: "#eef4f8", muted: "#889eb0", card: "#101a26", onAccent: "#0a121c", isLight: false
    },
    terracotta_film: {
      name: "Terracotta Film",
      bg: "#181210", bgAlt: "#281c18", accent: "#e0724a", accent2: "#e8be7c",
      text: "#f8f0e8", muted: "#b0988c", card: "#201815", onAccent: "#181210", isLight: false
    },
    emerald_signal: {
      name: "Emerald Signal",
      bg: "#0c1412", bgAlt: "#14221e", accent: "#4ac48e", accent2: "#e4b256",
      text: "#eef6f2", muted: "#8ca49a", card: "#111c19", onAccent: "#0c1412", isLight: false
    }
  };

  const ASPECTS = {
    "16:9": { w: 1280, h: 720 },
    "9:16": { w: 720, h: 1280 },
    "1:1": { w: 960, h: 960 }
  };

  const GRAPHIC_OPTIONS = [
    ["hero_wave", "Soundwave Bars"],
    ["growth_chart", "Growth Chart"],
    ["money_stack", "Money / Coins"],
    ["rocket_launch", "Rocket Launch"],
    ["globe_orbit", "Global Orbit"],
    ["lightbulb_idea", "Idea Bulb"],
    ["clock_timer", "Clock / Time"],
    ["shield_trust", "Shield / Trust"],
    ["mic_podcast", "Studio Mic"],
    ["code_terminal", "App / Code"],
    ["heart_pulse", "Pulse / Life"],
    ["megaphone", "Megaphone"],
    ["target_goal", "Target Goal"],
  ];

  const state = {
    project: null,
    aspect: "16:9",
    theme: "obsidian_brass",
    showCaptions: true,
    showBars: true,
    showProgress: true,
    playing: false,
    currentTime: 0,
    imageCache: new Map(),
    audioCtx: null,
    analyser: null,
    freqBins: null,
    rafId: null,
    pollTimer: null,
  };

  // Elements
  const previewCanvas = document.getElementById("preview-canvas");
  const ctx = previewCanvas.getContext("2d");
  const wfCanvas = document.getElementById("waveform-canvas");
  const wfCtx = wfCanvas.getContext("2d");
  const audioEl = document.getElementById("audio-el");
  const btnPlay = document.getElementById("btn-play");
  const playIcon = document.getElementById("play-icon");
  const timecodeEl = document.getElementById("timecode");
  const playheadEl = document.getElementById("playhead");
  const waveformWrap = document.getElementById("waveform-wrap");
  const sceneMarkersEl = document.getElementById("scene-markers");
  const sceneStripEl = document.getElementById("scene-strip");
  const activeSceneIndicator = document.getElementById("active-scene-indicator");
  const stageFormatMeta = document.getElementById("stage-format-meta");
  const projectTitleInput = document.getElementById("project-title");
  const themeSelect = document.getElementById("theme-select");
  const transcriptInput = document.getElementById("transcript-input");
  const transcriptionSource = document.getElementById("transcription-source");
  const scenesListEl = document.getElementById("scenes-list");
  const scenesCountLabel = document.getElementById("scenes-count-label");
  const toastEl = document.getElementById("toast");

  function showToast(msg, ms = 3000) {
    toastEl.textContent = msg;
    toastEl.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { toastEl.hidden = true; }, ms);
  }

  function formatTime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function hexToRgba(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  }

  function easeOutCubic(x) {
    const c = Math.max(0, Math.min(1, x));
    return 1 - Math.pow(1 - c, 3);
  }

  function easeInOut(x) {
    const c = Math.max(0, Math.min(1, x));
    return c * c * (3 - 2 * c);
  }

  function preloadSceneImages(scenes) {
    for (const s of scenes || []) {
      const url = (s.image_url || "").trim();
      if (!url || state.imageCache.has(url)) continue;
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        state.imageCache.set(url, img);
        renderPreviewFrame(state.currentTime);
      };
      img.src = url;
      state.imageCache.set(url, null);
    }
  }

  function setupWebAudio() {
    if (state.audioCtx) return;
    try {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AudioContext();
      const src = state.audioCtx.createMediaElementSource(audioEl);
      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 64;
      state.freqBins = new Uint8Array(state.analyser.frequencyBinCount);
      src.connect(state.analyser);
      state.analyser.connect(state.audioCtx.destination);
    } catch (_) {
      state.analyser = null;
    }
  }

  function getLiveSpectrum(t) {
    const count = 24;
    const out = new Array(count).fill(0);
    if (state.playing && state.analyser && state.freqBins) {
      state.analyser.getByteFrequencyData(state.freqBins);
      let sum = 0;
      for (let i = 0; i < count; i++) {
        const v = (state.freqBins[i] || 0) / 255;
        out[i] = Math.min(1, Math.pow(v, 0.9));
        sum += out[i];
      }
      if (sum > 0.05) {
        return { bands: out, rms: sum / count };
      }
    }
    // Smooth fallback reactive envelope derived from precomputed waveform + gentle motion
    const wf = state.project?.waveform || [];
    const dur = Math.max(0.1, state.project?.meta?.duration || 18);
    const idx = Math.min(wf.length - 1, Math.max(0, Math.floor((t / dur) * wf.length)));
    const base = wf.length ? wf[idx] : 0.45;
    let total = 0;
    for (let i = 0; i < count; i++) {
      const wave = 0.4 + 0.6 * Math.abs(Math.sin(t * (2.6 + (i % 5) * 0.45) + i * 0.55));
      const shape = 0.55 + 0.45 * Math.sin((i / count) * Math.PI);
      out[i] = Math.min(1, base * wave * shape * 1.15);
      total += out[i];
    }
    return { bands: out, rms: Math.min(1, total / count * 1.3) };
  }

  function getActiveSceneIndex(t) {
    const scenes = state.project?.scenes || [];
    if (!scenes.length) return 0;
    for (let i = 0; i < scenes.length; i++) {
      if (t >= scenes[i].start && t <= scenes[i].end) return i;
    }
    return t > scenes[scenes.length - 1].end ? scenes.length - 1 : 0;
  }

  function wrapLines(c, text, maxW) {
    const words = (text || "").split(/\s+/).filter(Boolean);
    const lines = [];
    let cur = "";
    for (const w of words) {
      const test = cur ? `${cur} ${w}` : w;
      if (c.measureText(test).width > maxW && cur) {
        lines.push(cur);
        cur = w;
      } else {
        cur = test;
      }
    }
    if (cur) lines.push(cur);
    return lines;
  }

  function drawMotionGraphic(c, graphic, cx, cy, size, localT, rms, theme, stat) {
    const enter = easeOutCubic(Math.min(1, localT / 0.72));
    const pulse = 1 + 0.055 * rms + 0.02 * Math.sin(localT * 3.1);
    const s = size * (0.82 + 0.18 * enter) * pulse;

    c.save();
    // Soft halo card
    c.beginPath();
    c.arc(cx, cy, s * 0.88, 0, Math.PI * 2);
    c.fillStyle = hexToRgba(theme.card, 0.68);
    c.fill();
    c.lineWidth = 2;
    c.strokeStyle = hexToRgba(theme.accent, 0.28 + 0.25 * rms);
    c.stroke();

    // Orbit arcs
    const ang = localT * 0.9;
    c.lineWidth = 3;
    c.beginPath();
    c.arc(cx, cy, s * 1.04, ang, ang + 1.35);
    c.strokeStyle = hexToRgba(theme.accent2, 0.7);
    c.stroke();
    c.beginPath();
    c.arc(cx, cy, s * 1.04, ang + Math.PI, ang + Math.PI + 1.08);
    c.strokeStyle = hexToRgba(theme.accent, 0.8);
    c.stroke();

    c.lineCap = "round";
    c.lineJoin = "round";

    if (graphic === "growth_chart") {
      const bars = [0.34, 0.50, 0.44, 0.68, 0.88, 1.0];
      const bw = s * 0.14;
      const gap = s * 0.065;
      const tw = bars.length * bw + (bars.length - 1) * gap;
      const x0 = cx - tw / 2;
      const yBase = cy + s * 0.40;
      const maxH = s * 0.78;
      c.strokeStyle = hexToRgba(theme.muted, 0.7);
      c.lineWidth = 3;
      c.beginPath();
      c.moveTo(x0 - 12, yBase);
      c.lineTo(x0 + tw + 12, yBase);
      c.stroke();
      const pts = [];
      bars.forEach((val, idx) => {
        const grow = easeOutCubic(Math.min(1, Math.max(0, (localT - idx * 0.08) / 0.5)));
        const hVal = maxH * val * grow * (0.94 + 0.09 * rms * Math.sin(localT * 6 + idx));
        const bx = x0 + idx * (bw + gap);
        c.fillStyle = idx >= 4 ? theme.accent : theme.accent2;
        c.beginPath();
        c.roundRect(bx, yBase - hVal, bw, hVal, 6);
        c.fill();
        pts.push([bx + bw / 2, yBase - hVal - 12]);
      });
      c.strokeStyle = theme.text;
      c.lineWidth = 4;
      c.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? c.moveTo(px, py) : c.lineTo(px, py)));
      c.stroke();
      const [ex, ey] = pts[pts.length - 1];
      c.fillStyle = theme.accent;
      c.beginPath();
      c.arc(ex, ey, 7, 0, Math.PI * 2);
      c.fill();
    } else if (graphic === "money_stack") {
      for (let i = 0; i < 4; i++) {
        const lift = easeOutCubic(Math.min(1, Math.max(0, (localT - i * 0.1) / 0.45)));
        const yy = cy + s * (0.34 - i * 0.17 * lift) + Math.sin(localT * 3 + i) * 3;
        c.fillStyle = "#8a5e22";
        c.beginPath();
        c.ellipse(cx, yy + 9, s * 0.42, s * 0.12, 0, 0, Math.PI * 2);
        c.fill();
        c.fillStyle = i % 2 === 0 ? theme.accent : theme.accent2;
        c.beginPath();
        c.ellipse(cx, yy, s * 0.42, s * 0.12, 0, 0, Math.PI * 2);
        c.fill();
        c.strokeStyle = hexToRgba(theme.text, 0.55);
        c.lineWidth = 2;
        c.stroke();
      }
      c.fillStyle = theme.text;
      c.font = `800 ${Math.round(s * 0.28)}px "Plus Jakarta Sans", sans-serif`;
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillText(stat || "$", cx, cy - s * 0.56);
    } else if (graphic === "rocket_launch") {
      const bob = Math.sin(localT * 5) * 6 - enter * 8;
      const ry = cy + bob;
      const fl = s * (0.28 + 0.18 * rms + 0.08 * Math.sin(localT * 18));
      c.fillStyle = theme.accent;
      c.beginPath();
      c.moveTo(cx - s * 0.12, ry + s * 0.24);
      c.lineTo(cx + s * 0.12, ry + s * 0.24);
      c.lineTo(cx, ry + s * 0.24 + fl);
      c.closePath();
      c.fill();
      c.fillStyle = theme.accent2;
      c.beginPath();
      c.moveTo(cx - s * 0.16, ry + s * 0.04);
      c.lineTo(cx - s * 0.34, ry + s * 0.30);
      c.lineTo(cx - s * 0.12, ry + s * 0.24);
      c.fill();
      c.beginPath();
      c.moveTo(cx + s * 0.16, ry + s * 0.04);
      c.lineTo(cx + s * 0.34, ry + s * 0.30);
      c.lineTo(cx + s * 0.12, ry + s * 0.24);
      c.fill();
      c.fillStyle = theme.text;
      c.beginPath();
      c.ellipse(cx, ry - s * 0.08, s * 0.18, s * 0.40, 0, 0, Math.PI * 2);
      c.fill();
      c.fillStyle = theme.accent2;
      c.beginPath();
      c.arc(cx, ry - s * 0.12, s * 0.085, 0, Math.PI * 2);
      c.fill();
    } else if (graphic === "globe_orbit") {
      const r = s * 0.46;
      c.strokeStyle = theme.accent2;
      c.lineWidth = 4;
      c.beginPath();
      c.arc(cx, cy, r, 0, Math.PI * 2);
      c.stroke();
      c.beginPath();
      c.moveTo(cx - r, cy);
      c.lineTo(cx + r, cy);
      c.stroke();
      const mr = Math.max(6, Math.abs(Math.cos(localT * 0.9)) * r);
      c.strokeStyle = theme.accent;
      c.lineWidth = 3;
      c.beginPath();
      c.ellipse(cx, cy, mr, r, 0, 0, Math.PI * 2);
      c.stroke();
      const ox = cx + Math.cos(localT * 1.9) * r * 1.24;
      const oy = cy + Math.sin(localT * 1.9) * r * 0.42;
      c.fillStyle = theme.accent;
      c.beginPath();
      c.arc(ox, oy, 9, 0, Math.PI * 2);
      c.fill();
    } else if (graphic === "clock_timer") {
      const r = s * 0.48;
      c.strokeStyle = theme.text;
      c.lineWidth = 5;
      c.beginPath();
      c.arc(cx, cy, r, 0, Math.PI * 2);
      c.stroke();
      for (let i = 0; i < 12; i++) {
        const a = (i * Math.PI) / 6;
        c.beginPath();
        c.moveTo(cx + Math.cos(a) * r * 0.80, cy + Math.sin(a) * r * 0.80);
        c.lineTo(cx + Math.cos(a) * r * 0.92, cy + Math.sin(a) * r * 0.92);
        c.strokeStyle = theme.muted;
        c.lineWidth = 3;
        c.stroke();
      }
      const sa = localT * 2.2 - Math.PI / 2;
      const ma = localT * 0.35 - Math.PI / 2;
      c.strokeStyle = theme.text;
      c.lineWidth = 6;
      c.beginPath();
      c.moveTo(cx, cy);
      c.lineTo(cx + Math.cos(ma) * r * 0.50, cy + Math.sin(ma) * r * 0.50);
      c.stroke();
      c.strokeStyle = theme.accent;
      c.lineWidth = 4;
      c.beginPath();
      c.moveTo(cx, cy);
      c.lineTo(cx + Math.cos(sa) * r * 0.72, cy + Math.sin(sa) * r * 0.72);
      c.stroke();
    } else if (graphic === "lightbulb_idea") {
      for (let k = 0; k < 8; k++) {
        const a = k * (Math.PI / 4) + localT * 0.25;
        const inner = s * 0.44;
        const outer = s * (0.58 + 0.08 * Math.sin(localT * 5 + k) + 0.08 * rms);
        c.strokeStyle = theme.accent;
        c.lineWidth = 4;
        c.beginPath();
        c.moveTo(cx + Math.cos(a) * inner, cy - s * 0.05 + Math.sin(a) * inner);
        c.lineTo(cx + Math.cos(a) * outer, cy - s * 0.05 + Math.sin(a) * outer);
        c.stroke();
      }
      c.fillStyle = theme.accent;
      c.beginPath();
      c.arc(cx, cy - s * 0.08, s * 0.29, 0, Math.PI * 2);
      c.fill();
      c.fillStyle = theme.text;
      c.beginPath();
      c.roundRect(cx - s * 0.14, cy + s * 0.17, s * 0.28, s * 0.22, 6);
      c.fill();
    } else if (graphic === "shield_trust") {
      c.fillStyle = theme.accent2;
      c.strokeStyle = theme.text;
      c.lineWidth = 4;
      c.beginPath();
      c.moveTo(cx, cy - s * 0.50);
      c.lineTo(cx + s * 0.42, cy - s * 0.34);
      c.lineTo(cx + s * 0.34, cy + s * 0.14);
      c.lineTo(cx, cy + s * 0.52);
      c.lineTo(cx - s * 0.34, cy + s * 0.14);
      c.lineTo(cx - s * 0.42, cy - s * 0.34);
      c.closePath();
      c.fill();
      c.stroke();
      c.strokeStyle = theme.card;
      c.lineWidth = 8;
      c.beginPath();
      c.moveTo(cx - s * 0.18, cy + s * 0.02);
      c.lineTo(cx - s * 0.03, cy + s * 0.18);
      c.lineTo(cx + s * 0.22, cy - s * 0.14);
      c.stroke();
    } else if (graphic === "code_terminal") {
      const x0 = cx - s * 0.54, y0 = cy - s * 0.36, w0 = s * 1.08, h0 = s * 0.72;
      c.fillStyle = hexToRgba(theme.card, 0.94);
      c.strokeStyle = theme.accent2;
      c.lineWidth = 4;
      c.beginPath();
      c.roundRect(x0, y0, w0, h0, 16);
      c.fill();
      c.stroke();
      [theme.accent, theme.accent2, theme.muted].forEach((col, i) => {
        c.fillStyle = col;
        c.beginPath();
        c.arc(x0 + 22 + i * 18, y0 + 21, 5.5, 0, Math.PI * 2);
        c.fill();
      });
      [0.68, 0.48, 0.78, 0.38].forEach((ln, i) => {
        const rev = Math.max(0.12, Math.min(1, localT * 1.4 - i * 0.25));
        c.fillStyle = i % 2 === 0 ? theme.accent : theme.text;
        c.beginPath();
        c.roundRect(x0 + 24, y0 + 48 + i * s * 0.13, (w0 - 48) * ln * rev, 9, 4);
        c.fill();
      });
    } else if (graphic === "heart_pulse") {
      const b = 1 + 0.12 * Math.pow(Math.sin(localT * 6), 6) + 0.1 * rms;
      c.strokeStyle = theme.accent;
      c.lineWidth = 7;
      c.beginPath();
      c.moveTo(cx - s * 0.56, cy);
      c.lineTo(cx - s * 0.28, cy);
      c.lineTo(cx - s * 0.16, cy - s * 0.24 * b);
      c.lineTo(cx - s * 0.02, cy + s * 0.30 * b);
      c.lineTo(cx + s * 0.12, cy - s * 0.42 * b);
      c.lineTo(cx + s * 0.24, cy + s * 0.12 * b);
      c.lineTo(cx + s * 0.32, cy);
      c.lineTo(cx + s * 0.56, cy);
      c.stroke();
      const px = cx - s * 0.56 + ((localT * 1.8) % 1) * s * 1.12;
      c.fillStyle = theme.accent2;
      c.beginPath();
      c.arc(px, cy, 8, 0, Math.PI * 2);
      c.fill();
    } else if (graphic === "megaphone") {
      c.fillStyle = theme.accent;
      c.beginPath();
      c.moveTo(cx - s * 0.32, cy - s * 0.12);
      c.lineTo(cx + s * 0.16, cy - s * 0.36);
      c.lineTo(cx + s * 0.16, cy + s * 0.36);
      c.lineTo(cx - s * 0.32, cy + s * 0.12);
      c.closePath();
      c.fill();
      c.fillStyle = theme.text;
      c.beginPath();
      c.roundRect(cx - s * 0.46, cy - s * 0.14, s * 0.2, s * 0.28, 6);
      c.fill();
      for (let i = 0; i < 3; i++) {
        const p = (localT * 1.6 + i * 0.33) % 1;
        c.strokeStyle = hexToRgba(theme.text, 1 - p);
        c.lineWidth = 4;
        c.beginPath();
        c.arc(cx + s * 0.12, cy, s * (0.20 + p * 0.38), -0.7, 0.7);
        c.stroke();
      }
    } else if (graphic === "target_goal") {
      [[0.52, theme.accent2], [0.34, theme.text], [0.16, theme.accent]].forEach(([rad, col]) => {
        c.fillStyle = col;
        c.beginPath();
        c.arc(cx, cy, s * rad, 0, Math.PI * 2);
        c.fill();
      });
      const slide = easeOutCubic(Math.min(1, localT / 0.6));
      const dx = cx + s * (0.58 * (1 - slide) + 0.04);
      const dy = cy - s * (0.48 * (1 - slide) + 0.04);
      c.strokeStyle = theme.text;
      c.lineWidth = 6;
      c.beginPath();
      c.moveTo(dx, dy);
      c.lineTo(dx + s * 0.32, dy - s * 0.32);
      c.stroke();
    } else if (graphic === "mic_podcast") {
      c.fillStyle = theme.text;
      c.beginPath();
      c.roundRect(cx - s * 0.18, cy - s * 0.44, s * 0.36, s * 0.54, s * 0.18);
      c.fill();
      c.strokeStyle = theme.accent;
      c.lineWidth = 6;
      c.beginPath();
      c.arc(cx, cy + s * 0.01, s * 0.30, 0, Math.PI);
      c.stroke();
      c.beginPath();
      c.moveTo(cx, cy + s * 0.31);
      c.lineTo(cx, cy + s * 0.46);
      c.stroke();
      c.strokeStyle = theme.accent2;
      c.beginPath();
      c.moveTo(cx - s * 0.20, cy + s * 0.46);
      c.lineTo(cx + s * 0.20, cy + s * 0.46);
      c.stroke();
    } else {
      const n = 9;
      const bw = s * 0.075;
      const gap = s * 0.045;
      const tw = n * bw + (n - 1) * gap;
      const x0 = cx - tw / 2;
      for (let i = 0; i < n; i++) {
        const dist = Math.abs(i - (n - 1) / 2) / 4.5;
        const wv = 0.35 + 0.65 * Math.abs(Math.sin(localT * 4.5 + i * 0.7));
        const bh = s * (0.24 + (1 - dist * 0.55) * 0.62 * wv * (0.55 + 0.75 * rms));
        c.fillStyle = i % 2 === 0 ? theme.accent : theme.accent2;
        c.beginPath();
        c.roundRect(x0 + i * (bw + gap), cy - bh / 2, bw, bh, bw / 2);
        c.fill();
      }
    }

    c.restore();
  }

  function drawCoverKenBurns(c, img, w, h, progress, idx, rms) {
    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    const tr = w / h;
    const ir = iw / ih;
    const baseW = ir > tr ? ih * tr : iw;
    const baseH = ir > tr ? ih : iw / tr;
    const zoom = 1.04 + 0.1 * easeInOut(progress) + 0.015 * rms;
    const cropW = baseW / zoom;
    const cropH = baseH / zoom;
    const dir = idx % 2 === 0 ? 1 : -1;
    const sx = (iw - cropW) * Math.max(0, Math.min(1, 0.5 + dir * (progress - 0.5) * 0.35));
    const sy = (ih - cropH) * Math.max(0, Math.min(1, 0.5 + (progress - 0.5) * 0.15));
    c.drawImage(img, sx, sy, cropW, cropH, 0, 0, w, h);
  }

  function renderPreviewFrame(t) {
    if (!state.project) return;
    const { w, h } = ASPECTS[state.aspect] || ASPECTS["16:9"];
    if (previewCanvas.width !== w || previewCanvas.height !== h) {
      previewCanvas.width = w;
      previewCanvas.height = h;
    }
    const theme = THEMES[state.theme] || THEMES.obsidian_brass;
    const scenes = state.project.scenes || [];
    if (!scenes.length) return;

    const sIdx = getActiveSceneIndex(t);
    const scene = scenes[sIdx];
    const start = Number(scene.start || 0);
    const end = Math.max(start + 0.2, Number(scene.end || start + 3));
    const localT = Math.max(0, t - start);
    const progress = Math.max(0, Math.min(1, localT / (end - start)));
    const enter = easeOutCubic(Math.min(1, localT / 0.55));
    const { bands, rms } = getLiveSpectrum(t);
    const dur = Math.max(0.1, state.project.meta?.duration || 18);
    const isVert = h > w;

    // Background
    const img = scene.image_url ? state.imageCache.get(scene.image_url) : null;
    if (img) {
      drawCoverKenBurns(ctx, img, w, h, progress, sIdx + 1, rms);
      ctx.fillStyle = hexToRgba(theme.bg, theme.isLight ? 0.74 : 0.60);
      ctx.fillRect(0, 0, w, h);
    } else {
      const grad = ctx.createLinearGradient(0, 0, w, h);
      grad.addColorStop(0, theme.bg);
      grad.addColorStop(1, theme.bgAlt);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      const rg1 = ctx.createRadialGradient(w * 0.8, h * 0.24, 10, w * 0.8, h * 0.24, Math.max(w, h) * 0.45);
      rg1.addColorStop(0, hexToRgba(theme.accent, 0.16));
      rg1.addColorStop(1, "transparent");
      ctx.fillStyle = rg1;
      ctx.fillRect(0, 0, w, h);
    }

    // Floating dust motes
    for (let i = 0; i < 16; i++) {
      const sd = i * 1.713;
      const mx = ((Math.sin(sd * 3.1) * 0.5 + 0.5) + 0.025 * Math.sin(t * (0.35 + (i % 4) * 0.12) + sd)) * w;
      const my = (((Math.cos(sd * 2.3) * 0.5 + 0.5) - (t * (0.015 + (i % 5) * 0.005))) % 1 + 1) % 1 * h;
      const mr = 1.6 + (i % 4) * 1.1 + rms * 1.5;
      ctx.fillStyle = hexToRgba(i % 2 === 0 ? theme.accent : theme.accent2, 0.18 + rms * 0.14);
      ctx.beginPath();
      ctx.arc(mx, my, mr, 0, Math.PI * 2);
      ctx.fill();
    }

    const pad = Math.round(Math.min(w, h) * 0.065);
    const monoSize = Math.max(13, Math.round(Math.min(w, h) * 0.02));
    ctx.font = `600 ${monoSize}px "IBM Plex Mono", monospace`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const badge = (scene.badge || "MOTION SCENE").toUpperCase();
    const bw = ctx.measureText(badge).width + 28;
    ctx.fillStyle = theme.accent;
    ctx.beginPath();
    ctx.roundRect(pad, pad, bw, 34, 17);
    ctx.fill();
    ctx.fillStyle = theme.onAccent;
    ctx.fillText(badge, pad + 14, pad + 17);

    if (!isVert && state.project.title) {
      ctx.textAlign = "right";
      ctx.fillStyle = hexToRgba(theme.muted, 0.85);
      ctx.fillText(state.project.title.slice(0, 28), w - pad, pad + 17);
      ctx.textAlign = "left";
    }

    // Motion graphic + headline
    if (isVert) {
      drawMotionGraphic(ctx, scene.graphic || "hero_wave", w * 0.5, h * 0.30, w * 0.30, localT, rms, theme, scene.stat);
      const hlSize = Math.max(30, Math.round(w * 0.072));
      ctx.font = `800 ${hlSize}px "Plus Jakarta Sans", sans-serif`;
      ctx.textAlign = "center";
      ctx.fillStyle = hexToRgba(theme.text, enter);
      const lines = wrapLines(ctx, scene.headline || "", w * 0.84).slice(0, 3);
      lines.forEach((ln, i) => ctx.fillText(ln, w / 2, h * 0.50 + i * hlSize * 1.18 - (1 - enter) * 18));
    } else {
      drawMotionGraphic(ctx, scene.graphic || "hero_wave", w * 0.72, h * 0.39, Math.min(w, h) * 0.27, localT, rms, theme, scene.stat);
      const hlSize = Math.max(30, Math.round(w * 0.044));
      ctx.font = `800 ${hlSize}px "Plus Jakarta Sans", sans-serif`;
      ctx.textAlign = "left";
      ctx.fillStyle = hexToRgba(theme.text, enter);
      const lines = wrapLines(ctx, scene.headline || "", w * 0.48).slice(0, 3);
      let curY = h * 0.27 - (1 - enter) * 20;
      lines.forEach((ln, i) => {
        ctx.fillText(ln, pad, curY + i * hlSize * 1.16);
      });
      curY += lines.length * hlSize * 1.16 + 18;
      if (scene.stat) {
        const stSize = Math.max(34, Math.round(w * 0.056));
        ctx.font = `800 ${stSize}px "Plus Jakarta Sans", sans-serif`;
        ctx.fillStyle = theme.accent;
        ctx.fillText(scene.stat, pad, curY);
        curY += stSize * 1.18;
      }
      const kws = scene.keywords || [];
      if (kws.length) {
        const kf = Math.max(13, Math.round(Math.min(w, h) * 0.022));
        ctx.font = `600 ${kf}px "IBM Plex Mono", monospace`;
        let kx = pad;
        for (const kw of kws.slice(0, 3)) {
          const txt = `#${String(kw).toUpperCase()}`;
          const tw = ctx.measureText(txt).width + 20;
          ctx.fillStyle = hexToRgba(theme.card, 0.76);
          ctx.strokeStyle = hexToRgba(theme.accent2, 0.5);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(kx, curY - 12, tw, 30, 8);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = theme.accent2;
          ctx.fillText(txt, kx + 10, curY + 3);
          kx += tw + 10;
        }
      }
    }

    // Karaoke captions
    if (state.showCaptions && scene.words && scene.words.length) {
      const fSize = Math.round(Math.min(w, h) * (isVert ? 0.045 : 0.039));
      ctx.font = `700 ${fSize}px "Plus Jakarta Sans", sans-serif`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      let act = 0;
      for (let i = 0; i < scene.words.length; i++) {
        if (t >= scene.words[i].start) act = i;
      }
      const win = isVert ? 7 : 10;
      const cStart = Math.floor(act / win) * win;
      const chunk = scene.words.slice(cStart, cStart + win);
      const spW = ctx.measureText(" ").width;
      const maxW = w * 0.84;
      const rows = [];
      let row = [];
      let rw = 0;
      chunk.forEach((wt, off) => {
        const ww = ctx.measureText(wt.word).width;
        if (row.length && rw + spW + ww > maxW) {
          rows.push({ items: row, width: rw });
          row = [{ idx: cStart + off, wt, ww }];
          rw = ww;
        } else {
          row.push({ idx: cStart + off, wt, ww });
          rw += (row.length > 1 ? spW : 0) + ww;
        }
      });
      if (row.length) rows.push({ items: row, width: rw });

      const lineH = fSize * 1.48;
      const totalH = rows.length * lineH;
      const yTop = h * (isVert ? 0.70 : 0.72) - totalH / 2;
      const maxRW = Math.max(...rows.map((r) => r.width));
      ctx.fillStyle = hexToRgba(theme.card, 0.78);
      ctx.beginPath();
      ctx.roundRect((w - maxRW) / 2 - 24, yTop - 12, maxRW + 48, totalH + 22, 18);
      ctx.fill();

      rows.forEach((rObj, ri) => {
        let x = (w - rObj.width) / 2;
        const y = yTop + ri * lineH + fSize * 0.6;
        rObj.items.forEach(({ idx, wt, ww }) => {
          if (idx === act) {
            ctx.fillStyle = theme.accent;
            ctx.beginPath();
            ctx.roundRect(x - 8, y - fSize * 0.62, ww + 16, fSize * 1.24, 9);
            ctx.fill();
            ctx.fillStyle = theme.onAccent;
          } else {
            ctx.fillStyle = hexToRgba(theme.text, idx < act ? 0.94 : 0.64);
          }
          ctx.fillText(wt.word, x, y);
          x += ww + spW;
        });
      });
    }

    // Equalizer bars
    if (state.showBars) {
      const margin = w * 0.07;
      const usable = w - margin * 2;
      const gap = Math.max(3, usable * 0.008);
      const bw = (usable - gap * (bands.length - 1)) / bands.length;
      const maxH = h * 0.095;
      const yBottom = h - 24;
      bands.forEach((val, i) => {
        const bh = Math.max(4, val * maxH);
        ctx.fillStyle = i % 2 === 0 ? hexToRgba(theme.accent, 0.85) : hexToRgba(theme.accent2, 0.85);
        ctx.beginPath();
        ctx.roundRect(margin + i * (bw + gap), yBottom - bh, bw, bh, 3);
        ctx.fill();
      });
    }

    // Progress rail
    if (state.showProgress) {
      ctx.fillStyle = hexToRgba(theme.muted, 0.25);
      ctx.fillRect(0, h - 7, w, 7);
      ctx.fillStyle = theme.accent;
      ctx.fillRect(0, h - 7, w * Math.max(0, Math.min(1, t / dur)), 7);
    }

    // Sync timeline indicators
    playheadEl.style.left = `${(t / dur) * 100}%`;
    timecodeEl.textContent = `${formatTime(t)} / ${formatTime(dur)}`;
    activeSceneIndicator.textContent = `SCENE ${sIdx + 1} OF ${scenes.length}`;
    document.querySelectorAll(".scene-pill").forEach((el, i) => el.classList.toggle("active", i === sIdx));
    document.querySelectorAll(".scene-card").forEach((el, i) => el.classList.toggle("active", i === sIdx));
  }

  function drawWaveform() {
    const wf = state.project?.waveform || [];
    const w = wfCanvas.width;
    const h = wfCanvas.height;
    wfCtx.clearRect(0, 0, w, h);
    if (!wf.length) return;
    const step = w / wf.length;
    const theme = THEMES[state.theme] || THEMES.obsidian_brass;
    wf.forEach((v, i) => {
      const bh = Math.max(4, v * h * 0.78);
      const x = i * step;
      wfCtx.fillStyle = i % 3 === 0 ? hexToRgba(theme.accent, 0.72) : hexToRgba(theme.accent2, 0.56);
      wfCtx.fillRect(x + 1, (h - bh) / 2, Math.max(2, step - 2), bh);
    });

    // Scene cut markers
    const dur = Math.max(0.1, state.project?.meta?.duration || 1);
    sceneMarkersEl.innerHTML = "";
    (state.project?.scenes || []).slice(1).forEach((s) => {
      const div = document.createElement("div");
      div.className = "scene-marker-line";
      div.style.left = `${(s.start / dur) * 100}%`;
      sceneMarkersEl.appendChild(div);
    });
  }

  function renderSceneStrip() {
    sceneStripEl.innerHTML = "";
    (state.project?.scenes || []).forEach((s, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "scene-pill";
      btn.innerHTML = `
        <div class="scene-pill-top">
          <span>0${i + 1}</span>
          <span>${Number(s.start).toFixed(1)}s</span>
        </div>
        <div class="scene-pill-text">${escapeHtml(s.headline || s.text || "Scene")}</div>
      `;
      btn.addEventListener("click", () => seekTo(Number(s.start)));
      sceneStripEl.appendChild(btn);
    });
  }

  function renderScenesEditor() {
    const scenes = state.project?.scenes || [];
    scenesCountLabel.textContent = `${scenes.length} SCENE${scenes.length === 1 ? "" : "S"}`;
    scenesListEl.innerHTML = "";
    scenes.forEach((s, idx) => {
      const card = document.createElement("div");
      card.className = "scene-card";
      card.dataset.id = s.id;
      const optionsHtml = GRAPHIC_OPTIONS.map(
        ([val, lbl]) => `<option value="${val}" ${s.graphic === val ? "selected" : ""}>${lbl}</option>`
      ).join("");
      const thumbSrc = s.image_url || "";
      card.innerHTML = `
        <div class="scene-card-head">
          <span class="scene-index">SCENE ${idx + 1}</span>
          <span class="scene-time">${Number(s.start).toFixed(1)}s → ${Number(s.end).toFixed(1)}s</span>
        </div>
        <input class="text-input" data-field="headline" value="${escapeAttr(s.headline || "")}" placeholder="Headline" />
        <textarea rows="2" data-field="text" placeholder="Spoken caption">${escapeHtml(s.text || "")}</textarea>
        <div class="scene-grid-2">
          <select class="ctrl-select" data-field="graphic">${optionsHtml}</select>
          <input class="text-input" data-field="stat" value="${escapeAttr(s.stat || "")}" placeholder="Stat (e.g. 3x, 90%)" />
        </div>
        <div class="scene-thumb-row">
          ${thumbSrc ? `<img class="scene-thumb" src="${escapeAttr(thumbSrc)}" alt="Scene artwork" />` : `<div class="scene-thumb"></div>`}
          <div class="scene-img-btns">
            <button type="button" class="btn btn-secondary btn-sm" data-action="gen-img">AI Picture</button>
            <label class="btn btn-ghost btn-sm">
              Upload Img
              <input type="file" accept="image/jpeg,image/png,image/webp" hidden data-action="upload-img" />
            </label>
          </div>
        </div>
      `;

      card.querySelector('[data-field="headline"]').addEventListener("input", (e) => {
        s.headline = e.target.value;
        renderPreviewFrame(state.currentTime);
        renderSceneStrip();
      });
      card.querySelector('[data-field="text"]').addEventListener("input", (e) => {
        s.text = e.target.value;
        rebuildLocalWords(s);
        renderPreviewFrame(state.currentTime);
      });
      card.querySelector('[data-field="graphic"]').addEventListener("change", (e) => {
        s.graphic = e.target.value;
        renderPreviewFrame(state.currentTime);
      });
      card.querySelector('[data-field="stat"]').addEventListener("input", (e) => {
        s.stat = e.target.value;
        renderPreviewFrame(state.currentTime);
      });
      card.querySelector('[data-action="gen-img"]').addEventListener("click", async (e) => {
        const btn = e.currentTarget;
        btn.disabled = true;
        btn.textContent = "Generating...";
        try {
          const resp = await fetch(`/api/projects/${state.project.id}/scenes/${s.id}/generate-image`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt: s.image_prompt || s.headline || s.text, provider: "auto" }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || "Image generation failed");
          s.image_url = data.image_url;
          preloadSceneImages([s]);
          renderScenesEditor();
          showToast(`Artwork updated for Scene ${idx + 1}`);
        } catch (err) {
          showToast(err.message);
        } finally {
          btn.disabled = false;
          btn.textContent = "AI Picture";
        }
      });
      card.querySelector('[data-action="upload-img"]').addEventListener("change", async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        const fd = new FormData();
        fd.append("file", file);
        try {
          const resp = await fetch(`/api/projects/${state.project.id}/scenes/${s.id}/upload-image`, {
            method: "POST",
            body: fd,
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || "Upload failed");
          s.image_url = data.image_url;
          preloadSceneImages([s]);
          renderScenesEditor();
          showToast(`Custom image attached to Scene ${idx + 1}`);
        } catch (err) {
          showToast(err.message);
        }
      });
      card.addEventListener("click", (ev) => {
        if (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA" || ev.target.tagName === "SELECT" || ev.target.tagName === "BUTTON") return;
        seekTo(Number(s.start));
      });
      scenesListEl.appendChild(card);
    });
  }

  function rebuildLocalWords(s) {
    const words = (s.text || "").trim().split(/\s+/).filter(Boolean);
    const dur = Math.max(0.3, s.end - s.start);
    const step = dur / Math.max(1, words.length);
    s.words = words.map((w, i) => ({ word: w, start: s.start + i * step, end: s.start + (i + 1) * step }));
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
  }

  function escapeAttr(str) {
    return escapeHtml(str);
  }

  function updateExportMeta() {
    if (!state.project) return;
    const { w, h } = ASPECTS[state.aspect];
    document.getElementById("export-resolution").textContent = `${w} × ${h} (${state.aspect})`;
    document.getElementById("export-theme-name").textContent = THEMES[state.theme]?.name || state.theme;
    const dur = Number(state.project.meta?.duration || 0).toFixed(1);
    document.getElementById("export-duration").textContent = `${dur}s`;
    const codec = (state.project.meta?.codec || "AUDIO").toUpperCase();
    stageFormatMeta.textContent = `${codec} · ${dur}s · ${state.aspect}`;
  }

  function applyProject(proj) {
    state.project = proj;
    state.theme = proj.theme || "obsidian_brass";
    state.aspect = proj.aspect_ratio || "16:9";
    state.currentTime = 0;
    state.playing = false;
    playIcon.textContent = "▶";
    projectTitleInput.value = proj.title || "Audio Video";
    themeSelect.value = state.theme;
    transcriptInput.value = proj.transcript || "";
    const srcLabel = {
      demo_script: "Demo script",
      openai_whisper: "Whisper AI transcript",
      user_script: "Edited script",
      auto_draft: "Auto storyboard",
    };
    transcriptionSource.textContent = srcLabel[proj.transcription_source] || "Ready";
    audioEl.src = proj.audio_url;
    audioEl.load();

    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.aspect === state.aspect));
    preloadSceneImages(proj.scenes);
    drawWaveform();
    renderSceneStrip();
    renderScenesEditor();
    updateExportMeta();
    renderPreviewFrame(0);
  }

  function seekTo(sec) {
    const dur = state.project?.meta?.duration || 18;
    const clamped = Math.max(0, Math.min(dur, sec));
    state.currentTime = clamped;
    try { audioEl.currentTime = clamped; } catch (_) {}
    renderPreviewFrame(clamped);
  }

  function tick() {
    if (state.playing) {
      state.currentTime = audioEl.currentTime || state.currentTime;
      renderPreviewFrame(state.currentTime);
      state.rafId = requestAnimationFrame(tick);
    }
  }

  function togglePlay() {
    if (!state.project) return;
    setupWebAudio();
    if (state.audioCtx && state.audioCtx.state === "suspended") state.audioCtx.resume();
    if (state.playing) {
      audioEl.pause();
      state.playing = false;
      playIcon.textContent = "▶";
      cancelAnimationFrame(state.rafId);
    } else {
      if (state.currentTime >= (state.project.meta?.duration || 18) - 0.1) seekTo(0);
      audioEl.play().then(() => {
        state.playing = true;
        playIcon.textContent = "❚❚";
        state.rafId = requestAnimationFrame(tick);
      }).catch(() => showToast("Press Play again to enable audio preview"));
    }
  }

  audioEl.addEventListener("ended", () => {
    state.playing = false;
    playIcon.textContent = "▶";
    cancelAnimationFrame(state.rafId);
    renderPreviewFrame(0);
  });

  btnPlay.addEventListener("click", togglePlay);

  waveformWrap.addEventListener("click", (e) => {
    if (!state.project) return;
    const rect = waveformWrap.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    seekTo(ratio * (state.project.meta?.duration || 18));
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`panel-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Aspect & Theme & Toggles
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.aspect = btn.dataset.aspect;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateExportMeta();
      renderPreviewFrame(state.currentTime);
    });
  });

  themeSelect.addEventListener("change", (e) => {
    state.theme = e.target.value;
    drawWaveform();
    updateExportMeta();
    renderPreviewFrame(state.currentTime);
  });

  document.getElementById("toggle-captions").addEventListener("change", (e) => { state.showCaptions = e.target.checked; renderPreviewFrame(state.currentTime); });
  document.getElementById("toggle-bars").addEventListener("change", (e) => { state.showBars = e.target.checked; renderPreviewFrame(state.currentTime); });
  document.getElementById("toggle-progress").addEventListener("change", (e) => { state.showProgress = e.target.checked; renderPreviewFrame(state.currentTime); });
  projectTitleInput.addEventListener("input", () => { if (state.project) { state.project.title = projectTitleInput.value; renderPreviewFrame(state.currentTime); } });

  // Audio upload
  const fileInput = document.getElementById("audio-file-input");
  const dropzone = document.getElementById("audio-dropzone");
  document.getElementById("btn-browse-audio").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => { if (fileInput.files?.[0]) uploadAudioFile(fileInput.files[0]); });

  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files?.[0]) uploadAudioFile(e.dataTransfer.files[0]);
  });

  async function uploadAudioFile(file) {
    showToast(`Converting ${file.name} via FFmpeg...`, 5000);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("transcript", transcriptInput.value.trim());
    fd.append("title", file.name.replace(/\.[^.]+$/, ""));
    fd.append("auto_transcribe", "true");
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Upload failed");
      applyProject(data);
      showToast(`Loaded ${file.name} (${data.scenes.length} motion scenes ready)`);
    } catch (err) {
      showToast(err.message, 5000);
    }
  }

  document.getElementById("btn-load-demo").addEventListener("click", async () => {
    const resp = await fetch("/api/projects/demo");
    const data = await resp.json();
    applyProject(data);
    showToast("Demo story loaded");
  });

  document.getElementById("btn-replan").addEventListener("click", async () => {
    if (!state.project) return;
    try {
      const resp = await fetch(`/api/projects/${state.project.id}/replan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          transcript: transcriptInput.value,
          title: projectTitleInput.value,
          theme: state.theme,
          aspect_ratio: state.aspect,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Could not replan");
      applyProject(data);
      showToast(`Rebuilt ${data.scenes.length} motion scenes`);
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("btn-save-scenes").addEventListener("click", async () => {
    if (!state.project) return;
    const resp = await fetch(`/api/projects/${state.project.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: projectTitleInput.value,
        theme: state.theme,
        aspect_ratio: state.aspect,
        scenes: state.project.scenes,
      }),
    });
    if (resp.ok) {
      state.project = await resp.json();
      showToast("Scene changes saved");
    }
  });

  // Render MP4
  async function startMp4Export() {
    if (!state.project) return;
    // Switch to export tab
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === "export"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "panel-export"));

    const btn = document.getElementById("btn-render-mp4");
    const panel = document.getElementById("render-progress-panel");
    const fill = document.getElementById("render-fill");
    const pctEl = document.getElementById("render-pct");
    const msgEl = document.getElementById("render-status-msg");
    const outBox = document.getElementById("rendered-output");

    btn.disabled = true;
    panel.hidden = false;
    outBox.hidden = true;
    fill.style.width = "4%";
    pctEl.textContent = "4%";
    msgEl.textContent = "Starting FFmpeg renderer...";

    try {
      const resp = await fetch(`/api/projects/${state.project.id}/render`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          theme: state.theme,
          aspect_ratio: state.aspect,
          fps: Number(document.getElementById("fps-select").value || 24),
          show_captions: state.showCaptions,
          show_bars: state.showBars,
          show_progress: state.showProgress,
          scenes: state.project.scenes,
          title: projectTitleInput.value,
        }),
      });
      const job = await resp.json();
      if (!resp.ok) throw new Error(job.detail || "Could not start render");

      clearInterval(state.pollTimer);
      state.pollTimer = setInterval(async () => {
        const jr = await fetch(`/api/jobs/${job.job_id}`);
        const jd = await jr.json();
        fill.style.width = `${jd.progress || 0}%`;
        pctEl.textContent = `${Math.round(jd.progress || 0)}%`;
        msgEl.textContent = jd.message || "Rendering...";
        if (jd.status === "done") {
          clearInterval(state.pollTimer);
          btn.disabled = false;
          outBox.hidden = false;
          const vid = document.getElementById("output-video");
          vid.src = jd.video_url;
          const dl = document.getElementById("download-mp4-link");
          dl.href = jd.video_url;
          dl.download = `${(state.project.title || "sonora_video").toLowerCase().replace(/[^a-z0-9]+/g, "_")}.mp4`;
          document.getElementById("output-file-size").textContent = `${(jd.size_bytes / (1024 * 1024)).toFixed(2)} MB`;
          showToast("MP4 exported & ready to download");
        } else if (jd.status === "error") {
          clearInterval(state.pollTimer);
          btn.disabled = false;
          showToast(`Render error: ${jd.message}`, 6000);
        }
      }, 650);
    } catch (err) {
      btn.disabled = false;
      showToast(err.message, 5000);
    }
  }

  document.getElementById("btn-render-mp4").addEventListener("click", startMp4Export);
  document.getElementById("btn-export-top").addEventListener("click", startMp4Export);

  // Init
  async function init() {
    try {
      const capResp = await fetch("/api/capabilities");
      const cap = await capResp.json();
      document.getElementById("engine-status-text").textContent =
        `FFmpeg ${cap.ffmpeg_ready ? "ready" : "missing"} · ${cap.supported_formats.length}+ formats · ` +
        (cap.openai_enabled ? "OpenAI Whisper/GPT/Images connected" : "Local motion graphics mode (add OPENAI_API_KEY in .env for Whisper auto-transcription)");
    } catch (_) {}

    const demoResp = await fetch("/api/projects/demo");
    const demo = await demoResp.json();
    applyProject(demo);
  }

  init();
})();
