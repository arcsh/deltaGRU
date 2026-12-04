"""Google Speech Commands v2 — clip task + synthetic streams."""
from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = ROOT / "data" / "raw" / "speech_commands"

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
# label: 0..9 keyword, 10=unknown, 11=silence
N_CLASSES = 12
SR = 16000
N_MELS = 40
WIN_MS = 25
HOP_MS = 10
WIN = int(SR * WIN_MS / 1000)
HOP = int(SR * HOP_MS / 1000)


def find_sc_root() -> Path:
    if (SC_ROOT / "yes").exists():
        return SC_ROOT
    for p in SC_ROOT.rglob("yes"):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError(SC_ROOT)


def which_set(filename: str, validation_percentage=10, testing_percentage=10) -> str:
    """Speech Commands official hash split (TensorFlow speech_commands)."""
    base = filename.split("/")[-1]
    if base.startswith("_"):
        return "train"
    h = hashlib.sha1(base.encode("utf-8")).digest()
    percentage_hash = ((h[0] * 256 + h[1]) % 10000) * (100.0 / 10000)
    if percentage_hash < validation_percentage:
        return "validation"
    if percentage_hash < validation_percentage + testing_percentage:
        return "testing"
    return "train"


def list_wavs(root: Path, split: str) -> List[Tuple[Path, int]]:
    items = []
    # keywords
    for i, kw in enumerate(KEYWORDS):
        d = root / kw
        if not d.exists():
            continue
        for w in d.glob("*.wav"):
            if which_set(w.name) == split:
                items.append((w, i))
    # unknown: other word folders
    known = set(KEYWORDS) | {"_background_noise_"}
    for d in root.iterdir():
        if not d.is_dir() or d.name in known or d.name.startswith("."):
            continue
        for w in d.glob("*.wav"):
            if which_set(w.name) == split:
                items.append((w, 10))
    return items


def load_wav(path: Path, target_len=SR) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        # crude resample
        t = np.linspace(0, len(audio), int(len(audio) * SR / sr), endpoint=False)
        audio = np.interp(t, np.arange(len(audio)), audio).astype(np.float32)
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    elif len(audio) > target_len:
        audio = audio[:target_len]
    return audio


def log_mel(audio: np.ndarray, sr=SR, n_mels=N_MELS) -> np.ndarray:
    """Causal-ish log-mel via STFT frames (librosa)."""
    import librosa

    # center=False for causal framing
    S = librosa.feature.melspectrogram(
        y=audio.astype(np.float32),
        sr=sr,
        n_fft=512,
        hop_length=HOP,
        win_length=WIN,
        n_mels=n_mels,
        center=False,
        power=2.0,
    )
    logmel = np.log(S + 1e-6).T.astype(np.float32)  # (T, n_mels)
    return logmel


def load_background(root: Path) -> List[np.ndarray]:
    bg_dir = root / "_background_noise_"
    clips = []
    if not bg_dir.exists():
        return clips
    for w in bg_dir.glob("*.wav"):
        a, sr = sf.read(str(w), dtype="float32")
        if a.ndim > 1:
            a = a.mean(1)
        if sr != SR:
            t = np.linspace(0, len(a), int(len(a) * SR / sr), endpoint=False)
            a = np.interp(t, np.arange(len(a)), a).astype(np.float32)
        clips.append(a)
    return clips


class SpeechClipDataset(Dataset):
    def __init__(self, split: str, max_unknown: Optional[int] = 2000, silence_n: int = 500, seed=42):
        root = find_sc_root()
        items = list_wavs(root, split)
        rng = random.Random(seed)
        # subsample unknown
        kw = [it for it in items if it[1] < 10]
        unk = [it for it in items if it[1] == 10]
        if max_unknown and len(unk) > max_unknown:
            unk = rng.sample(unk, max_unknown)
        self.items = kw + unk
        self.bg = load_background(root)
        self.silence_n = silence_n if split == "train" else max(50, silence_n // 5)
        self.rng = rng
        self.split = split
        self._cache = {}

    def __len__(self):
        return len(self.items) + self.silence_n

    def _feat(self, path: Path) -> np.ndarray:
        key = str(path)
        if key not in self._cache:
            self._cache[key] = log_mel(load_wav(path))
        return self._cache[key]

    def __getitem__(self, idx):
        if idx >= len(self.items):
            # silence / bg noise
            if self.bg:
                bg = self.rng.choice(self.bg)
                if len(bg) > SR:
                    s = self.rng.randint(0, len(bg) - SR)
                    audio = bg[s : s + SR] * self.rng.uniform(0.0, 0.3)
                else:
                    audio = np.zeros(SR, dtype=np.float32)
            else:
                audio = np.zeros(SR, dtype=np.float32)
            feat = log_mel(audio)
            return torch.from_numpy(feat), 11
        path, lab = self.items[idx]
        feat = self._feat(path)
        return torch.from_numpy(feat.copy()), lab


def build_stream(
    root: Path,
    duration_s: float = 45.0,
    seed: int = 0,
    split: str = "testing",
) -> dict:
    """Concatenate random clips + silence/noise into one long stream with frame labels."""
    rng = random.Random(seed)
    items = list_wavs(root, split)
    kw = [it for it in items if it[1] < 10]
    bg = load_background(root)
    target = int(duration_s * SR)
    audio_parts = []
    # sample-level labels: -1 silence/noise/unknown non-kw, 0..9 keyword active
    sample_lab = []
    total = 0
    while total < target:
        roll = rng.random()
        if roll < 0.35 and kw:
            path, lab = rng.choice(kw)
            clip = load_wav(path)
            audio_parts.append(clip)
            sample_lab.append(np.full(len(clip), lab, dtype=np.int64))
            total += len(clip)
        elif roll < 0.55 and bg:
            # background noise segment 0.5-2s
            dur = rng.randint(SR // 2, 2 * SR)
            b = rng.choice(bg)
            if len(b) > dur:
                s = rng.randint(0, len(b) - dur)
                seg = b[s : s + dur] * rng.uniform(0.05, 0.4)
            else:
                seg = np.zeros(dur, dtype=np.float32)
            audio_parts.append(seg)
            sample_lab.append(np.full(len(seg), -2, dtype=np.int64))  # noise
            total += len(seg)
        else:
            # silence 0.3-1.5s
            dur = rng.randint(int(0.3 * SR), int(1.5 * SR))
            audio_parts.append(np.zeros(dur, dtype=np.float32))
            sample_lab.append(np.full(dur, -1, dtype=np.int64))  # silence
            total += dur
    audio = np.concatenate(audio_parts)[:target]
    labs = np.concatenate(sample_lab)[:target]
    feat = log_mel(audio)
    # map sample labels to frames
    n_frames = feat.shape[0]
    frame_lab = np.zeros(n_frames, dtype=np.int64)
    frame_tag = np.zeros(n_frames, dtype=np.int64)  # 0 silence, 1 noise, 2 speech
    for t in range(n_frames):
        # frame t covers samples [t*HOP, t*HOP+WIN)
        s0 = t * HOP
        s1 = min(s0 + WIN, len(labs))
        chunk = labs[s0:s1]
        if len(chunk) == 0:
            frame_tag[t] = 0
            frame_lab[t] = 11
            continue
        # majority
        if (chunk >= 0).any():
            pos = chunk[chunk >= 0]
            frame_lab[t] = int(np.bincount(pos).argmax())
            frame_tag[t] = 2  # speech/keyword
        elif (chunk == -2).sum() >= (chunk == -1).sum():
            frame_lab[t] = 11
            frame_tag[t] = 1  # noise
        else:
            frame_lab[t] = 11
            frame_tag[t] = 0  # silence
    return {
        "x": feat,
        "y": frame_lab,
        "tag": frame_tag,
        "audio": audio,
        "duration_s": duration_s,
        "seed": seed,
    }


class StreamWindowDataset(Dataset):
    def __init__(self, streams: List[dict], win=98, hop=49):
        # ~1s of frames at 10ms hop ≈ 98 frames (center=False slightly less)
        self.samples = []
        self.streams = streams
        for si, st in enumerate(streams):
            x, y = st["x"], st["y"]
            for start in range(0, len(x) - win + 1, hop):
                yw = y[start : start + win]
                lab = int(np.bincount(yw).argmax())
                self.samples.append((si, start, win, lab))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        si, start, win, lab = self.samples[idx]
        x = self.streams[si]["x"][start : start + win]
        return torch.from_numpy(x), lab
