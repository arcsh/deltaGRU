#!/usr/bin/env python3
"""Download UCI HAR and Speech Commands v2 into data/raw/."""
from __future__ import annotations

import io
import sys
import tarfile
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

HAR_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
# Fallback mirrors
HAR_URLS = [
    HAR_URL,
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
]
SC_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"


def download(url: str, dest: Path, timeout=600):
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"exists: {dest}")
        return
    print(f"fetch {url}")
    r = requests.get(url, stream=True, timeout=timeout)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    print(f"saved {dest} ({dest.stat().st_size} bytes)")


def extract_har():
    marker = RAW / "UCI_HAR" / "RawData" / "labels.txt"
    alt = RAW / "UCI_HAR" / "UCI HAR Dataset" / "RawData" / "labels.txt"
    if marker.exists() or alt.exists():
        print("HAR RawData ready")
        return
    zpath = RAW / "uci_har.zip"
    last_err = None
    for url in HAR_URLS:
        try:
            download(url, zpath)
            break
        except Exception as e:
            last_err = e
            print(f"HAR url fail: {e}")
    else:
        raise last_err
    out = RAW / "UCI_HAR"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out)
    # Nested zip sometimes
    for nested in out.rglob("*.zip"):
        with zipfile.ZipFile(nested) as z2:
            z2.extractall(nested.parent)
    print("HAR extracted")


def extract_speech():
    marker = RAW / "speech_commands" / "yes"
    if marker.exists():
        print("Speech Commands ready")
        return
    tpath = RAW / "speech_commands_v0.02.tar.gz"
    download(SC_URL, tpath)
    out = RAW / "speech_commands"
    out.mkdir(exist_ok=True)
    with tarfile.open(tpath, "r:gz") as tar:
        tar.extractall(out)
    print("Speech Commands extracted")


def extract_hapt():
    """HAPT RawData (preferred continuous streams)."""
    marker = RAW / "HAPT" / "RawData" / "labels.txt"
    if marker.exists():
        print("HAPT RawData ready")
        return
    zpath = RAW / "hapt.zip"
    urls = [
        "https://archive.ics.uci.edu/static/public/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00341/HAPT%20Data%20Set.zip",
    ]
    last_err = None
    for url in urls:
        try:
            download(url, zpath)
            break
        except Exception as e:
            last_err = e
    else:
        raise last_err
    out = RAW / "HAPT"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out)
    for nested in out.rglob("*.zip"):
        with zipfile.ZipFile(nested) as z2:
            z2.extractall(nested.parent)
    print("HAPT extracted")


def main():
    extract_har()
    extract_hapt()
    extract_speech()
    print("DONE")


if __name__ == "__main__":
    main()
