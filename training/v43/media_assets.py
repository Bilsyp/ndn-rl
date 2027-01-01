"""
media_assets.py — loader aset video: MPD, ukuran segmen, durasi segmen, audio.

Aturan penting:
  * Urutan aksi PPO = urutan bandwidth MPD (240p<360p<480p<720p), BUKAN urutan XML.
    MPD ID hanya dicatat (id_by_action) untuk pemetaan ke Shaka/client.
  * Ukuran segmen dicari lewat label ("240p", ...) di segment_sizes.json, bukan posisi.
  * Audio: ukuran nyata dipakai kalau assets/audio_sizes.json ada; kalau tidak, diestimasi
    dari bandwidth MPD x durasi segmen video (timeline audio berbeda: 48 segmen vs 47 video,
    jadi ini hanya aproksimasi per-segmen).
"""
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

from . import config as cfg

_NS = {"m": "urn:mpeg:dash:schema:mpd:2011"}


class MediaAssets:
    def __init__(self, mpd_file=None, sizes_file=None, durations_file=None,
                 audio_sizes_file=None, include_audio=None):
        mpd_file = mpd_file or cfg.MPD_FILE
        sizes_file = sizes_file or cfg.SEGMENT_SIZES_FILE
        durations_file = durations_file or cfg.SEGMENT_DURATIONS_FILE
        audio_sizes_file = audio_sizes_file or cfg.AUDIO_SIZES_FILE
        self.include_audio = cfg.INCLUDE_AUDIO if include_audio is None else include_audio

        self._parse_mpd(mpd_file)
        with open(durations_file) as f:
            self.durations = np.asarray(json.load(f), dtype=float)
        with open(sizes_file) as f:
            raw = json.load(f)
        self.num_segments = len(self.durations)
        missing = [lv for lv in cfg.LEVELS if lv not in raw]
        if missing:
            raise ValueError(f"segment_sizes.json tidak punya level {missing}")
        self.sizes_bytes = np.asarray([raw[lv] for lv in cfg.LEVELS], dtype=float)   # [action, segment]
        if self.sizes_bytes.shape != (cfg.NUM_ACTIONS, self.num_segments):
            raise ValueError(f"Bentuk ukuran {self.sizes_bytes.shape} != "
                             f"({cfg.NUM_ACTIONS}, {self.num_segments})")

        # urutan aksi harus sama dengan urutan bandwidth MPD
        if [lv for lv, _ in self._video_by_label] != cfg.LEVELS:
            raise ValueError("Urutan LEVELS tidak sama dengan urutan bandwidth MPD")

        self.audio_bytes = self._load_audio(audio_sizes_file)

    # ---- MPD ------------------------------------------------------------------
    def _parse_mpd(self, path):
        root = ET.parse(path).getroot()
        self.duration_s = _iso_seconds(root.get("mediaPresentationDuration"))
        video, audio = [], []
        for aset in root.iterfind(".//m:AdaptationSet", _NS):
            for rep in aset.iterfind("m:Representation", _NS):
                item = (int(rep.get("id")), int(rep.get("bandwidth")), rep.get("height"))
                (video if aset.get("contentType") == "video" else audio).append(item)
        video.sort(key=lambda x: x[1])
        self._video_by_label = [(f"{h}p", (i, bw)) for i, bw, h in video]
        self.nominal_mbps = np.asarray([bw / 1e6 for _, (_, bw) in self._video_by_label])
        self.id_by_action = [i for _, (i, _) in self._video_by_label]
        self.audio_bps = float(audio[0][1]) if audio else 0.0

    def _load_audio(self, path):
        if not self.include_audio:
            return np.zeros(self.num_segments)
        if os.path.exists(path):
            with open(path) as f:
                sizes = np.asarray(json.load(f)["bytes"], dtype=float)
            if sizes.shape != (self.num_segments,):
                raise ValueError("audio_sizes.json harus berisi satu ukuran per segmen video")
            return sizes
        return self.audio_bps * self.durations / 8.0

    # ---- akses -----------------------------------------------------------------
    def segment_bytes(self, action, segment):
        """Byte total yang diunduh untuk (kualitas, segmen): video + audio."""
        return float(self.sizes_bytes[action, segment] + self.audio_bytes[segment])

    def segment_megabits(self, action, segment):
        return self.segment_bytes(action, segment) * 8.0 / 1e6

    def duration(self, segment):
        return float(self.durations[segment])

    def avg_video_mbps(self):
        return self.sizes_bytes.sum(axis=1) * 8.0 / self.durations.sum() / 1e6


def _iso_seconds(s):
    """'PT235.035004S' -> 235.035004 (cukup untuk format yang dihasilkan shaka-packager)."""
    s = s.upper()
    assert s.startswith("PT") and s.endswith("S"), s
    return float(s[2:-1])
