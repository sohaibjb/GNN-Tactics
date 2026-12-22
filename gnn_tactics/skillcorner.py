"""Pinned SkillCorner open data, streaming tracking reader and causal graph windows."""
from __future__ import annotations

import csv
import hashlib
import json
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, QhullError

REVISION = "4340d274572876239c154c90bc507a9b3250a656"
MATCHES = (
    "1874553", "1886347", "1899585", "1925299", "1927964", "1953632", "1959846",
    "1986691", "1996435", "1996436", "2006229", "2006363", "2007448", "2007721",
    "2010085", "2011166", "2013725", "2015213", "2016236", "2017461",
)
FILES = ("match.json", "phases_of_play.csv", "tracking_extrapolated.jsonl")
# SkillCorner frames are 10 Hz. Each 2s observation contains 10 frames and uses
# one earlier frame for the first backward velocity difference.
FPS, STEPS, STRIDE = 5, 10, 2
SCHEMA = 1


def _download(url: str, path: Path, pointer=None):
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=90) as response, partial.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
                length = response.headers.get("Content-Length")
            if not partial.stat().st_size or (length and partial.stat().st_size != int(length)):
                raise OSError("Incomplete download")
            if pointer and (partial.stat().st_size, digest.hexdigest()) != pointer:
                raise OSError("SkillCorner LFS data failed its size or SHA-256 check")
            partial.replace(path)
            return
        except OSError as exc:
            if attempt == 2:
                raise OSError(f"Could not download {url}. Retry or use --offline with a local copy.") from exc
            time.sleep(2 ** attempt)


def fetch(root: Path, match: str, offline=False):
    """Read an existing data/matches directory or fetch missing files, including LFS."""
    folder = root / match
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in FILES:
        name = f"{match}_{suffix}"
        path = folder / name
        rel = f"SkillCorner/opendata/{REVISION}/data/matches/{match}/{name}"
        if not path.is_file() or not path.stat().st_size:
            if offline:
                raise FileNotFoundError(f"Missing {path} in offline mode")
            print(f"Downloading {name}", flush=True)
            _download("https://raw.githubusercontent.com/" + rel, path)
        with path.open("rb") as f:
            header = f.read(256)
        if header.startswith(b"version https://git-lfs.github.com/"):
            if offline:
                raise ValueError(f"{path} is a Git LFS pointer. Run git lfs pull or omit --offline.")
            _, oid, size = header.decode().splitlines()
            _download("https://media.githubusercontent.com/media/" + rel, path,
                      (int(size.split()[1]), oid.split(":")[1]))
    return folder


def role_id(acronym):
    # A substitute's actual role isn't supplied. Keep unknown separate from GK.
    if acronym == "GK":
        return 0
    if acronym in {"CB", "RCB", "LCB", "LB", "RB", "LWB", "RWB"}:
        return 1
    if acronym and acronym.endswith("M"):
        return 2
    if acronym in {"LW", "RW", "CF", "ST", "LF", "RF", "SS"}:
        return 3
    return 6


def edge_codes(points):
    """Encode each undirected Delaunay side once. Zero denotes padding."""
    try:
        tri = Delaunay(points).simplices
    except QhullError:
        return None
    a, b = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    codes = np.unique(np.minimum(a, b) * 25 + np.maximum(a, b))
    padded = np.zeros(64, dtype=np.int16)  # at most 3*23-6 edges
    padded[:len(codes)] = codes
    return padded


def read_phases(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["frame_start"]))
    phases = []
    for row in rows:
        label = row["team_in_possession_phase_type"].strip()
        side = row["attacking_side"]
        team = row["team_in_possession_id"]
        if not label or not team or side not in ("left_to_right", "right_to_left"):
            continue
        shot = row["team_possession_lead_to_shot"].strip().lower()
        phases.append((int(row["frame_start"]), int(row["frame_end"]), int(row["period"]),
                       int(team), 1 if side == "left_to_right" else -1, label,
                       {"true": 1, "false": 0, "1": 1, "0": 0}.get(shot, -1)))
    if not phases:
        raise ValueError(f"No usable phase annotations in {path}")
    return phases


def read_match(folder: Path):
    """Return numpy arrays. No labels, outcomes or phase durations enter node features."""
    match = folder.name
    meta_file, phase_file, tracking = [folder / f"{match}_{suffix}" for suffix in FILES]
    meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
    if str(meta["id"]) != match:
        raise ValueError(f"Mismatched match ID in {meta_file}")
    home, away = meta["home_team"]["id"], meta["away_team"]["id"]
    players = {p["id"]: (p["team_id"], role_id((p.get("player_role") or {}).get("acronym", "")),
                         int(p.get("number") or 0)) for p in meta["players"]}
    scale = np.array([105 / float(meta["pitch_length"]), -68 / float(meta["pitch_width"])], dtype=np.float32)
    phases = read_phases(phase_file)
    # Keep only a short rolling buffer of measured positions. No interpolation
    # across missing frames, half-time, missing players or substitutions.
    history = deque(maxlen=STEPS + 1)
    samples, phase_idx, last_sample = [], 0, -1000
    previous = None
    with tracking.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            frame, period = row["frame"], row["period"]
            if frame % STRIDE or period not in (1, 2):
                continue
            while phase_idx < len(phases) and frame >= phases[phase_idx][1]:
                phase_idx += 1
            if phase_idx == len(phases):
                break
            start, _, half, attack, direction, label, shot = phases[phase_idx]
            positions = {p["player_id"]: (p["x"], p["y"]) for p in (row.get("player_data") or [])
                         if p["player_id"] in players}
            if len(positions) != 22:
                continue
            ids = tuple(sorted(positions, key=lambda i: (players[i][0] != home, i)))
            if players[ids[10]][0] != home or players[ids[11]][0] != away:
                continue
            ball = row.get("ball_data") or {}
            xy = np.asarray([positions[i] for i in ids] + [(ball.get("x"), ball.get("y"))],
                            dtype=np.float32)
            if not np.isfinite(xy).all():
                continue
            if previous != (frame - STRIDE, period, ids):
                history.clear()
            previous = (frame, period, ids)
            history.append(xy * scale)
            if (len(history) < STEPS + 1 or frame < start or period != half
                    or attack not in (home, away) or frame - last_sample < STRIDE * STEPS):
                continue
            # Canonicalize the attacking side at the prediction instant. The
            # entire trailing window uses the same orientation and player IDs.
            order = list(range(22)) if attack == home else list(range(11, 22)) + list(range(11))
            coords = np.stack(history)[:, order + [22]] * direction
            frames = np.concatenate((coords[1:], np.diff(coords, axis=0) * FPS), -1)
            edges = [edge_codes(p[:, :2]) for p in frames]
            if any(e is None for e in edges):
                continue
            lineup = [players[ids[i]] for i in order]
            samples.append(dict(
                frames=frames, edges=np.stack(edges), roles=np.array([p[1] for p in lineup], np.int64),
                numbers=np.array([p[2] for p in lineup]), label=label, shot=shot, phase=phase_idx,
                frame=frame, period=period, clock=str(row["timestamp"]), home=attack == home,
                match=match, lineup=[ids[i] for i in order],
            ))
            last_sample = frame
    if not samples:
        raise ValueError(f"No valid 11v11 tracking windows in {folder}. Check the metadata and Git LFS files.")
    arrays = {key: np.asarray([s[key] for s in samples]) for key in samples[0]}
    arrays["teams"] = np.array([meta["home_team"]["name"], meta["away_team"]["name"]])
    return arrays


def split_matches(matches):
    ids = sorted(set(matches))
    if len(ids) < 3:
        raise ValueError("Use at least three distinct match IDs for train, validation and test.")
    # Stable order by fixture ID. Keep complete games together.
    n = max(1, round(len(ids) * .15))
    return dict(train=ids[:-2*n], validation=ids[-2*n:-n], test=ids[-n:])


def prepare(root, cache, matches, offline=False, rebuild=False):
    cache.mkdir(parents=True, exist_ok=True)
    for match in matches:
        dest = cache / f"{match}.npz"
        if dest.exists() and not rebuild:
            with np.load(dest) as archive:
                if int(archive["schema"]) == SCHEMA and str(archive["source"]) == REVISION:
                    print(f"{match} cached", flush=True)
                    continue
        arrays = read_match(fetch(root, match, offline))
        partial = dest.with_suffix(".tmp.npz")
        np.savez(partial, schema=SCHEMA, source=REVISION, **arrays)
        partial.replace(dest)
        print(f"{match} prepared {len(arrays['label'])} windows", flush=True)
