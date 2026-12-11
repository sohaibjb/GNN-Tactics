"""
Synthetic tactical-scene generator.

Each scene is a frozen snapshot of a football match: 11 players for team A,
11 for team B, the ball, and both goals. Team A attacks towards +x.

Every team is generated from (strategy, formation). Formation is a *nuisance*
variable: a 4-4-2 and a 4-3-3 can both play a high press, so a model must
learn the collective geometry of a strategy, not memorise slot positions.

The counter-strategy ground truth is a payoff function that depends on the
opponent's *continuous* geometry (line height, width, compactness, gap between
lines, pressing intensity), not only on their strategy label. Reading the
actual shape therefore beats reading the label, which is the hypothesis the
counter-strategy experiment tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

HALF_L, HALF_W = 52.5, 34.0  # 105m x 68m pitch, centred at the origin
GOAL_A = np.array([-HALF_L, 0.0])  # team A defends this goal
GOAL_B = np.array([HALF_L, 0.0])   # team B defends this goal

STRATEGIES = ["possession", "counter_attack", "high_press", "wing_play", "long_ball"]
N_STRAT = len(STRATEGIES)
ROLES = ["GK", "DEF", "MID", "FWD"]

# (role, depth in block [0=deepest, 1=highest], lateral position [-1, 1])
FORMATIONS = {
    "4-4-2": [("DEF", 0, -.9), ("DEF", 0, -.3), ("DEF", 0, .3), ("DEF", 0, .9),
              ("MID", .5, -.9), ("MID", .5, -.3), ("MID", .5, .3), ("MID", .5, .9),
              ("FWD", 1, -.3), ("FWD", 1, .3)],
    "4-3-3": [("DEF", 0, -.9), ("DEF", 0, -.3), ("DEF", 0, .3), ("DEF", 0, .9),
              ("MID", .5, -.5), ("MID", .45, 0), ("MID", .5, .5),
              ("FWD", .95, -.8), ("FWD", 1, 0), ("FWD", .95, .8)],
    "3-5-2": [("DEF", 0, -.6), ("DEF", 0, 0), ("DEF", 0, .6),
              ("MID", .55, -1), ("MID", .45, -.4), ("MID", .4, 0), ("MID", .45, .4), ("MID", .55, 1),
              ("FWD", 1, -.3), ("FWD", 1, .3)],
    "4-2-3-1": [("DEF", 0, -.9), ("DEF", 0, -.3), ("DEF", 0, .3), ("DEF", 0, .9),
                ("MID", .3, -.3), ("MID", .3, .3), ("MID", .65, -.8), ("MID", .7, 0), ("MID", .65, .8),
                ("FWD", 1, 0)],
}

# Mean tactical parameters per strategy (metres, m/s). Jittered per sample.
STRATEGY_PARAMS = {
    "possession":     dict(center=5,   depth=34, width=29, fb_push=10, fwd_push=0,  wide_push=0, gk_x=-44, vel="drift",   speed=1.5),
    "counter_attack": dict(center=-20, depth=26, width=21, fb_push=0,  fwd_push=14, wide_push=0, gk_x=-48, vel="break",   speed=4.5),
    "high_press":     dict(center=18,  depth=27, width=23, fb_push=3,  fwd_push=0,  wide_push=0, gk_x=-36, vel="press",   speed=5.0),
    "wing_play":      dict(center=6,   depth=31, width=33, fb_push=12, fwd_push=0,  wide_push=6, gk_x=-45, vel="overlap", speed=4.0),
    "long_ball":      dict(center=-3,  depth=44, width=26, fb_push=0,  fwd_push=10, wide_push=0, gk_x=-47, vel="direct",  speed=3.5),
}
JITTER = dict(center=12.0, depth=8.0, width=7.0, fb_push=6.0, fwd_push=6.0, wide_push=4.0)
PLAYER_NOISE = 5.0
VEL_NOISE = 1.8
MAX_SPEED = 8.0

# ---------------------------------------------------------------- payoffs
METRIC_NAMES = ["line_height", "width", "line_gap", "spread", "press_intensity"]
# Rows: our strategy. Columns: opponent metric (z-scored). Each strategy
# exploits a different geometric weakness of the opponent.
PAYOFF_W = np.array([
    #  height  width   gap   spread  press
    [0.0,     0.0,    1.0,   0.0,   -0.6],  # possession: space between lines, hurt by pressing
    [1.0,     0.0,    0.0,   0.0,    0.3],  # counter: space behind a high line
    [-0.3,    0.0,   -0.3,   1.0,    0.0],  # high press: opponent spread out at build-up
    [0.0,    -1.0,    0.0,   0.0,    0.0],  # wing play: narrow opponents leave flanks open
    [0.2,     0.0,    0.0,   0.0,    1.0],  # long ball: bypasses an aggressive press
])
# Small label-level matchup prior (rock-paper-scissors flavour).
PAYOFF_M = np.array([
    [0.0,  -0.2,  -0.3,  0.1,   0.2],
    [0.3,   0.0,   0.2, -0.1,  -0.2],
    [-0.1,  0.2,   0.0,  0.1,  -0.3],
    [0.1,  -0.2,   0.1,  0.0,   0.1],
    [-0.2,  0.1,   0.3, -0.1,   0.0],
])
OUTCOME_NOISE = 0.6


@dataclass
class Scene:
    posA: np.ndarray; velA: np.ndarray; rolesA: np.ndarray
    posB: np.ndarray; velB: np.ndarray; rolesB: np.ndarray
    ball: np.ndarray
    s_A: int; s_B: int
    form_A: str; form_B: str
    payoff: np.ndarray       # noise-free payoff of each of OUR strategies vs this opponent
    outcome: float           # noisy observed outcome of the strategy actually played (s_A)


def _velocities(p, pos, roles, yrel, ball, rng):
    s, mode = p["speed"], p["vel"]
    vel = rng.normal(0, VEL_NOISE, size=(11, 2))
    outfield = roles > 0
    if mode == "drift":
        vel += rng.normal(0, s / 2, size=(11, 2))
    elif mode == "break":
        vel[roles == 3, 0] += s
        vel[roles == 2, 0] += 0.5 * s
    elif mode == "press":
        d = ball - pos
        dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
        near = (dist[:, 0] < 35) & outfield
        vel[near] += s * d[near] / dist[near]
        vel[~near & outfield] += 0.3 * s * d[~near & outfield] / dist[~near & outfield]
    elif mode == "overlap":
        wide = (np.abs(yrel) >= 0.75) & outfield
        vel[wide, 0] += s
    elif mode == "direct":
        vel[roles == 3, 0] += s
        vel[roles == 1, 0] -= 0.4 * s
    speed = np.linalg.norm(vel, axis=1, keepdims=True)
    return vel * np.minimum(1.0, MAX_SPEED / (speed + 1e-9))


def generate_team(strategy: str, formation: str, ball: np.ndarray, rng):
    """Generate one team in its *own* frame (attacking towards +x)."""
    p = dict(STRATEGY_PARAMS[strategy])
    p["speed"] *= rng.uniform(0.3, 1.0)  # execution intensity varies
    for k, sd in JITTER.items():
        p[k] = p[k] + rng.normal(0, sd)
    p["depth"], p["width"] = max(p["depth"], 15), max(p["width"], 12)

    pos, roles, yrel = np.zeros((11, 2)), np.zeros(11, dtype=int), np.zeros(11)
    pos[0] = [p["gk_x"] + rng.normal(0, 1.5), rng.normal(0, 2.0)]
    for i, (role, xr, yr) in enumerate(FORMATIONS[formation], start=1):
        x = p["center"] - p["depth"] / 2 + xr * p["depth"]
        y = yr * p["width"]
        if role == "DEF" and abs(yr) >= 0.8:
            x += p["fb_push"]
        if role == "FWD":
            x += p["fwd_push"]
        if role != "DEF" and abs(yr) >= 0.75:
            y += np.sign(yr) * p["wide_push"]
            x += 0.5 * p["wide_push"]
        pos[i], roles[i], yrel[i] = (x, y), ROLES.index(role), yr
    pos[1:] += rng.normal(0, PLAYER_NOISE, size=(10, 2))
    pos[:, 0] = np.clip(pos[:, 0], -HALF_L + 1, HALF_L - 1)
    pos[:, 1] = np.clip(pos[:, 1], -HALF_W + 1, HALF_W - 1)
    vel = _velocities(p, pos, roles, yrel, ball, rng)
    return pos, vel, roles


def team_metrics(pos, vel, roles, ball):
    """Interpretable shape descriptors of a team, in that team's own frame."""
    out, defs, mids = roles > 0, roles == 1, roles == 2
    height = pos[defs, 0].mean() + HALF_L
    width = pos[out, 1].std()
    gap = pos[mids, 0].mean() - pos[defs, 0].mean()
    P = pos[out]
    spread = np.linalg.norm(P[:, None] - P[None], axis=-1).sum() / (len(P) * (len(P) - 1))
    d = ball - P
    press = (vel[out] * d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)).sum(1).mean()
    return np.array([height, width, gap, spread, press])


@lru_cache(maxsize=1)
def metric_stats(n: int = 4000, seed: int = 12345):
    """Population mean/std of team metrics, used to z-score them."""
    rng = np.random.default_rng(seed)
    forms = list(FORMATIONS)
    M = []
    for _ in range(n):
        ball = np.array([rng.uniform(-25, 25), rng.uniform(-28, 28)])
        s = STRATEGIES[rng.integers(N_STRAT)]
        pos, vel, roles = generate_team(s, forms[rng.integers(len(forms))], ball, rng)
        M.append(team_metrics(pos, vel, roles, ball))
    M = np.array(M)
    return M.mean(0), M.std(0)


def payoff_vector(metrics: np.ndarray, s_B: int) -> np.ndarray:
    mu, sd = metric_stats()
    z = (metrics - mu) / sd
    return PAYOFF_W @ z + PAYOFF_M[:, s_B]


def generate_scene(rng, s_A: int | None = None, s_B: int | None = None) -> Scene:
    s_A = int(rng.integers(N_STRAT)) if s_A is None else s_A
    s_B = int(rng.integers(N_STRAT)) if s_B is None else s_B
    forms = list(FORMATIONS)
    fA, fB = forms[rng.integers(len(forms))], forms[rng.integers(len(forms))]
    ball = np.array([rng.uniform(-25, 25), rng.uniform(-28, 28)])

    posA, velA, rolesA = generate_team(STRATEGIES[s_A], fA, ball, rng)
    # Team B is generated in its own frame then rotated 180 degrees into the global frame.
    posB_own, velB_own, rolesB = generate_team(STRATEGIES[s_B], fB, -ball, rng)
    payoff = payoff_vector(team_metrics(posB_own, velB_own, rolesB, -ball), s_B)
    outcome = float(payoff[s_A] + rng.normal(0, OUTCOME_NOISE))
    return Scene(posA, velA, rolesA, -posB_own, -velB_own, rolesB, ball,
                 s_A, s_B, fA, fB, payoff, outcome)


def generate_scenes(n: int, seed: int) -> list[Scene]:
    rng = np.random.default_rng(seed)
    return [generate_scene(rng) for _ in range(n)]
