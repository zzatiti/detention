"""Experiments for the ghost AI in DETENTION (headless, no window or sound).

    python experiment_ai.py                       # quick run (a few minutes)
    python experiment_ai.py --episodes 30 --players 10 --rounds 10

A scripted bot plays the real 3D game logic (gamegl.Game): it collects the 3 keys, flees and hides
when the ghost gets close, then walks to the exit. The bot has a HABIT (it hides in cupboards ~85% of
the time), so the ghost's hiding memory has something to learn.

Experiment A  - ghost comparison / ablation (one fresh round each, same seeds for every ghost):
    patrol          no belief at all, wanders and chases only what it sees
    hmm_noneg       HMM without the "I looked there and you were not there" update
    hmm_nonoise     HMM without sounds and scent
    hmm_nomem       full HMM tracker, no hiding memory
    hmm             full ghost (HMM + hiding memory)
    hmm_goal        full ghost + goal-aware movement model (knows the player walks to keys / the exit)
    hmm_cost        hmm_goal + hiding places checked in order of probability / travel time
    hmm_plan        hmm_cost + interception: walks to where you will be when it arrives
    omniscient      cheater, always knows where you are (upper bound)
Experiment B  - learning curve: the same player over many rounds, hmm vs hmm_nomem.

Outputs go to results_ai/ : CSV files, PNG figures and summary.md (paste into the report).
"""
import argparse
import csv
import math
import multiprocessing as mp
import os
import random
import statistics
import time

import numpy as np

import gamegl
from gamegl import Game, K, REACH, TICK, SEARCH_TIME
from ghostmemory import HidingMemory
from world import astar

OUT = "results_ai"
DT = 0.05
MAX_T = 200.0                      # a round that lasts this long counts as survived (timeout)
FLEE_M = 16.0                      # the bot starts looking for a hiding place when the ghost is this close (metres)
BRAINS = ["patrol", "hmm_noneg", "hmm_nonoise", "hmm_nomem", "hmm", "hmm_goal", "hmm_cost", "hmm_plan", "omniscient"]


# ------------------------------------------------------------------ ablations
def make_game(brain, seed, memory=None, round_no=1):
    g = Game(brain, seed=seed, memory=memory, round_no=round_no)
    if brain == "hmm_noneg" and g.tracker is not None:
        g.tracker.observe_not_seen = lambda *a, **k: None
    if brain == "hmm_nonoise" and g.tracker is not None:
        g.tracker.observe_noise = lambda *a, **k: None
    return g


# ------------------------------------------------------------------------ bot
class Bot:
    """Walks to each key, flees into a hiding place when the ghost is near, then leaves through the exit."""

    def __init__(self, g, seed, p_cupboard=0.85, style="walk"):
        self.g, self.rng, self.p_cup, self.style = g, random.Random(seed * 7 + 1), p_cupboard, style
        self.free = g.solid.copy()
        self.mode = "go"                      # go | flee | hidden
        self.hide_until = 0.0
        self.flee_t = 0.0
        self.target_spot = None
        self.stuck_t, self.last_pos = 0.0, (g.px, g.py)
        self.goal_t = 0.0
        self.hid_this_round = 0

    # -- helpers
    def _cell(self):
        return int(self.g.py), int(self.g.px)

    def _nearest_free(self, rc):
        if not self.free[rc]:
            return rc
        for rad in range(1, 6):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    r, c = rc[0] + dr, rc[1] + dc
                    if 0 <= r < self.g.H and 0 <= c < self.g.W and not self.free[r, c]:
                        return (r, c)
        return rc

    def _open_doors_near(self):
        g = self.g
        for dd in g.doors:
            if dd["target"] < 0.1 and math.hypot(dd["centre"][0] - g.px, dd["centre"][1] - g.py) < 2.3 * K:
                g._toggle_door(dd, by_player=True)

    def _steer(self, goal_cell, dt, sprint=False):
        g = self.g
        path = astar(self.free, self._cell(), goal_cell)
        if not path:
            return False
        nxt = path[min(1, len(path) - 1)] if len(path) > 1 else path[0]
        tx, ty = nxt[1] + 0.5, nxt[0] + 0.5
        g.angle = math.atan2(ty - g.py, tx - g.px) % (2 * math.pi)
        self._open_doors_near()
        g.update(dt, forward=1.0, sprint=sprint, crouch=(self.style == "sneak"))
        return True

    def _face(self, x, y):
        self.g.angle = math.atan2(y - self.g.py, x - self.g.px) % (2 * math.pi)

    # -- objectives
    def _next_goal(self):
        g = self.g
        if g.keys_got < g.keys_total:
            left = [sp for sp in g.active_spots if not sp["taken"] and not self._spot_done(sp)]
            if left:
                return min(left, key=lambda s: abs(s["cell"][0] - g.px) + abs(s["cell"][1] - g.py))
        return None

    def _spot_done(self, sp):
        o = next(o for o in self.g.objects if o["id"] == sp["obj"])
        return sp["kind"] == "cupboard" and o["searched"]

    def _hide_choice(self):
        g = self.g
        want = "cupboard" if self.rng.random() < self.p_cup else "desk"
        spots = [o for o in g.hide_spots if o["hide_type"] == want and o["fronts"]] or \
                [o for o in g.hide_spots if o["fronts"]]
        return min(spots, key=lambda o: math.hypot(o["centre"][0] - g.px, o["centre"][1] - g.py))

    # -- one control step
    def step(self, dt):
        g = self.g
        if g.hidden:
            self.mode = "hidden"
            g.update(dt)
            safe = g.ghost_dist() > 12 * K
            if (g.t >= self.hide_until and safe) or g.t >= self.hide_until + 40:     # peeks out once the ghost has gone away
                g.interact()
                self.mode = "go"
            return
        close = g.ghost_dist() < FLEE_M * K
        if self.mode == "go" and close and g.t - g.last_seen_t > 0.0 and g.t > 6:
            self.mode, self.flee_t = "flee", 0.0
            self.target_spot = self._hide_choice()
        if self.mode == "flee":
            self.flee_t += dt
            o = self.target_spot
            fr = min(o["fronts"], key=lambda rc: abs(rc[0] + .5 - g.py) + abs(rc[1] + .5 - g.px))
            near = math.hypot(o["centre"][0] - g.px, o["centre"][1] - g.py) < REACH * 0.8
            if near:
                self._face(*o["centre"])
                g.update(dt)
                g.interact()
                if g.hidden:
                    self.hide_until = g.t + self.rng.uniform(9, 16)
                    self.hid_this_round += 1
                    self.mode = "hidden"
                    return
            else:
                self._steer(fr, dt, sprint=True)
            if self.flee_t > 10:                  # could not hide: carry on
                self.mode = "go"
            return
        sp = self._next_goal()
        if sp is not None:
            o = next(o for o in g.objects if o["id"] == sp["obj"])
            goal = self._nearest_free((int(sp["cell"][1]), int(sp["cell"][0])))
            if o["fronts"] and sp["kind"] == "cupboard":
                goal = min(o["fronts"], key=lambda rc: abs(rc[0] + .5 - g.py) + abs(rc[1] + .5 - g.px))
            d = math.hypot(sp["cell"][0] - g.px, sp["cell"][1] - g.py)
            self.goal_t += dt
            if d < 1.4 * K or (sp["kind"] == "cupboard" and
                               math.hypot(o["centre"][0] - g.px, o["centre"][1] - g.py) < REACH * 0.8):
                if sp["kind"] == "cupboard":
                    self._face(*o["centre"])
                    g.update(dt)
                    g.search_key()
                    for _ in range(int(SEARCH_TIME / dt) + 2):        # stand still while searching
                        if g.searching is None or g.status != "playing":
                            break
                        g.update(dt)
                else:
                    self._face(*sp["cell"])
                    g.update(dt)
                    g.interact()
                if self.goal_t > 25 and not sp["taken"] and sp["kind"] != "cupboard":
                    g._take_key(sp)                                     # safety net for odd geometry
                if self.goal_t > 25 and sp["kind"] == "cupboard":
                    o["searched"] = True
                return
            self._steer(goal, dt, sprint=(self.style == "sprint"))
            return
        # all keys: go to the exit
        ex = self._nearest_free((int(g.door[1]), int(g.door[0])))
        self._steer(ex, dt, sprint=(self.style == "sprint"))


# -------------------------------------------------------------------- episode
def run_episode(brain, seed, memory=None, round_no=1, style="walk", p_cup=0.85):
    g = make_game(brain, seed, memory, round_no)
    bot = Bot(g, seed, p_cup, style)
    hits, errs, ents, seen_ticks, ticks = [], [], [], 0, 0
    next_sample = 0.0
    while g.status == "playing" and g.t < MAX_T:
        t_before = g.t
        bot.step(DT)
        if g.t == t_before and g.status == "playing":        # bot had nothing to do (e.g. no path): stand still
            g.update(DT)
        if g.tracker is not None and g.t >= next_sample and g.t > 10:       # sample once per second
            next_sample += 1.0
            hits.append(g.tracker.prob_at(g.pcell))
            r, c = g.tracker.most_likely_cell(near=g.gcell)
            errs.append(math.hypot(r + .5 - g.py, c + .5 - g.px) / K)        # metres between belief peak and you
            ents.append(g.tracker.entropy())
        seen_ticks += g.ghost_sees
        ticks += 1
    status = g.status if g.status != "playing" else "timeout"
    found_hiding = any(h["found"] for h in g.round_hides)
    return {
        "brain": brain, "seed": seed, "round": round_no, "status": status, "time": round(g.t, 1),
        "keys": g.keys_got, "hides": len(g.round_hides), "caught_hiding": int(found_hiding),
        "cupboard_hides": sum(h["kind"] == "cupboard" for h in g.round_hides),
        "belief_at_player": float(np.mean(hits)) if hits else float("nan"),
        "belief_err_m": float(np.mean(errs)) if errs else float("nan"),
        "entropy": float(np.mean(ents)) if ents else float("nan"),
        "seen_frac": seen_ticks / max(ticks, 1),
        "prior_cupboard": (memory.type_prior()["cupboard"] if memory is not None else float("nan")),
    }


def _job_a(args):
    return run_episode(*args)


def _job_b(args):
    brain, player, rounds, p_cup = args
    mem = HidingMemory()
    rows = []
    for r in range(1, rounds + 1):
        prior_before = mem.type_prior()["cupboard"]
        row = run_episode(brain, 1000 * player + r, mem, r, p_cup=p_cup)
        row["player"] = player
        row["prior_before"] = prior_before
        rows.append(row)
    return rows


# ------------------------------------------------------------------- reporting
def write_csv(path, rows):
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def ci(vals):
    vals = [v for v in vals if v == v]
    if len(vals) < 2:
        return (statistics.mean(vals) if vals else float("nan")), 0.0
    return statistics.mean(vals), 1.96 * statistics.stdev(vals) / math.sqrt(len(vals))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=16, help="seeds per ghost in experiment A")
    ap.add_argument("--players", type=int, default=6, help="independent players in experiment B")
    ap.add_argument("--rounds", type=int, default=8, help="rounds per player in experiment B")
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--p-cupboard", type=float, default=0.85)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    gamegl.warmup()
    t0 = time.time()
    with mp.Pool(args.procs) as pool:
        # ---------------- A
        jobs = [(b, s, None, 1, "walk", args.p_cupboard) for b in BRAINS for s in range(1, args.episodes + 1)]
        rowsA = pool.map(_job_a, jobs, chunksize=1)
        write_csv(f"{OUT}/ghost_comparison.csv", rowsA)
        print("A done %.0fs" % (time.time() - t0), flush=True)
        # ---------------- B
        jobs = [(b, p, args.rounds, args.p_cupboard) for b in ("hmm", "hmm_nomem") for p in range(1, args.players + 1)]
        rowsB = [r for rows in pool.map(_job_b, jobs, chunksize=1) for r in rows]
        write_csv(f"{OUT}/learning_curve.csv", rowsB)
        print("B done %.0fs" % (time.time() - t0), flush=True)
    make_report(rowsA, rowsB, args)


def make_report(rowsA, rowsB, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    md = ["# Ghost AI experiments\n",
          f"Bot player: collects {gamegl.KEYS_TOTAL} keys, flees to a hiding place when the ghost is within {FLEE_M:.0f} m "
          f"(cupboard {args.p_cupboard:.0%} of the time), then exits. Round limit {MAX_T:.0f} s "
          f"(reaching it counts as a survival).\n",
          f"## A. Ghost comparison ({args.episodes} identical seeds per ghost)\n",
          "| ghost | caught | escaped | timeout | mean time (s) | belief on player | belief error (m) | entropy |",
          "|---|---|---|---|---|---|---|---|"]
    stats = {}
    for b in BRAINS:
        rs = [r for r in rowsA if r["brain"] == b]
        n = len(rs)
        caught = sum(r["status"] == "caught" for r in rs)
        esc = sum(r["status"] == "escaped" for r in rs)
        to = sum(r["status"] == "timeout" for r in rs)
        tm, tci = ci([r["time"] for r in rs])
        bp, _ = ci([r["belief_at_player"] for r in rs])
        be, _ = ci([r["belief_err_m"] for r in rs])
        en, _ = ci([r["entropy"] for r in rs])
        stats[b] = (caught, n, tm, tci, be)
        fmt = lambda x: "-" if x != x else f"{x:.3f}"
        md.append(f"| {b} | {caught/n:.0%} | {esc/n:.0%} | {to/n:.0%} | {tm:.0f} ± {tci:.0f} | {fmt(bp)} | "
                  f"{'-' if be != be else f'{be:.1f}'} | {'-' if en != en else f'{en:.2f}'} |")
    # figure A
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    cols = {"patrol": "#8a8f98", "hmm_noneg": "#c9a227", "hmm_nonoise": "#d98b3a", "hmm_nomem": "#4c78a8",
            "hmm": "#1f4e9c", "hmm_goal": "#2a9d8f", "hmm_cost": "#6bb36b", "hmm_plan": "#8e5ea2", "omniscient": "#b3261e"}
    xs = np.arange(len(BRAINS))
    p = [wilson(stats[b][0], stats[b][1]) for b in BRAINS]
    ax[0].bar(xs, [v[0] for v in p], color=[cols[b] for b in BRAINS],
              yerr=[[v[0] - v[1] for v in p], [v[2] - v[0] for v in p]], capsize=3)
    ax[0].set_title("Player caught (95% CI)")
    ax[0].set_ylim(0, 1.05)
    ax[1].bar(xs, [stats[b][2] for b in BRAINS], color=[cols[b] for b in BRAINS],
              yerr=[stats[b][3] for b in BRAINS], capsize=3)
    ax[1].set_title("Mean round length (s)")
    be = [stats[b][4] for b in BRAINS]
    ax[2].bar(xs, [0 if v != v else v for v in be], color=[cols[b] for b in BRAINS])
    ax[2].set_title("Belief peak vs. real position (m)")
    for a in ax:
        a.set_xticks(xs)
        a.set_xticklabels(BRAINS, rotation=35, ha="right", fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_ghost_comparison.png", dpi=150)
    plt.close()

    # ---------------- B
    md += ["\n## B. Does the hiding memory help? (same player, many rounds)\n",
           f"{args.players} players x {args.rounds} rounds. The player hides in cupboards ~{args.p_cupboard:.0%} of the time.\n",
           "| round | ghost's cupboard prior (hmm) | caught while hiding: hmm | caught while hiding: hmm_nomem | "
           "round length hmm (s) | round length hmm_nomem (s) |", "|---|---|---|---|---|---|"]
    rounds = sorted({r["round"] for r in rowsB})
    series = {"prior": [], "ch_h": [], "ch_n": [], "t_h": [], "t_n": []}
    for rd in rounds:
        h = [r for r in rowsB if r["brain"] == "hmm" and r["round"] == rd]
        nm = [r for r in rowsB if r["brain"] == "hmm_nomem" and r["round"] == rd]
        series["prior"].append(statistics.mean(r["prior_before"] for r in h))
        series["ch_h"].append(statistics.mean(r["caught_hiding"] for r in h))
        series["ch_n"].append(statistics.mean(r["caught_hiding"] for r in nm))
        series["t_h"].append(statistics.mean(r["time"] for r in h))
        series["t_n"].append(statistics.mean(r["time"] for r in nm))
        md.append(f"| {rd} | {series['prior'][-1]:.2f} | {series['ch_h'][-1]:.0%} | {series['ch_n'][-1]:.0%} | "
                  f"{series['t_h'][-1]:.0f} | {series['t_n'][-1]:.0f} |")
    hh = [r for r in rowsB if r["brain"] == "hmm" and r["hides"]]
    nn = [r for r in rowsB if r["brain"] == "hmm_nomem" and r["hides"]]
    late = rounds[len(rounds) // 2:]
    lh = [r["caught_hiding"] for r in hh if r["round"] in late]
    ln = [r["caught_hiding"] for r in nn if r["round"] in late]
    md.append(f"\nLater rounds ({late[0]}-{late[-1]}), rounds where the player hid: caught while hiding "
              f"hmm {sum(lh)}/{len(lh)}, hmm_nomem {sum(ln)}/{len(ln)}.")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(rounds, series["prior"], "-o", color="#1f4e9c")
    ax[0].axhline(0.5, ls="--", color="#8a8f98", lw=1)
    ax[0].axhline(args.p_cupboard, ls=":", color="#b3261e", lw=1)
    ax[0].set_ylim(0, 1)
    ax[0].set_title("Ghost's belief: player hides in cupboard")
    ax[0].set_xlabel("round")
    ax[1].plot(rounds, series["ch_h"], "-o", color="#1f4e9c", label="hmm (memory)")
    ax[1].plot(rounds, series["ch_n"], "-o", color="#8a8f98", label="hmm_nomem")
    ax[1].set_title("Found in the hiding place")
    ax[1].set_xlabel("round")
    ax[1].legend(fontsize=8, frameon=False)
    ax[2].plot(rounds, series["t_h"], "-o", color="#1f4e9c", label="hmm (memory)")
    ax[2].plot(rounds, series["t_n"], "-o", color="#8a8f98", label="hmm_nomem")
    ax[2].set_title("Round length (s)")
    ax[2].set_xlabel("round")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_learning_curve.png", dpi=150)
    plt.close()
    open(f"{OUT}/summary.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
