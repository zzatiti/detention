"""HMM belief tracker for the stalker enemy.

The stalker never reads the player's true position. It keeps a probability
distribution (the "belief") over grid cells and updates it every tick with the
forward algorithm:

    belief_t(cell)  ∝  P(obs_t | cell) * sum_prev P(cell | prev) * belief_{t-1}(prev)
                       (observation update)   (prediction step)

Hidden state : the player's cell (row, col)
Transition   : stay with prob p_stay, otherwise move to a uniformly chosen free
               4-neighbour
Observations : (a) sighting       -> the exact cell
               (b) no sighting    -> every cell in the stalker's view is (almost)
                                     ruled out ("negative information")
               (c) heard noise    -> a noisy reported location; likelihood falls
                                     off as a Gaussian in grid distance
"""
import numpy as np

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


class BeliefTracker:
    def __init__(self, walls, p_stay=0.4):
        self.walls = np.asarray(walls, dtype=bool)
        self.h, self.w = self.walls.shape
        self.n = self.h * self.w
        self.free = ~self.walls.reshape(-1)
        self.rows, self.cols = np.divmod(np.arange(self.n), self.w)
        self.T = self._build_transition(p_stay)  # T[to, from]
        self.belief = np.zeros(self.n)
        self.reset()

    # ------------------------------------------------------------------ model
    def _build_transition(self, p_stay):
        T = np.zeros((self.n, self.n))
        for r in range(self.h):
            for c in range(self.w):
                if self.walls[r, c]:
                    continue
                i = r * self.w + c
                nbrs = [
                    (r + dr, c + dc)
                    for dr, dc in DIRS
                    if 0 <= r + dr < self.h
                    and 0 <= c + dc < self.w
                    and not self.walls[r + dr, c + dc]
                ]
                if not nbrs:
                    T[i, i] = 1.0
                    continue
                T[i, i] += p_stay
                for rr, cc in nbrs:
                    T[rr * self.w + cc, i] += (1.0 - p_stay) / len(nbrs)
        return T

    def reset(self):
        """Total uncertainty: uniform over every free cell."""
        b = self.free.astype(float)
        self.belief = b / b.sum()

    def _normalize(self):
        self.belief[~self.free] = 0.0
        s = self.belief.sum()
        if s < 1e-12:  # observation contradicted everything -> start over
            self.reset()
        else:
            self.belief /= s

    # ------------------------------------------------------------ filter steps
    def predict(self):
        """Prediction step: the player may have moved since last tick."""
        self.belief = self.T @ self.belief

    def observe_seen(self, cell):
        """Stalker has line of sight to the player: belief collapses."""
        self.belief[:] = 0.0
        self.belief[cell[0] * self.w + cell[1]] = 1.0

    def observe_not_seen(self, visible_mask, detect_prob=0.95):
        """Stalker looked at these cells and saw nothing."""
        self.belief[visible_mask] *= 1.0 - detect_prob
        self._normalize()

    def observe_noise(self, reported_cell, sigma=2.0):
        """Stalker heard a noise that seemed to come from reported_cell."""
        r, c = reported_cell
        d2 = (self.rows - r) ** 2 + (self.cols - c) ** 2
        lik = np.exp(-d2 / (2.0 * sigma ** 2)) + 1e-4  # floor avoids collapse
        self.belief *= lik
        self._normalize()

    # ----------------------------------------------------------------- queries
    def most_likely_cell(self, near=None, tol=0.85):
        """Cell with the highest belief. Near-ties go to the cell closest to
        `near`, which makes the stalker sweep nearby unseen rooms first."""
        idx = np.flatnonzero(self.belief >= tol * self.belief.max())
        if near is None:
            i = idx[0]
        else:
            d = np.abs(self.rows[idx] - near[0]) + np.abs(self.cols[idx] - near[1])
            i = idx[np.argmin(d)]
        return int(self.rows[i]), int(self.cols[i])

    def prob_at(self, cell):
        return float(self.belief[cell[0] * self.w + cell[1]])

    def entropy(self):
        b = self.belief[self.belief > 0]
        return float(-(b * np.log(b)).sum())

    def grid(self):
        return self.belief.reshape(self.h, self.w)


class GoalBeliefTracker(BeliefTracker):
    """HMM whose hidden state is (goal, cell): WHERE the player is and WHAT it is walking towards.

    The player has to visit a key place and then the exit, so it does not move randomly. Each goal g has its
    own movement model: from every cell the player steps to the neighbour that is closer to g with higher
    probability (a softmax over the change in walking distance, strength `beta`). Goal 0 is "wander" (the
    old random walk). While the ghost watches the player walk, the goal weights are updated by Bayes' rule,
    so after a few steps it knows which key / the exit the player is heading for and spreads its belief
    along that route instead of in a circle. Everything else (sighting, "looked and saw nothing", noise) is
    the same as in BeliefTracker; `belief` is the marginal over goals, so the game code does not change.
    """

    def __init__(self, walls, goal_dists, goal_prior, exit_index=None, p_stay=0.3, beta=1.6,
                 wander_w=0.15, switch=0.002):
        self.G, self.goal_prior = 1, np.ones(1)
        super().__init__(walls, p_stay=0.4)            # keeps T (the plain random walk) for smoothing
        self.G = len(goal_dists) + 1                   # + wander
        self.beta, self.switch, self.exit_index = beta, switch, exit_index
        self.prior0 = np.asarray(goal_prior, float)
        self.wander_w = wander_w
        self.dists = [np.asarray(d, float).reshape(self.h, self.w) for d in goal_dists]
        self._build_moves(p_stay)
        self.progress = 0.0
        self.goal_prior = self._make_prior()
        self.reset()

    # ----------------------------------------------------------- movement models
    def _build_moves(self, p_stay):
        H, W, G = self.h, self.w, self.G
        free = ~self.walls
        # P[g, d, r, c]: probability to step in direction d (0 down, 1 up, 2 right, 3 left); stay = the rest
        self.P = np.zeros((G, 4, H, W))
        self.stay = np.ones((G, H, W))
        valid = np.zeros((4, H, W), bool)
        for d, (dr, dc) in enumerate(DIRS):
            tgt = np.zeros((H, W), bool)
            rs = slice(max(0, -dr), H - max(0, dr))
            cs = slice(max(0, -dc), W - max(0, dc))
            rt = slice(max(0, dr), H - max(0, -dr))
            ct = slice(max(0, dc), W - max(0, -dc))
            tgt[rs, cs] = free[rt, ct]
            valid[d] = tgt & free
        nvalid = valid.sum(0)
        # wander: the same uniform random walk as the plain tracker
        with np.errstate(divide="ignore", invalid="ignore"):
            for d in range(4):
                self.P[0, d] = np.where(valid[d], (1 - 0.4) / np.maximum(nvalid, 1), 0.0)
        self.stay[0] = 1.0 - self.P[0].sum(0)
        for g, dist in enumerate(self.dists, start=1):
            dd = np.zeros((4, H, W))
            for d, (dr, dc) in enumerate(DIRS):
                nb = np.full((H, W), 1e6)
                rs = slice(max(0, -dr), H - max(0, dr))
                cs = slice(max(0, -dc), W - max(0, dc))
                rt = slice(max(0, dr), H - max(0, -dr))
                ct = slice(max(0, dc), W - max(0, -dc))
                nb[rs, cs] = dist[rt, ct]
                dd[d] = np.where(valid[d] & (dist < 1e5), nb - dist, 0.0)
            w = np.where(valid & (dist < 1e5), np.exp(-self.beta * np.clip(dd, -1, 1)), 0.0)
            w = np.where(valid & (dist >= 1e5), 1.0, w)                      # unreachable goal: plain random walk
            tot = w.sum(0)
            at_goal = dist < 0.5
            stay = np.where(at_goal, 0.85, p_stay)                           # it stops at the goal (searching)
            stay = np.where(nvalid == 0, 1.0, stay)
            for d in range(4):
                self.P[g, d] = np.where(tot > 0, (1 - stay) * w[d] / np.maximum(tot, 1e-12), 0.0)
            self.stay[g] = 1.0 - self.P[g].sum(0)

    def _make_prior(self):
        w = np.zeros(self.G)
        w[0] = self.wander_w
        keys = self.prior0.copy()
        k = len(keys)
        if self.exit_index is not None:
            ex = 0.03 + 0.97 * min(1.0, self.progress)                   # the exit only matters once keys are found
            keys[self.exit_index] = 0.0
            keys = keys / max(keys.sum(), 1e-9) * (1 - ex)
            keys[self.exit_index] = ex
        else:
            keys = keys / max(keys.sum(), 1e-9)
        w[1:] = (1 - self.wander_w) * keys
        return w / w.sum()

    def set_progress(self, frac):
        """Fraction of the keys the player has (the ghost hears every key clink)."""
        if abs(frac - self.progress) > 1e-9:
            self.progress = frac
            self.goal_prior = self._make_prior()

    # ------------------------------------------------------------------ belief
    @property
    def belief(self):
        return self.B.sum(0).reshape(-1)

    @belief.setter
    def belief(self, v):                       # base class assigns belief; spread it over the goals
        v = np.asarray(v, float).reshape(1, -1)
        self.B = (self.goal_prior[:, None] * v).reshape(self.G, self.h, self.w)

    def reset(self):
        b = self.free.astype(float)
        self.belief = b / b.sum()

    def _normalize(self):
        self.B[:, self.walls] = 0.0
        s = self.B.sum()
        if s < 1e-12:
            self.reset()
        else:
            self.B /= s

    def goal_posterior(self):
        return self.B.sum((1, 2))

    # ------------------------------------------------------------ filter steps
    def predict(self):
        B = self.B
        new = B * self.stay[:, :, :]
        H, W = self.h, self.w
        for d, (dr, dc) in enumerate(DIRS):
            flow = B * self.P[:, d]
            rs = slice(max(0, -dr), H - max(0, dr))
            cs = slice(max(0, -dc), W - max(0, dc))
            rt = slice(max(0, dr), H - max(0, -dr))
            ct = slice(max(0, dc), W - max(0, -dc))
            new[:, rt, ct] += flow[:, rs, cs]
        # arrived at the goal: it picks its next goal
        for g, dist in enumerate(self.dists, start=1):
            gr, gc = np.unravel_index(int(np.argmin(dist)), dist.shape)
            m = 0.12 * new[g, gr, gc]
            if m > 0:
                new[g, gr, gc] -= m
                new[:, gr, gc] += m * self.goal_prior
        # rare spontaneous change of mind
        marg = new.sum(0)
        self.B = (1 - self.switch) * new + self.switch * self.goal_prior[:, None, None] * marg[None]
        self.B /= self.B.sum()

    def observe_seen(self, cell):
        w = self.B[:, cell[0], cell[1]].copy()          # which goals explain the step that just brought it here
        if w.sum() < 1e-9:
            w = self.goal_posterior()
        w /= w.sum()
        self.B[:] = 0.0
        self.B[:, cell[0], cell[1]] = w

    def observe_not_seen(self, visible_mask, detect_prob=0.95):
        self.B[:, visible_mask.reshape(self.h, self.w)] *= 1.0 - detect_prob
        self._normalize()

    def observe_noise(self, reported_cell, sigma=2.0):
        r, c = reported_cell
        d2 = (self.rows - r) ** 2 + (self.cols - c) ** 2
        lik = (np.exp(-d2 / (2.0 * sigma ** 2)) + 1e-4).reshape(self.h, self.w)
        self.B *= lik[None]
        self._normalize()

    def forecast(self, steps):
        """Where the player will probably be after each number of ticks in `steps` (ascending). Does not change the belief."""
        saved, out, done = self.B, [], 0
        self.B = saved.copy()
        try:
            for n in steps:
                for _ in range(n - done):
                    self.predict()
                done = n
                out.append(self.belief.reshape(self.h, self.w).copy())
        finally:
            self.B = saved
        return out
