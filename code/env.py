"""TablePix: a vectorized, pixel-observation, language-conditioned pick-and-place suite.

Six tasks "put the {red,green,blue} block on the {left,right} pad". The two pads have
randomly assigned colours, so the policy must ground the *spatial* word (left/right),
in the spirit of LIBERO-Spatial. Everything is numpy and batched over B environments.
"""
import numpy as np

IMG = 64
HORIZON = 100
SPEED = 0.03
GRASP_R = 0.09
PAD_R = 0.08
BLOCK_H = 0.05
SUCCESS_R = 0.07
GAIN_DIST = 0.12
CLOSE_R = 0.07  # expert closes when this close to the target block
RELEASE_R = 0.04  # expert opens when the held block is this close to the pad centre

BLOCKS = ["red", "green", "blue"]
SIDES = ["left", "right", "marked"]
# tasks 0-5: standard suite (spatial grounding); tasks 6-8: memory suite ("marked" pad is cued only
# for the first CUE_STEPS frames, after which both pads look identical -> must be remembered)
TASKS = [(b, s) for b in range(3) for s in range(2)] + [(b, 2) for b in range(3)]
STD_TASKS, MEM_TASKS = list(range(6)), [6, 7, 8]
CUE_STEPS = 4
VOCAB = ["<pad>", "put", "the", "red", "green", "blue", "block", "on", "left", "right", "pad", "marked"]
BLOCK_RGB = np.array([[0.85, 0.20, 0.20], [0.20, 0.70, 0.25], [0.20, 0.35, 0.85]])
PAD_RGB = np.array([[0.95, 0.80, 0.20], [0.35, 0.85, 0.85]])

# phase labels used for analysis (token-retention heatmaps)
PHASES = ["reach", "grasp", "transport", "place"]


def instruction_ids(task):
    b, s = TASKS[task]
    words = ["put", "the", BLOCKS[b], "block", "on", "the", SIDES[s], "pad"]
    return np.array([VOCAB.index(w) for w in words], dtype=np.int64)


def instruction_text(task):
    b, s = TASKS[task]
    return f"put the {BLOCKS[b]} block on the {SIDES[s]} pad"


_yy, _xx = np.meshgrid((np.arange(IMG) + 0.5) / IMG, (np.arange(IMG) + 0.5) / IMG, indexing="ij")


class BatchEnv:
    def __init__(self, tasks, rng):
        self.tasks = np.asarray(tasks)
        self.B = len(self.tasks)
        self.rng = rng
        self.reset()

    def _sample_layout(self):
        rng, B = self.rng, self.B
        pads = np.zeros((B, 2, 2))
        blocks = np.zeros((B, 3, 2))
        for i in range(B):
            while True:
                p = rng.uniform(0.12, 0.88, size=(2, 2))
                if abs(p[0, 0] - p[1, 0]) > 0.25:
                    break
            pts = [p[0], p[1]]
            bl = []
            while len(bl) < 3:
                q = rng.uniform(0.08, 0.92, size=2)
                if all(np.linalg.norm(q - r) > 0.16 for r in pts):
                    pts.append(q)
                    bl.append(q)
            pads[i], blocks[i] = p, np.array(bl)
        return pads, blocks

    def reset(self):
        B = self.B
        self.pads, self.blocks = self._sample_layout()
        self.pad_color = self.rng.integers(0, 2, size=B)  # which colour pad 0 gets
        self.grip = self.rng.uniform(0.2, 0.8, size=(B, 2))
        self.closed = np.zeros(B, bool)
        self.held = -np.ones(B, int)
        self.bg = 0.5 + self.rng.uniform(-0.06, 0.06, size=(B, 3))
        self.t = 0
        self.success = np.zeros(B, bool)
        self.success_t = -np.ones(B, int)
        tb = np.array([TASKS[k][0] for k in self.tasks])
        ts = np.array([TASKS[k][1] for k in self.tasks])
        self.target_block = tb
        left = np.argmin(self.pads[:, :, 0], axis=1)
        self.target_pad = np.where(ts == 0, left, 1 - left)
        self.cued = ts == 2
        self.target_pad[self.cued] = self.rng.integers(0, 2, size=int(self.cued.sum()))
        return self.render()

    def target_pos(self):
        ar = np.arange(self.B)
        return self.blocks[ar, self.target_block], self.pads[ar, self.target_pad]

    def step(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64), -1, 1)
        self.grip = np.clip(self.grip + a[:, :2] * SPEED, 0.0, 1.0)
        close = a[:, 2] > 0
        ar = np.arange(self.B)
        # grasp: closing near a free block
        d = np.linalg.norm(self.blocks - self.grip[:, None], axis=-1)
        nearest = np.argmin(d, axis=1)
        can = close & (self.held < 0) & (d[ar, nearest] < GRASP_R)
        self.held[can] = nearest[can]
        self.held[~close] = -1
        self.closed = close
        h = self.held >= 0
        self.blocks[ar[h], self.held[h]] = self.grip[h]
        self.t += 1
        bpos, ppos = self.target_pos()
        ok = (np.linalg.norm(bpos - ppos, axis=-1) < SUCCESS_R) & (self.held != self.target_block)
        new = ok & ~self.success
        self.success_t[new] = self.t
        self.success |= ok
        return self.render()

    def render(self):
        B = self.B
        img = np.broadcast_to(self.bg[:, None, None, :], (B, IMG, IMG, 3)).copy()
        for p in range(2):
            c = PAD_RGB[np.where(p == 0, self.pad_color, 1 - self.pad_color)]
            m = (_xx[None] - self.pads[:, p, 0, None, None]) ** 2 + (_yy[None] - self.pads[:, p, 1, None, None]) ** 2 < PAD_R**2
            img[m] = np.broadcast_to(c[:, None, None, :], img.shape)[m]
        order = np.argsort((np.arange(3)[None] == self.held[:, None]).astype(int), axis=1, kind="stable")  # held block drawn last
        for j in range(3):
            bidx = order[:, j]
            pos = self.blocks[np.arange(B), bidx]
            m = (np.abs(_xx[None] - pos[:, 0, None, None]) < BLOCK_H) & (np.abs(_yy[None] - pos[:, 1, None, None]) < BLOCK_H)
            img[m] = np.broadcast_to(BLOCK_RGB[bidx][:, None, None, :], img.shape)[m]
        r2 = (_xx[None] - self.grip[:, 0, None, None]) ** 2 + (_yy[None] - self.grip[:, 1, None, None]) ** 2
        ring = (r2 < 0.032**2) & (r2 > 0.020**2)
        dot = (r2 < 0.014**2) & self.closed[:, None, None]
        img[ring | dot] = 0.08
        if self.t < CUE_STEPS and self.cued.any():  # transient white ring around the marked pad
            ar = np.arange(B)
            pc = self.pads[ar, self.target_pad]
            r2p = (_xx[None] - pc[:, 0, None, None]) ** 2 + (_yy[None] - pc[:, 1, None, None]) ** 2
            cue = (r2p < (PAD_R + 0.035) ** 2) & (r2p > (PAD_R + 0.012) ** 2) & self.cued[:, None, None]
            img[cue] = 1.0
        return (img * 255).astype(np.uint8)

    def proprio(self):
        """Proprioceptive input. Policies are vision-only: feeding gripper state caused the
        "copycat" shortcut in behaviour cloning (val MSE rose, closed-loop success 0%), so this is zeros."""
        return np.zeros((self.B, 3), np.float32)

    def phase(self):
        """Ground-truth manipulation phase per env (0 reach,1 grasp,2 transport,3 place)."""
        bpos, ppos = self.target_pos()
        holding = self.held == self.target_block
        db = np.linalg.norm(self.grip - bpos, axis=-1)
        dp = np.linalg.norm(self.grip - ppos, axis=-1)
        ph = np.where(holding, np.where(dp < 0.12, 3, 2), np.where(db < 0.12, 1, 0))
        ph[self.success] = 3
        return ph


def expert_action(env, noise_rng=None):
    """Scripted expert. Returns clean action labels (B,3)."""
    bpos, ppos = env.target_pos()
    holding = env.held == env.target_block
    tgt = np.where(holding[:, None], ppos, bpos)
    delta = tgt - env.grip
    dist = np.linalg.norm(delta, axis=-1)
    move = np.clip(delta / GAIN_DIST, -1, 1)  # proportional controller, saturating far away
    g = np.ones(env.B)
    # approaching a block: keep gripper open, close once on top of it
    g[~holding] = np.where(dist[~holding] < CLOSE_R, 1.0, -1.0)
    # wrong block held (shouldn't happen) -> open
    wrong = (env.held >= 0) & ~holding
    g[wrong] = -1.0
    at = dist < 0.02
    move[at] = 0.0
    # holding and on the pad: release
    g[holding & (dist < RELEASE_R)] = -1.0
    done = env.success
    move[done] = 0.0
    g[done] = -1.0
    return np.concatenate([move, g[:, None]], axis=1)


def collect_demos(n_per_task, seed, act_noise=0.3, tasks=STD_TASKS):
    """DART-style: execute noisy actions, record clean expert labels."""
    rng = np.random.default_rng(seed)
    tasks = np.repeat(np.asarray(tasks), n_per_task)
    rng.shuffle(tasks)
    env = BatchEnv(tasks, rng)
    obs = [env.render()]
    props = [env.proprio()]
    acts, phases = [], []
    lengths = np.full(env.B, HORIZON)
    for t in range(HORIZON):
        a = expert_action(env)
        acts.append(a.astype(np.float32))
        phases.append(env.phase())
        noisy = a.copy()
        noisy[:, :2] += rng.normal(0, act_noise, size=(env.B, 2))
        o = env.step(noisy)
        obs.append(o)
        props.append(env.proprio())
        fin = env.success & (lengths == HORIZON) & (env.t >= env.success_t + 3)
        lengths[fin] = t + 1
        if (lengths < HORIZON).all():
            break
    T = max(lengths)
    obs = np.stack(obs[:T], 1)
    acts = np.stack(acts[:T], 1)
    phases = np.stack(phases[:T], 1)
    props = np.stack(props[:T], 1)
    return dict(obs=obs, act=acts, prop=props, phase=phases, len=lengths, task=tasks, success=env.success)


if __name__ == "__main__":
    import time

    t0 = time.time()
    d = collect_demos(20, 0)
    print("demo success", d["success"].mean(), "len mean", d["len"].mean(), "max", d["len"].max(), time.time() - t0)
    # expert without noise
    rng = np.random.default_rng(1)
    env = BatchEnv(np.arange(600) % 6, rng)
    for _ in range(HORIZON):
        env.step(expert_action(env))
    print("clean expert success", env.success.mean(), "mean t", env.success_t[env.success].mean())
