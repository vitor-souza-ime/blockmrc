"""Robust target/obstacle estimation under perception faults (MRC), evaluated in MuJoCo.

Planar cylindrical base, real contact dynamics, ray-cast occlusion, synthetic detections.
CPU only. Linux or Google Colab (uses fork-based multiprocessing).
Usage: python mrc_experiment.py [--quick]
"""
import importlib.util, subprocess, sys
for _pkg in ["mujoco", "numpy", "pandas", "scipy", "matplotlib", "jinja2"]:
    if importlib.util.find_spec(_pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import argparse, itertools, json, multiprocessing as mp, os, platform, shutil, time
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
import scipy
from scipy.special import chndtr
from scipy.stats import binomtest

MAX_STEP, STEPS, R_OBS, R_GOAL, SIGMA = 0.12, 250, 0.5, 0.30, 0.05
N_TEST, N_DEV = 120, 20
DEV_SEED, TEST_SEED = 10_000, 20_000
# The order of FAULTS is part of the random seed: do not reorder.
FAULTS = ["nominal", "occlusion", "noise", "false_positive", "latency", "combined",
          "model_mismatch", "ghost", "clustered"]
HELD_OUT = ("ghost", "clustered")      # never used for tuning
LEVELS = [0.3, 0.6, 0.9]               # 0.9 is never used for tuning
BASELINES = ["bt", "bt_kf", "bt_kf_adaptive", "bt_median", "pda", "pda_adaptive"]
ABLATIONS = ["mrc_no_mixture", "mrc_no_chance", "mrc_no_latency"]
METHODS = BASELINES + ["mrc"] + ABLATIONS
LABELS = {"bt": "BT", "bt_kf": "BT+KF", "bt_kf_adaptive": "BT+KF adaptive", "bt_median": "BT+median",
          "pda": "PDA", "pda_adaptive": "PDA adaptive", "mrc": "MRC"}
GRID_CHANCE = dict(alpha=[.05, .2, .4], delta=[.01, .1, .3])
GRID_FIXED = dict(margin=[.6, .75, .9], stop=[.1, .15, .25])
GRIDS = dict(mrc=GRID_CHANCE, **{m: GRID_FIXED for m in BASELINES if m != "bt"})
PAR = {}                               # filled by tune()

XML = """<mujoco><option timestep="0.02" integrator="implicitfast"/>
<worldbody>
 <body name="robot" pos="0 0 0.5"><joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
  <geom type="cylinder" size="0.25 0.5" mass="35" group="0"/></body>
 <body name="obstacle" mocap="true" pos="3 0 0.5"><geom type="cylinder" size="0.25 0.5" group="0"/></body>
 <body name="pillar" mocap="true" pos="3 2 0.5"><geom type="box" size="0.2 0.2 0.5" group="1" contype="0" conaffinity="0"/></body>
</worldbody>
<actuator><velocity joint="x" kv="700"/><velocity joint="y" kv="700"/></actuator></mujoco>"""
MODEL = mujoco.MjModel.from_xml_string(XML)
DATA = mujoco.MjData(MODEL)
RAY_GROUPS = np.array([0, 1, 0, 0, 0, 0], np.uint8)   # rays only see the pillar
RAY_HIT = np.zeros(1, np.int32)


def visible(pos, target):
    ray = np.r_[target - pos, 0.0]
    dist = mujoco.mj_ray(MODEL, DATA, np.r_[pos, .5], ray, RAY_GROUPS, 1, -1, RAY_HIT)
    return dist < 0 or dist > 1


def make_world(seed, fault, level):
    """Pre-samples the world and all noise, so every method sees identical conditions (paired)."""
    g = np.random.default_rng([seed, FAULTS.index(fault), int(level * 100)])
    goal = np.array([6.0, g.uniform(-2, 2)])
    obstacle = goal * g.uniform(.35, .65) + np.array([0, g.uniform(-.4, .4)])
    on = lambda *f: level if fault in (*f, "combined") else 0.0
    occluded = np.zeros((STEPS, 2), bool)
    for i in range(2):                                  # burst occlusions
        t = 0
        while t < STEPS:
            if g.random() < .08 * on("occlusion"):
                d = int(g.integers(5, 30))
                occluded[t:t + d, i] = True
                t += d
            t += 1
    fp = g.random((STEPS, 2)) < .35 * on("false_positive")
    fp_pos = g.uniform([0, -3], [7, 3], (STEPS, 2, 2))
    if fault == "ghost":                                # persistent false target at a fixed point
        fp = g.random((STEPS, 2)) < .6 * level
        fp_pos = np.broadcast_to(g.uniform([1, -2.5], [6, 2.5], (1, 2, 2)), (STEPS, 2, 2))
    if fault == "clustered":                            # non-uniform outliers around the true object
        fp = g.random((STEPS, 2)) < .5 * level
        fp_pos = np.stack([goal, obstacle]) + g.normal(0, 1.0, (STEPS, 2, 2))
    pillar = goal * g.uniform(.3, .8) + np.array([0, g.choice([-1, 1]) * g.uniform(.6, 1.4)])
    noise = g.normal(0, SIGMA * (1 + 8 * on("noise", "model_mismatch")), (STEPS, 2, 2))
    confidence = g.normal(0, 1, (STEPS, 2))
    # model_mismatch: the noise grows but the filters are still told the nominal deviation
    return dict(goal=goal, obstacle=obstacle, occluded=occluded, pillar=pillar,
                use_pillar=on("occlusion") > 0, noise=noise, fp=fp, fp_pos=fp_pos, confidence=confidence,
                delay=int(round(12 * on("latency"))), sigma=SIGMA * (1 + 8 * on("noise")))


def sense(w, t, poses, vis):
    """Per object: (relative position, confidence, calibrated sigma, timestamp) or None."""
    s = t - w["delay"]
    if s < 0:
        return [None, None]
    out = []
    for i, p in enumerate((w["goal"], w["obstacle"])):
        if w["fp"][s, i]:
            z, c = w["fp_pos"][s, i] - poses[s], .62 + .15 * w["confidence"][s, i]
        elif w["occluded"][s, i] or not vis[s, i]:
            out.append(None)
            continue
        else:
            z, c = p - poses[s] + w["noise"][s, i], .75 + .10 * w["confidence"][s, i]
        out.append((z, c, w["sigma"], s))
    return out


class Kalman:
    """Static-target Kalman filter with chi-square gating and optional adaptive variance."""

    def __init__(self, adaptive=False):
        self.x, self.P, self.adaptive = None, 9.0, adaptive
        self.prev, self.d2, self.rejected = None, [], []

    def variance(self, z, sig):
        R = sig ** 2
        if self.adaptive:        # ||z_k - z_(k-1)||^2 ~ 2 sigma^2 chi2(2), whose median is 1.386
            if self.prev is not None:
                self.d2 = (self.d2 + [np.sum((z - self.prev) ** 2)])[-25:]
            self.prev = z.copy()
            if len(self.d2) >= 5:
                R = max(R, np.median(self.d2) / (2 * 1.386))
        return R

    def update(self, z, sig):
        self.P += 1e-4
        if z is None:
            return
        R = self.variance(z, sig)
        if self.x is None:
            self.x, self.P = z.copy(), R
            return
        if np.sum((z - self.x) ** 2) / (self.P + R) > 9.21:      # 99% gate, 2 dof
            self.rejected = (self.rejected + [z])[-4:]
            # four mutually consistent rejections: the initial belief was wrong
            if len(self.rejected) == 4 and np.std(self.rejected, axis=0).max() < 2 * sig:
                self.x, self.P, self.rejected = np.mean(self.rejected, axis=0), R, []
            return
        K = self.P / (self.P + R)
        self.x = self.x + K * (z - self.x)
        self.P *= (1 - K)
        self.rejected = []


class PDA(Kalman):
    """Probabilistic Data Association, static target, one measurement per step."""
    PD, PG, CLUTTER, GATE = .9, .99, 1 / 42.0, 9.21

    def update(self, z, sig):
        self.P += 1e-4
        if z is None:
            return
        R = self.variance(z, sig)
        if self.x is None:
            self.x, self.P = z.copy(), R
            return
        S = self.P + R
        v = z - self.x
        m = v @ v / S
        if m > self.GATE:                                   # same re-initialisation rule
            self.rejected = (self.rejected + [z])[-4:]
            if len(self.rejected) == 4 and np.std(self.rejected, axis=0).max() < 2 * np.sqrt(R):
                self.x, self.P, self.rejected = np.mean(self.rejected, axis=0), R, []
            return
        self.rejected = []
        L = self.PD * np.exp(-m / 2) / (2 * np.pi * S)
        beta = L / (L + self.CLUTTER * (1 - self.PD * self.PG))
        K = self.P / S
        self.x = self.x + K * beta * v
        self.P = (1 - beta * K) * self.P + beta * (1 - beta) * K ** 2 * (v @ v) / 2


class Mixture:
    """Proposed estimator: EM over a window, Gaussian inliers plus uniform outliers."""
    OUTLIER_DENSITY = 1 / 42.0                              # 7 m x 6 m arena

    def __init__(self):
        self.x, self.P, self.Z = None, 9.0, []

    def update(self, z, sig):
        if z is None:
            return
        self.Z = (self.Z + [z])[-40:]
        Z = np.array(self.Z)
        best = None
        for mu in [np.median(Z, axis=0)] + ([] if self.x is None else [self.x]):
            s2, pin = max(sig ** 2, .04), .7
            for _ in range(6):
                d2 = ((Z - mu) ** 2).sum(1)
                a = pin * np.exp(-d2 / (2 * s2)) / (2 * np.pi * s2)
                total = a + (1 - pin) * self.OUTLIER_DENSITY
                weight = a / total
                n = weight.sum() + 1e-9
                mu = (weight[:, None] * Z).sum(0) / n
                s2 = max(sig ** 2, (weight * ((Z - mu) ** 2).sum(1)).sum() / (2 * n))
                pin = min(.98, max(.2, n / len(Z)))
            loglik = np.log(total).sum()
            if best is None or loglik > best[0]:
                best = (loglik, mu, s2 / n)
        _, self.x, self.P = best


class Median:
    def __init__(self):
        self.x, self.P, self.Z = None, 9.0, []

    def update(self, z, sig):
        if z is None:
            return
        self.Z = (self.Z + [z])[-40:]
        self.x, self.P = np.median(self.Z, axis=0), sig ** 2 / len(self.Z)


ESTIMATORS = {"bt_kf": Kalman, "bt_kf_adaptive": lambda: Kalman(True), "bt_median": Median,
              "pda": PDA, "pda_adaptive": lambda: PDA(True), "mrc": Mixture,
              "mrc_no_mixture": lambda: Kalman(True), "mrc_no_chance": Mixture, "mrc_no_latency": Mixture}


def steer(pos, goal, obstacle, margin):
    """Potential field with a tangential term, identical for all methods."""
    v = (goal - pos) / (np.linalg.norm(goal - pos) + 1e-9)
    if obstacle is not None:
        d = pos - obstacle
        n = np.linalg.norm(d) + 1e-9
        if n < margin + .6:
            u = d / n
            tg = np.array([-u[1], u[0]])
            if tg @ v < 0:
                tg = -tg
            w = np.clip((margin + .6 - n) / .6, 0, 1)
            v = (1 - w) * v + w * (tg + u * (1.5 if n < margin else .2))
    return v / (np.linalg.norm(v) + 1e-9) * min(MAX_STEP, np.linalg.norm(goal - pos))


def episode(method, w, par=None):
    chance = method.startswith("mrc")
    if method != "bt":
        par = par or PAR["mrc" if chance else method]
        est = [ESTIMATORS[method](), ESTIMATORS[method]()]
    mujoco.mj_resetData(MODEL, DATA)
    DATA.mocap_pos[0] = [*w["obstacle"], .5]
    DATA.mocap_pos[1] = [*(w["pillar"] if w["use_pillar"] else (-20, -20)), .5]
    mujoco.mj_forward(MODEL, DATA)
    vis = np.ones((STEPS, 2), bool)
    poses = np.zeros((STEPS, 2))
    pos, hit, min_dist = np.zeros(2), False, np.inf
    last, age = [None, None], [99, 99]
    for t in range(STEPS):
        poses[t] = pos
        vis[t] = [visible(pos, w["goal"]), visible(pos, w["obstacle"])]
        detections = sense(w, t, poses, vis)
        if method == "bt":              # confidence threshold, short memory, latency compensated
            for i, d in enumerate(detections):
                age[i] += 1
                if d is not None and d[1] >= 0.6:
                    last[i], age[i] = poses[d[3]] + d[0], 0
            goal, obstacle = last
            margin, stop, ready = R_OBS + .25, .15, goal is not None
            if age[0] > 20:
                goal = None
        else:
            for i, d in enumerate(detections):
                if d is None:
                    est[i].update(None, 0)
                    continue
                z, _, sig, s = d
                ref = pos if method == "mrc_no_latency" else poses[s]   # timestamp compensation
                est[i].update(ref + z, sig)
            goal, obstacle, Pg, Po = est[0].x, est[1].x, est[0].P, est[1].P
            ready = goal is not None and (method != "bt_kf" or Pg < .02)
            if chance:                  # chance-constrained margin and arrival declaration
                k = np.sqrt(-2 * np.log(par["delta"]))
                margin = R_OBS + .1 + min(k * np.sqrt(Po), .5)
                stop = .15 if method == "mrc_no_chance" else R_GOAL
                if method != "mrc_no_chance" and goal is not None:
                    prob = chndtr(R_GOAL ** 2 / Pg, 2, np.sum((goal - pos) ** 2) / Pg)
                    ready = prob >= 1 - par["alpha"]
            else:
                margin, stop = par["margin"], par["stop"]
        if goal is None:                # search: small exploratory circle
            step = .04 * np.array([np.cos(t / 5), np.sin(t / 5)])
        elif ready and np.linalg.norm(goal - pos) < stop:               # declare arrival
            ok = np.linalg.norm(w["goal"] - pos) < R_GOAL
            return dict(success=ok and not hit, collision=hit, false_arrival=not ok,
                        steps=t, min_distance=min_dist)
        else:
            step = steer(pos, goal, obstacle, margin)
        DATA.ctrl[:] = np.zeros(2) + step / 0.1       # 10 Hz control, 50 Hz physics
        for _ in range(5):
            mujoco.mj_step(MODEL, DATA)
            hit = hit or DATA.ncon > 0
        pos = DATA.qpos[:2].copy()
        min_dist = min(min_dist, np.linalg.norm(pos - w["obstacle"]))
    return dict(success=False, collision=hit, false_arrival=False, steps=STEPS, min_distance=min_dist)


# ---------------------------------------------------------------- experiment
_DEV = []


def _score(args):
    method, par = args
    return np.mean([episode(method, w, par)["success"] for w in _DEV])


def _run(job):
    fault, level, seed = job
    w = make_world(TEST_SEED + seed, fault, level)
    return [dict(fault=fault, level=level, seed=seed, method=m, **episode(m, w)) for m in METHODS]


def tune(n_dev, ctx):
    """Same budget (9 combinations) for MRC and for every tunable baseline."""
    global _DEV
    _DEV = [make_world(DEV_SEED + k, f, lv) for f in FAULTS[1:] if f not in HELD_OUT
            for lv in (.3, .6) for k in range(n_dev)]
    for method, grid in GRIDS.items():
        candidates = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
        with ctx.Pool() as pool:
            scores = pool.map(_score, [(method, c) for c in candidates])
        PAR[method] = candidates[int(np.argmax(scores))]
        print(f"{method}: best {PAR[method]} (dev success {max(scores):.3f})", flush=True)


def holm(p):
    p = np.asarray(p)
    adjusted, running = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, min(1, p[i] * (len(p) - k)))
        adjusted[i] = running
    return adjusted


def mcnemar(df, metric, others):
    """Exact paired McNemar test, MRC against each method, globally and per condition."""
    table = df.pivot_table(index=["fault", "level", "seed"], columns="method", values=metric,
                           aggfunc="first").astype(bool)
    rows = []
    for (f, lv), q in [(("all", -1), table)] + list(table.groupby(level=[0, 1])):
        for m in others:
            b, c = int((q.mrc & ~q[m]).sum()), int((~q.mrc & q[m]).sum())
            rows.append(dict(metric=metric, fault=f, level=lv, method=m, mrc=q.mrc.mean(), other=q[m].mean(),
                             only_mrc=b, only_other=c, p=binomtest(b, b + c).pvalue if b + c else 1.0))
    return pd.DataFrame(rows)


def bootstrap_ci(x, n=2000):
    g = np.random.default_rng(0)
    x = np.asarray(x, float)
    b = g.binomial(len(x), x.mean(), n) / len(x)
    return pd.Series(dict(mean=x.mean(), low=np.quantile(b, .025), high=np.quantile(b, .975)))


def save(name):
    plt.tight_layout()
    plt.savefig(name + ".pdf", bbox_inches="tight")
    plt.close()


def figures(df):
    base = BASELINES + ["mrc"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True, sharey=True)
    for ax, f in zip(axes.flat, FAULTS[1:]):
        for m in base:
            s = df[(df.fault == f) & (df.method == m)].groupby("level").success.apply(bootstrap_ci).unstack()
            ax.errorbar(s.index, s["mean"], yerr=[s["mean"] - s.low, s.high - s["mean"]],
                        label=LABELS[m], marker="o", capsize=3)
        ax.set(title=f.replace("_", " "), xlabel="intensity", ylabel="success rate")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    save("fig_success_by_fault")

    sub = df[df.method.isin(base)]
    a = sub.groupby("method")[["success", "collision", "false_arrival"]].mean().loc[base]
    a.rename(index=LABELS).plot.bar(figsize=(9, 4), rot=20)
    plt.ylabel("rate")
    plt.xlabel("")
    save("fig_overall")

    h = sub.pivot_table(index=["fault", "level"], columns="method", values="success")[base]
    plt.figure(figsize=(8, 10))
    plt.imshow(h, vmin=0, vmax=1, aspect="auto", cmap="viridis")
    plt.colorbar(label="success rate")
    plt.xticks(range(len(base)), [LABELS[m] for m in base], rotation=45, ha="right")
    plt.yticks(range(len(h)), [f"{f.replace('_', ' ')} {lv}" for f, lv in h.index])
    for i in range(len(h)):
        for j in range(len(base)):
            v = h.values[i, j]
            plt.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="k" if v > .6 else "w")
    save("fig_heatmap")

    abl = df[df.method.isin(["mrc"] + ABLATIONS)].groupby("method").success.mean()
    abl.sort_values().plot.barh(figsize=(7, 3))
    plt.xlabel("success rate")
    plt.ylabel("")
    save("fig_ablation")

    plt.figure(figsize=(7, 4))
    for m in base:
        x = np.sort(df[df.method == m].min_distance.replace(np.inf, np.nan).dropna())
        plt.plot(x, np.arange(1, len(x) + 1) / len(x), label=LABELS[m])
    plt.axvline(R_OBS, color="k", ls="--")
    plt.xlim(.3, 1.5)
    plt.xlabel("minimum distance to obstacle (m)")
    plt.ylabel("cumulative fraction")
    plt.legend()
    save("fig_min_distance")


def timings():
    """Single-process cost of one estimator update."""
    Z = np.random.default_rng(0).normal([3, 0], .1, (2000, 2))
    rows = []
    for name in ["bt_kf", "bt_kf_adaptive", "bt_median", "pda", "pda_adaptive", "mrc"]:
        est = ESTIMATORS[name]()
        t0 = time.perf_counter()
        for z in Z:
            est.update(z, SIGMA)
        rows.append(dict(method=name, microseconds_per_update=(time.perf_counter() - t0) / len(Z) * 1e6))
    pd.DataFrame(rows).to_csv("timings.csv", index=False)


def report(df):
    metrics = ["success", "collision", "false_arrival", "steps"]
    df.groupby(["fault", "level", "method"])[metrics].mean().to_csv("summary.csv")
    overall = df.groupby("method")[metrics].mean().loc[METHODS]
    print(overall.round(3))
    overall.to_latex("table_overall.tex", float_format="%.3f", escape=True)
    df.pivot_table(index=["fault", "level"], columns="method", values="success").to_latex(
        "table_by_fault.tex", float_format="%.2f", escape=True)
    others = [m for m in METHODS if m != "mrc"]
    tests = pd.concat([mcnemar(df, "success", others), mcnemar(df, "collision", others)], ignore_index=True)
    tests["p_holm"] = holm(tests.p)              # one Holm family over all reported tests
    tests.to_csv("tests.csv", index=False)
    print(tests[tests.fault == "all"][["metric", "method", "only_mrc", "only_other", "p_holm"]].to_string(index=False))
    figures(df)
    timings()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test with very few seeds")
    args, _ = ap.parse_known_args()              # ignores notebook kernel arguments
    n_test, n_dev = (4, 2) if args.quick else (N_TEST, N_DEV)
    out = "results_quick" if args.quick else "results"
    os.makedirs(out, exist_ok=True)
    os.chdir(out)
    try:
        ctx = mp.get_context("fork")
        tune(n_dev, ctx)
        jobs = [(f, lv, k) for f in FAULTS for lv in ([0.0] if f == "nominal" else LEVELS) for k in range(n_test)]
        with ctx.Pool() as pool:
            rows = [r for chunk in pool.map(_run, jobs, chunksize=20) for r in chunk]
        df = pd.DataFrame(rows)
        df.to_csv("episodes.csv", index=False)
        report(df)
        json.dump(PAR, open("parameters.json", "w"), indent=2)
        json.dump(dict(python=platform.python_version(), mujoco=mujoco.__version__, numpy=np.__version__,
                       pandas=pd.__version__, scipy=scipy.__version__, test_seeds_per_condition=n_test,
                       dev_seeds_per_condition=n_dev), open("environment.json", "w"), indent=2)
    finally:
        os.chdir("..")
    shutil.make_archive(out, "zip", out)
    print(f"Done: {out}.zip")


if __name__ == "__main__":
    main()
