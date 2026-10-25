"""python -m app.ml.pipeline [--n 30000] [--trials 20] [--device cpu|gpu]

Synthetic world → training → calibration → metrics → artifacts/ (the API loads them at start)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import world
from .train import train_all

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000, help="applications in the synthetic world")
    ap.add_argument("--trials", type=int, default=20, help="Optuna trials for the PD model (0 — defaults)")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu", help="gpu: CatBoost on CUDA (falls back to CPU)")
    ap.add_argument("--out", default=str(ROOT / "artifacts"))
    a = ap.parse_args(argv)
    rng = np.random.default_rng(2026)
    comp = world.companies(max(2000, a.n // 3), rng)
    apps = world.applications(comp, a.n, rng)
    steps = world.step_attempts(comp, max(20000, 2 * a.n), rng)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    apps.sample(min(2000, len(apps)), random_state=1).to_csv(out / "sample_applications.csv", index=False)
    rep = train_all(apps, steps, out, a.trials, a.device)
    print(json.dumps({k: rep[k] for k in ("data", "M0_pd", "M1_approval", "M2_step_success", "M2_duration", "robustness", "optuna_pd", "train_seconds")},
                     ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
