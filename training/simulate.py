"""Simulated weekly facility data to fine-tune on.

    uv run python simulate.py worlds --n-worlds 1500 --jobs 10

A world is a made-up country: ``N_PARENTS`` districts with ``N_FACILITIES`` facilities between them over
``N_WEEKS`` weeks, simulated with malaria-sim's latent pipeline (``latent_incidence``, ``reporting``, ``noise``).
Every district has an incidence curve, a season plus anomalies that last for months, and its facilities share it.
The facilities differ in size and report with missed weeks, outages, late starts, closures, stockouts, level
shifts and outliers. Each world draws its parameters from the ranges in ``ranges.yaml``. A week without a report
is zero, as in routine exports.

Worlds are written in chunks, ``chunk_<n>.npz``, with ``cases`` (worlds, facilities, weeks) and ``parent``
(worlds, facilities), each facility's district.
"""

import argparse
import multiprocessing
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import yaml

N_PARENTS, N_FACILITIES, N_WEEKS = 8, 240, 260
CHUNK = 50
RANGES = Path(__file__).parent / "ranges.yaml"


def week_starts(n_weeks: int = N_WEEKS, first: date = date(2020, 1, 6)) -> list[date]:
    return [first + timedelta(weeks=i) for i in range(n_weeks)]


def periods() -> list[str]:
    return [f"{d.isocalendar().year}-W{d.isocalendar().week:02d}" for d in week_starts()]


def reporting_draws(ranges: dict, n: int = 1000, seed: int = 0) -> list[dict]:
    """``n`` sets of reporting parameters; a world takes one of them."""
    from malaria_sim.calibration import from_unit

    rng = np.random.default_rng(seed)
    return [from_unit(rng.uniform(size=len(ranges)), ranges) for _ in range(n)]


def parent_sizes(rng: np.random.Generator) -> np.ndarray:
    """Each facility's district: at least 4 facilities a district, the rest split unevenly."""
    extra = rng.multinomial(N_FACILITIES - 4 * N_PARENTS, rng.dirichlet(np.full(N_PARENTS, 2.0)))
    return np.repeat(np.arange(N_PARENTS), 4 + extra)


def simulate_world(seed: int, settings: dict, draws: list[dict]) -> dict:
    from malaria_sim.calibration import with_values
    from malaria_sim.config import apply_options, default_priors
    from malaria_sim.context import Context
    from malaria_sim.model import run
    from malaria_sim.modules import LATENT_PIPELINE

    rng = np.random.default_rng(seed)
    values = {k: float(v) for k, v in draws[rng.choice(len(draws), p=np.full(len(draws), 1 / len(draws)))].items()}
    values.update({name: float(rng.uniform(r["low"], r["high"])) for name, r in settings["curve"].items()})
    priors = with_values(apply_options(default_priors(), settings["fixed"]), values)
    parent = parent_sizes(rng)
    locations = [f"f{i:04d}" for i in range(len(parent))]
    ctx = Context(locations, np.full((len(parent), 2), np.nan), periods(), {}, 0, [f"p{k:02d}" for k in parent])
    arrays, _ = run(ctx, priors, seed, pipeline=LATENT_PIPELINE)
    return {"cases": np.nan_to_num(arrays["cases"]).astype(np.float32), "parent": parent}


def _chunk(task) -> str:
    index, out, n, first_seed, ranges_path = task
    settings = yaml.safe_load(Path(ranges_path).read_text())
    draws = reporting_draws(settings["reporting"])
    worlds = [simulate_world(first_seed + index * CHUNK + i, settings, draws) for i in range(n)]
    path = Path(out) / f"chunk_{index:05d}.npz"
    np.savez_compressed(path, cases=np.stack([w["cases"] for w in worlds]).astype(np.uint32),
                        parent=np.stack([w["parent"] for w in worlds]).astype(np.int16))
    return str(path)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--n-worlds", type=int, default=1500)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0, help="seed of the first world")
    p.add_argument("--ranges", default=str(RANGES))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(i, str(args.out), min(CHUNK, args.n_worlds - i * CHUNK), args.seed, args.ranges)
             for i in range((args.n_worlds + CHUNK - 1) // CHUNK)]
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        for i, path in enumerate(pool.imap_unordered(_chunk, tasks)):
            print(f"{i + 1}/{len(tasks)} {path}", flush=True)


if __name__ == "__main__":
    main()
