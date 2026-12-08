"""Score checkpoints on your own weekly data, beside zero-shot Timestral and a seasonal baseline.

    uv run python evaluate.py cases.csv --parents parents.csv --models run ../weights

``cases.csv`` has ``location``, ``time_period`` (``2024-W07``) and ``disease_cases``; ``parents.csv`` has
``location`` and ``parent`` (without it all locations are one district). Forecasts are made 12 weeks ahead from an
origin every ``--step`` weeks over the last ``--test-weeks`` weeks, each from the weeks before its origin. A
missing count is read as zero.

The score is the weighted quantile loss: twice the pinball loss summed over all forecasts and averaged over the
quantile levels, divided by the sum of the observed counts. ``coverage80`` is the share of counts inside the
10%-90% interval. Locations and their districts are scored separately.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
import forecast as F  # noqa: E402

from train import device  # noqa: E402


def week_start(period: str) -> date:
    year, week = str(period).split("-W")
    return date.fromisocalendar(int(year), int(week), 1)


def scores(quantiles: np.ndarray, future: np.ndarray, levels: np.ndarray) -> dict[str, float]:
    error = future[..., None] - quantiles
    pinball = np.maximum(levels * error, (levels - 1) * error)
    lo, hi = quantiles[..., int(np.argmin(np.abs(levels - 0.1)))], quantiles[..., int(np.argmin(np.abs(levels - 0.9)))]
    return {"wql": float(2 * pinball.sum((0, 1, 2)).mean() / np.abs(future).sum()),
            "coverage80": float(((future >= lo) & (future <= hi)).mean())}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data")
    p.add_argument("--parents")
    p.add_argument("--models", nargs="*", default=[str(Path(__file__).parents[1] / "weights")], help="checkpoint folders")
    p.add_argument("--base", default="mistralai/Timestral-5M", help="the zero-shot model")
    p.add_argument("--test-weeks", type=int, default=52)
    p.add_argument("--step", type=int, default=4)
    args = p.parse_args(argv)

    df = pd.read_csv(args.data, dtype={"location": str, "time_period": str})
    table = df.assign(week=[week_start(x) for x in df["time_period"]]).pivot_table(
        index="location", columns="week", values="disease_cases", aggfunc="sum")
    weeks = sorted(table.columns)
    cases = np.nan_to_num(table[weeks].to_numpy(dtype=float)).astype(np.float32)
    if args.parents:
        mapping = pd.read_csv(args.parents, dtype=str).set_index("location")["parent"]
        district = pd.factorize(mapping.reindex(table.index).fillna(""))[0]
    else:
        district = np.zeros(len(cases), dtype=int)
    rows, _ = F.series(cases, district)
    n, t = len(cases), cases.shape[1]
    origins = np.arange(t - args.test_weeks, t - F.HORIZON + 1, args.step)
    future = np.stack([rows[:, o: o + F.HORIZON] for o in origins])  # (O, S, H)

    dev = device()
    models = {"zero-shot": args.base, **{Path(m).resolve().name: m for m in args.models}}
    results = {}
    for name, path in models.items():
        model = F.load(path, dev)
        levels = F.levels(model)
        results[name] = np.stack([F.quantiles(model, cases[:, :o], district, weeks[:o]) for o in origins])
        print(f"forecast with {name}", flush=True)
    assert origins.min() >= 52, "the seasonal baseline needs a year of history before the first origin"
    results["same week a year earlier"] = np.stack(
        [np.repeat(rows[:, o - 52: o - 52 + F.HORIZON, None], len(levels), -1) for o in origins])

    for level, part in (("locations", slice(0, n)), ("districts", slice(n, None))):
        if level == "districts" and not args.parents:
            continue
        print(f"== {level}: {len(origins)} origins, {future[:, part].shape[1]} series")
        for name, q in sorted(results.items(), key=lambda kv: scores(kv[1][:, part], future[:, part], levels)["wql"]):
            s = scores(q[:, part], future[:, part], levels)
            print(f"{name:28s} wql {s['wql']:.4f}  coverage80 {s['coverage80']:.2f}")


if __name__ == "__main__":
    main()
