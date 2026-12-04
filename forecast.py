"""Forecasts of weekly malaria cases at health facilities and their districts, with Timestral-5M fine-tuned on
simulated data.

    import forecast
    model = forecast.load()
    q = forecast.quantiles(model, cases, district, week_starts)   # (facilities + districts, 12, 21)

Every series is forecast by itself. Besides its own history the model reads one companion series (for a facility
the rest of its district, for a district the rest of the country) and the position in the year.
"""

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from timestral import TimestralForecaster
from timestral.loading import load_model
from timestral.model import TimestralModel

WEIGHTS = Path(__file__).parent / "weights"
CONTEXT = 256  # weeks of history the model reads
HORIZON = 12   # weeks ahead it was fine-tuned and scored at
MAX_HORIZON = 32  # one decode block


def load(path: str | Path = WEIGHTS, device: str = "cpu") -> TimestralModel:
    return load_model(path, device=device).eval()


def levels(model: TimestralModel) -> np.ndarray:
    """The quantile levels of the forecasts."""
    return np.asarray(model.config.quantile_knots)


def calendar(week_starts: list[date]) -> np.ndarray:
    """``(2, T)``: sine and cosine of the position in the year."""
    angle = np.array([2 * np.pi * (d.timetuple().tm_yday - 1) / 365.25 for d in week_starts])
    return np.stack([np.sin(angle), np.cos(angle)]).astype(np.float32)


def series(cases: np.ndarray, district: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows the model forecasts and their companions, both ``(F + D, T)``: the facilities, then the district
    totals. ``cases`` ``(F, T)`` are the facilities' weekly counts, with zero for a week without a report;
    ``district`` ``(F,)`` is each facility's district as an index 0..D-1."""
    cases = np.nan_to_num(np.asarray(cases, dtype=np.float32))
    totals = np.zeros((int(district.max()) + 1, cases.shape[1]), dtype=np.float32)
    np.add.at(totals, district, cases)
    companion = np.concatenate([totals[district] - cases, totals.sum(0, keepdims=True) - totals])
    return np.concatenate([cases, totals]), companion


def _predict(model: TimestralModel, context: torch.Tensor, known: torch.Tensor, companion: torch.Tensor,
             horizon: int) -> torch.Tensor:
    forecaster = TimestralForecaster(model)
    inputs, mask = forecaster._as_context(context, None)
    rows, mask, role_ids, kf, kfm, _ = forecaster._assemble_rows(inputs, mask, horizon, companion, known)
    b, v, t = rows.shape
    group_ids = torch.arange(b, device=rows.device).repeat_interleave(v)
    patches = math.ceil(horizon / model.config.patch_size)
    q = model.predict_block(rows.reshape(b * v, t), mask.reshape(b * v, t), group_ids, patches, role_ids, kf, kfm)
    return q.reshape(b, v, -1, q.shape[-1])[:, 0, :horizon]


@torch.no_grad()
def quantiles(model: TimestralModel, cases: np.ndarray, district: np.ndarray, week_starts: list[date],
              horizon: int = HORIZON, batch_size: int = 512) -> np.ndarray:
    """Case quantiles ``(F + D, horizon, Q)`` at ``levels(model)`` for the weeks after the last one of ``cases``:
    the facilities, then the districts. ``week_starts`` are the first days of the weeks of ``cases``.

    Only the last ``CONTEXT`` weeks are read; shorter histories are padded. Forecasts are capped at 10 times the
    series' highest count in the context."""
    assert 1 <= horizon <= MAX_HORIZON, f"horizon {horizon} outside 1..{MAX_HORIZON}"
    assert len(week_starts) == np.shape(cases)[1], "one week start per column of cases"
    district = np.asarray(district, dtype=int)
    rows, companion = series(cases, district)
    weeks = list(week_starts) + [week_starts[-1] + timedelta(weeks=i + 1) for i in range(horizon)]
    known = calendar(weeks)
    t = rows.shape[1]
    if t >= CONTEXT:
        rows, companion, known = rows[:, t - CONTEXT:], companion[:, t - CONTEXT:], known[:, t - CONTEXT:]
    else:
        pad = np.full((len(rows), CONTEXT - t), np.nan, dtype=np.float32)
        rows, companion = np.concatenate([pad, rows], 1), np.concatenate([pad, companion], 1)
        known = np.concatenate([np.full((2, CONTEXT - t), np.nan, dtype=np.float32), known], 1)
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(rows), batch_size):
        context = rows[i: i + batch_size]
        q = _predict(model, torch.as_tensor(context, device=device),
                     torch.as_tensor(np.repeat(known[None], len(context), 0), device=device),
                     torch.as_tensor(companion[i: i + batch_size, None], device=device), horizon).cpu().numpy()
        record = np.nan_to_num(np.nanmax(context, axis=1, initial=-np.inf), neginf=0.0)
        out.append(np.sort(np.clip(q, 0, 10 * record[:, None, None]), axis=-1))
    return np.concatenate(out)
