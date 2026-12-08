"""Fine-tune Timestral on simulated worlds (``simulate.py``).

    uv run python train.py worlds run --steps 1500

A training window is a random series of a random world at a random week: a district total with probability
``--parent-share``, else a facility. The model reads up to ``--context-length`` weeks of the series, its
companion (for a facility the rest of its district, for a district the rest of the country) and the position in
the year, and forecasts the next 12 weeks. The loss is the pinball loss over Timestral's 21 quantiles, on the
counts divided by the mean level of the context, so that every window counts the same.

Writes to ``out``: ``config.json`` and ``model.safetensors``, which ``forecast.load`` and Timestral's own loader
read, ``training.json`` with the settings, and ``log.jsonl`` with the training loss.
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from timestral.loading import load_model

sys.path.insert(0, str(Path(__file__).parents[1]))
import forecast as F  # noqa: E402

from simulate import N_WEEKS, week_starts  # noqa: E402


def device() -> str:
    """CUDA, MPS or CPU, whichever is available first. On MPS, Timestral's scaler runs in float32."""
    name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps":
        import timestral.scaler

        class Float32Torch:
            float64 = torch.float32

            def __getattr__(self, attribute):
                return getattr(torch, attribute)

        timestral.scaler.torch = Float32Torch()
    return name


def load_worlds(directory: str | Path, max_worlds: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All series ``(S, T)``, their companions ``(S, T)`` and whether each is a district total ``(S,)``: per
    world its facilities, then its districts."""
    rows, companions, is_parent, n = [], [], [], 0
    for path in sorted(Path(directory).glob("chunk_*.npz")):
        with np.load(path) as data:
            for cases, parent in zip(data["cases"], data["parent"]):
                if max_worlds and n >= max_worlds:
                    break
                series, companion = F.series(cases, parent.astype(int))
                rows.append(series), companions.append(companion)
                is_parent.append(np.arange(len(series)) >= len(cases))
                n += 1
    assert rows, f"no worlds in {directory}"
    return np.concatenate(rows), np.concatenate(companions), np.concatenate(is_parent)


class Sampler:
    """Random windows with at least ``min_context`` weeks of history and the whole horizon inside the world."""

    def __init__(self, cases, companion, is_parent, context_length: int, min_context: int, parent_share: float, seed: int):
        self.cases, self.companion, self.length, self.min_context = cases, companion, context_length, min_context
        self.parents, self.facilities = np.flatnonzero(is_parent), np.flatnonzero(~is_parent)
        self.parent_share, self.rng = parent_share, np.random.default_rng(seed)
        self.calendar = F.calendar(week_starts())

    def batch(self, size: int):
        """Context ``(B, L)``, calendar ``(B, 2, L + H)``, future ``(B, H)`` and companion ``(B, 1, L)``; NaN
        before the start of the world."""
        is_parent = self.rng.random(size) < self.parent_share
        rows = np.where(is_parent, self.rng.choice(self.parents, size), self.rng.choice(self.facilities, size))
        origins = self.rng.integers(self.min_context, N_WEEKS - F.HORIZON + 1, size)
        steps = origins[:, None] - self.length + np.arange(self.length + F.HORIZON)[None, :]
        inside, at = steps >= 0, np.clip(steps, 0, None)
        window = np.where(inside, self.cases[rows[:, None], at], np.nan).astype(np.float32)
        companion = np.where(inside, self.companion[rows[:, None], at], np.nan).astype(np.float32)[:, None, : self.length]
        known = np.where(inside[:, None, :], self.calendar[:, at].transpose(1, 0, 2), np.nan).astype(np.float32)
        return window[:, : self.length], known, window[:, self.length:], companion


def pinball_loss(quantiles, future, context, levels):
    scale = torch.nan_to_num(context.abs(), nan=0.0).sum(1) / torch.isfinite(context).sum(1).clamp_min(1) + 1.0
    error = (future[..., None] - quantiles) / scale[:, None, None]
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("worlds", help="folder written by simulate.py")
    p.add_argument("out", type=Path)
    p.add_argument("--base", default="mistralai/Timestral-5M", help="the pretrained model to start from")
    p.add_argument("--max-worlds", type=int)
    p.add_argument("--parent-share", type=float, default=0.3)
    p.add_argument("--context-length", type=int, default=F.CONTEXT)
    p.add_argument("--min-context", type=int, default=26)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    dev = device()
    model = load_model(args.base, device=dev)
    cases, companion, is_parent = load_worlds(args.worlds, args.max_worlds)
    sampler = Sampler(cases, companion, is_parent, args.context_length, args.min_context, args.parent_share, args.seed)
    levels = torch.as_tensor(F.levels(model), dtype=torch.float32, device=dev)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    print(f"{len(cases)} training series; {sum(x.numel() for x in model.parameters()) / 1e6:.1f}M parameters on {dev}",
          flush=True)

    log_path = args.out / "log.jsonl"
    log_path.write_text("")
    losses, start = [], time.time()
    model.train()
    for step in range(1, args.steps + 1):
        context, known, future, other = (torch.as_tensor(x, device=dev) for x in sampler.batch(args.batch_size))
        loss = pinball_loss(F._predict(model, context, known, other, F.HORIZON), future, context, levels)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        losses.append(loss.item())
        if step % args.log_every == 0 or step == args.steps:
            entry = {"step": step, "train_loss": float(np.mean(losses)), "minutes": (time.time() - start) / 60}
            with log_path.open("a") as log:
                log.write(json.dumps(entry) + "\n")
            print(json.dumps(entry), flush=True)
            losses = []

    shutil.copy(hf_hub_download(args.base, "config.json"), args.out / "config.json")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, args.out / "model.safetensors")
    (args.out / "training.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
