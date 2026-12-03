"""Learn a causal meet-attempt sequence and a smooth, decreasing load curve."""

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from scipy.special import expit
from torch import Tensor, nn
from torch.nn import functional as F

from attempt_lab.config import LIFTS
from attempt_lab.models.monotonic import ALL_MONOTONE_CONSTRAINTS, SEX_VALUES, attempt_features

SLOTS = 3 * len(LIFTS)
TOKEN_FEATURES = 3
KNOTS = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
KNOT_WIDTH = 0.65
FORMAT_VERSION = 1
PREDICT_BATCH = 16_384


def slot_index() -> pl.Expr:
    lift = pl.col("lift").cast(pl.Enum(LIFTS)).to_physical().cast(pl.Int64)
    return 3 * lift + pl.col("attempt_num") - 1


@dataclass(frozen=True)
class MeetSequences:
    meet_ids: np.ndarray
    tokens: Tensor

    @classmethod
    def from_attempts(cls, attempts_with_priors: pl.LazyFrame) -> "MeetSequences":
        weight = pl.col("weight_kg")
        valid = (
            pl.col("is_taken") & weight.is_finite() & (weight > 0) & pl.col("made").is_in([0, 1])
        ).fill_null(False)
        z = (weight - pl.col("strength_mean_kg")) / pl.col("strength_sd_kg")
        slot = slot_index().alias("slot")
        table = (
            attempts_with_priors.select(
                "meet_entry_id",
                slot,
                valid.cast(pl.Float32).alias("observed"),
                pl.when(valid).then(pl.col("made")).otherwise(0).cast(pl.Float32).alias("made"),
                pl.when(valid & z.is_finite())
                .then(z.clip(-8, 8) / 4)
                .otherwise(0)
                .cast(pl.Float32)
                .alias("relative_load"),
            )
            .sort("meet_entry_id", "slot")
            .collect()
        )
        ids = table["meet_entry_id"].to_numpy().reshape(-1, SLOTS)
        slots = table["slot"].to_numpy().reshape(-1, SLOTS)
        if not np.all(ids == ids[:, :1]) or not np.all(slots == np.arange(SLOTS)):
            raise ValueError("Expected nine distinct, ordered slots for every meet entry")
        tokens = table.select("observed", "made", "relative_load").to_numpy(order="c")
        return cls(ids[:, 0].copy(), torch.from_numpy(tokens.reshape(-1, SLOTS, TOKEN_FEATURES)))

    def for_ids(self, ids: np.ndarray) -> Tensor:
        indices = np.searchsorted(self.meet_ids, ids)
        if np.any(indices == self.meet_ids.size) or not np.array_equal(self.meet_ids[indices], ids):
            raise ValueError("Missing attempt sequence for a meet entry")
        return self.tokens[indices]


class MonotonicSequenceNet(nn.Module):
    """Use a GRU for prior attempts and reserve the proposed load for the curve."""

    def __init__(self, context_size: int, federation_count: int, hidden: int) -> None:
        super().__init__()
        self.position = nn.Embedding(SLOTS, 4)
        self.federation = nn.Embedding(federation_count + 1, 6)
        self.sex = nn.Embedding(len(SEX_VALUES) + 1, 3)
        self.history = nn.GRU(TOKEN_FEATURES + 4, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(context_size + hidden + 4 + 6 + 3, 2 * hidden),
            nn.SiLU(),
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 + len(KNOTS)),
        )
        self.register_buffer("slots", torch.arange(SLOTS), persistent=False)
        self.register_buffer("knots", torch.tensor(KNOTS), persistent=False)
        with torch.no_grad():
            self.head[-1].bias[1:] = -1.5

    def prior_states(self, tokens: Tensor) -> Tensor:
        position = self.position(self.slots).expand(tokens.shape[0], -1, -1)
        # Eight updates suffice for nine decisions. A slot cannot read its own token.
        history, _ = self.history(torch.cat([tokens[:, :-1], position[:, :-1]], dim=-1))
        return F.pad(history, (0, 0, 1, 0))

    def curve_parameters(
        self, history: Tensor, context: Tensor, slot: Tensor, categories: Tensor
    ) -> Tensor:
        return self.head(
            torch.cat(
                [
                    history,
                    context,
                    self.position(slot),
                    self.federation(categories[..., 0]),
                    self.sex(categories[..., 1]),
                ],
                dim=-1,
            )
        )

    def logit(self, curve: Tensor, load_z: Tensor) -> Tensor:
        z = load_z.unsqueeze(-1)
        parts = torch.sigmoid((z - self.knots) / KNOT_WIDTH)
        centered = parts - torch.sigmoid(-self.knots / KNOT_WIDTH)
        basis = torch.cat([z, centered], dim=-1)
        return curve[..., 0] - (F.softplus(curve[..., 1:]) * basis).sum(dim=-1)

    def forward(
        self, tokens: Tensor, context: Tensor, load_z: Tensor, categories: Tensor
    ) -> Tensor:
        slots = self.slots.expand_as(load_z)
        curve = self.curve_parameters(self.prior_states(tokens), context, slots, categories)
        return self.logit(curve, load_z)


def _feature_arrays(frame: pl.DataFrame, features: tuple[str, ...], vocab: tuple[str, ...]):
    selected = attempt_features(frame, (*features, "load_z", "federation_code", "sex_code"), vocab)
    return (
        selected.select(pl.col(features).cast(pl.Float32)).to_numpy(order="c"),
        selected["load_z"].to_numpy().astype(np.float32),
        selected.select("federation_code", pl.col("sex_code").cast(pl.Int64).fill_null(3)).to_numpy(
            order="c"
        ),
    )


def _fit_normalization(context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(context)
    count = np.maximum(valid.sum(axis=0), 1)
    filled = np.where(valid, context, 0)
    location = filled.sum(axis=0, dtype=np.float64) / count
    squared_error = np.where(valid, (filled - location) ** 2, 0).sum(axis=0)
    scale = np.sqrt(squared_error / count)
    return location.astype(np.float32), np.where(scale > 1e-6, scale, 1).astype(np.float32)


def _normalize(context: np.ndarray, location: np.ndarray, scale: np.ndarray) -> np.ndarray:
    normalized = np.clip((context - location) / scale, -6, 6)
    return np.where(np.isfinite(context), normalized, -9)


@dataclass
class SequenceAttemptModel:
    net: MonotonicSequenceNet
    features: tuple[str, ...]
    federation_vocab: tuple[str, ...]
    location: np.ndarray
    scale: np.ndarray
    hidden: int
    calibration: tuple[float, float] = (0.0, 1.0)

    @torch.inference_mode()
    def predict_logit(self, frame: pl.DataFrame, sequences: MeetSequences) -> np.ndarray:
        context, load, categories = _feature_arrays(frame, self.features, self.federation_vocab)
        context = torch.from_numpy(_normalize(context, self.location, self.scale))
        load_z = torch.from_numpy(load)
        categories = torch.from_numpy(categories)
        slots = torch.from_numpy(frame.select(slot_index()).to_series().to_numpy().copy())
        meet_ids, indices = np.unique(frame["meet_entry_id"].to_numpy(), return_inverse=True)
        tokens = sequences.for_ids(meet_ids)
        device = next(self.net.parameters()).device
        histories = torch.cat(
            [self.net.prior_states(batch.to(device)).cpu() for batch in tokens.split(PREDICT_BATCH)]
        )
        logits = np.empty(frame.height, dtype=np.float64)
        for start in range(0, frame.height, PREDICT_BATCH):
            batch = slice(start, start + PREDICT_BATCH)
            slot = slots[batch]
            curve = self.net.curve_parameters(
                histories[indices[batch], slot].to(device),
                context[batch].to(device),
                slot.to(device),
                categories[batch].to(device),
            )
            logits[batch] = self.net.logit(curve, load_z[batch].to(device)).cpu().numpy()
        return logits

    def predict(self, frame: pl.DataFrame, sequences: MeetSequences) -> np.ndarray:
        intercept, slope = self.calibration
        return expit(intercept + slope * self.predict_logit(frame, sequences))

    def to_dict(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "features": list(self.features),
            "federation_vocab": list(self.federation_vocab),
            "location": self.location.tolist(),
            "scale": self.scale.tolist(),
            "hidden": self.hidden,
            "calibration": list(self.calibration),
            "state": {name: value.tolist() for name, value in self.net.state_dict().items()},
        }

    @classmethod
    def from_dict(cls, saved: dict) -> "SequenceAttemptModel":
        if saved["format_version"] != FORMAT_VERSION:
            raise ValueError("Unsupported sequence model format")
        features, vocab = tuple(saved["features"]), tuple(saved["federation_vocab"])
        hidden = saved["hidden"]
        net = MonotonicSequenceNet(len(features), len(vocab), hidden)
        net.load_state_dict({name: torch.tensor(value) for name, value in saved["state"].items()})
        return cls(
            net.eval(),
            features,
            vocab,
            np.array(saved["location"], dtype=np.float32),
            np.array(saved["scale"], dtype=np.float32),
            hidden,
            tuple(saved["calibration"]),
        )


def fit_sequence_model(
    frame: pl.DataFrame,
    sequences: MeetSequences,
    *,
    features: tuple[str, ...],
    federation_vocab: tuple[str, ...],
    epochs: int,
    hidden: int,
    batch_meets: int,
    seed: int,
    device: str = "cpu",
) -> tuple[SequenceAttemptModel, list[float]]:
    if any(ALL_MONOTONE_CONSTRAINTS.get(name) == -1 for name in features):
        raise ValueError("The sequence encoder requires context independent of the proposed load")
    raw_context, load, categories = _feature_arrays(frame, features, federation_vocab)
    location, scale = _fit_normalization(raw_context)
    meet_ids, indices = np.unique(frame["meet_entry_id"].to_numpy(), return_inverse=True)
    slots = frame.select(slot_index()).to_series().to_numpy()
    shape = (len(meet_ids), SLOTS)
    context = np.zeros((*shape, len(features)), dtype=np.float32)
    context[indices, slots] = _normalize(raw_context, location, scale)
    del raw_context
    load_z = np.zeros(shape, dtype=np.float32)
    load_z[indices, slots] = load
    category_grid = np.zeros((*shape, 2), dtype=np.int64)
    category_grid[indices, slots] = categories
    target = np.full(shape, -1, dtype=np.float32)
    target[indices, slots] = frame["made"].to_numpy()
    packed = tuple(torch.from_numpy(value) for value in (context, load_z, category_grid, target))
    tokens = sequences.for_ids(meet_ids)

    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    net = MonotonicSequenceNet(len(features), len(federation_vocab), hidden).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    losses = []
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(meet_ids), generator=shuffle).split(batch_meets):
            x, z, group, made = (value[batch].to(device) for value in packed)
            valid = made >= 0
            optimizer.zero_grad(set_to_none=True)
            logit = net(tokens[batch].to(device), x, z, group)
            summed = (
                F.binary_cross_entropy_with_logits(logit, made.clamp_min(0), reduction="none")
                * valid
            ).sum()
            (summed / valid.sum()).backward()
            optimizer.step()
            total += summed.detach()
        losses.append(total.item() / frame.height)
        print(f"  epoch {epoch + 1}/{epochs}: training log loss {losses[-1]:.6f}", flush=True)
    return SequenceAttemptModel(
        net.eval(), features, federation_vocab, location, scale, hidden
    ), losses
