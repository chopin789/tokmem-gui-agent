#!/usr/bin/env python3
"""Neural setwise verifier pilot for the VERA candidate bank."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VERASetVerifier(nn.Module):
    def __init__(
        self,
        context_dimension: int,
        candidate_dimension: int,
        hidden_dimension: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.context_projection = nn.Sequential(
            nn.Linear(context_dimension, hidden_dimension),
            nn.GELU(),
            nn.LayerNorm(hidden_dimension),
        )
        self.candidate_projection = nn.Sequential(
            nn.Linear(candidate_dimension, hidden_dimension),
            nn.GELU(),
            nn.LayerNorm(hidden_dimension),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dimension,
            nhead=num_heads,
            dim_feedforward=hidden_dimension * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.candidate_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.scorer = nn.Sequential(
            nn.LayerNorm(hidden_dimension),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, 1),
        )

    def forward(self, context: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        state = self.context_projection(context)[:, None, :]
        candidate = self.candidate_projection(candidates)
        encoded = self.candidate_encoder(candidate + state)
        return self.scorer(encoded).squeeze(-1)


def normalize(
    context: torch.Tensor,
    candidates: torch.Tensor,
    train_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    context_mean = context[train_indices].mean(dim=0)
    context_std = context[train_indices].std(dim=0, unbiased=False).clamp_min(1e-4)
    train_candidates = candidates[train_indices].flatten(0, 1)
    candidate_mean = train_candidates.mean(dim=0)
    candidate_std = train_candidates.std(dim=0, unbiased=False).clamp_min(1e-4)
    return (
        (context - context_mean) / context_std,
        (candidates - candidate_mean) / candidate_std,
        {
            "context_constant_dimensions": int((context_std <= 1e-4).sum()),
            "candidate_constant_dimensions": int((candidate_std <= 1e-4).sum()),
        },
    )


def verification_loss(logits: torch.Tensor, outcomes: torch.Tensor, pos_weight: float) -> dict:
    binary = F.binary_cross_entropy_with_logits(
        logits,
        outcomes,
        pos_weight=torch.tensor(pos_weight, device=logits.device),
    )
    successful = outcomes.sum(dim=1, keepdim=True)
    soft_targets = outcomes / successful.clamp_min(1.0)
    no_success = successful.squeeze(1) == 0
    soft_targets[no_success] = 0.0
    soft_targets[no_success, 1] = 1.0
    listwise = -(soft_targets * logits.log_softmax(dim=1)).sum(dim=1).mean()

    delta = outcomes - outcomes[:, 1:2]
    differential = delta != 0
    differences = logits - logits[:, 1:2]
    if differential.any():
        pairwise = F.binary_cross_entropy_with_logits(
            differences[differential], (delta[differential] > 0).float()
        )
    else:
        pairwise = logits.sum() * 0.0
    total = binary + 0.5 * listwise + 0.5 * pairwise
    return {"total": total, "binary": binary, "listwise": listwise, "pairwise": pairwise}


def select_with_margin(logits: torch.Tensor, margin: float) -> torch.Tensor:
    alternatives = logits.clone()
    alternatives[:, 1] = -torch.inf
    selected = alternatives.argmax(dim=1)
    best = alternatives.gather(1, selected[:, None]).squeeze(1)
    choose = (best - logits[:, 1]) >= margin
    return torch.where(choose, selected, torch.ones_like(selected))


def tune_margin(logits: torch.Tensor, outcomes: torch.Tensor) -> tuple[float, dict]:
    best = None
    for margin in (-1.0, -0.5, -0.2, 0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
        selected = select_with_margin(logits, margin)
        realized = outcomes[torch.arange(len(outcomes)), selected]
        switches = int((selected != 1).sum())
        candidate = (float(realized.mean()), -switches, margin)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], {"success_rate": best[0], "switches": -best[1]}


def summarize(selected: torch.Tensor, outcomes: torch.Tensor, names: list[str]) -> dict:
    rows = torch.arange(len(outcomes))
    realized = outcomes[rows, selected]
    delta = realized - outcomes[:, 1]
    return {
        "states": len(outcomes),
        "success_count": int(realized.sum()),
        "success_rate": float(realized.mean()),
        "delta_successes_vs_P": int(delta.sum()),
        "delta_pp_vs_P": float(delta.mean() * 100),
        "selection_counts": {
            name: int((selected == index).sum()) for index, name in enumerate(names)
        },
        "beneficial_switches": int(((selected != 1) & (delta > 0)).sum()),
        "harmful_switches": int(((selected != 1) & (delta < 0)).sum()),
        "net_atomic_vs_P": int(delta[selected < 3].sum()),
        "net_joint_vs_P": int(delta[selected >= 3].sum()),
    }


@torch.no_grad()
def infer(
    model: nn.Module,
    context: torch.Tensor,
    candidates: torch.Tensor,
    indices: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    rows = []
    for start in range(0, len(indices), batch_size):
        batch = indices[start : start + batch_size]
        rows.append(model(context[batch], candidates[batch]).float().cpu())
    return torch.cat(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden-dimension", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    artifact = torch.load(args.bank, map_location="cpu", weights_only=False)
    context_cpu = artifact["state_context"].float()
    candidates_cpu = artifact["candidate_features"].float()
    outcomes_cpu = artifact["outcomes"].float()
    folds = artifact["folds"].long()
    names = list(artifact["candidate_names"])
    oof_pairs = []
    fold_reports = []

    for test_fold in range(int(folds.max()) + 1):
        fold_seed = args.seed + test_fold
        random.seed(fold_seed)
        np.random.seed(fold_seed)
        torch.manual_seed(fold_seed)
        calibration_fold = (test_fold + 1) % (int(folds.max()) + 1)
        train = torch.nonzero(
            (folds != test_fold) & (folds != calibration_fold), as_tuple=False
        ).flatten()
        calibration = torch.nonzero(folds == calibration_fold, as_tuple=False).flatten()
        test = torch.nonzero(folds == test_fold, as_tuple=False).flatten()
        context, candidates, normalization_report = normalize(
            context_cpu, candidates_cpu, train
        )
        context = context.to(args.device)
        candidates = candidates.to(args.device)
        outcomes = outcomes_cpu.to(args.device)
        model = VERASetVerifier(
            context.shape[-1],
            candidates.shape[-1],
            args.hidden_dimension,
            args.num_heads,
            args.num_layers,
            args.dropout,
        ).to(args.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        train_positive = float(outcomes_cpu[train].sum())
        train_total = outcomes_cpu[train].numel()
        pos_weight = (train_total - train_positive) / max(train_positive, 1.0)
        best_key = None
        best_state = None
        best_epoch = 0
        best_margin = 0.0
        epochs_without_improvement = 0
        generator = torch.Generator().manual_seed(fold_seed)

        for epoch in range(args.epochs):
            model.train()
            permutation = train[torch.randperm(len(train), generator=generator)]
            for start in range(0, len(permutation), args.batch_size):
                batch = permutation[start : start + args.batch_size].to(args.device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(context[batch], candidates[batch])
                losses = verification_loss(logits, outcomes[batch], pos_weight)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            calibration_logits = infer(
                model, context, candidates, calibration.to(args.device), args.batch_size
            )
            margin, margin_report = tune_margin(
                calibration_logits, outcomes_cpu[calibration]
            )
            key = (margin_report["success_rate"], -margin_report["switches"], -epoch)
            if best_key is None or key > best_key:
                best_key = key
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                best_margin = margin
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

        assert best_state is not None
        model.load_state_dict(best_state)
        test_logits = infer(
            model, context, candidates, test.to(args.device), args.batch_size
        )
        selected = select_with_margin(test_logits, best_margin)
        oof_pairs.extend(zip(test.tolist(), selected.tolist()))
        fold_reports.append(
            {
                "test_fold": test_fold,
                "calibration_fold": calibration_fold,
                "best_epoch": best_epoch,
                "epochs_run": epoch + 1,
                "margin": best_margin,
                "calibration_success_rate": best_key[0],
                "normalization": normalization_report,
                "test": summarize(selected, outcomes_cpu[test], names),
            }
        )
        print(json.dumps({"finished_fold": test_fold, "best_epoch": best_epoch}), flush=True)
        del model, optimizer, context, candidates, outcomes
        torch.cuda.empty_cache()

    oof_pairs.sort()
    indices = np.asarray([index for index, _ in oof_pairs])
    if not np.array_equal(indices, np.arange(len(outcomes_cpu))):
        raise ValueError("incomplete OOF coverage")
    selected = torch.tensor([candidate for _, candidate in oof_pairs])
    report = {
        "schema_version": "vera-set-verifier-pilot-v1",
        "seed": args.seed,
        "model": {
            "hidden_dimension": args.hidden_dimension,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
        },
        "fixed_P": summarize(
            torch.ones(len(outcomes_cpu), dtype=torch.long), outcomes_cpu, names
        ),
        "bank_oracle": {
            "success_count": int(outcomes_cpu.max(dim=1).values.sum()),
            "success_rate": float(outcomes_cpu.max(dim=1).values.mean()),
        },
        "oof": summarize(selected, outcomes_cpu, names),
        "folds": fold_reports,
        "selections": selected.tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"folds", "selections"}}, indent=2))


if __name__ == "__main__":
    main()
