"""
Utility script to visualize MegaPose training logs.

It expects a log file where each line is a JSON dict, as produced by
`train_megapose.py` via `write_logs` (e.g. the `log.txt` files in
`local_data/experiments/<run_id>/`).

Example usage:

    python -m megapose.scripts.plot_training_logs \\
        --log_path local_data/experiments/refiner-space-dataset--331268/log.txt

This will create a `plots/` subdirectory next to the log file with several
PNG charts showing the evolution of training / validation losses.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

import matplotlib.pyplot as plt


def _load_log_lines(log_path: str) -> List[Dict]:
    """Load newline-separated JSON logs into a list of dicts."""
    records: List[Dict] = []
    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # Skip malformed lines instead of failing hard
                continue
            records.append(rec)
    return records


def _get_series(
    records: List[Dict], key: str, x_key: str = "epoch"
) -> Optional[Dict[str, List[float]]]:
    """Extract a metric series and corresponding x-axis values.

    Returns None if the metric does not appear in any record.
    """
    xs: List[float] = []
    ys: List[Optional[float]] = []

    # Track whether this metric key appears at all, even if values are always null/None.
    # This makes the function robust to logs where validation metrics are present
    # but logged as null (e.g. due to NaNs filtered by ignore_nan=True), while still
    # allowing training metrics to be plotted.
    has_any_key = False
    for rec in records:
        x = rec.get(x_key)
        if x is None:
            # Fallback to iteration count if epoch is missing
            x = rec.get("n_iterations")
        if x is None:
            continue

        if key in rec:
            has_any_key = True
        xs.append(x)
        val = rec.get(key)
        ys.append(val)

    if not has_any_key or not xs:
        return None

    return {"x": xs, "y": ys}


def _plot_series(
    x: List[float],
    ys: Dict[str, List[Optional[float]]],
    title: str,
    ylabel: str,
    out_path: str,
) -> None:
    """Plot multiple named series against a shared x-axis."""
    if not ys:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    for name, series in sorted(ys.items()):
        # Filter out None values to avoid breaks
        x_filt = [xi for xi, yi in zip(x, series) if yi is not None]
        y_filt = [yi for yi in series if yi is not None]
        if not x_filt:
            continue
        ax.plot(x_filt, y_filt, label=name)

    if not ax.lines:
        plt.close(fig)
        return

    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_plots(log_path: str, output_dir: Optional[str] = None) -> None:
    records = _load_log_lines(log_path)
    if not records:
        raise RuntimeError(f"No valid JSON records found in {log_path}")

    if output_dir is None:
        # Default: create a `plots/` folder next to the log file
        base_dir = os.path.dirname(os.path.abspath(log_path))
        output_dir = os.path.join(base_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    # Shared x-axis: epochs (or iterations as fallback)
    x_key = "epoch" if any("epoch" in r for r in records) else "n_iterations"

    # --- 1) Global train / val TCO loss (refiner) ---
    train_TCO = _get_series(records, "train_loss_TCO", x_key)
    val_TCO = _get_series(records, "val_loss_TCO", x_key)
    y_dict: Dict[str, List[Optional[float]]] = {}
    if train_TCO is not None:
        y_dict["train_loss_TCO"] = train_TCO["y"]
        x_vals = train_TCO["x"]
    elif val_TCO is not None:
        x_vals = val_TCO["x"]
    else:
        x_vals = []

    if val_TCO is not None:
        # Make sure x-axis matches length; if not, we still plot with its own x inside _plot_series
        y_dict["val_loss_TCO"] = val_TCO["y"]

    if x_vals and y_dict:
        _plot_series(
            x_vals,
            y_dict,
            title="Pose loss (TCO) over training",
            ylabel="loss_TCO",
            out_path=os.path.join(output_dir, "loss_TCO_train_val.png"),
        )

    # --- 1b) Global train / val total loss (generic: works for coarse & refiner) ---
    train_total = _get_series(records, "train_loss_total", x_key)
    val_total = _get_series(records, "val_loss_total", x_key)
    y_dict_total: Dict[str, List[Optional[float]]] = {}
    x_vals_total: List[float] = []
    if train_total is not None:
        y_dict_total["train_loss_total"] = train_total["y"]
        x_vals_total = train_total["x"]
    elif val_total is not None:
        x_vals_total = val_total["x"]

    if val_total is not None:
        y_dict_total["val_loss_total"] = val_total["y"]

    if x_vals_total and y_dict_total:
        _plot_series(
            x_vals_total,
            y_dict_total,
            title="Total loss over training",
            ylabel="loss_total",
            out_path=os.path.join(output_dir, "loss_total_train_val.png"),
        )


    # --- 2) Per-iteration TCO losses (train) ---
    # Discover available iteration keys automatically
    all_keys = set()
    for rec in records:
        all_keys.update(rec.keys())

    train_iter_keys = sorted(
        k
        for k in all_keys
        if k.startswith("train_loss_TCO-iter=") and "-loss_" not in k
    )
    val_iter_keys = sorted(
        k
        for k in all_keys
        if k.startswith("val_loss_TCO-iter=") and "-loss_" not in k
    )

    if train_iter_keys:
        ys_iter: Dict[str, List[Optional[float]]] = {}
        x_vals_iter: Optional[List[float]] = None
        for k in train_iter_keys:
            series = _get_series(records, k, x_key)
            if series is None:
                continue
            ys_iter[k] = series["y"]
            if x_vals_iter is None:
                x_vals_iter = series["x"]
        if x_vals_iter is not None and ys_iter:
            _plot_series(
                x_vals_iter,
                ys_iter,
                title="Train loss per refinement iteration",
                ylabel="train_loss_TCO-iter",
                out_path=os.path.join(output_dir, "train_loss_TCO_per_iter.png"),
            )

    if val_iter_keys:
        ys_iter_val: Dict[str, List[Optional[float]]] = {}
        x_vals_iter_val: Optional[List[float]] = None
        for k in val_iter_keys:
            series = _get_series(records, k, x_key)
            if series is None:
                continue
            ys_iter_val[k] = series["y"]
            if x_vals_iter_val is None:
                x_vals_iter_val = series["x"]
        if x_vals_iter_val is not None and ys_iter_val:
            _plot_series(
                x_vals_iter_val,
                ys_iter_val,
                title="Validation loss per refinement iteration",
                ylabel="val_loss_TCO-iter",
                out_path=os.path.join(output_dir, "val_loss_TCO_per_iter.png"),
            )

    # --- 3) Disentangled components for iteration 1 (orn, xy, z) ---
    def _component_plot(prefix: str, tag: str, filename: str) -> None:
        ys_comp: Dict[str, List[Optional[float]]] = {}
        x_vals_comp: Optional[List[float]] = None

        for comp in ("loss_orn", "loss_xy", "loss_z"):
            key = f"{prefix}-iter=1-{comp}"
            series = _get_series(records, key, x_key)
            if series is None:
                continue
            ys_comp[comp] = series["y"]
            if x_vals_comp is None:
                x_vals_comp = series["x"]

        if x_vals_comp is not None and ys_comp:
            _plot_series(
                x_vals_comp,
                ys_comp,
                title=f"{tag} pose components (iteration 1)",
                ylabel="ADD-L1 loss",
                out_path=os.path.join(output_dir, filename),
            )

    _component_plot("train_loss_TCO", "Train", "train_loss_components_iter1.png")
    _component_plot("val_loss_TCO", "Val", "val_loss_components_iter1.png")

    # --- 4) Gradient norm over training ---
    grad_series = _get_series(records, "grad_norm", x_key)
    if grad_series is None:
        grad_series = _get_series(records, "train_grad_norm", x_key)
    if grad_series is not None:
        _plot_series(
            grad_series["x"],
            {"grad_norm": grad_series["y"]},
            title="Gradient norm over training",
            ylabel="grad_norm (L2)",
            out_path=os.path.join(output_dir, "grad_norm.png"),
        )


def main() -> None:

    log_path = "local_data/experiments/coarse-space-dataset--539423/log.txt"
    output_dir = "local_data/experiments/coarse-space-dataset--539423/plots"

    make_plots(log_path, output_dir)


if __name__ == "__main__":
    main()


