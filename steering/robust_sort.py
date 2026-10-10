"""
robust_intensity.py

Fixes non-monotonic edit-intensity ordering caused by DreamSim's non-monotonic
behaviour vs. steering strength (see ElasticBandRunner / elastic_band_search).

Plotting is now built directly into the sorting/cleaning functions:
pass `plot=True` (and optionally `save_dir`) to `sort_strengths_by_intensity`
or `build_robust_slider` to get diagnostic figures for free.

Now includes:
- DreamSim scoring
- Per-metric individual sorting and plotting
- Cross-metric disagreement detection and visualization
- Full JSON export of all sorted orderings
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression

try:
    import lpips
except ImportError as e:
    raise ImportError("pip install lpips") from e

try:
    import open_clip
except ImportError as e:
    raise ImportError("pip install open_clip_torch") from e

try:
    import dreamsim
    from dreamsim import dreamsim as load_dreamsim
    _HAS_DREAMSIM = True
except ImportError:
    _HAS_DREAMSIM = False

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Patch
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

METRIC_NAMES = ["clip_dist", "lpips_dist", "directional_sim", "dreamsim_dist"]
METRIC_LABELS = {
    "clip_dist": "CLIP Distance",
    "lpips_dist": "LPIPS Distance",
    "directional_sim": "Directional Similarity",
    "dreamsim_dist": "DreamSim Distance",
    "composite": "Composite Rank",
}
METRIC_COLORS = {
    "clip_dist": "tab:blue",
    "lpips_dist": "tab:green",
    "directional_sim": "tab:purple",
    "dreamsim_dist": "tab:orange",
    "composite": "black",
}
# Higher value = stronger edit for distance metrics; directional_sim needs inversion
METRIC_HIGHER_IS_MORE_INTENSE = {
    "clip_dist": True,
    "lpips_dist": True,
    "directional_sim": False,   # higher sim means more aligned → we invert
    "dreamsim_dist": True,
    "composite": True,
}


def canonical_strength(value: float) -> float:
    """Round a strength value to 1 decimal place for stable cache keys."""
    return float(f"{value:.1f}")


ImageLoader = Callable[[Path, str, torch.Tensor, float], Image.Image]


# ---------------------------------------------------------------------------
# Composite, direction-aware intensity scorer (now with DreamSim)
# ---------------------------------------------------------------------------


class IntensityScorer:
    """Composite perceptual-intensity metric.

    Combines:
      - CLIP image-embedding cosine distance to the reference
      - CLIP directional similarity to the intended edit direction
      - LPIPS distance
      - DreamSim distance (if available)
    """

    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        clip_model_name: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        lpips_net: str = "alex",
        use_dreamsim: bool = True,
    ):
        self.device = device
        self.use_dreamsim = use_dreamsim and _HAS_DREAMSIM

        # ---- CLIP ----
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            clip_model_name, pretrained=clip_pretrained
        )
        self.clip_model = self.clip_model.to(device).eval()
        self.clip_tokenizer = open_clip.get_tokenizer(clip_model_name)

        # ---- LPIPS ----
        self.lpips_fn = lpips.LPIPS(net=lpips_net).to(device).eval()

        # ---- DreamSim ----
        self.dreamsim_model = None
        self.dreamsim_preprocess = None
        if self.use_dreamsim:
            try:
                self.dreamsim_model, self.dreamsim_preprocess = load_dreamsim(
                    pretrained=True, device=device
                )
                self.dreamsim_model.eval()
                print("[IntensityScorer] DreamSim loaded successfully.")
            except Exception as exc:
                print(f"[IntensityScorer] DreamSim failed to load ({exc}); skipping.")
                self.use_dreamsim = False

    # ------------------------------------------------------------------
    # CLIP helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def clip_image_embed(self, pil_img: Image.Image) -> torch.Tensor:
        x = self.clip_preprocess(pil_img.convert("RGB")).unsqueeze(0).to(self.device)
        feat = self.clip_model.encode_image(x)
        return F.normalize(feat.float(), dim=-1)

    @torch.no_grad()
    def clip_text_embed(self, prompt: str) -> torch.Tensor:
        tokens = self.clip_tokenizer([prompt]).to(self.device)
        feat = self.clip_model.encode_text(tokens)
        return F.normalize(feat.float(), dim=-1)

    @torch.no_grad()
    def clip_text_direction(self, source_prompt: str, target_prompt: str) -> torch.Tensor:
        e_src = self.clip_text_embed(source_prompt)
        e_tgt = self.clip_text_embed(target_prompt)
        return F.normalize(e_tgt - e_src, dim=-1)

    # ------------------------------------------------------------------
    # LPIPS helpers
    # ------------------------------------------------------------------

    def _to_lpips_tensor(self, pil_img: Image.Image, size: int = 256) -> torch.Tensor:
        img = pil_img.convert("RGB").resize((size, size), Image.BICUBIC)
        arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def lpips_distance(self, img_a: Image.Image, img_b: Image.Image) -> float:
        ta = self._to_lpips_tensor(img_a)
        tb = self._to_lpips_tensor(img_b)
        return float(self.lpips_fn(ta, tb).item())

    # ------------------------------------------------------------------
    # DreamSim helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def dreamsim_distance(self, img_a: Image.Image, img_b: Image.Image) -> Optional[float]:
        """Return DreamSim perceptual distance, or None if unavailable."""
        if not self.use_dreamsim or self.dreamsim_model is None:
            return None
        try:
            ta = self.dreamsim_preprocess(img_a.convert("RGB")).to(self.device)
            tb = self.dreamsim_preprocess(img_b.convert("RGB")).to(self.device)
            dist = self.dreamsim_model(ta, tb)
            return float(dist.item())
        except Exception as exc:
            print(f"[dreamsim_distance] error: {exc}")
            return None

    # ------------------------------------------------------------------
    # Unified scoring
    # ------------------------------------------------------------------

    @torch.no_grad()
    def score_pair(
        self,
        ref_img: Image.Image,
        edited_img: Image.Image,
        src_img: Image.Image,
        text_direction: Optional[torch.Tensor] = None,
    ) -> dict:
        e_ref  = self.clip_image_embed(ref_img)
        e_edit = self.clip_image_embed(edited_img)
        e_src  = self.clip_image_embed(src_img)

        clip_cos_sim = F.cosine_similarity(e_ref, e_edit).item()
        clip_dist    = 1.0 - clip_cos_sim

        if text_direction is not None:
            img_direction  = F.normalize(e_edit - e_src, dim=-1)
            directional_sim = F.cosine_similarity(img_direction, text_direction).item()
        else:
            img_direction  = F.normalize(e_edit - e_src, dim=-1)
            ref_direction  = F.normalize(e_ref  - e_src, dim=-1)
            directional_sim = F.cosine_similarity(img_direction, ref_direction).item()

        lpips_dist    = self.lpips_distance(ref_img, edited_img)
        dreamsim_dist = self.dreamsim_distance(ref_img, edited_img)

        return {
            "clip_dist":       clip_dist,
            "directional_sim": directional_sim,
            "lpips_dist":      lpips_dist,
            "dreamsim_dist":   dreamsim_dist,   # None if DreamSim unavailable
        }


# ---------------------------------------------------------------------------
# Per-metric sorting helpers
# ---------------------------------------------------------------------------


def _intensity_array_for_metric(records: List[dict], metric: str) -> Optional[np.ndarray]:
    """
    Return a float array of per-record intensity values for a single metric.
    For directional_sim we invert so that higher = more intense edit.
    Returns None if the metric is unavailable (e.g. dreamsim_dist all None).
    """
    vals = [r.get(metric) for r in records]
    if any(v is None for v in vals):
        return None
    arr = np.array(vals, dtype=np.float64)
    if not METRIC_HIGHER_IS_MORE_INTENSE[metric]:
        arr = -arr          # invert so higher rank → stronger edit
    return arr


def sort_by_single_metric(
    records: List[dict],
    metric: str,
) -> Tuple[List[int], np.ndarray]:
    """
    Sort record indices by ascending intensity for `metric`.

    Returns
    -------
    sorted_indices : list[int]
        Indices into `records` ordered weakest → strongest.
    scores : np.ndarray
        The (possibly inverted) raw score for each record in original order.
    """
    arr = _intensity_array_for_metric(records, metric)
    if arr is None:
        return [], np.array([])
    order = np.argsort(arr).tolist()
    return order, arr


def all_metric_orderings(records: List[dict]) -> Dict[str, List[int]]:
    """
    Compute per-metric sorted orderings for every available metric.
    A metric is only included if ALL records have a non-None value for it.

    Returns a dict  metric_name -> list of record indices (weakest->strongest).
    """
    orderings: Dict[str, List[int]] = {}
    for metric in METRIC_NAMES:
        # Check availability before attempting sort
        vals = [r.get(metric) for r in records]
        if any(v is None for v in vals):
            print(
                f"[all_metric_orderings] Skipping '{metric}': "
                f"{sum(v is None for v in vals)}/{len(vals)} records have None."
            )
            continue

        order, arr = sort_by_single_metric(records, metric)
        # sort_by_single_metric returns empty list if arr is None
        if len(order) == len(records):
            orderings[metric] = order
        else:
            print(f"[all_metric_orderings] Skipping '{metric}': sort returned incomplete order.")

    return orderings


# ---------------------------------------------------------------------------
# Cross-metric disagreement detection
# ---------------------------------------------------------------------------


def detect_cross_metric_disagreements(
    orderings: Dict[str, List[int]],
    records: List[dict],
) -> Dict:
    """
    For every pair of available metrics compute:
      - Spearman rank correlation
      - Positions where the two orderings assign *different ranks*
        (i.e. disagreement indices) using a threshold of ±1 rank position.

    Returns a rich dict ready for JSON serialisation and plotting.
    """
    metrics = list(orderings.keys())
    n = len(records)
    # Build rank-per-index arrays   rank_matrix[metric][original_idx] = rank_position
    rank_matrix: Dict[str, np.ndarray] = {}
    for m, order in orderings.items():
        ranks = np.empty(n, dtype=int)
        for rank_pos, orig_idx in enumerate(order):
            ranks[orig_idx] = rank_pos
        rank_matrix[m] = ranks

    results: Dict = {
        "n_records": n,
        "metrics": metrics,
        "pairwise": {},
        "per_record": [],    # one entry per original record
    }

    # ---- Pairwise ----
    for i, ma in enumerate(metrics):
        for mb in metrics[i + 1:]:
            ra = rank_matrix[ma]
            rb = rank_matrix[mb]
            rho, pval = spearmanr(ra, rb)
            rank_diff = (ra - rb).tolist()
            # disagreement = absolute rank difference > 1
            disagree_indices = [idx for idx, d in enumerate(rank_diff) if abs(d) > 1]
            key = f"{ma}_vs_{mb}"
            results["pairwise"][key] = {
                "spearman_rho": float(rho),
                "p_value":      float(pval),
                "rank_diff":    rank_diff,
                "disagreement_indices": disagree_indices,
                "disagreement_strengths": [
                    records[idx]["strength"] for idx in disagree_indices
                ],
            }

    # ---- Per-record summary ----
    for idx in range(n):
        ranks_for_record = {m: int(rank_matrix[m][idx]) for m in metrics}
        rank_vals = list(ranks_for_record.values())
        spread = int(max(rank_vals) - min(rank_vals))
        results["per_record"].append({
            "original_index": idx,
            "strength":       records[idx]["strength"],
            "ranks":          ranks_for_record,
            "rank_spread":    spread,
            "high_disagreement": spread > 1,
        })

    return results


# ---------------------------------------------------------------------------
# Internal plotting helpers
# ---------------------------------------------------------------------------


def _require_mpl():
    if not _HAS_MPL:
        raise ImportError("matplotlib required; pip install matplotlib")


def _normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 1e-8 else np.zeros_like(x)


# ---------------------------------------------------------------------------
# Plot 1 – per-metric score vs raw α  (one subplot per metric)
# ---------------------------------------------------------------------------


def plot_per_metric_score_vs_strength(
    records: List[dict],
    orderings: Dict[str, List[int]],
    disagreement_info: Dict,
    concept_name: str,
    save_dir: Optional[Path] = None,
):
    """
    One subplot per available metric.

    •  Raw (normalised) score plotted in metric colour vs steering-strength α.
    •  Points that are flagged as high-disagreement (rank_spread > 1) across
       ANY other metric are circled in red.
    •  The ordering produced by that metric is shown in the x-axis ticks.
    """
    _require_mpl()
    metrics = list(orderings.keys())
    n_metrics = len(metrics)
    if n_metrics == 0:
        return None

    high_disagree_idx = {
        r["original_index"]
        for r in disagreement_info["per_record"]
        if r["high_disagreement"]
    }

    strengths_orig = np.array([r["strength"] for r in records])
    sort_by_strength = np.argsort(strengths_orig)
    strengths_sorted = strengths_orig[sort_by_strength]

    fig, axes = plt.subplots(
        n_metrics, 1,
        figsize=(10, 4.5 * n_metrics),
        sharex=False,
    )
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        color = METRIC_COLORS.get(metric, "tab:gray")
        label = METRIC_LABELS.get(metric, metric)

        arr, _ = sort_by_single_metric(records, metric)
        # raw values in original order, then reorder by strength for plotting
        raw_vals = _intensity_array_for_metric(records, metric)
        raw_sorted = raw_vals[sort_by_strength]
        norm_sorted = _normalize01(raw_sorted)

        ax.plot(
            strengths_sorted, norm_sorted,
            "o-", color=color, lw=2, label=f"{label} (norm.)"
        )

        # Mark high-disagreement points
        disagree_in_strength_order = [
            (strengths_orig[i], norm_sorted[np.where(sort_by_strength == i)[0][0]])
            for i in high_disagree_idx
            if i < len(records)
        ]
        if disagree_in_strength_order:
            xs, ys = zip(*disagree_in_strength_order)
            ax.scatter(xs, ys, s=160, facecolors="none", edgecolors="red",
                       linewidths=2, zorder=6, label="Cross-metric disagreement")

        # Annotate the rank order produced by this metric
        metric_order = orderings[metric]   # list of orig-indices weakest→strongest
        for rank_pos, orig_idx in enumerate(metric_order):
            s = records[orig_idx]["strength"]
            # find y in norm_sorted
            plot_pos = np.where(sort_by_strength == orig_idx)[0]
            if len(plot_pos) == 0:
                continue
            y = norm_sorted[plot_pos[0]]
            ax.annotate(
                f"#{rank_pos + 1}",
                xy=(s, y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=color,
            )

        ax.set_title(f"{label} vs Steering Strength α — {concept_name}", fontsize=11)
        ax.set_xlabel("Steering Strength (α)")
        ax.set_ylabel(f"Normalised {label}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Per-Metric Score vs Steering Strength\n{concept_name}",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(save_dir) / f"{concept_name}_per_metric_score_vs_strength.png",
            dpi=150, bbox_inches="tight",
        )
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# Plot 2 – rank position per record, coloured by metric
# ---------------------------------------------------------------------------


def plot_rank_positions(
    records: List[dict],
    orderings: Dict[str, List[int]],
    disagreement_info: Dict,
    concept_name: str,
    save_dir: Optional[Path] = None,
):
    """
    One row per strength value (original record), one column per metric.
    Cell colour encodes rank position (0 = weakest, N-1 = strongest).
    Cells belonging to high-disagreement records are outlined in red.
    """
    _require_mpl()
    metrics = list(orderings.keys())
    n = len(records)
    if n == 0 or not metrics:
        return None

    # Build rank matrix  [n_records × n_metrics]
    rank_matrix = np.zeros((n, len(metrics)), dtype=int)
    for col, m in enumerate(metrics):
        for rank_pos, orig_idx in enumerate(orderings[m]):
            rank_matrix[orig_idx, col] = rank_pos

    strengths = [r["strength"] for r in records]
    sort_by_s  = np.argsort(strengths)
    row_labels = [f"α={strengths[i]:+.2f}" for i in sort_by_s]
    display_matrix = rank_matrix[sort_by_s, :]

    high_disagree_orig = {
        r["original_index"] for r in disagreement_info["per_record"] if r["high_disagreement"]
    }
    high_disagree_display_rows = set()
    for display_row, orig_idx in enumerate(sort_by_s):
        if orig_idx in high_disagree_orig:
            high_disagree_display_rows.add(display_row)

    fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(metrics)), max(4, 0.7 * n)))
    im = ax.imshow(display_matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=n - 1)

    # Cell text + red border for high-disagreement
    for row in range(n):
        for col in range(len(metrics)):
            ax.text(col, row, str(display_matrix[row, col]),
                    ha="center", va="center", fontsize=9,
                    color="white" if display_matrix[row, col] > n // 2 else "black")
        if row in high_disagree_display_rows:
            for col in range(len(metrics)):
                rect = plt.Rectangle(
                    (col - 0.5, row - 0.5), 1, 1,
                    linewidth=2.5, edgecolor="red", facecolor="none",
                )
                ax.add_patch(rect)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([METRIC_LABELS.get(m, m) for m in metrics], fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_title(
        f"Rank Position per Metric (0=weakest, {n-1}=strongest)\n"
        f"{concept_name}  |  Red outline = cross-metric disagreement",
        fontsize=11,
    )
    plt.colorbar(im, ax=ax, label="Rank position")
    fig.tight_layout()

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(save_dir) / f"{concept_name}_rank_positions.png",
            dpi=150, bbox_inches="tight",
        )
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# Plot 3 – pairwise Spearman + rank-diff heatmap
# ---------------------------------------------------------------------------


def plot_pairwise_agreement(
    disagreement_info: Dict,
    concept_name: str,
    save_dir: Optional[Path] = None,
):
    """
    Two panels:
      Left  – Spearman ρ matrix between all metric pairs.
      Right – Mean absolute rank difference matrix.
    """
    _require_mpl()
    metrics = disagreement_info["metrics"]
    n_m = len(metrics)
    if n_m < 2:
        return None

    rho_mat  = np.eye(n_m)
    diff_mat = np.zeros((n_m, n_m))

    for i, ma in enumerate(metrics):
        for j, mb in enumerate(metrics):
            if i == j:
                diff_mat[i, j] = 0.0
                continue
            key = f"{ma}_vs_{mb}" if f"{ma}_vs_{mb}" in disagreement_info["pairwise"] \
                  else f"{mb}_vs_{ma}"
            if key not in disagreement_info["pairwise"]:
                continue
            pw = disagreement_info["pairwise"][key]
            rho_mat[i, j] = pw["spearman_rho"]
            diff_mat[i, j] = np.mean(np.abs(pw["rank_diff"]))

    labels = [METRIC_LABELS.get(m, m) for m in metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5 * n_m, 4))

    # Spearman ρ
    im1 = ax1.imshow(rho_mat, vmin=-1, vmax=1, cmap="coolwarm")
    for i in range(n_m):
        for j in range(n_m):
            ax1.text(j, i, f"{rho_mat[i,j]:.2f}", ha="center", va="center", fontsize=9)
    ax1.set_xticks(range(n_m)); ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax1.set_yticks(range(n_m)); ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_title("Spearman ρ between metrics")
    plt.colorbar(im1, ax=ax1)

    # Mean |rank diff|
    im2 = ax2.imshow(diff_mat, vmin=0, cmap="Oranges")
    for i in range(n_m):
        for j in range(n_m):
            ax2.text(j, i, f"{diff_mat[i,j]:.1f}", ha="center", va="center", fontsize=9)
    ax2.set_xticks(range(n_m)); ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax2.set_yticks(range(n_m)); ax2.set_yticklabels(labels, fontsize=8)
    ax2.set_title("Mean |rank difference|")
    plt.colorbar(im2, ax=ax2)

    fig.suptitle(f"Cross-Metric Agreement — {concept_name}", fontsize=12, fontweight="bold")
    fig.tight_layout()

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(save_dir) / f"{concept_name}_pairwise_agreement.png",
            dpi=150, bbox_inches="tight",
        )
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# Plot 4 – per-metric sorted slider view  (existing _plot_score_vs_index, extended)
# ---------------------------------------------------------------------------


def plot_per_metric_slider(
    records: List[dict],
    orderings: Dict[str, List[int]],
    chosen_metric: str,
    concept_name: str,
    save_dir: Optional[Path] = None,
):
    """
    Show the final slider ordering for every metric in separate subplots.
    The *chosen_metric* subplot is highlighted with a gold background.
    Skips any metric whose raw values are unavailable (all None).
    """
    _require_mpl()
    metrics = list(orderings.keys())

    # ------------------------------------------------------------------
    # Pre-filter: only keep metrics that have valid raw arrays.
    # "composite" is derived (stored in rec["composite_rank"]) so we
    # handle it separately; all others go through _intensity_array_for_metric.
    # ------------------------------------------------------------------
    valid_metrics: List[str] = []
    for metric in metrics:
        if metric == "composite":
            # composite_rank is always present if records were scored
            if all(r.get("composite_rank") is not None for r in records):
                valid_metrics.append(metric)
        else:
            arr = _intensity_array_for_metric(records, metric)
            if arr is not None:
                valid_metrics.append(metric)

    if not valid_metrics:
        print("[plot_per_metric_slider] No metrics with valid data; skipping plot.")
        return None

    n_m = len(valid_metrics)
    fig, axes = plt.subplots(n_m, 1, figsize=(10, 4 * n_m))
    if n_m == 1:
        axes = [axes]

    for ax, metric in zip(axes, valid_metrics):
        # Guard: metric must have an ordering entry
        if metric not in orderings:
            ax.set_visible(False)
            continue

        order = orderings[metric]

        # ---- Retrieve the intensity array for this metric ----
        if metric == "composite":
            raw_vals = np.array(
                [r.get("composite_rank", 0.0) for r in records], dtype=np.float64
            )
        else:
            raw_vals = _intensity_array_for_metric(records, metric)
            if raw_vals is None:
                # Shouldn't happen after pre-filtering, but be safe
                ax.set_visible(False)
                continue

        # Guard: order indices must all be valid
        max_idx = len(records) - 1
        order = [i for i in order if 0 <= i <= max_idx]
        if not order:
            ax.set_visible(False)
            continue

        ordered_vals = _normalize01(raw_vals[np.array(order)])
        ordered_strengths = [records[i]["strength"] for i in order]
        idx = np.arange(len(order))

        color = METRIC_COLORS.get(metric, "tab:gray")
        label_str = METRIC_LABELS.get(metric, metric)

        ax.plot(
            idx, ordered_vals, "o-", color=color, lw=2,
            label=f"{label_str} (norm.)"
        )

        # Highlight chosen metric
        if metric == chosen_metric:
            ax.set_facecolor("#fffbe6")
            ax.set_title(
                f"[CHOSEN] {label_str} slider ordering — {concept_name}",
                fontsize=11, fontweight="bold",
            )
        else:
            ax.set_title(
                f"{label_str} slider ordering — {concept_name}",
                fontsize=11,
            )

        ax.set_xticks(idx)
        ax.set_xticklabels(
            [f"#{i}\nα={s:+.2f}" for i, s in enumerate(ordered_strengths)],
            fontsize=7,
        )
        ax.set_xlabel("Slider index (weakest → strongest)")
        ax.set_ylabel("Normalised intensity")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # If chosen_metric was skipped, note it in the suptitle
    chosen_label = METRIC_LABELS.get(chosen_metric, chosen_metric)
    chosen_available = chosen_metric in valid_metrics
    suptitle = (
        f"Per-Metric Slider Orderings — {concept_name}\n"
        f"(gold background = user-chosen metric: {chosen_label}"
        + (")" if chosen_available else " — unavailable, skipped)")
    )
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    fig.tight_layout()

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(save_dir) / f"{concept_name}_per_metric_slider.png",
            dpi=150, bbox_inches="tight",
        )
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------


def _make_json_safe(obj):
    """Recursively convert numpy types to Python natives for JSON."""
    if isinstance(obj, dict):
        return {k: _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

def _get_raw_vals_for_metric(records: List[dict], metric: str) -> Optional[np.ndarray]:
    """
    Unified retrieval of raw intensity arrays for ANY metric key,
    including the derived 'composite' metric which lives in
    rec['composite_rank'] rather than being a direct score key.

    Returns None if the metric is unavailable or all values are None.
    """
    if metric == "composite":
        vals = [r.get("composite_rank") for r in records]
        if any(v is None for v in vals):
            return None
        return np.array(vals, dtype=np.float64)

    # For all other metrics, use the existing helper which also handles
    # the directional_sim inversion (higher = more intense)
    return _intensity_array_for_metric(records, metric)


def save_metric_orderings_json(
    records: List[dict],
    orderings: Dict[str, List[int]],
    disagreement_info: Dict,
    concept_name: str,
    chosen_metric: str,
    save_dir: Path,
) -> Path:
    """
    Serialise all per-metric orderings, raw scores, and cross-metric
    disagreement data to a single JSON file.

    Schema
    ------
    {
      "concept_name": str,
      "chosen_metric": str,
      "n_records": int,
      "metrics_available": [...],
      "per_metric_orderings": {
          "<metric>": {
              "sorted_strengths":           [float, ...],
              "sorted_record_indices":      [int,   ...],
              "raw_scores_in_sorted_order": [float, ...]   # None if unavailable
          },
          ...
      },
      "per_record_raw_scores": [
          {
            "original_index":  int,
            "strength":        float,
            "clip_dist":       float,
            "lpips_dist":      float,
            "directional_sim": float,
            "dreamsim_dist":   float | null,
            "composite_rank":  float | null
          }
      ],
      "cross_metric_disagreement": { ... }
    }
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    per_metric: Dict[str, dict] = {}
    for metric, order in orderings.items():

        # ------------------------------------------------------------------
        # Safely retrieve the raw value array for this metric.
        # _get_raw_vals_for_metric handles both "composite" and raw metrics.
        # ------------------------------------------------------------------
        raw_vals = _get_raw_vals_for_metric(records, metric)

        if raw_vals is None:
            # Metric was in orderings dict but values are missing —
            # record it with null scores so the JSON is still complete.
            print(
                f"[save_metric_orderings_json] '{metric}' has no raw values; "
                f"raw_scores_in_sorted_order will be null."
            )
            per_metric[metric] = {
                "sorted_strengths":           [records[i]["strength"] for i in order],
                "sorted_record_indices":      [int(i) for i in order],
                "raw_scores_in_sorted_order": None,
            }
            continue

        # Validate all indices are in bounds before indexing
        n = len(records)
        bad_indices = [i for i in order if not (0 <= i < n)]
        if bad_indices:
            print(
                f"[save_metric_orderings_json] '{metric}' ordering contains "
                f"out-of-bound indices {bad_indices} (n_records={n}); skipping."
            )
            continue

        per_metric[metric] = {
            "sorted_strengths":           [records[i]["strength"]   for i in order],
            "sorted_record_indices":      [int(i)                   for i in order],
            "raw_scores_in_sorted_order": [float(raw_vals[i])       for i in order],
        }

    # ------------------------------------------------------------------
    # Per-record raw scores (one entry per original record)
    # ------------------------------------------------------------------
    per_record_raw: List[dict] = []
    for idx, rec in enumerate(records):
        per_record_raw.append({
            "original_index":  idx,
            "strength":        rec.get("strength"),
            "clip_dist":       rec.get("clip_dist"),
            "lpips_dist":      rec.get("lpips_dist"),
            "directional_sim": rec.get("directional_sim"),
            "dreamsim_dist":   rec.get("dreamsim_dist"),
            "composite_rank":  rec.get("composite_rank"),
        })

    payload = {
        "concept_name":              concept_name,
        "chosen_metric":             chosen_metric,
        "n_records":                 len(records),
        "metrics_available":         list(orderings.keys()),
        "per_metric_orderings":      per_metric,
        "per_record_raw_scores":     per_record_raw,
        "cross_metric_disagreement": disagreement_info,
    }

    out_path = save_dir / f"{concept_name}_metric_orderings.json"
    with open(out_path, "w") as fh:
        json.dump(_make_json_safe(payload), fh, indent=2)
    print(f"[save_metric_orderings_json] Saved → {out_path}")
    return out_path

# ---------------------------------------------------------------------------
# Rank aggregation (unchanged from original)
# ---------------------------------------------------------------------------


def rank_aggregate_intensity(
    records: List[dict],
    is_clip: bool = False,
    is_lpips: bool = False,
    is_dirsim: bool = False,
    is_dreamsim: bool = False,
) -> np.ndarray:
    clip_dist  = np.array([r["clip_dist"]  for r in records])
    lpips_dist = np.array([r["lpips_dist"] for r in records])
    has_dir    = all(r.get("directional_sim") is not None for r in records)
    has_dream  = all(r.get("dreamsim_dist") is not None  for r in records)

    r_clip  = rankdata(clip_dist)
    r_lpips = rankdata(lpips_dist)

    components = []
    if is_clip:
        components.append(r_clip)
    if is_lpips:
        components.append(r_lpips)
    if is_dirsim and has_dir:
        directional = np.array([r["directional_sim"] for r in records])
        components.append(rankdata(1.0 - directional))
    if is_dreamsim and has_dream:
        dreamsim_arr = np.array([r["dreamsim_dist"] for r in records])
        components.append(rankdata(dreamsim_arr))

    if not components:
        return r_clip + r_lpips   # fallback

    return sum(components)


# ---------------------------------------------------------------------------
# Runner wrapper (unchanged API, dreamsim weight added)
# ---------------------------------------------------------------------------


@dataclass
class RobustDistanceRunner:
    base_runner: "object"
    scorer: IntensityScorer
    image_loader: ImageLoader
    text_direction: Optional[torch.Tensor] = None
    dreamsim_weight: float = 0.25
    lpips_weight:    float = 0.35
    clip_weight:     float = 0.25
    dirsim_weight:   float = 0.15
    ref_strength:    float = 0.0

    _pair_cache: dict = field(default_factory=dict)

    def generate_images(self, concept_dir, concept_name, steering_vector, strengths):
        self.base_runner.generate_images(concept_dir, concept_name, steering_vector, strengths)

    def _composite(self, concept_dir, concept_name, steering_vector, a, b, dreamsim_value):
        key = (str(concept_dir), concept_name, canonical_strength(a), canonical_strength(b))
        src_img = Image.open("./assets/dress.png").convert("RGB")

        if key in self._pair_cache:
            rec = self._pair_cache[key]
        else:
            img_a = self.image_loader(concept_dir, concept_name, steering_vector, a)
            img_b = self.image_loader(concept_dir, concept_name, steering_vector, b)
            rec   = self.scorer.score_pair(img_a, img_b, src_img=src_img,
                                           text_direction=self.text_direction)
            self._pair_cache[key] = rec

        directional_term = (
            (1.0 - rec["directional_sim"])
            if rec["directional_sim"] is not None
            else rec["clip_dist"]
        )
        dreamsim_term = rec["dreamsim_dist"] if rec["dreamsim_dist"] is not None else 0.0

        return (
            self.dreamsim_weight * dreamsim_value
            + self.lpips_weight  * rec["lpips_dist"]
            + self.clip_weight   * rec["clip_dist"]
            + self.dirsim_weight * directional_term
            + (self.dreamsim_weight * 0.5) * dreamsim_term
        )

    def reference_distance(self, concept_dir, concept_name, steering_vector, strength):
        dreamsim_value = self.base_runner.reference_distance(
            concept_dir, concept_name, steering_vector, strength
        )
        if math.isclose(strength, self.ref_strength, abs_tol=1e-6):
            return 0.0
        return self._composite(
            concept_dir, concept_name, steering_vector, self.ref_strength, strength, dreamsim_value
        )

    def pair_distance(self, concept_dir, concept_name, steering_vector, left, right):
        dreamsim_value = self.base_runner.pair_distance(
            concept_dir, concept_name, steering_vector, left, right
        )
        return self._composite(concept_dir, concept_name, steering_vector, left, right, dreamsim_value)


# ---------------------------------------------------------------------------
# Monotonicity outlier detection (unchanged)
# ---------------------------------------------------------------------------


def flag_monotonicity_outliers(
    strengths: List[float],
    intensity_scores: List[float],
    residual_thresh: float = 1.5,
) -> List[float]:
    if len(strengths) < 3:
        return []

    order        = np.argsort(np.abs(strengths))
    alpha_sorted = np.abs(np.array(strengths,        dtype=np.float64))[order]
    score_sorted = np.array(intensity_scores,        dtype=np.float64)[order]
    strengths_s  = np.array(strengths,               dtype=np.float64)[order]

    iso    = IsotonicRegression(increasing=True, out_of_bounds="clip")
    fitted = iso.fit_transform(alpha_sorted, score_sorted)

    residual      = score_sorted - fitted
    mad           = np.median(np.abs(residual - np.median(residual))) + 1e-8
    modified_z    = 0.6745 * residual / mad
    outlier_mask  = np.abs(modified_z) > residual_thresh

    return strengths_s[outlier_mask].tolist()


# ---------------------------------------------------------------------------
# Core scoring pipeline
# ---------------------------------------------------------------------------


def sort_strengths_by_intensity(
    strengths: List[float],
    scorer: IntensityScorer,
    concept_dir: Path,
    concept_name: str,
    steering_vector: torch.Tensor,
    image_loader: ImageLoader,
    text_direction: Optional[torch.Tensor] = None,
    ref_strength: float = 0.0,
    src_img_path: str = "./assets/dress.png",
    plot: bool = False,
    save_dir: Optional[Path] = None,
    chosen_metric: str = "lpips_dist",
) -> Tuple[List[float], List[dict]]:
    """
    Score every candidate strength against the unsteered reference.

    Returns
    -------
    sorted_strengths : list[float]
        Ordered by chosen_metric (or composite if "composite").
    records : list[dict]
        One dict per strength, containing all raw metric scores.
    """
    if not strengths:
        return [], []

    ref_img = image_loader(concept_dir, concept_name, steering_vector, ref_strength)
    src_img = Image.open(src_img_path).convert("RGB")

    # ---- Score all strengths ----
    records: List[dict] = []
    for s in strengths:
        img = image_loader(concept_dir, concept_name, steering_vector, s)
        rec = scorer.score_pair(ref_img, img, src_img=src_img, text_direction=text_direction)
        rec["strength"] = s
        records.append(rec)

    # ---- Composite rank (used as fallback / default) ----
    composite_rank = rank_aggregate_intensity(
        records, is_clip=True, is_lpips=True, is_dirsim=True,
        is_dreamsim=scorer.use_dreamsim,
    )
    for rec, rank_val in zip(records, composite_rank):
        rec["composite_rank"] = float(rank_val)

    # ---- Per-metric orderings ----
    orderings = all_metric_orderings(records)
    orderings["composite"] = np.argsort(composite_rank).tolist()
    print(orderings)

    # ---- Choose final ordering ----
    if chosen_metric not in orderings:
        print(f"[sort_strengths_by_intensity] metric '{chosen_metric}' unavailable; "
              f"falling back to composite.")
        chosen_metric = "composite"

    final_order    = orderings[chosen_metric]
    sorted_strengths = [records[i]["strength"] for i in final_order]
    sorted_records   = [records[i]             for i in final_order]

    # ---- Disagreement analysis ----
    # Use only the four base metrics (not composite, which is derived)
    base_orderings = {m: v for m, v in orderings.items() if m != "composite"}
    disagreement   = detect_cross_metric_disagreements(base_orderings, records)

    # ---- Plots ----
    if plot:
        plot_per_metric_score_vs_strength(
            records, base_orderings, disagreement, concept_name, save_dir
        )
        plot_rank_positions(records, base_orderings, disagreement, concept_name, save_dir)
        plot_pairwise_agreement(disagreement, concept_name, save_dir)
        plot_per_metric_slider(records, orderings, chosen_metric, concept_name, save_dir)

    return sorted_strengths, sorted_records


# ---------------------------------------------------------------------------
# Existing plot helpers kept for back-compat
# ---------------------------------------------------------------------------


def _plot_score_vs_strength(records, outliers, concept_name, save_dir):
    _require_mpl()
    records_sorted = sorted(records, key=lambda r: r["strength"])
    strengths  = np.array([r["strength"]  for r in records_sorted])
    composite  = np.array([r.get("composite_rank", 0) for r in records_sorted])
    clip_dist  = np.array([r["clip_dist"] for r in records_sorted])
    lpips_dist = np.array([r["lpips_dist"]for r in records_sorted])
    has_dir    = records_sorted[0].get("directional_sim") is not None
    has_dream  = records_sorted[0].get("dreamsim_dist")   is not None
    directional = np.array([r["directional_sim"] for r in records_sorted]) if has_dir else None
    dreamsim_d  = np.array([r["dreamsim_dist"]   for r in records_sorted]) if has_dream else None

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(strengths, _normalize01(clip_dist),  "o-", color="tab:blue",
             label="CLIP dist (norm.)")
    ax1.plot(strengths, _normalize01(lpips_dist), "s-", color="tab:green",
             label="LPIPS dist (norm.)")
    if has_dir:
        ax1.plot(strengths, _normalize01(1 - directional), "^-", color="tab:purple",
                 label="1-dirsim (norm.)")
    if has_dream:
        ax1.plot(strengths, _normalize01(dreamsim_d), "P-", color="tab:orange",
                 label="DreamSim dist (norm.)")
    ax1.plot(strengths, _normalize01(composite), "D-", color="black", lw=2.5,
             label="Composite rank (norm.)")

    if outliers:
        ax1.scatter(outliers, [0.0] * len(outliers), marker="x",
                    color="red", s=100, zorder=5, label="Flagged outlier α")
        for s in outliers:
            ax1.axvline(s, color="red", linestyle=":", alpha=0.5)

    ax1.set_xlabel("Steering Strength (α)")
    ax1.set_ylabel("Normalized distance / score")
    ax1.set_title(f"Robust Intensity vs Steering Strength — {concept_name}")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(save_dir) / f"{concept_name}_score_vs_strength.png", dpi=150
        )
    plt.show()
    return fig


def _plot_score_vs_index(final_strengths, final_records, concept_name, save_dir):
    _require_mpl()
    idx        = np.arange(len(final_strengths))
    composite  = np.array([r.get("composite_rank", 0) for r in final_records], dtype=np.float64)
    comp_norm  = _normalize01(composite)
    deltas     = np.diff(comp_norm)
    is_mono    = bool(np.all(deltas >= -1e-6))

    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(idx, comp_norm, "o-", color="tab:blue", lw=2,
             label="Composite intensity (norm.)")
    ax1.set_xlabel("Slider index (0 = weakest edit)")
    ax1.set_ylabel("Normalised composite intensity", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_xticks(idx)
    ax1.set_xticklabels(
        [f"{i}\n(α={s:+.2f})" for i, s in zip(idx, final_strengths)], fontsize=8
    )

    ax2 = ax1.twinx()
    if len(idx) > 1:
        ax2.bar(idx[:-1] + 0.5, deltas, width=0.3,
                color="tab:orange", alpha=0.5, label="Step Δ intensity")
    ax2.axhline(0.0, color="gray", linewidth=0.8)
    ax2.set_ylabel("Δ intensity per slider step", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    status = "✓ monotonic" if is_mono else "✗ NON-monotonic"
    ax1.set_title(
        f"Slider Index vs Composite Intensity — {concept_name}\n{status}"
    )
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(save_dir) / f"{concept_name}_score_vs_index.png", dpi=150
        )
    plt.show()
    return fig, is_mono


def build_robust_slider(
    scorer: IntensityScorer,
    concept_dir: Path,
    concept_name: str,
    steering_vector: torch.Tensor,
    candidate_strengths: List[float],
    image_loader: ImageLoader,
    text_direction: Optional[torch.Tensor] = None,
    ref_strength: float = 0.0,
    num_slider_steps: int = 8,
    outlier_residual_thresh: float = 1.5,
    drop_outliers: bool = True,
    chosen_metric: str = "lpips_dist",   # which metric the user wants to sort by
    plot: bool = False,
    src_img_path: str = "./assets/dress.png",
    save_dir: Optional[Path] = None,
) -> Tuple[List[float], dict]:
    """
    End-to-end pipeline:
      1. Score all candidate strengths with every metric (CLIP, LPIPS, DirSim, DreamSim).
      2. Sort by each metric independently.
      3. Detect cross-metric ordering disagreements.
      4. Apply isotonic outlier filtering on chosen_metric.
      5. Subsample to num_slider_steps.
      6. Optionally plot four diagnostic figures.
      7. Save all orderings + disagreement data to JSON.

    Parameters
    ----------
    chosen_metric : str
        One of "clip_dist", "lpips_dist", "directional_sim", "dreamsim_dist",
        or "composite".  The final slider will use this metric's ordering.
    """
    # ---- Step 1-2: score and sort ----
    sorted_strengths, records = sort_strengths_by_intensity(
        candidate_strengths, scorer, concept_dir, concept_name,
        steering_vector, image_loader, text_direction, ref_strength,
        plot=False,           # we do richer plots below
        save_dir=save_dir,
        chosen_metric=chosen_metric,
        src_img_path=src_img_path
    )

    if not sorted_strengths:
        return [], {"records": [], "outliers_detected": [], "final_strengths": []}

    # ---- Step 3: per-metric orderings + disagreement ----
    composite_rank = np.array([r["composite_rank"] for r in records])
    orderings = all_metric_orderings(records)
    orderings["composite"] = np.argsort(composite_rank).tolist()
    base_orderings = {m: v for m, v in orderings.items() if m != "composite"}
    disagreement = detect_cross_metric_disagreements(base_orderings, records)

    # ---- Step 4: outlier detection on chosen metric ----
    chosen_order  = orderings.get(chosen_metric, orderings["composite"])
    chosen_scores = _intensity_array_for_metric(records, chosen_metric)
    if chosen_scores is None:
        chosen_scores = composite_rank

    chosen_strengths_ordered = [records[i]["strength"] for i in chosen_order]
    chosen_scores_ordered    = [float(chosen_scores[i]) for i in chosen_order]
    outliers = flag_monotonicity_outliers(
        chosen_strengths_ordered, chosen_scores_ordered, outlier_residual_thresh
    )

    # ---- Step 5: drop outliers + subsample ----
    cleaned_strengths = chosen_strengths_ordered
    cleaned_records   = [records[i] for i in chosen_order]

    if drop_outliers and outliers:
        keep = [s not in outliers for s in cleaned_strengths]
        cleaned_strengths = [s for s, k in zip(cleaned_strengths, keep) if k]
        cleaned_records   = [r for r, k in zip(cleaned_records,   keep) if k]

    print(f"[build_robust_slider] chosen_metric  : {chosen_metric}")
    print(f"[build_robust_slider] sorted strengths: {chosen_strengths_ordered}")
    print(f"[build_robust_slider] outliers         : {outliers}")
    print(f"[build_robust_slider] cleaned strengths: {cleaned_strengths}")

    if len(cleaned_strengths) > num_slider_steps:
        idx = np.linspace(0, len(cleaned_strengths) - 1, num_slider_steps).round().astype(int)
        idx = sorted(set(idx.tolist()))
        final_strengths = [cleaned_strengths[i] for i in idx]
        final_records   = [cleaned_records[i]   for i in idx]
    else:
        final_strengths = cleaned_strengths
        final_records   = cleaned_records

    # ---- Step 6: plots ----
    if plot:
        # Plot A – per-metric score vs raw α  (with outliers marked)
        plot_per_metric_score_vs_strength(
            records, base_orderings, disagreement, concept_name, save_dir
        )
        # Plot B – rank-position heatmap
        plot_rank_positions(records, base_orderings, disagreement, concept_name, save_dir)
        # Plot C – pairwise agreement matrices
        plot_pairwise_agreement(disagreement, concept_name, save_dir)
        # Plot D – per-metric slider orderings (chosen highlighted)
        all_ord_for_slider = all_metric_orderings(records)
        all_ord_for_slider["composite"] = np.argsort(composite_rank).tolist()
        plot_per_metric_slider(
            records, all_ord_for_slider, chosen_metric, concept_name, save_dir
        )
        # Plot E – legacy composite slider view
        _plot_score_vs_strength(records, outliers, concept_name, save_dir)
        _, is_monotonic = _plot_score_vs_index(
            final_strengths, final_records, concept_name, save_dir
        )
    else:
        is_monotonic = None

    # ---- Step 7: JSON export ----
    json_path = None
    if save_dir:
        json_path = save_metric_orderings_json(
            records, orderings, disagreement,
            concept_name, chosen_metric, save_dir,
        )

    debug = {
        "records":                records,
        "orderings":              {m: [records[i]["strength"] for i in v]
                                   for m, v in orderings.items()},
        "outliers_detected":      outliers,
        "cleaned_strengths":      cleaned_strengths,
        "final_strengths":        final_strengths,
        "final_records":          final_records,
        "disagreement_info":      disagreement,
        "final_is_monotonic":     is_monotonic,
        "json_path":              str(json_path) if json_path else None,
    }

    return final_strengths, debug


def make_default_image_loader(filename_fmt: str = "{strength:.1f}.png") -> ImageLoader:
    def _loader(
        concept_dir: Path,
        concept_name: str,
        steering_vector,
        strength: float,
    ) -> Image.Image:
        path = Path(concept_dir) / f"strength_{strength:+.6f}.png"
        return Image.open(path).convert("RGB")
    return _loader