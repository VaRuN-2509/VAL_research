#!/usr/bin/env python3
"""Flux 2 end-to-end steering workflow.

Runs all steps in a single process (one model load) with skip logic so
re-runs only execute missing steps:

  1. [concurrent API] Generate contrastive dataset + select steering tokens
  2. Compute steering vectors  (text encoder only; freed after)
  3. Load full pipeline        (kept in memory for steps 4 and 5)
  4. Elastic-band search
  5. Inference: grid across the valid steering range

Usage
-----
python -m models.flux2.run --concept cartoon --prompt "make the scene cartoon"  --input_image path/to/image.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers.utils import load_image
from PIL import Image
from steering.robust_sort import (
        IntensityScorer,
        RobustDistanceRunner,
        build_robust_slider,
        make_default_image_loader,
    )

from dataset.generate import generate_dataset
from dataset.select_tokens import select_tokens
from steering import DTYPE_MAP, compute_difference_of_means, load_steering_vector, save_steering_outputs
from steering.elastic_band import (
    canonical_strength,
    elastic_band_search,
    find_effective_minimum,
    load_min_projection_value,
    summarize_valid_range,
    elastic_band_search_monotonic
)
from ._utils import (
    MAX_SEQUENCE_LENGTH,
    SYSTEM_MESSAGE,
    TEXT_ENCODER_OUT_LAYERS,
    build_pipeline,
)
from .compute_vectors import collect_style_representations
from steering.elastic_band import ElasticBandConfig, DefaultCompositeScorer, MonotonicBandConfig
from .elastic_band import ElasticBandFlux2Runner

def _make_grid(images: list[Image.Image], cols: int = 4, pad: int = 16) -> Image.Image:
    w, h = images[0].size
    cols = max(1, min(cols, len(images)))
    rows = math.ceil(len(images) / cols)
    grid = Image.new("RGB", (cols * w + (cols - 1) * pad, rows * h + (rows - 1) * pad), (255, 255, 255))
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        grid.paste(img, (c * (w + pad), r * (h + pad)))
    return grid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Flux 2 end-to-end steering workflow.")
    parser.add_argument("--concept", required=True, help="Concept name, e.g. 'cartoon'.")
    parser.add_argument("--prompt", required=True, help="Editing prompt, e.g. 'make the scene cartoon'.")
    parser.add_argument("--input_image", required=True, help="Path to the input conditioning image.")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"),
                        help="Root output directory (default: outputs).")
    # Dataset generation
    parser.add_argument("--num_examples", type=int, default=100,
                        help="Contrastive pairs to generate (default: 100).")
    parser.add_argument("--openai_model", type=str, default="Qwen/Qwen3-8B",
                        help="OpenAI model for dataset generation (default: gpt-4o).")
    # Token selection
    parser.add_argument("--token_model", type=str, default="Qwen/Qwen3-8B",
                        help="Local HuggingFace model for token selection (default: Qwen/Qwen3-8B).")
    # Shared credentials (only needed if dataset generation is required)
    parser.add_argument("--api_key", type=str, default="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",
                        help="OpenAI API key for dataset generation. Defaults to OPENAI_API_KEY env var.")
    # Inference
    parser.add_argument("--num_outputs", type=int, default=8,
                        help="Number of output images across the valid range (default: 8).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--lora", action="store_true", default=False)
    parser.add_argument("--no_lora", dest="lora", action="store_false")
    parser.add_argument("--distributed", action="store_true", default=False)
    parser.add_argument("--no_distributed", dest="distributed", action="store_false")
    parser.add_argument("--guidance_scale", type=float, default=None,
                        help="Defaults to 2.5 with LoRA, 4.0 without.")
    parser.add_argument("--max_sequence_length", type=int, default=MAX_SEQUENCE_LENGTH)
    parser.add_argument("--text_encoder_out_layers", type=int, nargs="+",
                        default=list(TEXT_ENCODER_OUT_LAYERS))
    # Compute-vectors
    parser.add_argument("--model", type=str, default="black-forest-labs/FLUX.2-klein-9B",
                        help="Flux 2 model ID for steering vector computation.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP.keys()))
    parser.add_argument("--max_pairs", type=int, default=-1,
                        help="Max contrastive pairs to use for vector computation (-1 = all).")
    parser.add_argument("--config", type=Path, default=None,
                        help="Path to elastic-band YAML config. Auto-selected from concept type if omitted "
                             "(configs/flux2_local.yaml for Local Edit, configs/flux2_global.yaml otherwise).")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    # -----------------------------------------------------------------------
    # Paths
    # -----------------------------------------------------------------------
    concept_dir = args.out_dir / args.concept
    concept_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = concept_dir / f"{args.concept}.jsonl"
    tokens_path = concept_dir / "tokens_to_edit.json"
    concept_type_path = concept_dir / "concept_type.json"
    eb_dir = concept_dir / "elastic_band"
    so_dir = concept_dir / "similarity_ordered"
    so_summary_path = so_dir / "summary.json"
    eb_summary_path = eb_dir / "summary.json"
    inference_dir = concept_dir / "inference" / "similarity_order"

    guidance_scale = args.guidance_scale if args.guidance_scale is not None else (2.5 if args.lora else 4.0)

    # -----------------------------------------------------------------------
    # Step 1: Dataset generation + token selection
    # -----------------------------------------------------------------------
    needs_dataset = not jsonl_path.exists()
    needs_tokens = not tokens_path.exists() or not concept_type_path.exists()

    if needs_dataset:
        
        records = generate_dataset(args.concept, 10, args.openai_model)
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"Dataset saved → {jsonl_path} ({len(records)} pairs)")

    if needs_tokens:
        print(f"Selecting tokens with {args.token_model}…")
        tokens, concept_type = select_tokens(args.prompt, args.concept, args.token_model, args.device)
        tokens_path.write_text(json.dumps(tokens))
        concept_type_path.write_text(json.dumps(concept_type))

    tokens_to_edit: list[str] = json.loads(tokens_path.read_text())
    concept_type: str = json.loads(concept_type_path.read_text())
    print(f"Tokens to edit {'(new)' if needs_tokens else '(cached)'}: {tokens_to_edit}")
    print(f"Concept type {'(new)' if needs_tokens else '(cached)'}: {concept_type}")

    # Auto-select config based on concept type unless the user overrides it.
    if args.config is not None:
        config_path = args.config
    else:
        config_path = Path("configs/flux2_local.yaml" if concept_type == "Local Edit" else "configs/flux2_global.yaml")
        print(f"Auto-selected config: {config_path}")
    elastic_band_config = ElasticBandConfig.from_yaml(config_path)
    monotonic_config = MonotonicBandConfig()

    # -----------------------------------------------------------------------
    # Step 2: Compute steering vectors (text encoder only)
    # -----------------------------------------------------------------------
    vectors_done = (concept_dir / "steering_last_layer.npy").exists()
    if not vectors_done:
        print("Computing steering vectors…")
        cv_args = argparse.Namespace(
            pairs_file=jsonl_path,
            model=args.model,
            device=args.device,
            dtype=args.dtype,
            max_pairs=args.max_pairs,
            max_sequence_length=args.max_sequence_length,
            system_message=SYSTEM_MESSAGE,
            text_encoder_out_layers=tuple(args.text_encoder_out_layers),
        )
        vectors, labels = collect_style_representations(cv_args)
        steering_vec, max_proj, min_proj = compute_difference_of_means(vectors, labels)
        save_steering_outputs(concept_dir, steering_vec, max_proj, min_proj)
        print(f"Steering vectors saved → {concept_dir}")
    else:
        print("Steering vectors already computed, skipping.")

    # -----------------------------------------------------------------------
    # Step 3: Load full pipeline (kept in memory for steps 4 and 5)
    # -----------------------------------------------------------------------
    print("Loading pipeline…")
    pipe = build_pipeline(torch_dtype=DTYPE_MAP[args.dtype], use_lora=args.lora, use_distributed=args.distributed)
    steering_vector = load_steering_vector(concept_dir / "steering_last_layer.npy", device=args.device)
    condition_image = load_image(args.input_image).convert("RGB")

    image_loader = make_default_image_loader()  # <-- point this at your real cache path/format

    # # 1) Make the search itself robust (recommended)
    scorer = IntensityScorer(device="cuda")

    text_direction = scorer.clip_text_direction(
        source_prompt="",
        target_prompt=f"{args.prompt}",
    )


    # -----------------------------------------------------------------------
    # Step 4: Elastic-band search
    # -----------------------------------------------------------------------
    if not eb_summary_path.exists():
        eb_dir.mkdir(parents=True, exist_ok=True)
        print("Running elastic-band search…")
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        runner = ElasticBandFlux2Runner(
            pipe=pipe,
            prompt=args.prompt,
            tokens_to_edit=tokens_to_edit,
            condition_image=condition_image,
            seed=args.seed,
            use_lora=args.lora,
            height=args.height,
            width=args.width,
            guidance_scale=guidance_scale,
            max_sequence_length=args.max_sequence_length,
            text_encoder_out_layers=(9,18,27),
        )
        stored_min = load_min_projection_value(concept_dir)
        initialization = find_effective_minimum(
            runner=runner,
            concept_dir=eb_dir,
            concept_name=args.concept,
            steering_vector=steering_vector,
            initial_min=stored_min,
            config=elastic_band_config,
        )

        print(f"running elastic band monotic search with initialization: {initialization}")
        default_comp_scorer = DefaultCompositeScorer(runner = runner, intensity_scorer=scorer,image_loader=image_loader,config = MonotonicBandConfig, text_direction = text_direction,src_img_path=args.input_image)
        elastic_result = elastic_band_search_monotonic(
            runner=runner,
            scorer = default_comp_scorer,
            concept_dir=eb_dir,
            concept_name=args.concept,
            steering_vector=steering_vector,
            a_min=initialization["search_minimum_value"],
            a_max=0.0,
            config=monotonic_config,
        )
        valid_range = summarize_valid_range(elastic_result["valid_control_points"])
        eb_summary = {
            "concept": args.concept,
            "prompt": args.prompt,
            "tokens_to_edit": tokens_to_edit,
            "seed": args.seed,
            "initialization": initialization,
            "elastic_band": elastic_band_config.to_dict(),
            "valid_range": valid_range,
            "all_generated_strengths": sorted(runner.image_cache.keys()),
            "elastic_search_result": elastic_result,
        }
        eb_summary_path.write_text(json.dumps(eb_summary, indent=2))
        print(f"Elastic band complete. Valid range: {valid_range}")


    else:
        print("Elastic-band search already done, loading summary…")
        eb_summary = json.loads(eb_summary_path.read_text())
        valid_range = eb_summary["valid_range"]
        runner = ElasticBandFlux2Runner(
            pipe=pipe,
            prompt=args.prompt,
            tokens_to_edit=tokens_to_edit,
            condition_image=condition_image,
            seed=args.seed,
            use_lora=args.lora,
            height=args.height,
            width=args.width,
            guidance_scale=guidance_scale,
            max_sequence_length=args.max_sequence_length,
            text_encoder_out_layers=tuple(args.text_encoder_out_layers),
        )
        print(f"Valid range (cached): {valid_range}")

    

    # Optional: if your steering vector corresponds to a (source_prompt, target_prompt)
    # pair, get a CLIP text direction to align image drift against. If not available,
    # just pass text_direction=None and the scorer falls back to plain CLIP distance.


    # # 2) Safety net: sort + clean the final valid points into a monotone slider
    # ["clip_dist", "lpips_dist", "directional_sim", "dreamsim_dist"]
    print("valid control points from elastic band search:", eb_summary["elastic_search_result"]["valid_control_points"])
    final_strengths, debug = build_robust_slider(
        scorer=scorer,
        concept_dir=eb_dir,
        concept_name=args.concept,
        steering_vector=steering_vector,
        candidate_strengths=eb_summary["elastic_search_result"]["valid_control_points"],
        image_loader=image_loader,
        text_direction=text_direction,
        num_slider_steps=8,
        chosen_metric = "dreamsim_dist",
        plot=True,
        src_img_path=args.input_image,
        save_dir = Path(concept_dir)
    )

    print("Final perceptually-monotonic slider strengths:", final_strengths)


    # -----------------------------------------------------------------------
    # # Step 5: Inference across the valid range
    # -----------------------------------------------------------------------
    # final_strengths = eb_summary["elastic_search_result"]["valid_control_points"]
    inference_dir.mkdir(parents=True, exist_ok=True)
    sorted_inference_dir = concept_dir / "inference_sorted"
    sorted_inference_dir.mkdir(parents=True, exist_ok=True)
    a_min = valid_range["minimum_valid_value"]
    a_max = valid_range["maximum_valid_value"]
    strengths = np.linspace(a_min, a_max, args.num_outputs).tolist()


    runner.clear_caches()
    # final_strengths.append(final_strengths[-1]*2)
    strengths_d = [0]
    print(f"Generating images across the valid range: {final_strengths}")
    # image_cache = runner.generate_images(sorted_inference_dir, args.concept, steering_vector, eb_summary["elastic_search_result"]["valid_control_points"])
    image_cache = {}
    print(f"Generated {len(image_cache)} images across the valid range.")
    for s in final_strengths:
        img = Image.open(f"{concept_dir}/elastic_band/strength_{s:+.6f}.png")
        image_cache[canonical_strength(s)] = img

    images = [image_cache[canonical_strength(s)] for s in final_strengths[:]]
    grid = _make_grid(images, cols=min(4, len(images)))
    grid.save(sorted_inference_dir / "grid_cache.png")
    print(f"Grid saved → {sorted_inference_dir / 'grid_cache.png'}")


if __name__ == "__main__":
    main()


   