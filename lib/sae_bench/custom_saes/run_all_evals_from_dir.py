import argparse
import os
from pathlib import Path
import sys
from typing import Any

# Add the current working directory (PWD) to sys.path
current_dir = os.getcwd()
if current_dir not in sys.path:
    sys.path.append(current_dir)

from tqdm import tqdm

from lib.paths import SAE_BENCH_EVAL_OUTPUT_FOLDER
from lib.sae_bench.custom_saes.load_utils import load_all_saes_from_dir
import lib.sae_bench.evals.core.main as core
import lib.sae_bench.sae_bench_utils.general_utils as general_utils

RANDOM_SEED = 42

MODEL_CONFIGS = {
    "gemma-2-2b": {
        "batch_size": 32,
        "dtype": "bfloat16",
        "layers": [12],
        "d_model": 2304,
    },
    "pythia-160m-deduped": {
        "batch_size": 512,
        "dtype": "float32",
        "layers": [8],
        "d_model": 768,
    },
}

output_folders = {
    "core": SAE_BENCH_EVAL_OUTPUT_FOLDER,
}


def run_evals(
    model_name: str,
    dict_size: int,
    selected_saes: list[tuple[str, Any]],
    llm_dtype: str,
    device: str,
    eval_types: list[str],
    suffix: str,
):
    """Run selected evaluations for the given model and SAEs."""

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_name}")

    # Mapping of eval types to their functions and output paths
    eval_runners = {
        "core": (
            lambda: core.multiple_evals(
                selected_saes=selected_saes,
                n_eval_reconstruction_batches=200,
                n_eval_sparsity_variance_batches=2000,
                eval_batch_size_prompts=16,
                compute_featurewise_density_statistics=True,
                compute_featurewise_weight_based_metrics=True,
                exclude_special_tokens_from_reconstruction=True,
                dataset="Skylion007/openwebtext",
                context_size=128,
                output_folder=Path(
                    SAE_BENCH_EVAL_OUTPUT_FOLDER, model_name, str(dict_size), suffix
                ),
                verbose=True,
                dtype=llm_dtype,
                device=device,
            )
        ),
    }

    # Run selected evaluations
    for eval_type in tqdm(eval_types, desc="Evaluations"):
        print(f"\n\n\nRunning {eval_type} evaluation\n\n\n")

        if eval_type in eval_runners:
            os.makedirs(output_folders[eval_type], exist_ok=True)
            eval_runners[eval_type]()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", type=str, required=True, help="path to trained saes")
    parser.add_argument("--dict_size", type=int, required=True, help="dictionary size")
    parser.add_argument("--suffix", type=str, required=False, help="additional suffix")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    device = general_utils.setup_environment()
    save_dirs = [args.save_dir]

    dict_size = args.dict_size
    suffix = args.suffix

    assert int(args.save_dir.split("_")[-1]) == dict_size

    if "pythia" in save_dirs[0]:
        model_name = "pythia-160m-deduped"
    elif "gemma" in save_dirs[0]:
        model_name = "gemma-2-2b"

    d_model = MODEL_CONFIGS[model_name]["d_model"]
    llm_batch_size = MODEL_CONFIGS[model_name]["batch_size"]
    llm_dtype = MODEL_CONFIGS[model_name]["dtype"]

    # Note: Unlearning is not recommended for models with < 2B parameters and we recommend an instruct tuned model
    # Unlearning will also require requesting permission for the WMDP dataset (see unlearning/README.md)
    # Absorption not recommended for models < 2B parameters

    # Select your eval types here.
    eval_types = [
        "core",
    ]

    # If evaluating multiple SAEs on the same layer, set save_activations to True
    # This will require at least 100GB of disk space
    save_activations = False

    selected_saes = load_all_saes_from_dir(save_dirs, device=device, model_name=model_name)
    print("successfully loaded!")

    for sae_name, sae in selected_saes:
        sae = sae.to(dtype=general_utils.str_to_dtype(llm_dtype))
        sae.cfg.dtype = llm_dtype

    run_evals(
        model_name,
        dict_size,
        selected_saes,
        llm_dtype,
        device,
        eval_types=eval_types,
        suffix=suffix,
    )
