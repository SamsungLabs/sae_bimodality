import json
import os

import pandas as pd


def find_eval_results_files(folders: list[str]) -> list[str]:
    """
    Recursively explores the given list of folder names and finds all file paths
    containing 'eval_results.json'. Returns a list of the full file paths.

    Args:
        folders (list[str]): A list of folder names to explore.

    Returns:
        list[str]: A list of full file paths containing 'eval_results.json'.
    """
    result_files = []

    for folder in folders:
        for root, dirs, files in os.walk(folder):
            for file in files:
                if "eval_results.json" in file:
                    result_files.append(os.path.join(root, file))

    return result_files


def get_d_sae_string(d_sae: int) -> str:
    rounded_d_sae = round(d_sae / 1000) * 1000

    # TODO: Temp SAE Bench fix
    if rounded_d_sae == 66000:
        rounded_d_sae = 65000

    if rounded_d_sae >= 1_000_000 and rounded_d_sae <= 1_060_000:
        return "1M"
    else:
        return f"{rounded_d_sae // 1000}k"


def get_core_results(core_filenames: list[str]) -> dict:
    eval_results = {}
    core_results = {}
    for filepath in core_filenames:
        results_key = filepath.replace("_eval_results.json", "")
        if not os.path.exists(filepath):
            print(f"File not found: {filepath}")
            continue

        with open(filepath) as f:
            single_sae_results = json.load(f)

        core_results = single_sae_results["eval_result_metrics"]
        eval_results[results_key] = {}
        for parent_key, child_dict in core_results.items():
            for metric_key, value in child_dict.items():
                eval_results[results_key][metric_key] = value
                eval_results[results_key]["eval_config"] = single_sae_results["eval_config"]

        sae_config = single_sae_results["sae_cfg_dict"]

        eval_results[results_key]["sae_class"] = sae_config["architecture"]
        if "weight_tying" in sae_config and sae_config["weight_tying"]:
            eval_results[results_key]["sae_class"] = "weight_tying"

        eval_results[results_key]["d_sae"] = get_d_sae_string(sae_config["d_sae"])
    return eval_results


def generate_df(path_to_results):
    result_files = find_eval_results_files([path_to_results])
    core_results = get_core_results(result_files)
    data = []

    for result in core_results.values():
        config_sae_type = (
            "standard" if result["sae_class"] == "standard_new" else result["sae_class"]
        )
        dict_size = result["d_sae"]
        l0 = result["l0"]
        explained_variance = result["explained_variance"]
        loss_recovered = result["ce_loss_score"]
        frac_alive = result["frac_alive"]
        data.append(
            {
                "config_sae_type": config_sae_type,
                "dictionary_size": dict_size,
                "l0": l0,
                "explained_variance": explained_variance,
                "loss_recovered": loss_recovered,
                "frac_alive": frac_alive,
            }
        )

    return pd.DataFrame(data)


def plot_explained_variance(df, ax, model_name):
    for sae_type, data in df.groupby("config_sae_type"):
        data = data.sort_values(by="l0")
        ax.plot(data["l0"], data["explained_variance"], marker="o", linestyle="--", label=sae_type)

    ax.set_title(f"Explained variance vs sparsity ({model_name})")
    ax.set_xlabel("L0 (Sparsity)")
    ax.set_ylabel("Explained variance")
    ax.legend()
    ax.grid(True)


def plot_recovered_loss(df, ax, model_name):
    for sae_type, data in df.groupby("config_sae_type"):
        data = data.sort_values(by="l0")
        ax.plot(data["l0"], data["loss_recovered"], marker="o", linestyle="--", label=sae_type)

    ax.set_title(f"Loss recovered vs sparsity ({model_name})")
    ax.set_xlabel("L0 (Sparsity)")
    ax.set_ylabel("CE loss recovered")
    ax.legend()
    ax.grid(True)


def plot_frac_alive(df, ax, model_name):
    for sae_type, data in df.groupby("config_sae_type"):
        data = data.sort_values(by="l0")
        ax.plot(data["l0"], data["frac_alive"], marker="o", linestyle="--", label=sae_type)

    ax.set_title(f"Fraction of alive features vs sparsity ({model_name})")
    ax.set_ylim([0, None])
    ax.set_xlabel("L0 (Sparsity)")
    ax.set_ylabel("Fraction of alive features")
    ax.legend()
    ax.grid(True)
