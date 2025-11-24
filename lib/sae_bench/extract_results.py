import json
import os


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

        eval_results[results_key]["d_sae"] = get_d_sae_string(sae_config["d_sae"])
    return eval_results


def get_feature_results(core_filenames: list[str]) -> dict:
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
        eval_results[results_key]["eval_result_details"] = single_sae_results["eval_result_details"]

        sae_config = single_sae_results["sae_cfg_dict"]

        eval_results[results_key]["sae_class"] = sae_config["architecture"]

        eval_results[results_key]["d_sae"] = get_d_sae_string(sae_config["d_sae"])
    return eval_results
