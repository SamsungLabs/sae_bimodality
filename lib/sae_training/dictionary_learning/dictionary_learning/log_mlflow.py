import json
import os

import mlflow
import torch

from lib.paths import MLFLOW_RUNS

mlflow.set_tracking_uri(MLFLOW_RUNS)


def init_mlflow_experiment(experiment):
    mlflow.set_experiment(experiment)


def init_mlflow_run(run_name, config):
    mlflow.start_run(run_name=run_name)
    mlflow.log_params(config)


def init_mlflow(entity, project, config, name):
    mlflow.set_experiment(project)  # optional
    mlflow.start_run(run_name=name)
    mlflow.log_params(config)


def log_mlflow(log_dict, step):
    mlflow.log_metrics(log_dict, step)


def finish_mlflow():
    mlflow.end_run()


def save_checkpoint(sae, cfg, step):
    save_dir = f"checkpoints/{cfg['name']}_{step}"
    os.makedirs(save_dir, exist_ok=True)

    # Save model state
    sae_path = os.path.join(save_dir, "sae.pt")
    torch.save(sae.state_dict(), sae_path)

    # Prepare config for JSON serialization
    json_safe_cfg = {}
    for key, value in cfg.items():
        if isinstance(value, (int, float, str, bool, type(None))):
            json_safe_cfg[key] = value
        elif isinstance(value, (torch.dtype, type)):
            json_safe_cfg[key] = str(value)
        else:
            json_safe_cfg[key] = str(value)

    # Save config
    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(json_safe_cfg, f, indent=4)

    print(f"Model and config saved as artifact at step {step}")
