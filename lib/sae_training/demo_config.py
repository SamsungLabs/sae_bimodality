from dataclasses import asdict, dataclass, field
from enum import Enum
import itertools
from typing import Any, Optional, Type

from dictionary_learning.dictionary_learning.dictionary import (
    AlignedAutoEncoder,
    AlignedJumpReluAutoEncoder,
    AutoEncoder,
    GatedAutoEncoder,
    JumpReluAutoEncoder,
)
from dictionary_learning.dictionary_learning.trainers.aligned_batch_top_k import (
    AlignedBatchTopKSAE,
    AlignedBatchTopKTrainer,
)
from dictionary_learning.dictionary_learning.trainers.aligned_jumprelu import (
    AlignedJumpReluTrainer,
)
from dictionary_learning.dictionary_learning.trainers.aligned_p_anneal import (
    AlignedPAnnealTrainer,
)
from dictionary_learning.dictionary_learning.trainers.aligned_top_k import (
    AlignedAutoEncoderTopK,
    AlignedTopKTrainer,
)
from dictionary_learning.dictionary_learning.trainers.batch_top_k import (
    BatchTopKSAE,
    BatchTopKTrainer,
)
from dictionary_learning.dictionary_learning.trainers.gdm import GatedSAETrainer
from dictionary_learning.dictionary_learning.trainers.jumprelu import JumpReluTrainer
from dictionary_learning.dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
    MatryoshkaBatchTopKTrainer,
)
from dictionary_learning.dictionary_learning.trainers.p_anneal import PAnnealTrainer
from dictionary_learning.dictionary_learning.trainers.standard import (
    AlignedTrainer,
    StandardTrainer,
    StandardTrainerAprilUpdate,
)
from dictionary_learning.dictionary_learning.trainers.top_k import (
    AutoEncoderTopK,
    TopKTrainer,
)
import torch as t


class TrainerType(Enum):
    STANDARD = "standard"
    STANDARD_NEW = "standard_new"
    ALIGNED = "aligned"
    TOP_K = "top_k"
    ALIGNED_TOP_K = "aligned_top_k"
    BATCH_TOP_K = "batch_top_k"
    ALIGNED_BATCH_TOP_K = "aligned_batch_top_k"
    GATED = "gated"
    P_ANNEAL = "p_anneal"
    ALIGNED_P_ANNEAL = "aligned_p_anneal"
    JUMP_RELU = "jump_relu"
    ALIGNED_JUMP_RELU = "aligned_jump_relu"
    Matryoshka_BATCH_TOP_K = "matryoshka_batch_top_k"


@dataclass
class LLMConfig:
    llm_batch_size: int
    context_length: int
    sae_batch_size: int
    dtype: t.dtype


@dataclass
class SparsityPenalties:
    standard: list[float]
    standard_new: list[float]
    aligned: list[float]
    p_anneal: list[float]
    gated: list[float]
    aligned_p_anneal: list[float]


num_tokens = 50_000_000  # 500_000_000

eval_num_inputs = 200
random_seeds = [0]

WARMUP_STEPS = 1000
SPARSITY_WARMUP_STEPS = 5000
DECAY_START_FRACTION = 0.8

learning_rates = [3e-4]

LLM_CONFIG = {
    "EleutherAI/pythia-70m-deduped": LLMConfig(
        llm_batch_size=64, context_length=1024, sae_batch_size=2048, dtype=t.float32
    ),
    "EleutherAI/pythia-160m-deduped": LLMConfig(
        llm_batch_size=32, context_length=1024, sae_batch_size=2048, dtype=t.float32
    ),
    "google/gemma-2-2b": LLMConfig(
        llm_batch_size=4, context_length=1024, sae_batch_size=2048, dtype=t.bfloat16
    ),
    "Qwen/Qwen2.5-Coder-32B-Instruct": LLMConfig(
        llm_batch_size=4, context_length=2048, sae_batch_size=2048, dtype=t.bfloat16
    ),
}

SPARSITY_PENALTIES = SparsityPenalties(
    standard=[0.025, 0.035, 0.045, 0.07],  # [0.02, 0.03, 0.04, 0.06, 0.012, 0.015]
    standard_new=[
        0.025,
        0.035,
        0.045,
        0.07,
    ],  # , 0.02, 0.03, 0.04], #[0.012, 0.015, 0.02, 0.03, 0.04, 0.06],
    aligned=[0.02, 0.03, 0.04, 0.06],
    p_anneal=[0.015, 0.02, 0.025, 0.03],  # [0.006, 0.008, 0.01, 0.015, 0.02, 0.025],
    aligned_p_anneal=[0.015, 0.02, 0.025, 0.03],
    gated=[0.012, 0.018, 0.024, 0.04, 0.06, 0.08],
)

TARGET_L0s = [20, 40, 80]  # , 40, 80] #, 320, 640]

init_b_dec_as_geometric_median_settings = [True]
apply_b_dec_to_input_settings = [True]

homogenous_settings = [True]
weight_tying_settings = [False]


@dataclass
class BaseTrainerConfig:
    activation_dim: int
    device: str
    layer: str
    lm_name: str
    submodule_name: str
    trainer: Type[Any]
    dict_class: Type[Any]
    log_name: str
    warmup_steps: int
    steps: int
    decay_start: Optional[int]


@dataclass
class StandardTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    l1_penalty: float
    sparsity_warmup_steps: Optional[int]
    resample_steps: Optional[int] = None
    init_b_dec_as_geometric_median: bool = False


@dataclass
class StandardNewTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    l1_penalty: float
    sparsity_warmup_steps: Optional[int]
    init_b_dec_as_geometric_median: bool = False


@dataclass
class AlignedTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    l1_penalty: float
    sparsity_warmup_steps: Optional[int]
    init_b_dec_as_geometric_median: bool = False
    weight_tying: bool = False


@dataclass
class PAnnealTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    initial_sparsity_penalty: float
    sparsity_warmup_steps: Optional[int]
    sparsity_function: str = "Lp^p"
    p_start: float = 1.0
    p_end: float = 0.2
    anneal_start: int = 10000
    anneal_end: Optional[int] = None
    sparsity_queue_length: int = 10
    n_sparsity_updates: int = 10


@dataclass
class AlignedPAnnealTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    initial_sparsity_penalty: float
    sparsity_warmup_steps: Optional[int]
    sparsity_function: str = "Lp^p"
    p_start: float = 1.0
    p_end: float = 0.2
    anneal_start: int = 10000
    anneal_end: Optional[int] = None
    sparsity_queue_length: int = 10
    n_sparsity_updates: int = 10
    init_b_dec_as_geometric_median: bool = False


@dataclass
class TopKTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    k: int
    auxk_alpha: float = 1 / 32
    threshold_beta: float = 0.999
    threshold_start_step: int = 1000  # when to begin tracking the average threshold


@dataclass
class AlignedTopKTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    k: int
    auxk_alpha: float = 1 / 32
    threshold_beta: float = 0.999
    threshold_start_step: int = 1000  # when to begin tracking the average threshold
    homogenous: bool = False


@dataclass
class MatryoshkaBatchTopKTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    k: int
    group_fractions: list[float] = field(
        default_factory=lambda: [
            (1 / 32),
            (1 / 16),
            (1 / 8),
            (1 / 4),
            ((1 / 2) + (1 / 32)),
        ]
    )
    group_weights: Optional[list[float]] = None
    auxk_alpha: float = 1 / 32
    threshold_beta: float = 0.999
    threshold_start_step: int = 1000  # when to begin tracking the average threshold


@dataclass
class GatedTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    l1_penalty: float
    sparsity_warmup_steps: Optional[int]


@dataclass
class JumpReluTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    target_l0: int
    sparsity_warmup_steps: Optional[int]
    sparsity_penalty: float = 1.0
    bandwidth: float = 0.001
    apply_b_dec_to_input: bool = False


@dataclass
class AlignedJumpReluTrainerConfig(BaseTrainerConfig):
    dict_size: int
    seed: int
    lr: float
    target_l0: int
    sparsity_warmup_steps: Optional[int]
    sparsity_penalty: float = 1.0
    bandwidth: float = 0.001
    apply_b_dec_to_input: bool = False


def get_trainer_configs(
    architectures: list[str],
    learning_rates: list[float],
    seeds: list[int],
    activation_dim: int,
    dict_sizes: list[int],
    model_name: str,
    device: str,
    layer: str,
    submodule_name: str,
    steps: int,
    warmup_steps: int = WARMUP_STEPS,
    sparsity_warmup_steps: int = SPARSITY_WARMUP_STEPS,
    decay_start_fraction=DECAY_START_FRACTION,
) -> list[dict]:
    decay_start = int(steps * decay_start_fraction)

    trainer_configs = []

    base_config = {
        "activation_dim": activation_dim,
        "steps": steps,
        "warmup_steps": warmup_steps,
        "decay_start": decay_start,
        "device": device,
        "layer": layer,
        "lm_name": model_name,
        "submodule_name": submodule_name,
    }
    if TrainerType.P_ANNEAL.value in architectures:
        for seed, dict_size, learning_rate, sparsity_penalty in itertools.product(
            seeds, dict_sizes, learning_rates, SPARSITY_PENALTIES.p_anneal
        ):
            config = PAnnealTrainerConfig(
                **base_config,
                trainer=PAnnealTrainer,
                dict_class=AutoEncoder,
                sparsity_warmup_steps=sparsity_warmup_steps,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                initial_sparsity_penalty=sparsity_penalty,
                log_name=f"PAnnealTrainer-{model_name}-{submodule_name}",
            )
            trainer_configs.append(asdict(config))

    if TrainerType.ALIGNED_P_ANNEAL.value in architectures:
        for (
            seed,
            dict_size,
            learning_rate,
            sparsity_penalty,
            init_b_dec_as_geometric_median,
        ) in itertools.product(
            seeds,
            dict_sizes,
            learning_rates,
            SPARSITY_PENALTIES.p_anneal,
            init_b_dec_as_geometric_median_settings,
        ):
            config = AlignedPAnnealTrainerConfig(
                **base_config,
                trainer=AlignedPAnnealTrainer,
                dict_class=AlignedAutoEncoder,
                sparsity_warmup_steps=sparsity_warmup_steps,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                initial_sparsity_penalty=sparsity_penalty,
                log_name=f"AlignedPAnnealTrainer-{model_name}-{submodule_name}",
                init_b_dec_as_geometric_median=init_b_dec_as_geometric_median,
            )
            trainer_configs.append(asdict(config))

    if TrainerType.STANDARD.value in architectures:
        for (
            seed,
            dict_size,
            learning_rate,
            l1_penalty,
            init_b_dec_as_geometric_median,
        ) in itertools.product(
            seeds,
            dict_sizes,
            learning_rates,
            SPARSITY_PENALTIES.standard,
            init_b_dec_as_geometric_median_settings,
        ):
            config = StandardTrainerConfig(
                **base_config,
                trainer=StandardTrainer,
                dict_class=AutoEncoder,
                sparsity_warmup_steps=sparsity_warmup_steps,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                l1_penalty=l1_penalty,
                log_name=f"StandardTrainer-{model_name}-{submodule_name}",
                init_b_dec_as_geometric_median=init_b_dec_as_geometric_median,
            )
            trainer_configs.append(asdict(config))

    if TrainerType.STANDARD_NEW.value in architectures:
        for (
            seed,
            dict_size,
            learning_rate,
            l1_penalty,
            init_b_dec_as_geometric_median,
        ) in itertools.product(
            seeds,
            dict_sizes,
            learning_rates,
            SPARSITY_PENALTIES.standard_new,
            init_b_dec_as_geometric_median_settings,
        ):
            config = StandardNewTrainerConfig(
                **base_config,
                trainer=StandardTrainerAprilUpdate,
                dict_class=AutoEncoder,
                sparsity_warmup_steps=sparsity_warmup_steps,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                l1_penalty=l1_penalty,
                log_name=f"StandardTrainerNew-{model_name}-{submodule_name}",
                init_b_dec_as_geometric_median=init_b_dec_as_geometric_median,
            )
            trainer_configs.append(asdict(config))

    if TrainerType.ALIGNED.value in architectures:
        for (
            seed,
            dict_size,
            learning_rate,
            l1_penalty,
            init_b_dec_as_geometric_median,
            weight_tying,
        ) in itertools.product(
            seeds,
            dict_sizes,
            learning_rates,
            SPARSITY_PENALTIES.aligned,
            init_b_dec_as_geometric_median_settings,
            weight_tying_settings,
        ):
            config = AlignedTrainerConfig(
                **base_config,
                trainer=AlignedTrainer,
                dict_class=AlignedAutoEncoder,
                sparsity_warmup_steps=sparsity_warmup_steps,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                l1_penalty=l1_penalty,
                log_name=f"AlignedTrainer{model_name}-{submodule_name}",
                init_b_dec_as_geometric_median=init_b_dec_as_geometric_median,
                weight_tying=weight_tying,
            )
            trainer_configs.append(asdict(config))

    if TrainerType.GATED.value in architectures:
        for seed, dict_size, learning_rate, l1_penalty in itertools.product(
            seeds, dict_sizes, learning_rates, SPARSITY_PENALTIES.gated
        ):
            config = GatedTrainerConfig(
                **base_config,
                trainer=GatedSAETrainer,
                dict_class=GatedAutoEncoder,
                sparsity_warmup_steps=sparsity_warmup_steps,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                l1_penalty=l1_penalty,
                log_name=f"GatedTrainer-{model_name}-{submodule_name}",
            )
            trainer_configs.append(asdict(config))

    if TrainerType.TOP_K.value in architectures:
        for seed, dict_size, learning_rate, k in itertools.product(
            seeds, dict_sizes, learning_rates, TARGET_L0s
        ):
            config = TopKTrainerConfig(
                **base_config,
                trainer=TopKTrainer,
                dict_class=AutoEncoderTopK,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                k=k,
                log_name=f"TopKTrainer-{model_name}-{submodule_name}",
            )
            trainer_configs.append(asdict(config))

    if TrainerType.ALIGNED_TOP_K.value in architectures:
        for seed, dict_size, learning_rate, k, homogenous in itertools.product(
            seeds, dict_sizes, learning_rates, TARGET_L0s, homogenous_settings
        ):
            config = AlignedTopKTrainerConfig(
                **base_config,
                trainer=AlignedTopKTrainer,
                dict_class=AlignedAutoEncoderTopK,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                k=k,
                log_name=f"TopKTrainer-{model_name}-{submodule_name}",
                homogenous=homogenous,
            )
            trainer_configs.append(asdict(config))

    if TrainerType.BATCH_TOP_K.value in architectures:
        for seed, dict_size, learning_rate, k in itertools.product(
            seeds, dict_sizes, learning_rates, TARGET_L0s
        ):
            config = TopKTrainerConfig(
                **base_config,
                trainer=BatchTopKTrainer,
                dict_class=BatchTopKSAE,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                k=k,
                log_name=f"BatchTopKTrainer-{model_name}-{submodule_name}",
            )
            trainer_configs.append(asdict(config))

    if TrainerType.ALIGNED_BATCH_TOP_K.value in architectures:
        for seed, dict_size, learning_rate, k, homogenous in itertools.product(
            seeds, dict_sizes, learning_rates, TARGET_L0s, homogenous_settings
        ):
            config = AlignedTopKTrainerConfig(
                **base_config,
                trainer=AlignedBatchTopKTrainer,
                dict_class=AlignedBatchTopKSAE,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                k=k,
                log_name=f"AlignedBatchTopKTrainer-{model_name}-{submodule_name}",
                homogenous=homogenous,
            )
            trainer_configs.append(asdict(config))

    if TrainerType.Matryoshka_BATCH_TOP_K.value in architectures:
        for seed, dict_size, learning_rate, k in itertools.product(
            seeds, dict_sizes, learning_rates, TARGET_L0s
        ):
            config = MatryoshkaBatchTopKTrainerConfig(
                **base_config,
                trainer=MatryoshkaBatchTopKTrainer,
                dict_class=MatryoshkaBatchTopKSAE,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                k=k,
                log_name=f"MatryoshkaBatchTopKTrainer-{model_name}-{submodule_name}",
            )
            trainer_configs.append(asdict(config))

    if TrainerType.JUMP_RELU.value in architectures:
        for seed, dict_size, learning_rate, target_l0, apply_b_dec_to_input in itertools.product(
            seeds, dict_sizes, learning_rates, TARGET_L0s, apply_b_dec_to_input_settings
        ):
            config = JumpReluTrainerConfig(
                **base_config,
                trainer=JumpReluTrainer,
                dict_class=JumpReluAutoEncoder,
                sparsity_warmup_steps=sparsity_warmup_steps,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                target_l0=target_l0,
                log_name=f"JumpReluTrainer-{model_name}-{submodule_name}",
                apply_b_dec_to_input=apply_b_dec_to_input,
            )
            trainer_configs.append(asdict(config))

    if TrainerType.ALIGNED_JUMP_RELU.value in architectures:
        for seed, dict_size, learning_rate, target_l0, apply_b_dec_to_input in itertools.product(
            seeds, dict_sizes, learning_rates, TARGET_L0s, apply_b_dec_to_input_settings
        ):
            config = AlignedJumpReluTrainerConfig(
                **base_config,
                trainer=AlignedJumpReluTrainer,
                dict_class=AlignedJumpReluAutoEncoder,
                sparsity_warmup_steps=sparsity_warmup_steps,
                lr=learning_rate,
                dict_size=dict_size,
                seed=seed,
                target_l0=target_l0,
                log_name=f"JumpReluTrainer-{model_name}-{submodule_name}",
                apply_b_dec_to_input=apply_b_dec_to_input,
            )
            trainer_configs.append(asdict(config))

    return trainer_configs
