"""Uses API calls to simulate neuron activations based on an explanation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from enum import Enum
import logging
from typing import Sequence, Union

import numpy as np

from lib.autointerp.neuron_explainer.activations.activation_records import (
    calculate_max_activation,
    format_activation_records,
    format_sequences_for_simulation,
)
from lib.autointerp.neuron_explainer.explanations.explainer import EXPLANATION_PREFIX
from lib.autointerp.neuron_explainer.explanations.explanations import (
    ActivationScale,
    SequenceSimulation,
)
from lib.autointerp.neuron_explainer.explanations.few_shot_examples import (
    FewShotExampleSet,
)
from lib.autointerp.neuron_explainer.explanations.prompt_builder import (
    HarmonyMessage,
    PromptBuilder,
    PromptFormat,
    Role,
)
from lib.autointerp.neuron_explainer.gemma_as_judge import (
    check_unknown_token,
    get_logits,
    get_logits_batch,
    get_logits_with_prefix_cache,
    get_logits_with_prefix_cache_batch,
    get_prefix_cache,
    get_score_logits_batch,
    get_score_logits_with_prefix_cache_batch,
)

logger = logging.getLogger(__name__)


# Our prompts use normalized activation values, which map any range of positive activations to the
# integers from 0 to 10.
MAX_NORMALIZED_ACTIVATION = 10
VALID_ACTIVATION_TOKENS_ORDERED = list(str(i) for i in range(MAX_NORMALIZED_ACTIVATION + 1))
VALID_ACTIVATION_TOKENS = set(VALID_ACTIVATION_TOKENS_ORDERED)


class SimulationType(str, Enum):
    """How to simulate neuron activations. Values correspond to subclasses of NeuronSimulator."""

    ALL_AT_ONCE = "all_at_once"
    """
    Use a single prompt with <unknown> tokens; calculate EVs using logprobs.
    
    Implemented by ExplanationNeuronSimulator.
    """

    ONE_AT_A_TIME = "one_at_a_time"
    """
    Use a separate prompt for each token being simulated; calculate EVs using logprobs.
    
    Implemented by ExplanationTokenByTokenSimulator.
    """

    @classmethod
    def from_string(cls, s: str) -> SimulationType:
        for simulation_type in SimulationType:
            if simulation_type.value == s:
                return simulation_type
        raise ValueError(f"Invalid simulation type: {s}")


def compute_expected_value(
    norm_probabilities_by_distribution_value: OrderedDict[int, float],
) -> float:
    """
    Given a map from distribution values (integers on the range [0, 10]) to normalized
    probabilities, return an expected value for the distribution.
    """
    return np.dot(
        np.array(list(norm_probabilities_by_distribution_value.keys())),
        np.array(list(norm_probabilities_by_distribution_value.values())),
    )


def parse_top_logprobs(top_logprobs: dict[str, float]) -> OrderedDict[int, float]:
    """
    Given a map from tokens to logprobs, return a map from distribution values (integers on the
    range [0, 10]) to unnormalized probabilities (in the sense that they may not sum to 1).
    """
    probabilities_by_distribution_value = OrderedDict()
    for token, logprob in top_logprobs.items():
        if token in VALID_ACTIVATION_TOKENS:
            token_as_int = int(token)
            probabilities_by_distribution_value[token_as_int] = np.exp(logprob)
    return probabilities_by_distribution_value


def parse_score_logits(score_logits) -> OrderedDict[int, float]:
    """
    Given a map from tokens to logprobs, return a map from distribution values (integers on the
    range [0, 10]) to unnormalized probabilities (in the sense that they may not sum to 1).
    """
    probabilities_by_distribution_value = OrderedDict()
    for i in range(10):
        probabilities_by_distribution_value[i] = np.exp(score_logits[i].item())
    return probabilities_by_distribution_value


def compute_predicted_activation_stats_for_token_from_probabilities(
    probabilities_by_distribution_value: dict[str, float],
) -> tuple[OrderedDict[int, float], float]:
    total_p_of_distribution_values = sum(probabilities_by_distribution_value.values())
    norm_probabilities_by_distribution_value = OrderedDict(
        {
            distribution_value: p / total_p_of_distribution_values
            for distribution_value, p in probabilities_by_distribution_value.items()
        }
    )
    expected_value = compute_expected_value(norm_probabilities_by_distribution_value)
    return (
        norm_probabilities_by_distribution_value,
        expected_value,
    )


def compute_predicted_activation_stats_for_token(
    top_logprobs: dict[str, float],
) -> tuple[OrderedDict[int, float], float]:
    probabilities_by_distribution_value = parse_top_logprobs(top_logprobs)
    total_p_of_distribution_values = sum(probabilities_by_distribution_value.values())
    norm_probabilities_by_distribution_value = OrderedDict(
        {
            distribution_value: p / total_p_of_distribution_values
            for distribution_value, p in probabilities_by_distribution_value.items()
        }
    )
    expected_value = compute_expected_value(norm_probabilities_by_distribution_value)
    return (
        norm_probabilities_by_distribution_value,
        expected_value,
    )


# Adapted from tether/tether/core/encoder.py.
def convert_to_byte_array(s: str) -> bytearray:
    byte_array = bytearray()
    assert s.startswith("bytes:"), s
    s = s[6:]
    while len(s) > 0:
        if s[0] == "\\":
            # Hex encoding.
            assert s[1] == "x"
            assert len(s) >= 4
            byte_array.append(int(s[2:4], 16))
            s = s[4:]
        else:
            # Regular ascii encoding.
            byte_array.append(ord(s[0]))
            s = s[1:]
    return byte_array


def handle_byte_encoding(
    response_tokens: Sequence[str], merged_response_index: int
) -> tuple[str, int]:
    """
    Handle the case where the current token is a sequence of bytes. This may involve merging
    multiple response tokens into a single token.
    """
    response_token = response_tokens[merged_response_index]
    if response_token.startswith("bytes:"):
        byte_array = bytearray()
        while True:
            byte_array = convert_to_byte_array(response_token) + byte_array
            try:
                # If we can decode the byte array as utf-8, then we're done.
                response_token = byte_array.decode("utf-8")
                break
            except UnicodeDecodeError:
                # If not, then we need to merge the previous response token into the byte
                # array.
                merged_response_index -= 1
                response_token = response_tokens[merged_response_index]
    return response_token, merged_response_index


def was_token_split(current_token: str, response_tokens: Sequence[str], start_index: int) -> bool:
    """
    Return whether current_token (a token from the subject model) was split into multiple tokens by
    the simulator model (as represented by the tokens in response_tokens). start_index is the index
    in response_tokens at which to begin looking backward to form a complete token. It is usually
    the first token *before* the delimiter that separates the token from the normalized activation,
    barring some unusual cases.

    This mainly happens if the subject model uses a different tokenizer than the simulator model.
    But it can also happen in cases where Unicode characters are split. This function handles both
    cases.
    """
    merged_response_tokens = ""
    merged_response_index = start_index
    while len(merged_response_tokens) < len(current_token):
        response_token = response_tokens[merged_response_index]
        response_token, merged_response_index = handle_byte_encoding(
            response_tokens, merged_response_index
        )
        merged_response_tokens = response_token + merged_response_tokens
        merged_response_index -= 1
    # It's possible that merged_response_tokens is longer than current_token at this point,
    # since the between-lines delimiter may have been merged into the original token. But it
    # should always be the case that merged_response_tokens ends with current_token.
    try:
        assert merged_response_tokens.replace("▁", " ").endswith(current_token)
    except AssertionError as e:
        print(merged_response_tokens)
        print(current_token)
        raise e
    num_merged_tokens = start_index - merged_response_index
    token_was_split = num_merged_tokens > 1
    if token_was_split:
        logger.debug(
            "Warning: token from the subject model was split into 2+ tokens by the simulator model."
        )
    return token_was_split


def convert_logits_tensor_to_dict(tokenizer, logits):
    topk_logprobs = logits.topk(15)
    values = topk_logprobs.values.numpy()
    indices = topk_logprobs.indices
    tokens = tokenizer.convert_ids_to_tokens(indices)
    return dict(zip(tokens, values))


def parse_simulation_response_from_score_logits(
    text: str,
    tokens: list[str],
    response_tokens: list[str],
    token_text_offset,
    score_logits,
) -> SequenceSimulation:
    """
    Parse an API response to a simulation prompt.

    Args:
        response: response from the API
        prompt_format: how the prompt was formatted
        tokens: list of tokens as strings in the sequence where the neuron is being simulated
    """
    # This only works because the sequence "<start>" tokenizes into multiple tokens if it appears in
    # a text sequence in the prompt.
    scoring_start = text.rfind("<start>")
    expected_values = []
    original_sequence_tokens: list[str] = []
    distribution_values: list[list[float]] = []
    distribution_probabilities: list[list[float]] = []
    for i in range(2, len(response_tokens)):
        if len(original_sequence_tokens) == len(tokens):
            # Make sure we haven't hit some sort of off-by-one error.
            # TODO(sbills): Generalize this to handle different tokenizers.
            reached_end = response_tokens[i + 1] == "<" and response_tokens[i + 2] == "end"
            assert reached_end, f"{response_tokens[i-3:i+3]}"
            break
        if token_text_offset[i] >= scoring_start:
            # We're looking for the first token after a tab. This token should be the text
            # "unknown" if hide_activations=True or a normalized activation (0-10) otherwise.
            # If it isn't, that means that the tab is not appearing as a delimiter, but rather
            # as a token, in which case we should move on to the next response token.
            if response_tokens[i - 1] == "\t":
                if response_tokens[i] != "unknown":
                    logger.debug("Ignoring tab token that is not followed by an 'unknown' token.")
                    continue

                # j represents the index of the token in a "token<tab>activation" line, barring
                # one of the unusual cases handled below.
                j = i - 2

                current_token = tokens[len(original_sequence_tokens)]

                if (
                    current_token == response_tokens[j].replace("▁", " ")
                    or check_unknown_token(current_token, response_tokens[j])
                    or was_token_split(current_token, response_tokens, j)
                ):
                    # We're in the normal case where the tokenization didn't throw off the
                    # formatting or in the token-was-split case, which we handle the usual way.
                    current_logits = score_logits[i - 1]
                    probabilities_dict = parse_score_logits(current_logits)
                    (
                        norm_probabilities_by_distribution_value,
                        expected_value,
                    ) = compute_predicted_activation_stats_for_token_from_probabilities(
                        probabilities_dict,
                    )
                    current_distribution_values = list(
                        norm_probabilities_by_distribution_value.keys()
                    )
                    current_distribution_probabilities = list(
                        norm_probabilities_by_distribution_value.values()
                    )
                else:
                    # We're in a case where the tokenization resulted in a newline being folded into
                    # the token. We can't do our usual prediction of activation stats for the token,
                    # since the model did not observe the original token. Instead, we use dummy
                    # values. See the TODO elsewhere in this file about coming up with a better
                    # prompt format that avoids this situation.
                    newline_folded_into_token = "\n" in response_tokens[j]
                    assert (
                        newline_folded_into_token
                    ), f"`{current_token=}` {response_tokens[j-3:j+3]=}"
                    logger.debug(
                        "Warning: newline before a token<tab>activation line was folded into the token"
                    )
                    current_distribution_values = []
                    current_distribution_probabilities = []
                    expected_value = 0.0

                original_sequence_tokens.append(current_token)
                distribution_values.append([float(v) for v in current_distribution_values])
                distribution_probabilities.append(current_distribution_probabilities)
                expected_values.append(expected_value)

    return SequenceSimulation(
        tokens=original_sequence_tokens,
        expected_activations=expected_values,
        activation_scale=ActivationScale.SIMULATED_NORMALIZED_ACTIVATIONS,
        distribution_values=distribution_values,
        distribution_probabilities=distribution_probabilities,
    )


def parse_simulation_response(
    tokenizer,
    text: str,
    tokens: list[str],
    response_tokens: list[str],
    token_text_offset,
    logits,
) -> SequenceSimulation:
    """
    Parse an API response to a simulation prompt.

    Args:
        response: response from the API
        prompt_format: how the prompt was formatted
        tokens: list of tokens as strings in the sequence where the neuron is being simulated
    """
    # This only works because the sequence "<start>" tokenizes into multiple tokens if it appears in
    # a text sequence in the prompt.
    scoring_start = text.rfind("<start>")
    expected_values = []
    original_sequence_tokens: list[str] = []
    distribution_values: list[list[float]] = []
    distribution_probabilities: list[list[float]] = []
    for i in range(2, len(response_tokens)):
        if len(original_sequence_tokens) == len(tokens):
            # Make sure we haven't hit some sort of off-by-one error.
            # TODO(sbills): Generalize this to handle different tokenizers.
            reached_end = response_tokens[i + 1] == "<" and response_tokens[i + 2] == "end"
            assert reached_end, f"{response_tokens[i-3:i+3]}"
            break
        if token_text_offset[i] >= scoring_start:
            # We're looking for the first token after a tab. This token should be the text
            # "unknown" if hide_activations=True or a normalized activation (0-10) otherwise.
            # If it isn't, that means that the tab is not appearing as a delimiter, but rather
            # as a token, in which case we should move on to the next response token.
            if response_tokens[i - 1] == "\t":
                if response_tokens[i] != "unknown":
                    logger.debug("Ignoring tab token that is not followed by an 'unknown' token.")
                    continue

                # j represents the index of the token in a "token<tab>activation" line, barring
                # one of the unusual cases handled below.
                j = i - 2

                current_token = tokens[len(original_sequence_tokens)]

                if (
                    current_token == response_tokens[j].replace("▁", " ")
                    or check_unknown_token(current_token, response_tokens[j])
                    or was_token_split(current_token, response_tokens, j)
                ):
                    # We're in the normal case where the tokenization didn't throw off the
                    # formatting or in the token-was-split case, which we handle the usual way.
                    current_logits = logits[i - 1]
                    current_top_logprobs = convert_logits_tensor_to_dict(tokenizer, current_logits)
                    (
                        norm_probabilities_by_distribution_value,
                        expected_value,
                    ) = compute_predicted_activation_stats_for_token(
                        current_top_logprobs,
                    )
                    current_distribution_values = list(
                        norm_probabilities_by_distribution_value.keys()
                    )
                    current_distribution_probabilities = list(
                        norm_probabilities_by_distribution_value.values()
                    )
                else:
                    # We're in a case where the tokenization resulted in a newline being folded into
                    # the token. We can't do our usual prediction of activation stats for the token,
                    # since the model did not observe the original token. Instead, we use dummy
                    # values. See the TODO elsewhere in this file about coming up with a better
                    # prompt format that avoids this situation.
                    newline_folded_into_token = "\n" in response_tokens[j]
                    assert (
                        newline_folded_into_token
                    ), f"`{current_token=}` {response_tokens[j-3:j+3]=}"
                    logger.debug(
                        "Warning: newline before a token<tab>activation line was folded into the token"
                    )
                    current_distribution_values = []
                    current_distribution_probabilities = []
                    expected_value = 0.0

                original_sequence_tokens.append(current_token)
                distribution_values.append([float(v) for v in current_distribution_values])
                distribution_probabilities.append(current_distribution_probabilities)
                expected_values.append(expected_value)

    return SequenceSimulation(
        tokens=original_sequence_tokens,
        expected_activations=expected_values,
        activation_scale=ActivationScale.SIMULATED_NORMALIZED_ACTIVATIONS,
        distribution_values=distribution_values,
        distribution_probabilities=distribution_probabilities,
    )


class NeuronSimulator(ABC):
    """Abstract base class for simulating neuron behavior."""

    @abstractmethod
    async def simulate(self, tokens: Sequence[str]) -> SequenceSimulation:
        """Simulate the behavior of a neuron based on an explanation."""
        ...


class ExplanationNeuronSimulator(NeuronSimulator):
    """
    Simulate neuron behavior based on an explanation.

    This class uses a few-shot prompt with examples of other explanations and activations. This
    prompt allows us to score all of the tokens at once using a nifty trick involving logprobs.
    """

    def __init__(
        self,
        tokenizer,
        model,
        explanation: str,
        few_shot_example_set: FewShotExampleSet = FewShotExampleSet.ORIGINAL,
        prompt_format: PromptFormat = PromptFormat.INSTRUCTION_FOLLOWING,
        prefix_cache=None,
    ):
        self.tokenizer = tokenizer
        self.model = model
        self.explanation = explanation
        self.few_shot_example_set = few_shot_example_set
        self.prompt_format = prompt_format
        self.prefix_cache = prefix_cache

    def cache_prefix(self):
        prompt_prefix = self.get_prompt_prefix()
        self.prefix_cache = get_prefix_cache(self.model, self.tokenizer, prompt_prefix)

    def simulate_batch_with_cache_prefix(
        self,
        tokens: list[list[str]],
    ) -> list[SequenceSimulation]:
        new_texts = [self.get_prompt_suffix(x) for x in tokens]
        results = []
        for i, new_text in enumerate(new_texts):
            response_tokens, token_text_offset, logits = get_logits_with_prefix_cache(
                self.model, self.tokenizer, prompt=new_text, prefix_cache=self.prefix_cache
            )
            result = parse_simulation_response(
                self.tokenizer, new_text, tokens[i], response_tokens, token_text_offset, logits
            )
            logger.debug("result in score_explanation_by_activations is %s", result)
            results.append(result)

        return results

    def simulate_batch_with_cache_prefix_option_2(
        self,
        tokens: list[list[str]],
    ) -> list[SequenceSimulation]:
        new_texts = [self.get_prompt_suffix(x) for x in tokens]
        response_tokens, token_text_offset, logits = get_logits_with_prefix_cache_batch(
            self.model, self.tokenizer, prompts=new_texts, prefix_cache=self.prefix_cache
        )
        results = []
        for i, new_text in enumerate(new_texts):
            result = parse_simulation_response(
                self.tokenizer,
                new_text,
                tokens[i],
                response_tokens[i],
                token_text_offset[i],
                logits[i],
            )
            logger.debug("result in score_explanation_by_activations is %s", result)
            results.append(result)
        return results

    def simulate_batch_legacy(
        self,
        tokens: list[list[str]],
    ) -> list[SequenceSimulation]:
        if self.prefix_cache is not None:
            prompts = [self.get_prompt_suffix(x) for x in tokens]
            response_tokens, token_text_offset, logits = get_logits_with_prefix_cache_batch(
                self.model, self.tokenizer, prompts=prompts, prefix_cache=self.prefix_cache
            )
        else:
            prompts = [self.make_simulation_prompt(x) for x in tokens]
            response_tokens, token_text_offset, logits = get_logits_batch(
                self.model, self.tokenizer, prompts=prompts
            )
        results = []
        for i, prompt in enumerate(prompts):
            result = parse_simulation_response(
                self.tokenizer,
                prompt,
                tokens[i],
                response_tokens[i],
                token_text_offset[i],
                logits[i],
            )
            logger.debug("result in score_explanation_by_activations is %s", result)
            results.append(result)
        return results

    def simulate_batch(
        self,
        tokens: list[list[str]],
    ) -> list[SequenceSimulation]:
        if self.prefix_cache is not None:
            prompts = [self.get_prompt_suffix(x) for x in tokens]
            response_tokens, token_text_offset, logits = get_score_logits_with_prefix_cache_batch(
                self.model, self.tokenizer, prompts=prompts, prefix_cache=self.prefix_cache
            )
        else:
            prompts = [self.make_simulation_prompt(x) for x in tokens]
            response_tokens, token_text_offset, logits = get_score_logits_batch(
                self.model, self.tokenizer, prompts=prompts
            )
        results = []
        for i, prompt in enumerate(prompts):
            result = parse_simulation_response_from_score_logits(
                prompt, tokens[i], response_tokens[i], token_text_offset[i], logits[i]
            )
            logger.debug("result in score_explanation_by_activations is %s", result)
            results.append(result)
        return results

    async def simulate(
        self,
        tokens: Sequence[str],
    ) -> SequenceSimulation:
        prompt = self.make_simulation_prompt(tokens)

        response_tokens, token_text_offset, logits = get_logits(
            self.model, self.tokenizer, prompt=prompt
        )
        result = parse_simulation_response(
            self.tokenizer, prompt, tokens, response_tokens, token_text_offset, logits
        )
        logger.debug("result in score_explanation_by_activations is %s", result)
        return result

    # TODO(sbills): The current token<tab>activation format can result in improper tokenization.
    # In particular, if the token is itself a tab, we may get a single "\t\t" token rather than two
    # "\t" tokens. Consider using a separator that does not appear in any multi-character tokens.
    def make_simulation_prompt(
        self, tokens: Sequence[str], return_common_prefix: bool = False
    ) -> Union[str, list[HarmonyMessage]]:
        """Create a few-shot prompt for predicting neuron activations for the given tokens."""

        # TODO(sbills): The prompts in this file are subtly different from the ones in explainer.py.
        # Consider reconciling them.
        prompt_builder = PromptBuilder()
        prompt_builder.add_message(
            Role.SYSTEM,
            """We're studying neurons in a neural network.
Each neuron looks for some particular thing in a short document.
Look at summary of what the neuron does, and try to predict how it will fire on each token.

The activation format is token<tab>activation, activations go from 0 to 9, "unknown" indicates an unknown activation. Most activations will be 0.
""",
        )

        few_shot_examples = self.few_shot_example_set.get_examples()
        for i, example in enumerate(few_shot_examples):
            prompt_builder.add_message(
                Role.USER,
                f"\n\nNeuron {i + 1}\nExplanation of neuron {i + 1} behavior: {EXPLANATION_PREFIX} "
                f"{example.explanation}",
            )
            formatted_activation_records = format_activation_records(
                example.activation_records,
                calculate_max_activation(example.activation_records),
                start_indices=example.first_revealed_activation_indices,
            )
            prompt_builder.add_message(
                Role.ASSISTANT, f"\nActivations: {formatted_activation_records}\n"
            )

        if return_common_prefix:
            return prompt_builder.build(self.prompt_format, add_end_of_prompt=True)
        else:
            prompt_builder.add_message(
                Role.USER,
                f"\n\nNeuron {len(few_shot_examples) + 1}\nExplanation of neuron "
                f"{len(few_shot_examples) + 1} behavior: {EXPLANATION_PREFIX} "
                f"{self.explanation.strip()}",
            )

            prompt_builder.add_message(
                Role.ASSISTANT, f"\nActivations: {format_sequences_for_simulation([tokens])}"
            )

            return prompt_builder.build(self.prompt_format, add_end_of_prompt=True)

    def get_prompt_prefix(self):
        prompt_builder = PromptBuilder()
        prompt_builder.add_message(
            Role.SYSTEM,
            """We're studying neurons in a neural network.
Each neuron looks for some particular thing in a short document.
Look at summary of what the neuron does, and try to predict how it will fire on each token.

The activation format is token<tab>activation, activations go from 0 to 9, "unknown" indicates an unknown activation. Most activations will be 0.
""",
        )
        few_shot_examples = self.few_shot_example_set.get_examples()
        for i, example in enumerate(few_shot_examples):
            prompt_builder.add_message(
                Role.USER,
                f"\n\nNeuron {i + 1}\nExplanation of neuron {i + 1} behavior: {EXPLANATION_PREFIX} "
                f"{example.explanation}",
            )
            formatted_activation_records = format_activation_records(
                example.activation_records,
                calculate_max_activation(example.activation_records),
                start_indices=example.first_revealed_activation_indices,
            )
            prompt_builder.add_message(
                Role.ASSISTANT, f"\nActivations: {formatted_activation_records}\n"
            )
        return prompt_builder.build(self.prompt_format, add_end_of_prompt=False) + "\t"

    def get_prompt_suffix(self, tokens: list[str]):
        prompt_builder = PromptBuilder()
        few_shot_examples = self.few_shot_example_set.get_examples()
        prompt_builder.add_message(
            Role.SYSTEM,
            """""",
        )
        prompt_builder.add_message(
            Role.USER,
            f"\n\nNeuron {len(few_shot_examples) + 1}\nExplanation of neuron "
            f"{len(few_shot_examples) + 1} behavior: {EXPLANATION_PREFIX} "
            f"{self.explanation.strip()}",
        )

        prompt_builder.add_message(
            Role.ASSISTANT, f"\nActivations: {format_sequences_for_simulation([tokens])}"
        )

        return prompt_builder.build(self.prompt_format, add_end_of_prompt=True)


def get_simulation_prompt_prefix():
    prompt_builder = PromptBuilder()
    prompt_builder.add_message(
        Role.SYSTEM,
        """We're studying neurons in a neural network.
Each neuron looks for some particular thing in a short document.
Look at summary of what the neuron does, and try to predict how it will fire on each token.

The activation format is token<tab>activation, activations go from 0 to 9, "unknown" indicates an unknown activation. Most activations will be 0.
""",
    )
    few_shot_examples = FewShotExampleSet.ORIGINAL.get_examples()
    for i, example in enumerate(few_shot_examples):
        prompt_builder.add_message(
            Role.USER,
            f"\n\nNeuron {i + 1}\nExplanation of neuron {i + 1} behavior: {EXPLANATION_PREFIX} "
            f"{example.explanation}",
        )
        formatted_activation_records = format_activation_records(
            example.activation_records,
            calculate_max_activation(example.activation_records),
            start_indices=example.first_revealed_activation_indices,
        )
        prompt_builder.add_message(
            Role.ASSISTANT, f"\nActivations: {formatted_activation_records}\n"
        )
    return prompt_builder.build(PromptFormat.INSTRUCTION_FOLLOWING, add_end_of_prompt=False) + "\t"


def load_simulator_prefix_cache(model, tokenizer):
    prompt_prefix = get_simulation_prompt_prefix()
    return get_prefix_cache(model, tokenizer, prompt_prefix)
