import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    GenerationConfig,
)

torch._dynamo.config.disable = True

if torch.cuda.is_available():
    DEVICE = "auto"
else:
    DEVICE = "cpu"

MODEL_PATH = "google/gemma-3-27b-it"


def load_model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        device_map=DEVICE,
        local_files_only=True,
    )
    model.requires_grad_(False)
    return model


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.eos_token is None:
        tokenizer.eos_token = "<|endoftext|>"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token

    if tokenizer.chat_template is None:
        tokenizer.chat_template = "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    return tokenizer


def chat(model, tokenizer, messages, **kwargs):
    generation_config = GenerationConfig(**kwargs)
    generation_config.pad_token_id = tokenizer.pad_token_id

    tokenized_instructions = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )

    generation_toks = model.generate(
        tokenized_instructions.to(model.device),
        generation_config=generation_config,
    )

    generation_toks = generation_toks[0, tokenized_instructions.shape[-1] :]

    return tokenizer.decode(generation_toks, skip_special_tokens=True).strip()


def make_batch_request(
    model: AutoModelForCausalLM, tokenizer: AutoTokenizer, chats: list[list[dict]], **kwargs
) -> list[str]:
    generation_config = GenerationConfig(**kwargs)
    generation_config.pad_token_id = tokenizer.pad_token_id

    tokenized_instructions = tokenizer.apply_chat_template(
        chats, tokenize=True, add_generation_prompt=True, return_tensors="pt", padding=True
    )

    generation_toks = model.generate(
        tokenized_instructions.to(model.device),
        generation_config=generation_config,
    )

    generation_toks = generation_toks[:, tokenized_instructions.shape[-1] :]

    return [
        tokenizer.decode(answer, skip_special_tokens=True).strip() for answer in generation_toks
    ]


def get_logits(model, tokenizer, prompt):
    tokens = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    response_tokens = tokenizer.convert_ids_to_tokens(tokens["input_ids"][0])
    token_text_offset = tokens["offset_mapping"][0][:, 0]
    return response_tokens, token_text_offset, model(**tokens).logits[0]


def get_logits_batch(model, tokenizer, prompts):
    tokens = tokenizer(prompts, return_tensors="pt", return_offsets_mapping=True, padding=True)
    logits = model(**tokens).logits
    response_tokens = [tokenizer.convert_ids_to_tokens(x) for x in tokens["input_ids"]]
    token_text_offset = tokens["offset_mapping"][:, :, 0]
    return response_tokens, token_text_offset, logits


def check_unknown_token(model_token, gemma_token):
    return (model_token == " \x97" or model_token == "\x97") and gemma_token == "<0x97>"


def get_prefix_cache(model, tokenizer, prompt_prefix):
    tokens = tokenizer(prompt_prefix, return_tensors="pt")
    prompt_cache = model(**tokens, use_cache=True).past_key_values
    return prompt_cache


def clone_past_key_values(past_key_values):
    return DynamicCache((k.clone(), v.clone()) for k, v in past_key_values)


def clone_and_expand_past_key_values(past_key_values, number_of_copies: int = 1):
    return DynamicCache(
        (
            k.clone().expand(number_of_copies, -1, -1, -1),
            v.clone().expand(number_of_copies, -1, -1, -1),
        )
        for k, v in past_key_values
    )


def get_logits_with_prefix_cache(model, tokenizer, prompt, prefix_cache):
    safe_cache = clone_past_key_values(prefix_cache)  # Model changes cache inplace!
    tokens = tokenizer(
        prompt, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False
    )
    response_tokens = tokenizer.convert_ids_to_tokens(tokens["input_ids"][0])
    token_text_offset = tokens["offset_mapping"][0][:, 0]
    return (
        response_tokens,
        token_text_offset,
        model(tokens["input_ids"], past_key_values=safe_cache, use_cache=True).logits[0],
    )


def get_logits_with_prefix_cache_batch(model, tokenizer, prompts, prefix_cache):
    safe_cache = clone_and_expand_past_key_values(
        prefix_cache, number_of_copies=len(prompts)
    )  # Model changes cache inplace!
    tokens = tokenizer(
        prompts,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=False,
        padding=True,
        padding_side="right",
    )
    logits = model(tokens["input_ids"], past_key_values=safe_cache, use_cache=True).logits
    response_tokens = [tokenizer.convert_ids_to_tokens(x) for x in tokens["input_ids"]]
    token_text_offset = tokens["offset_mapping"][:, :, 0]
    return response_tokens, token_text_offset, logits


MAX_NORMALIZED_ACTIVATION = 9
VALID_ACTIVATION_TOKENS_ORDERED = list(str(i) for i in range(MAX_NORMALIZED_ACTIVATION + 1))


def get_score_logits_with_prefix_cache_batch(model, tokenizer, prompts, prefix_cache):
    safe_cache = clone_and_expand_past_key_values(
        prefix_cache, number_of_copies=len(prompts)
    )  # Model changes cache inplace!
    tokens = tokenizer(
        prompts,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=False,
        padding=True,
        padding_side="right",
    )
    token_ids_from_0_to_9 = tokenizer.convert_tokens_to_ids(VALID_ACTIVATION_TOKENS_ORDERED)
    logits = model(tokens["input_ids"], past_key_values=safe_cache, use_cache=True).logits[
        :, :, token_ids_from_0_to_9
    ]
    response_tokens = [tokenizer.convert_ids_to_tokens(x) for x in tokens["input_ids"]]
    token_text_offset = tokens["offset_mapping"][:, :, 0]
    return response_tokens, token_text_offset, logits


def get_score_logits_batch(model, tokenizer, prompts):
    tokens = tokenizer(prompts, return_tensors="pt", return_offsets_mapping=True, padding=True)
    token_ids_from_0_to_9 = tokenizer.convert_tokens_to_ids(VALID_ACTIVATION_TOKENS_ORDERED)
    logits = model(**tokens).logits[:, :, token_ids_from_0_to_9]
    response_tokens = [tokenizer.convert_ids_to_tokens(x) for x in tokens["input_ids"]]
    token_text_offset = tokens["offset_mapping"][:, :, 0]
    return response_tokens, token_text_offset, logits
