"""Megatron-Bridge recipe that fine-tunes on OTel chat JSONL instead of SQuAD.

The stock Megatron-Bridge fine-tuning recipes (for example ``qwen.qwen3``) build
their dataset with ``default_squad_config`` and take no dataset argument, so
Primus cannot point them at other data. This recipe calls a stock recipe for
everything else (model, optimizer, PEFT, checkpointing) and then swaps the
dataset for this repo's ``{"messages": [...]}`` rows.

Each row is rendered with the model's chat template into the prompt/answer
pairs that the SQuAD path already feeds to Megatron-Bridge: the prompt is the
conversation up to the last assistant turn plus the generation prompt, the
answer is that turn as the template renders it, and the loss covers the answer
only. Megatron-Bridge's own
chat dataset is not used because it puts the loss on every token when the chat
template has no ``{% generation %}`` block, which Qwen3's does not.

Select it from a Primus experiment YAML, under ``modules.post_trainer.overrides``:

    recipe: otel_recipes.chat_sft
    flavor: otel_chat_finetune_config
    otel_base_recipe: qwen.qwen3
    otel_base_flavor: qwen3_32b_finetune_config
    otel_dataset_root: /data/otel_dataset

``otel_dataset_root`` must be writable and hold ``training.jsonl`` and,
optionally, ``validation.jsonl``; ``train_llm_primus.py`` writes both. This
folder has to be on ``PYTHONPATH`` in the training process.
"""

import dataclasses
import fcntl
import importlib
import json
import logging
import os
import tempfile

logger = logging.getLogger(__name__)

BASE_RECIPE_KEY = "otel_base_recipe"
BASE_FLAVOR_KEY = "otel_base_flavor"
DATASET_ROOT_KEY = "otel_dataset_root"

TRAIN_FILE = "training.jsonl"
VALIDATION_FILE = "validation.jsonl"
RENDERED_DIR = "rendered"
# The dataset joins prompt and answer with this template; the default has a space.
PROMPT_TEMPLATE = "{input}{output}"


def render_chat_row(messages, tokenizer):
    """Split one conversation into (prompt, answer) text using the chat template.

    The prompt is the template's rendering up to and including the generation
    prompt. The answer is everything the template renders after that for the
    last assistant turn, minus the closing EOS token, which the dataset appends
    again. For Qwen3 the answer therefore starts with the empty ``<think>``
    block its template gives an assistant turn.
    """
    if (
        not isinstance(messages, list)
        or len(messages) < 2
        or not isinstance(messages[-1], dict)
        or messages[-1].get("role") != "assistant"
    ):
        raise ValueError("a row needs at least one turn before a final assistant turn")
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False).rstrip()
    eos = tokenizer.eos_token or ""
    if not rendered.startswith(prompt) or not eos or not rendered.endswith(eos):
        raise ValueError(
            "otel_recipes.chat_sft cannot split this tokenizer's chat template into "
            "prompt + answer + EOS: the rendered conversation must start with the "
            f"generation prompt and end with the EOS token {eos!r}. "
            f"It ends with {rendered[-40:]!r}."
        )
    return prompt, rendered[len(prompt) : -len(eos)]


def render_split(source_path, target_path, tokenizer, seq_length):
    """Render one chat JSONL split to prompt/answer JSONL. Returns rows kept."""
    stamp = {
        "source_size": os.path.getsize(source_path),
        "source_mtime": os.path.getmtime(source_path),
        "seq_length": seq_length,
        "tokenizer": tokenizer.name_or_path,
    }
    stamp_path = target_path + ".stamp"
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)

    # Every rank runs the recipe. The lock lets the first one render and the
    # rest reuse its output, so no rank rewrites a file another is reading.
    with open(target_path + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        if os.path.isfile(target_path) and os.path.isfile(stamp_path):
            with open(stamp_path, encoding="utf-8") as handle:
                previous = json.load(handle)
            if {key: previous.get(key) for key in stamp} == stamp:
                return previous["rows"]

        kept, dropped = 0, 0
        out = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target_dir, delete=False)
        try:
            with out, open(source_path, encoding="utf-8") as source:
                for number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    try:
                        prompt, answer = render_chat_row(json.loads(line)["messages"], tokenizer)
                    except (ValueError, KeyError, TypeError) as error:
                        raise ValueError(f"{source_path} line {number}: {error}") from error
                    # +1 for the EOS token the dataset appends. Over-length rows are
                    # dropped: truncating the prompt would cut the generation prompt.
                    tokens = len(tokenizer(prompt + answer, add_special_tokens=False)["input_ids"]) + 1
                    if tokens > seq_length:
                        dropped += 1
                        continue
                    out.write(json.dumps({"input": prompt, "output": answer}, ensure_ascii=False) + "\n")
                    kept += 1
        except BaseException:
            os.unlink(out.name)
            raise

        # Megatron-Bridge caches a line index next to the file; it is stale now.
        for name in os.listdir(target_dir):
            if name.startswith(os.path.basename(target_path) + ".idx"):
                os.remove(os.path.join(target_dir, name))
        os.replace(out.name, target_path)
        with open(stamp_path, "w", encoding="utf-8") as handle:
            json.dump({**stamp, "rows": kept}, handle)

    logger.info("rendered %s: kept %d rows, dropped %d longer than %d tokens", source_path, kept, dropped, seq_length)
    return kept


def otel_chat_finetune_config(**kwargs):
    """Return the base recipe's ConfigContainer with the OTel chat dataset."""
    from megatron.bridge.training.config import DataloaderConfig, FinetuningDatasetConfig
    from primus.backends.megatron_bridge.config_utils import auto_filter_and_call
    from transformers import AutoTokenizer

    base_recipe = kwargs.pop(BASE_RECIPE_KEY, None)
    base_flavor = kwargs.pop(BASE_FLAVOR_KEY, None)
    dataset_root = kwargs.pop(DATASET_ROOT_KEY, None)
    # Primus passes the whole module config; these two name this recipe.
    kwargs.pop("recipe", None)
    kwargs.pop("flavor", None)

    missing = [
        key
        for key, value in ((BASE_RECIPE_KEY, base_recipe), (BASE_FLAVOR_KEY, base_flavor), (DATASET_ROOT_KEY, dataset_root))
        if not value
    ]
    if missing:
        raise ValueError(f"otel_recipes.chat_sft needs these overrides: {', '.join(missing)}")

    train_source = os.path.join(dataset_root, TRAIN_FILE)
    if not os.path.isfile(train_source):
        raise FileNotFoundError(
            f"{train_source} not found. {DATASET_ROOT_KEY} must contain {TRAIN_FILE}; "
            "train_llm_primus.py writes it from --data-path."
        )

    module = importlib.import_module(f"megatron.bridge.recipes.{base_recipe}")
    # The base recipe rejects keys it does not know; Primus' helper drops them.
    config = auto_filter_and_call(getattr(module, base_flavor), kwargs)

    base = config.dataset
    seq_length = base.seq_length
    global_batch_size = config.train.global_batch_size
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer.tokenizer_model)

    # One folder per tokenizer and sequence length, so runs with other settings
    # keep their own rendering.
    tokenizer_name = os.path.basename(str(config.tokenizer.tokenizer_model).rstrip("/"))
    rendered_root = os.path.join(dataset_root, RENDERED_DIR, f"{tokenizer_name}-seq{seq_length}")
    train_rows = render_split(train_source, os.path.join(rendered_root, TRAIN_FILE), tokenizer, seq_length)
    # The batch sampler drops incomplete global batches, so a split smaller than
    # one global batch yields nothing and the data iterator never returns.
    if train_rows < global_batch_size:
        raise ValueError(
            f"{train_rows} training rows fit in seq_length={seq_length}, fewer than "
            f"global_batch_size={global_batch_size}. Add data or lower global_batch_size."
        )

    do_validation = False
    validation_source = os.path.join(dataset_root, VALIDATION_FILE)
    if os.path.isfile(validation_source):
        validation_rows = render_split(
            validation_source, os.path.join(rendered_root, VALIDATION_FILE), tokenizer, seq_length
        )
        do_validation = validation_rows >= global_batch_size
        if not do_validation:
            logger.warning(
                "validation disabled: %d rows, fewer than global_batch_size=%d", validation_rows, global_batch_size
            )

    dataloader_settings = {
        field.name: getattr(base, field.name)
        for field in dataclasses.fields(DataloaderConfig)
        if hasattr(base, field.name)
    }
    dataset_kwargs = dict(getattr(base, "dataset_kwargs", None) or {})
    dataset_kwargs["prompt_template"] = PROMPT_TEMPLATE

    config.dataset = FinetuningDatasetConfig(
        dataset_root=rendered_root,
        seq_length=seq_length,
        seed=base.seed,
        packed_sequence_specs=getattr(base, "packed_sequence_specs", None),
        dataset_kwargs=dataset_kwargs,
        do_validation=do_validation,
        do_test=False,
        **dataloader_settings,
    )
    return config
