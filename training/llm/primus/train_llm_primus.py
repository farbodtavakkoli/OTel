import argparse
import json
import logging
import os
import random
import shutil
import subprocess

from dotenv import load_dotenv

load_dotenv("dev.env")

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# gfx942 = MI300X / MI325X, gfx950 = MI350X / MI355X; the tuned reference configs differ per arch.
ARCH_ALIASES = {
    "MI300X": "MI300X", "MI325X": "MI300X",
    "MI350X": "MI355X", "MI355X": "MI355X",
}

RECIPE_DIR = os.path.dirname(os.path.abspath(__file__))
# Where --work-dir is mounted in container mode. The Primus checkpoint hook also
# writes the converted base checkpoint under /data.
CONTAINER_DATA_DIR = "/data"
DATASET_SUBDIR = "otel_dataset"
# Primus's install hook upgrades some packages without a version bound on every
# launch; pip reads these pins through PIP_CONSTRAINT. What has to be pinned
# depends on the image release, so the file is chosen from the --image tag.
PIP_CONSTRAINTS = os.path.join(RECIPE_DIR, "pip_constraints_primus.txt")
PIP_CONSTRAINTS_BY_RELEASE = {
    "v26.5": os.path.join(RECIPE_DIR, "pip_constraints_primus_v26.5.txt"),
}


def constraints_for(image):
    """Return the pins file for an image such as rocm/primus:v26.5-pytorch2.12-te2.15."""
    tag = image.rsplit(":", 1)[-1] if ":" in image else ""
    for release, path in PIP_CONSTRAINTS_BY_RELEASE.items():
        if tag == release or tag.startswith(release + "-") or tag.startswith(release + "."):
            return path
    return PIP_CONSTRAINTS


def parse_args():
    parser = argparse.ArgumentParser(description="AMD Primus SFT/LoRA post-training launcher")

    parser.add_argument("--config", default=None,
                        help="explicit path to a Primus YAML; overrides --method/--arch")
    parser.add_argument("--method", default="sft", choices=["sft", "lora"])
    parser.add_argument("--arch", default="MI300X", choices=sorted(ARCH_ALIASES))

    parser.add_argument("--mode", default="container", choices=["container", "direct", "slurm"],
                        help="container = run inside the ROCm image (recommended); "
                             "direct = bare metal or already inside a container")
    parser.add_argument("--image", default="rocm/primus:v26.10",
                        help="ROCm training image for --mode container; in every mode its tag "
                             "selects the package pins, so name the image you are running in")
    parser.add_argument("--cli", default="./primus-cli",
                        help="path to primus-cli (a clone often exposes ./runner/primus-cli)")

    # Common key=value overrides; anything else goes through --extra.
    parser.add_argument("--data-path", default="data/OTel_LLM_sample_10.jsonl",
                        help="chat JSONL ({\"messages\": [...]} per line) to train on")
    parser.add_argument("--work-dir", default="primus_work",
                        help="host folder for the prepared dataset; mounted at /data in container mode")
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="share of rows held out for validation (0 disables validation)")
    parser.add_argument("--split-seed", type=int, default=5678)
    parser.add_argument("--train-iters", type=int, default=None)
    parser.add_argument("--global-batch-size", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--finetune-lr", type=float, default=None)
    parser.add_argument("--log-file", default=None, help="write the training log here")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="everything after --extra is forwarded verbatim to primus-cli")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_config(args):
    if args.config:
        return args.config

    local = f"configs/{ARCH_ALIASES[args.arch]}/qwen3_32b_{args.method}_posttrain.yaml"
    if os.path.exists(local):
        return local

    # Fall back to the reference configs inside a Primus checkout.
    return (f"./examples/megatron_bridge/configs/{ARCH_ALIASES[args.arch]}/"
            f"qwen3_32b_{args.method}_posttrain.yaml")


def read_row_offsets(data_path):
    """Validate every row and return the byte offset of each, without keeping the text."""
    offsets = []
    with open(data_path, "rb") as handle:
        number = 0
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            number += 1
            if not line.strip():
                continue
            try:
                messages = json.loads(line).get("messages")
            except (json.JSONDecodeError, AttributeError) as error:
                raise SystemExit(f"{data_path} line {number}: not a JSON object ({error})")
            if (
                not isinstance(messages, list)
                or len(messages) < 2
                or not isinstance(messages[-1], dict)
                or messages[-1].get("role") != "assistant"
            ):
                raise SystemExit(
                    f"{data_path} line {number}: expected \"messages\" with at least one turn "
                    "before a final assistant turn"
                )
            offsets.append(offset)
    return offsets


def prepare_dataset(args):
    """Split --data-path into the training.jsonl / validation.jsonl the recipe reads."""
    if not 0 <= args.val_fraction < 1:
        raise SystemExit(f"--val-fraction must be at least 0 and below 1, got {args.val_fraction}")

    offsets = read_row_offsets(args.data_path)
    if not offsets:
        raise SystemExit(f"{args.data_path} has no rows")
    val_count = 0
    if args.val_fraction > 0:
        if len(offsets) < 2:
            raise SystemExit(
                f"{args.data_path} has 1 row; a validation split needs at least 2. "
                "Add data or pass --val-fraction 0."
            )
        val_count = min(max(round(len(offsets) * args.val_fraction), 1), len(offsets) - 1)

    # The trainer reads rows in file order, so shuffle here.
    random.Random(args.split_seed).shuffle(offsets)
    splits = {"training.jsonl": offsets[val_count:], "validation.jsonl": offsets[:val_count]}

    dataset_dir = os.path.join(os.path.abspath(args.work_dir), DATASET_SUBDIR)
    if args.dry_run:
        return dataset_dir
    os.makedirs(dataset_dir, exist_ok=True)
    with open(args.data_path, "rb") as source:
        for name, split in splits.items():
            path = os.path.join(dataset_dir, name)
            if not split:
                if os.path.exists(path):
                    os.remove(path)
                continue
            with open(path, "wb") as target:
                for offset in split:
                    source.seek(offset)
                    target.write(source.readline().rstrip(b"\r\n") + b"\n")
    logger.info("dataset: %d training / %d validation rows in %s", len(offsets) - val_count, val_count, dataset_dir)
    return dataset_dir


def check_env(args):
    if shutil.which("rocm-smi") is None:
        logger.warning("rocm-smi not found - Primus targets AMD Instinct GPUs on ROCm >= 7.0")
    else:
        subprocess.call(["rocm-smi", "--showproductname"])

    if not os.getenv("HF_TOKEN"):
        logger.warning("HF_TOKEN not set - gated model/tokenizer downloads will fail")


def build_command(args, config, dataset_dir):
    cmd = [args.cli, args.mode]
    env = dict(os.environ)
    # Primus's checkpoint hook resolves a relative config path against its own folder.
    if os.path.exists(config):
        config = os.path.abspath(config)
    image_constraints = constraints_for(args.image)
    constraints = os.getenv("PIP_CONSTRAINT") or image_constraints

    if args.mode == "container":
        cmd += ["--image", args.image]
        # The container does not inherit the host environment; pass the token in.
        if os.getenv("HF_TOKEN"):
            cmd += ["--env", f"HF_TOKEN={os.environ['HF_TOKEN']}"]
        # This folder holds the recipe module and the configs; mount it at the same path.
        cmd += ["--volume", f"{RECIPE_DIR}:{RECIPE_DIR}", "--env", f"PYTHONPATH={RECIPE_DIR}"]
        cmd += ["--env", f"PIP_CONSTRAINT={image_constraints}"]
        cmd += ["--volume", f"{os.path.abspath(args.work_dir)}:{CONTAINER_DATA_DIR}"]
        dataset_root = f"{CONTAINER_DATA_DIR}/{DATASET_SUBDIR}"
    else:
        # otel_recipes must be importable by the training process.
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [RECIPE_DIR, env.get("PYTHONPATH")]))
        env["PIP_CONSTRAINT"] = constraints
        dataset_root = dataset_dir

    if args.log_file:
        cmd += ["--", "--log_file", args.log_file]

    cmd += ["--", "train", "posttrain", "--config", config]

    overrides = {
        "otel_dataset_root": dataset_root,
        "train_iters": args.train_iters,
        "global_batch_size": args.global_batch_size,
        "micro_batch_size": args.micro_batch_size,
        "seq_length": args.seq_length,
        "finetune_lr": args.finetune_lr,
    }
    for key, value in overrides.items():
        if value is not None:
            cmd.append(f"{key}={value}")

    if args.method == "lora":
        cmd.append("peft=lora")

    cmd += args.extra
    return cmd, env


def main():
    args = parse_args()
    config = resolve_config(args)

    check_env(args)

    if not os.path.exists(config) and args.mode != "container":
        logger.warning("config not found on this host: %s", config)
        logger.warning("run from a Primus checkout, or pass --config explicitly")

    dataset_dir = prepare_dataset(args)
    cmd, env = build_command(args, config, dataset_dir)
    logger.info("method=%s arch=%s mode=%s", args.method, args.arch, args.mode)
    logger.info("config=%s", config)
    logger.info("launching: %s", " ".join(cmd))

    if args.dry_run:
        return

    raise SystemExit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
