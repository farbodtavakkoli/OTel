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


def parse_args():
    parser = argparse.ArgumentParser(description="AMD Primus SFT/LoRA post-training launcher")

    parser.add_argument("--config", default=None,
                        help="explicit path to a Primus YAML; overrides --method/--arch")
    parser.add_argument("--method", default="sft", choices=["sft", "lora"])
    parser.add_argument("--arch", default="MI300X", choices=sorted(ARCH_ALIASES))

    parser.add_argument("--mode", default="container", choices=["container", "direct", "slurm"],
                        help="container = run inside the ROCm image (recommended); "
                             "direct = bare metal or already inside a container")
    parser.add_argument("--image", default="rocm/primus:v26.5",
                        help="ROCm training image, used when --mode container")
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


def prepare_dataset(args):
    """Split --data-path into the training.jsonl / validation.jsonl the recipe reads."""
    with open(args.data_path, encoding="utf-8") as handle:
        rows = [line for line in handle if line.strip()]
    for number, line in enumerate(rows, start=1):
        messages = json.loads(line).get("messages")
        if not messages or messages[-1].get("role") != "assistant":
            raise SystemExit(f"{args.data_path} line {number}: expected \"messages\" ending with an assistant turn")

    random.Random(args.split_seed).shuffle(rows)
    val_count = min(round(len(rows) * args.val_fraction), len(rows) - 1)
    if args.val_fraction > 0:
        val_count = max(val_count, 1)
    splits = {"training.jsonl": rows[val_count:], "validation.jsonl": rows[:val_count]}

    dataset_dir = os.path.join(os.path.abspath(args.work_dir), DATASET_SUBDIR)
    if args.dry_run:
        return dataset_dir
    os.makedirs(dataset_dir, exist_ok=True)
    for name, split in splits.items():
        path = os.path.join(dataset_dir, name)
        if split:
            with open(path, "w", encoding="utf-8") as handle:
                handle.writelines(line if line.endswith("\n") else line + "\n" for line in split)
        elif os.path.exists(path):
            os.remove(path)
    logger.info("dataset: %d training / %d validation rows in %s", len(rows) - val_count, val_count, dataset_dir)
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

    if args.mode == "container":
        cmd += ["--image", args.image]
        # The container does not inherit the host environment; pass the token in.
        if os.getenv("HF_TOKEN"):
            cmd += ["--env", f"HF_TOKEN={os.environ['HF_TOKEN']}"]
        # This folder holds the recipe module and the configs; mount it at the same path.
        cmd += ["--volume", RECIPE_DIR, "--env", f"PYTHONPATH={RECIPE_DIR}"]
        cmd += ["--volume", f"{os.path.abspath(args.work_dir)}:{CONTAINER_DATA_DIR}"]
        dataset_root = f"{CONTAINER_DATA_DIR}/{DATASET_SUBDIR}"
        if os.path.exists(config):
            config = os.path.abspath(config)
    else:
        # otel_recipes must be importable by the training process.
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [RECIPE_DIR, env.get("PYTHONPATH")]))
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
