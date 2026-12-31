import json
from types import SimpleNamespace

import pytest

import train_llm_primus as launcher


def write_rows(path, count):
    lines = [
        json.dumps({"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]})
        for i in range(count)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def make_args(tmp_path, **overrides):
    values = dict(data_path=str(tmp_path / "data.jsonl"), work_dir=str(tmp_path / "work"),
                  val_fraction=0.1, split_seed=5678, dry_run=False)
    values.update(overrides)
    return SimpleNamespace(**values)


def read_split(dataset_dir, name):
    path = dataset_dir / name
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else None


@pytest.mark.parametrize("rows,fraction,expected", [
    (10, 0.1, (9, 1)),
    (10, 0.0, (10, None)),
    (2, 0.1, (1, 1)),
    (10, 0.99, (1, 9)),
    (1, 0.0, (1, None)),
])
def test_split_sizes(tmp_path, rows, fraction, expected):
    lines = write_rows(tmp_path / "data.jsonl", rows)
    dataset_dir = tmp_path / "work" / "otel_dataset"
    launcher.prepare_dataset(make_args(tmp_path, val_fraction=fraction))

    training = read_split(dataset_dir, "training.jsonl")
    validation = read_split(dataset_dir, "validation.jsonl")
    assert (len(training), validation and len(validation)) == expected
    assert sorted(training + (validation or [])) == sorted(lines), "every row lands in exactly one split"


def test_split_is_shuffled_and_repeatable(tmp_path):
    lines = write_rows(tmp_path / "data.jsonl", 50)
    dataset_dir = tmp_path / "work" / "otel_dataset"
    launcher.prepare_dataset(make_args(tmp_path))
    first = read_split(dataset_dir, "training.jsonl")
    launcher.prepare_dataset(make_args(tmp_path))

    assert first == read_split(dataset_dir, "training.jsonl")
    assert first != [line for line in lines if line in first]


def test_stale_validation_file_is_removed(tmp_path):
    write_rows(tmp_path / "data.jsonl", 10)
    dataset_dir = tmp_path / "work" / "otel_dataset"
    launcher.prepare_dataset(make_args(tmp_path))
    launcher.prepare_dataset(make_args(tmp_path, val_fraction=0.0))
    assert read_split(dataset_dir, "validation.jsonl") is None


@pytest.mark.parametrize("fraction", [-0.1, 1.0, 1.5])
def test_val_fraction_out_of_range_is_rejected(tmp_path, fraction):
    write_rows(tmp_path / "data.jsonl", 10)
    with pytest.raises(SystemExit, match="--val-fraction"):
        launcher.prepare_dataset(make_args(tmp_path, val_fraction=fraction))


@pytest.mark.parametrize("content,message", [
    ("", "no rows"),
    ('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n', "at least 2"),
    ('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n{broken\n', "line 2"),
    ('{"messages": [{"role": "assistant", "content": "alone"}]}\n', "line 1"),
    ('{"messages": [{"role": "user", "content": "q"}]}\n', "line 1"),
    ('{"messages": [{"role": "user", "content": "q"}, "not a dict"]}\n', "line 1"),
    ('{"messages": [{"role": "user", "content": "q"}, null]}\n', "line 1"),
    ('["not", "an", "object"]\n', "line 1"),
])
def test_bad_input_is_rejected_with_a_clear_message(tmp_path, content, message):
    (tmp_path / "data.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match=message):
        launcher.prepare_dataset(make_args(tmp_path))
    assert not (tmp_path / "work").exists()


def test_dry_run_writes_nothing(tmp_path):
    write_rows(tmp_path / "data.jsonl", 10)
    launcher.prepare_dataset(make_args(tmp_path, dry_run=True))
    assert not (tmp_path / "work").exists()


def make_launch_args(tmp_path, mode):
    return SimpleNamespace(cli="primus-cli", mode=mode, image="rocm/primus:v26.5", work_dir=str(tmp_path), log_file=None,
                           train_iters=None, global_batch_size=None, micro_batch_size=None, seq_length=None,
                           finetune_lr=None, method="sft", extra=[])


@pytest.mark.parametrize("mode", ["container", "direct", "slurm"])
def test_existing_config_is_passed_as_an_absolute_path(tmp_path, monkeypatch, mode):
    (tmp_path / "exp.yaml").write_text("modules: {}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cmd, _ = launcher.build_command(make_launch_args(tmp_path, mode), "exp.yaml", str(tmp_path / "otel_dataset"))
    assert cmd[cmd.index("--config") + 1] == str(tmp_path / "exp.yaml")


def test_pip_constraints_reach_the_training_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("PIP_CONSTRAINT", raising=False)
    pins = launcher.constraints_for("rocm/primus:v26.5")

    _, env = launcher.build_command(make_launch_args(tmp_path, "direct"), "missing.yaml", str(tmp_path))
    assert env["PIP_CONSTRAINT"] == pins

    cmd, _ = launcher.build_command(make_launch_args(tmp_path, "container"), "missing.yaml", str(tmp_path))
    assert f"PIP_CONSTRAINT={pins}" in cmd

    monkeypatch.setenv("PIP_CONSTRAINT", "/somewhere/else.txt")
    _, env = launcher.build_command(make_launch_args(tmp_path, "direct"), "missing.yaml", str(tmp_path))
    assert env["PIP_CONSTRAINT"] == "/somewhere/else.txt", "an existing constraint file is left in place"


@pytest.mark.parametrize("image,pinned,not_pinned", [
    ("rocm/primus:v26.5", ["datasets==", "huggingface_hub<", "nvidia-resiliency-ext=="], []),
    ("rocm/primus:v26.5-pytorch2.12-te2.15", ["datasets=="], []),
    ("rocm/primus:v26.5.1", ["datasets=="], []),
    # transformers 5 in later images needs a newer huggingface_hub than the v26.5 pins allow.
    ("rocm/primus:v26.10", ["nvidia-resiliency-ext=="], ["datasets", "huggingface_hub"]),
    ("rocm/primus:v26.50", ["nvidia-resiliency-ext=="], ["datasets"]),
    ("registry.example:5000/primus", ["nvidia-resiliency-ext=="], ["datasets"]),
])
def test_pins_follow_the_image_release(image, pinned, not_pinned):
    lines = [line for line in open(launcher.constraints_for(image), encoding="utf-8").read().splitlines()
             if line and not line.startswith("#")]
    for name in pinned:
        assert any(line.startswith(name) for line in lines), (image, name)
    for name in not_pinned:
        assert not any(line.startswith(name) for line in lines), (image, name)


def test_container_mode_bind_mounts_the_recipe_folder(tmp_path):
    args = SimpleNamespace(cli="primus-cli", mode="container", image="img", work_dir=str(tmp_path), log_file=None,
                           train_iters=None, global_batch_size=None, micro_batch_size=None, seq_length=None,
                           finetune_lr=None, method="sft", extra=[])
    cmd, _ = launcher.build_command(args, "missing.yaml", str(tmp_path / "otel_dataset"))
    volumes = [cmd[i + 1] for i, token in enumerate(cmd) if token == "--volume"]
    assert f"{launcher.RECIPE_DIR}:{launcher.RECIPE_DIR}" in volumes
    assert all(":" in volume for volume in volumes), "a bare path makes Docker create an empty anonymous volume"
