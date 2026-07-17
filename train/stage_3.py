import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4,5,6,7")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TMPDIR", "/public2/RenJinke/hanshankui/tmp")
os.environ.setdefault("TRITON_CACHE_DIR", "/public2/RenJinke/hanshankui/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/public2/RenJinke/hanshankui/torch_cache")
os.environ.setdefault("DS_TRITON_AUTOTUNE", "0")
os.environ.setdefault("TRITON_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")

for cache_dir in (
    os.environ["TMPDIR"],
    os.environ["TRITON_CACHE_DIR"],
    os.environ["TORCHINDUCTOR_CACHE_DIR"],
):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)


MODEL_PATH = "/public2/RenJinke/hanshankui/stage2_output"
DPO_DATASET_PATH = "/public2/RenJinke/hanshankui/hsk_data/dpo_dataset_stage2.parquet"
OUTPUT_DIR = "/public2/RenJinke/hanshankui/stage3_output"

VAL_RATIO = 0.1
SPLIT_SEED = 42

TRAIN_BATCH_SIZE = 4
MAX_LENGTH = 2048
LEARNING_RATE = 5e-6
BETA = 0.3
EPOCHS = 2
LORA_RANK = 8
LORA_ALPHA = 16
TARGET_MODULES = "[q_proj,v_proj]"
CHAT_TEMPLATE_MARKERS = ("<|im_start|>", "<|start_header_id|>", "[INST]")


def get_nproc_per_node() -> int:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [device.strip() for device in visible_devices.split(",") if device.strip()]
    return len(devices) if devices else 1


def prepare_train_val_files(dataset_path: str, output_dir: str) -> tuple[str, str]:
    source_path = Path(dataset_path)
    if not source_path.exists():
        raise FileNotFoundError(
            f"DPO 数据集不存在: {source_path}\n"
            "请先运行 DPO_DATA.py 生成基于 stage2 模型采样的 prompt/chosen/rejected parquet。"
        )

    df = pd.read_parquet(source_path)
    required_columns = ["prompt", "chosen", "rejected"]
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise KeyError(f"DPO 数据集缺少列: {sorted(missing_columns)}")
    if df.empty:
        raise ValueError(f"DPO 数据集为空: {source_path}")

    df = df[required_columns].dropna().drop_duplicates().reset_index(drop=True)
    if df.empty:
        raise ValueError(f"DPO 数据集清洗后为空: {source_path}")
    prompt_text = df["prompt"].astype(str)
    if any(prompt_text.str.contains(marker, regex=False).any() for marker in CHAT_TEMPLATE_MARKERS):
        raise ValueError(
            "DPO 数据集里的 prompt 看起来已经包含 chat template 标记。\n"
            "请用最新的 DPO_DATA.py 重新生成 parquet，避免 verl 再次套 chat template。"
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    shuffled = df.sample(frac=1.0, random_state=SPLIT_SEED).reset_index(drop=True)
    val_size = max(1, int(len(shuffled) * VAL_RATIO))
    if len(shuffled) == 1:
        train_df = shuffled
        val_df = shuffled
    else:
        val_df = shuffled.iloc[:val_size]
        train_df = shuffled.iloc[val_size:]

    train_path = output_path / "dpo_train.parquet"
    val_path = output_path / "dpo_val.parquet"
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    print(f"verl DPO 训练集: {train_path} ({len(train_df)} 条)")
    print(f"verl DPO 验证集: {val_path} ({len(val_df)} 条)")
    return str(train_path), str(val_path)


def build_verl_command(train_file: str, val_file: str) -> list[str]:
    torchrun = shutil.which("torchrun") or "torchrun"
    return [
        torchrun,
        f"--nproc_per_node={get_nproc_per_node()}",
        "-m",
        "verl.trainer.dpo_trainer",
        f"model.path={MODEL_PATH}",
        f"model.lora_rank={LORA_RANK}",
        f"model.lora_alpha={LORA_ALPHA}",
        f"model.target_modules={TARGET_MODULES}",
        f"data.train_files={train_file}",
        f"data.val_files={val_file}",
        "data.prompt_key=prompt",
        "data.chosen_key=chosen",
        "data.rejected_key=rejected",
        f"data.train_batch_size={TRAIN_BATCH_SIZE}",
        f"data.max_length={MAX_LENGTH}",
        "data.truncation=right",
        "data.remove_invalid=True",
        f"optim.lr={LEARNING_RATE}",
        f"trainer.beta={BETA}",
        "trainer.loss_type=sigmoid",
        f"trainer.total_epochs={EPOCHS}",
        "trainer.logger=[console]",
        "trainer.project_name=cot",
        "trainer.experiment_name=stage3_verl_dpo",
        f"trainer.default_local_dir={OUTPUT_DIR}",
        "trainer.resume_mode=auto",
        "trainer.save_freq=-1",
        "trainer.test_freq=1",
    ]


def main() -> None:
    train_file, val_file = prepare_train_val_files(DPO_DATASET_PATH, OUTPUT_DIR)
    command = build_verl_command(train_file, val_file)

    print("启动 verl DPO 训练命令:")
    print(" ".join(command))
    subprocess.run(command, check=True)
    print(f"阶段三 verl DPO 训练完成，checkpoint 保存至 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()