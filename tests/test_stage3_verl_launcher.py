from pathlib import Path


def test_stage3_uses_verl_dpo_trainer():
    source = Path("train/stage_3.py").read_text(encoding="utf-8")

    assert "verl.trainer.dpo_trainer" in source
    assert "DPOTrainer" not in source
    assert "trl" not in source
