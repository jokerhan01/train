import os
from typing import Mapping, Optional, Sequence


TRUTHY_VALUES = {"1", "true", "yes", "on"}


def is_vllm_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("USE_VLLM", "")).strip().lower() in TRUTHY_VALUES


def count_visible_devices(cuda_visible_devices: Optional[str] = None) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "") if cuda_visible_devices is None else cuda_visible_devices
    devices = [device.strip() for device in visible.split(",") if device.strip()]
    return len(devices) if devices else 1


def normalize_vllm_outputs(request_outputs) -> list[list[str]]:
    normalized = []
    for request_output in request_outputs:
        normalized.append([completion.text for completion in request_output.outputs])
    return normalized


class VLLMTextGenerator:
    """Small wrapper around vLLM with delayed imports for local testability."""

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: Optional[int] = None,
        dtype: str = "auto",
        gpu_memory_utilization: float = 0.9,
        trust_remote_code: bool = True,
        max_model_len: Optional[int] = None,
    ):
        from vllm import LLM

        llm_kwargs = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size or count_visible_devices(),
            "dtype": dtype,
            "gpu_memory_utilization": gpu_memory_utilization,
            "trust_remote_code": trust_remote_code,
        }
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = max_model_len
        self.llm = LLM(**llm_kwargs)

    def generate(
        self,
        prompts: Sequence[str],
        num_generations: int = 1,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[Sequence[str]] = None,
    ) -> list[list[str]]:
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            n=num_generations,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        return normalize_vllm_outputs(self.llm.generate(list(prompts), sampling_params))
