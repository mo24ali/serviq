"""Training callbacks for numerical-stability and GPU telemetry checks."""

import math

import torch
from transformers import TrainerCallback


class TrainingMonitorCallback(TrainerCallback):
    """Fail immediately on non-finite losses and retain GPU memory samples."""

    def __init__(self):
        self.memory_samples = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key, value in (logs or {}).items():
            if (
                (key == "loss" or key == "eval_loss")
                and value is not None
                and not math.isfinite(float(value))
            ):
                raise FloatingPointError(f"Non-finite {key} at step {state.global_step}: {value}")
        if torch.cuda.is_available():
            self.memory_samples.append({
                "step": int(state.global_step),
                "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
                "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
            })
        return control
