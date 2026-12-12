"""QLoRA-specific entry point backed by the shared SFT training workflow."""

from serviq.training.train_lora import train_adapter


def train_qlora(**kwargs):
    """Train QLoRA without duplicating the LoRA data/trainer implementation."""
    return train_adapter("qlora", **kwargs)
