"""Run a paired base-versus-LoRA inference check on fixed support questions."""

import argparse

from serviq.evaluation.lora_inference import validate_lora_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lora", "qlora"), default="lora")
    parser.add_argument("--adapter", help="defaults to the mode's final_adapter directory")
    args = parser.parse_args()
    adapter = args.adapter or f"artifacts/{'lora_full' if args.mode == 'lora' else 'qlora'}/final_adapter"
    report = validate_lora_inference(adapter, adapter_label=args.mode)
    print(f"Inference report saved; mean {args.mode.upper()} latency: {report['mean_inference_latency_seconds']} s")


if __name__ == "__main__":
    main()
