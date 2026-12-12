"""Start full LoRA fine-tuning (this script is intentionally opt-in)."""

import argparse

from serviq.training.train_lora import train_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lora", "qlora"), default="lora")
    parser.add_argument("--max-steps", type=int, help="short smoke run only")
    args = parser.parse_args()
    report = train_adapter(args.mode, max_steps=args.max_steps)
    print(f"{args.mode.upper()} complete. Report: {report['final_adapter_location']}")


if __name__ == "__main__":
    main()
