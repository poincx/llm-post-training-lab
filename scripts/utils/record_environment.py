import argparse
from pathlib import Path

from llm_post_training_lab.utils.environment import save_environment


def main():
    parser = argparse.ArgumentParser(
        description="Record the local runtime environment as JSON."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/scratch/environment.json"),
        help="Destination JSON path (default: experiments/scratch/environment.json).",
    )
    args = parser.parse_args()

    output_path = args.output
    save_environment(output_path)
    print(f"Environment saved to {output_path}")


if __name__ == "__main__":
    main()
