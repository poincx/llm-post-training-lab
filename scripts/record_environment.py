from pathlib import Path

from llm_post_training_lab.utils.environment import save_environment


def main():
    output_path = Path("experiments/baseline_050/environment.json")

    save_environment(output_path)

    print(f"Environment saved to {output_path}")


if __name__ == "__main__":
    main()
