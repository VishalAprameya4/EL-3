"""Load the GSM8K and ARC-Challenge datasets and print basic split details."""

from datasets import load_dataset


def describe_dataset(name, dataset):
    print(f"{name}")
    for split_name, split in dataset.items():
        print(f"{split_name}: {len(split)} rows")

    print("first training example fields:")
    for field, value in dataset["train"][0].items():
        print(f"  {field}: {value!r}")


def main():
    gsm8k = load_dataset("openai/gsm8k", "main")
    arc_challenge = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    describe_dataset("GSM8K (openai/gsm8k, main)", gsm8k)
    describe_dataset("ARC-Challenge (allenai/ai2_arc, ARC-Challenge)", arc_challenge)


if __name__ == "__main__":
    main()
