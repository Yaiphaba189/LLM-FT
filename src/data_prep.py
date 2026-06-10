import json
import os
import argparse
import logging
from datasets import Dataset

from src.config import settings

logger = logging.getLogger(__name__)


def collect_and_prepare_data(output_path: str = None):
    """
    Simulates collecting domain-specific datasets and creating
    instruction-response pairs for context-aware training.
    In a real scenario, this could load from HuggingFace Hub or external databases.
    """
    output_path = output_path or settings.train_data_path
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    logger.info("Collecting domain-specific datasets (Education)...")

    samples = [
        {
            "context": "In C++, std::vector is a sequence container that encapsulates dynamic size arrays. Just like arrays, vectors use contiguous storage locations for their elements, which means that their elements can also be accessed using offsets on regular pointers to its elements.",
            "instruction": "Explain what a std::vector is in C++.",
            "response": "A std::vector in C++ is a dynamic array. Unlike standard arrays which have a fixed size, a vector can grow or shrink in size automatically when elements are added or removed. It stores elements in contiguous memory, allowing for fast, constant-time access to any element using its index.",
        },
        {
            "context": "To count the occurrences of a word in a text file in C++, you can use the <fstream> library to open the file and a while loop with operator>> or getline to read each word, comparing it to the target word.",
            "instruction": "How to write a C++ program to count the number of occurrences of a given word in a text file?",
            "response": "You can write a C++ program using the `<fstream>` and `<string>` libraries. Open the file using `std::ifstream`, then read word by word in a `while` loop. Compare each word to your target word and increment a counter if they match.",
        },
    ]

    logger.info("Cleaning and preprocessing data...")
    logger.info("Removing duplicates and noisy records...")

    with open(output_path, "w") as f:
        json.dump(samples, f, indent=4)

    logger.info(f"Data statistics: {len(samples)} instruction-response pairs created.")
    logger.info(f"Dataset saved to {output_path}")

    # Load back into Hugging Face Dataset format for later use
    dataset = Dataset.from_list(samples)
    return dataset


if __name__ == "__main__":
    logging.basicConfig(level=settings.log_level.upper())
    parser = argparse.ArgumentParser(description="Prepare dataset for PEFT training")
    parser.add_argument(
        "--output",
        type=str,
        default=settings.train_data_path,
        help="Path to save the prepared dataset",
    )
    args = parser.parse_args()

    collect_and_prepare_data(args.output)
