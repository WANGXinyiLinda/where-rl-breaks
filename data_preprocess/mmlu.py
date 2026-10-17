"""
Preprocess Social IQa dataset for Logic-RL framework.
"""

import os
import json
import argparse
from datasets import Dataset, load_dataset
from tqdm import tqdm


def make_prefix(dp, template_type):
    """
    Generate prompt prefix for MMLU dataset.
    
    Args:
        dp: A single data point (dictionary) from the MMLU dataset.
        template_type: Type of template to use ('base' or 'qwen-instruct' or 'llama-instruct').
    
    Returns:
        str: Generated prefix string.
    """
    question = dp['question']
    choices = dp['choices']

    if template_type == 'base': 
        prefix = (
            f"""Please answer the following multiple-choice questions step by step and provide your reasoning process inside <think> and </think>. """
            f"""Select the final answer from the given options and enclose it within <answer>...</answer> tags.\n"""
            f"""Question: {question} \n"""
            f"""Choose from the following options: (A) {choices[0]}\n (B) {choices[1]}\n (C) {choices[2]}\n (D) {choices[3]}\n """
            f"""<think>"""
        )
    elif template_type == 'qwen-instruct':
        prefix = (
            f"""<|im_start|>system\nYou are a helpful assistant. """
            f"""The user asks a context-dependent, multiple-choice question. """
            f"""The assistant first reasons through the question and then selects the final answer. """
            f"""The reasoning process is enclosed within <think>...</think> tags, and the answer is enclosed within <answer>...</answer> tags. """
            f"""For example: \"<think> reasoning process here </think> <answer> (D) </answer>.\" """
            f"""The user now asks the assistant to reason through and answer the following problem:\n<|im_end|>\n"""
            f"""<|im_start|>user\nBased on the context: \"{context}\", answer the question: \"{question}\". Choose one of the following options: (A) {answers[0]}, (B) {answers[1]}, (C) {answers[2]}. Express your reasoning process and provide the final answer.\n<|im_end|>\n"""
            f"""<|im_start|>assistant\n<think>"""
        )
    elif template_type == 'llama-instruct':
        prefix = (
            f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are a helpful assistant. """
            f"""The user asks a context-dependent, multiple-choice question. """
            f"""The assistant first reasons through the question and then selects the final answer. """
            f"""The reasoning process is enclosed within <think>...</think> tags, and the answer is enclosed within <answer>...</answer> tags. """
            f"""For example: \"<think> reasoning process here </think> <answer> (D) </answer>.\" """
            f"""The user now asks the assistant to reason through and answer the following problem:\n"""
            f"""<|start_header_id|>user<|end_header_id|>\nBased on the context: \"{context}\", answer the question: \"{question}\". Choose one of the following options: (A) {answers[0]}, (B) {answers[1]}, (C) {answers[2]}. Express your reasoning process and provide the final answer.\n"""
            f"""<|start_header_id|>assistant<|end_header_id|>\n<think>"""
        )
    return prefix


def preprocess_mmlu(input_dir, output_dir, template_type):
    """
    Preprocess MMLU dataset for Logic-RL.
    
    Args:
        input_dir (str): Path to the raw MMLU dataset directory.
        output_dir (str): Path to save the processed dataset.
        template_type (str): The type of template to use ('base' or 'qwen-instruct' or 'llama-instruct').
    """
    
    dataset = load_dataset(input_dir, "all")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    for split in ["train", "test", "validation"]:
        # Process dataset
        output_file = os.path.join(output_dir, f"{split}.parquet")
        processed_data = []
        if split == "train":
            _split = "auxiliary_train"
        else:
            _split = split
        for idx, data in tqdm(enumerate(dataset[_split]), desc="Processing dataset"):
            processed_data.append({
                "data_source": "mmlu",
                    "prompt": [{
                        "role": "user",
                        "content": make_prefix({
                            "question": data["question"],
                            "choices": data["choices"]
                        }, template_type=template_type)
                    }],
                    "ability": "reasoning",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": {  # Change ground_truth to a dictionary
                            "answer": data["answer"],
                            "choices": data["choices"]
                        }
                    },
                    "extra_info": {
                        "split": split,
                        "index": idx,
                        "subject": data["subject"]
                    }
                })

        # Save processed data
        Dataset.from_list(processed_data).to_parquet(output_file)
        print(f"Processed {split} data saved to {output_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocess MMLU dataset for Logic-RL.")
    parser.add_argument('--local_dir', type=str, default='../data/mmlu_processed', help="Path to save processed data.")
    parser.add_argument('--data_path', type=str, default='../data/mmlu', help="Path to raw MMLU data.")
    parser.add_argument('--template_type', type=str, default='base', help="Template type ('base' or 'qwen-instruct' or 'llama-instruct').")
    args = parser.parse_args()

    preprocess_mmlu(args.data_path, args.local_dir, args.template_type)