import re
from typing import Dict, Optional

def extract_solution(solution_str: str) -> Optional[str]:
    """
    Extracts the final answer from the model's response string.

    Args:
        solution_str: Raw response string from the language model.

    Returns:
        Extracted answer string or None if extraction fails.
    """
    # Find the correct header
    pattern = r"<answer>(.*?)</answer>"
    match = re.search(pattern, solution_str)
    if match:
        final_answer = match.group(1).strip()
        return final_answer
    else:
        return None


def compute_score(
    solution_str: str,
    ground_truth: Dict[str, str]
):
    """
    Computes a reward score for the MMLU task based on model responses.

    Args:
        solution_str: Raw model response string.
        ground_truth: Dictionary containing ground truth answers.

    Returns:
        Total score (sum of format and answer rewards).
    """
    correct_label = ground_truth["answer"]
    extracted_answer = extract_solution(solution_str)
    if not extracted_answer:
        extracted_answer = None
    
    possible_answers = [["(A)", "A", "A.", "A)", "(a)", "a", "a.", "a)"],
                        ["(B)", "B", "B.", "B)", "(b)", "b", "b.", "b)"],
                        ["(C)", "C", "C.", "C)", "(c)", "c", "c.", "c)"],
                        ["(D)", "D", "D.", "D)", "(d)", "d", "d.", "d)"]]
    for i, possible_answer in enumerate(possible_answers):
        other_answers = []
        for answer in possible_answer:
            other_answers.append(answer + ' ' + ground_truth["choices"][i])
        possible_answer += other_answers

    return int(extracted_answer in possible_answers[correct_label])