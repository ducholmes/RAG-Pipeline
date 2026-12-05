"""SQuAD-style answer scoring matching the adjacent EXIT reproduction runner."""

from collections import Counter
import re
import string

METRIC_PROFILE = "exit_squad"


def normalize_answer(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("answer/prediction must be a string")
    text = "".join(character for character in text.lower() if character not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(prediction: str, answer: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(answer))


def token_f1(prediction: str, answer: str) -> float:
    predicted, gold = normalize_answer(prediction).split(), normalize_answer(answer).split()
    if not predicted or not gold:
        return float(predicted == gold)
    overlap = sum((Counter(predicted) & Counter(gold)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def score_answer(prediction: str, answers):
    if not isinstance(prediction, str):
        raise ValueError("prediction must be a string")
    if answers is None:
        answers = []
    if isinstance(answers, str):
        answers = [answers]
    if not isinstance(answers, (list, tuple)) or any(not isinstance(answer, str) for answer in answers):
        raise ValueError("answers must be a string or sequence of strings")
    if not answers:
        return None, None
    return max(exact_match(prediction, answer) for answer in answers), max(token_f1(prediction, answer) for answer in answers)
