import math
from collections import Counter


def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    counts = Counter(labels)
    total = len(labels)

    return -sum(
        (count / total) * math.log2(count / total)
        for count in counts.values()
    )


def calculate_information_gain(
    examples: list[dict], attr: str, target_attr: str
) -> float:
    """Calculate the information gain of splitting on attr."""
    labels = [example[target_attr] for example in examples]
    entropy = calculate_entropy(labels)

    values = sorted(set(example[attr] for example in examples))
    weighted_entropy = 0.0

    for value in values:
        subset = [
            example for example in examples
            if example[attr] == value
        ]

        subset_labels = [
            example[target_attr] for example in subset
        ]

        weighted_entropy += (
            len(subset) / len(examples)
            * calculate_entropy(subset_labels)
        )

    return entropy - weighted_entropy


def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    counts = Counter(
        example[target_attr] for example in examples
    )

    return max(sorted(counts), key=counts.get)


def learn_decision_tree(
    examples: list[dict], attributes: list[str], target_attr: str
) -> dict:
    """Build a decision tree using the ID3 algorithm."""
    labels = [example[target_attr] for example in examples]

    # Все элементы принадлежат одному классу
    if len(set(labels)) == 1:
        return labels[0]

    # Больше нет доступных атрибутов
    if not attributes:
        return majority_class(examples, target_attr)

    # Выбираем лучший атрибут
    best_attr = max(
        attributes,
        key=lambda attr: calculate_information_gain(
            examples, attr, target_attr
        )
    )

    tree = {best_attr: {}}

    remaining_attributes = [
        attr for attr in attributes if attr != best_attr
    ]

    values = sorted(
        set(example[best_attr] for example in examples)
    )

    # Рекурсивно строим каждую ветку
    for value in values:
        subset = [
            example for example in examples
            if example[best_attr] == value
        ]

        tree[best_attr][value] = learn_decision_tree(
            subset, remaining_attributes, target_attr
        )

    return tree