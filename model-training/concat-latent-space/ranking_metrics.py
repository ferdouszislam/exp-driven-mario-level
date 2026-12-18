"""Metrics for binary ordered-pair preference predictions."""


def classification_metrics(targets: list[int], predictions: list[int]) -> dict:
    matrix = [[0, 0], [0, 0]]
    for target, predicted in zip(targets, predictions, strict=True):
        matrix[target][predicted] += 1
    if not targets:
        raise ValueError("Cannot compute metrics without observations.")
    tp, fp, fn = matrix[1][1], matrix[0][1], matrix[1][0]
    denominator = 2 * tp + fp + fn
    return {
        "accuracy": (matrix[0][0] + matrix[1][1]) / len(targets),
        "f1_score": 2 * tp / denominator if denominator else 0.0,
        "f1_positive_label": 1,
        "confusion_matrix": matrix,
        "confusion_matrix_axes": "rows=true, columns=predicted; labels=[0,1]",
        "class_support": {"0": sum(matrix[0]), "1": sum(matrix[1])},
        "ordered_examples": len(targets),
    }
