"""Multiclass metrics; all classes get equal weight in macro averages."""

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from local_code.base_class.evaluate import evaluate


class Evaluate(evaluate):
    def __init__(self, class_count):
        super().__init__("Classification metrics", "Accuracy and macro precision/recall/F1")
        self.classes = list(range(class_count))

    def score(self, true_labels, predicted_labels):
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predicted_labels, labels=self.classes, average="macro", zero_division=0,
        )
        matrix = confusion_matrix(true_labels, predicted_labels, labels=self.classes)
        return {
            "accuracy": float(accuracy_score(true_labels, predicted_labels)),
            "macro_precision": float(precision), "macro_recall": float(recall),
            "macro_f1": float(f1), "confusion_matrix": matrix.tolist(),
        }
