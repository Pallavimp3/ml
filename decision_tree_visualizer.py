"""
Decision tree visualizer and demo of splits/decisions using scikit-learn.

Run:
    python decision_tree_visualizer.py

Outputs:
    - tree.png: Matplotlib rendering of the trained decision tree.
    - Console: Example decision paths showing which feature thresholds were used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


@dataclass
class TreeArtifacts:
    model: DecisionTreeClassifier
    feature_names: List[str]
    class_names: List[str]


def train_tree(random_state: int = 42, max_depth: int = 3) -> TreeArtifacts:
    """Train a simple decision tree on the Iris dataset."""
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=random_state, stratify=iris.target
    )

    clf = DecisionTreeClassifier(
        criterion="gini", max_depth=max_depth, random_state=random_state
    )
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    print(f"Test accuracy: {accuracy:.3f}")

    return TreeArtifacts(
        model=clf,
        feature_names=list(iris.feature_names),
        class_names=list(iris.target_names),
    )


def visualize_tree(artifacts: TreeArtifacts, output_path: Path = Path("tree.png")) -> None:
    """Render the decision tree splits to a PNG file."""
    plt.figure(figsize=(10, 6))
    plot_tree(
        artifacts.model,
        feature_names=artifacts.feature_names,
        class_names=artifacts.class_names,
        filled=True,
        rounded=True,
        impurity=True,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved tree visualization to {output_path.resolve()}")


def describe_path(
    artifacts: TreeArtifacts, sample: Iterable[float]
) -> Tuple[str, str]:
    """
    Return human-readable description of the decision path for a single sample.

    Returns a tuple of (path_description, predicted_label).
    """
    model = artifacts.model
    node_indicator = model.decision_path([sample])
    leaf_id = model.apply([sample])[0]
    feature = model.tree_.feature
    threshold = model.tree_.threshold

    conditions = []
    for node_id in node_indicator.indices:
        if leaf_id == node_id:
            # Leaf node: no split condition.
            continue
        feat_idx = feature[node_id]
        threshold_val = threshold[node_id]
        comparator = "<=" if sample[feat_idx] <= threshold_val else ">"
        conditions.append(
            f"{artifacts.feature_names[feat_idx]} {comparator} {threshold_val:.3f}"
        )

    predicted = artifacts.class_names[model.predict([sample])[0]]
    path_text = " AND ".join(conditions) if conditions else "Root node (no splits)"
    return path_text, predicted


def demo_decisions(artifacts: TreeArtifacts) -> None:
    """Print example decisions for a few samples."""
    iris = load_iris()
    examples = [
        ("Setosa-like sample", iris.data[0]),
        ("Versicolor-like sample", iris.data[60]),
        ("Virginica-like sample", iris.data[140]),
    ]

    for label, sample in examples:
        path_text, predicted = describe_path(artifacts, sample)
        print(f"\n{label}:")
        print(f"  Path: {path_text}")
        print(f"  Predicted class: {predicted}")


def main() -> None:
    artifacts = train_tree()
    visualize_tree(artifacts)
    demo_decisions(artifacts)


if __name__ == "__main__":
    main()

