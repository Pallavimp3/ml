"""
Streamlit app for visualizing a decision tree and exploring decisions.

Run locally:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

from io import BytesIO
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.datasets import load_iris

from decision_tree_visualizer import TreeArtifacts, describe_path, train_tree, visualize_tree


@st.cache_resource
def get_artifacts(random_state: int, max_depth: int) -> TreeArtifacts:
    """Cache the trained tree to avoid retraining on every rerun."""
    return train_tree(random_state=random_state, max_depth=max_depth)


def render_tree_image(artifacts: TreeArtifacts) -> bytes:
    """Return a PNG image of the decision tree."""
    buffer = BytesIO()
    plt.figure(figsize=(10, 6))
    # Reuse visualize_tree logic but write to buffer instead of disk.
    from sklearn.tree import plot_tree  # local import to avoid circular issues

    plot_tree(
        artifacts.model,
        feature_names=artifacts.feature_names,
        class_names=artifacts.class_names,
        filled=True,
        rounded=True,
        impurity=True,
    )
    plt.tight_layout()
    plt.savefig(buffer, format="png", dpi=200)
    plt.close()
    buffer.seek(0)
    return buffer.getvalue()


def main() -> None:
    st.set_page_config(page_title="Decision Tree Visualizer", layout="wide")
    st.title("Decision Tree Visualizer (Iris)")
    st.markdown(
        "Interactively explore how a decision tree splits features and makes predictions."
    )

    iris = load_iris()
    feature_names: List[str] = iris.feature_names

    with st.sidebar:
        st.header("Training settings")
        max_depth = st.slider("Max depth", min_value=1, max_value=5, value=3, step=1)
        random_state = st.number_input("Random state", value=42, step=1)
        st.caption("Model retrains when these settings change.")

    artifacts = get_artifacts(random_state=random_state, max_depth=max_depth)

    # Layout: inputs on the left, tree and results on the right.
    left, right = st.columns([1, 2])

    with left:
        st.subheader("Sample to predict")
        default_sample = iris.data[0].tolist()
        sample = []
        for i, feat in enumerate(feature_names):
            val = st.number_input(
                feat,
                value=float(default_sample[i]),
                format="%.2f",
                key=f"feature_{i}",
            )
            sample.append(val)

        if st.button("Predict and explain", type="primary"):
            path_text, predicted = describe_path(artifacts, sample)
            st.success(f"Predicted class: **{predicted}**")
            st.write("Decision path:")
            st.write(path_text)

    with right:
        st.subheader("Tree visualization")
        image_bytes = render_tree_image(artifacts)
        st.image(image_bytes, caption="Decision tree splits", use_column_width=True)

        st.markdown("**Class labels:** " + ", ".join(artifacts.class_names))
        st.markdown("**Features:** " + ", ".join(artifacts.feature_names))


if __name__ == "__main__":
    main()

