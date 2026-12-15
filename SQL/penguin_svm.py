"""Run this file or use %run penguin_svm.py from the SQL notebook."""
from pathlib import Path
import sqlite3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

folder = Path(__file__).resolve().parent
db = folder / "peguins.sqlite"
with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
    data = pd.read_sql_query("SELECT * FROM penguins WHERE sex IS NOT NULL", conn)
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
data = data.dropna(subset=features + ["species", "island"])
species, y = np.unique(data.species, return_inverse=True)
pca = PCA(n_components=2)
scores = pca.fit_transform(StandardScaler().fit_transform(data[features]))
variance = pca.explained_variance_ratio_
colors = ["#007872", "#bc4b11", "#5943ac"]


def draw_regions(ax, points, model, title, xlabel, ylabel):
    model.fit(points, y)
    pad = np.ptp(points, axis=0) * 0.07
    low, high = points.min(axis=0) - pad, points.max(axis=0) + pad
    xx, yy = np.meshgrid(*[np.linspace(a, b, 400) for a, b in zip(low, high)])
    predicted = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, predicted, levels=[-0.5, 0.5, 1.5, 2.5], colors=colors, alpha=.14)
    for i, name in enumerate(species):
        ax.contour(xx, yy, predicted == i, levels=[.5], colors="#485463", linewidths=1)
        ax.scatter(*points[y == i].T, label=name, color=colors[i], marker="o^s"[i],
                   s=32, edgecolor="white", linewidth=.55, alpha=.9)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left", weight="bold", pad=12)
    ax.spines[:].set_visible(False)


fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
fig.subplots_adjust(left=.07, right=.98, bottom=.15, top=.76, wspace=.22)
fig.text(.07, .915, "Penguin species   /   RBF support vector machine", size=17, weight="bold")
fig.text(.07, .855, f"Markers show {len(data)} observed penguins. Shading shows the predicted species.", color="#485463")
draw_regions(axes[0], data[features[:2]].to_numpy(),
             make_pipeline(StandardScaler(), SVC(kernel="rbf")),
             "Bill measurements", "Bill length (mm)", "Bill depth (mm)")
draw_regions(axes[1], scores, SVC(kernel="rbf"), "PCA of four body measurements",
             f"PC1 ({variance[0]:.1%} of variance)", f"PC2 ({variance[1]:.1%} of variance)")
axes[0].legend(loc="upper left", framealpha=.95)
fig.savefig(folder / "penguin_svm.png", dpi=150)
plt.show()
