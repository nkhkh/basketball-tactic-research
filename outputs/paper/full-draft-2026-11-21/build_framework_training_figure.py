from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


stages = [
    (
        "1. Motion forecasting",
        "Recent tracking → encoder → future velocities",
        "Learns: encoder and forecasting head",
        "Carry the encoder into the next stage.",
    ),
    (
        "2. Movement-description alignment",
        "Tracking → encoder → projector → Qwen",
        "Target: answer computed from coordinates",
        "Learns: projector. Encoder and Qwen stay fixed.",
    ),
    (
        "3. Pick or handoff classification",
        "Tracking → encoder → projector → Qwen",
        "Three contextual ball states → classifier",
        "Head-only: classifier learns.\nJoint: encoder, projector and classifier learn.\nQwen stays fixed in both modes.",
    ),
]

fig, axis = plt.subplots(figsize=(3.28, 3.60))
axis.set(xlim=(0, 1), ylim=(0, 1))
axis.axis("off")
boxes = [(0.702, 0.964), (0.398, 0.660), (0.035, 0.356)]
for (bottom, top), (title, pathway, target, trainable) in zip(boxes, stages):
    axis.add_patch(
        FancyBboxPatch(
            (0.035, bottom), 0.93, top - bottom,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor="#f0f3f5", edgecolor="#263746", linewidth=0.7,
        )
    )
    axis.text(0.065, top - 0.038, title, fontsize=8.4, weight="bold", va="top", color="#17334a")
    axis.text(0.065, top - 0.100, pathway, fontsize=7.0, va="top")
    axis.text(0.065, top - 0.151, target, fontsize=7.0, va="top")
    axis.text(0.065, top - 0.204, trainable, fontsize=7.0, va="top", linespacing=1.15)
for (upper_bottom, _), (_, lower_top) in zip(boxes, boxes[1:]):
    axis.annotate("", xy=(0.5, lower_top + 0.008), xytext=(0.5, upper_bottom - 0.008),
                  arrowprops={"arrowstyle": "->", "color": "#263746", "linewidth": 0.8})
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

output = Path(__file__).with_name("figure1_framework_training")
fig.savefig(output.with_suffix(".png"), dpi=300)
fig.savefig(output.with_suffix(".pdf"))
plt.close(fig)
