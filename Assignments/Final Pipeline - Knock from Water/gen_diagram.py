"""Draw the supervised-NMF architecture diagram -> architecture_diagram.png.

Distinct from learning_curve.png (NMF convergence) and performance_spectrograms.png
(recovered audio). This one shows the data flow: learn fixed dictionaries from the
reference knock and the water, decompose the mixture against them, build a soft mask,
and reconstruct using the mixture's own phase.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

LEARN = "#DCE7F2"; LEARN_E = "#4C78A8"      # learning lane
INFER = "#F2E4DC"; INFER_E = "#C06A3B"      # inference lane
KEEP  = "#E6DCF2"; KEEP_E  = "#7A5BA8"      # dictionary / phase-reuse

fig, ax = plt.subplots(figsize=(14, 7.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=10):
    """Draw a rounded, filled, labelled box at (x, y) with size (w, h)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                facecolor=fc, edgecolor=ec, linewidth=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2, ec="#444444"):
    """Draw an arrowhead line from (x1, y1) to (x2, y2)."""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=16, linewidth=1.5, color=ec))


# ---- Lane titles
ax.text(2, 97, "1. Learn fixed dictionaries (once)", fontsize=12, weight="bold", color=LEARN_E)
ax.text(2, 47, "2. Separate the mixture", fontsize=12, weight="bold", color=INFER_E)

# ---- Learning lane (top): reference knock row + water row -> combined dictionary
box(1,  78, 15, 11, "Reference knock\n(muffled)", LEARN, LEARN_E)
box(20, 78, 12, 11, "STFT\n|magnitude|", LEARN, LEARN_E)
box(36, 78, 12, 11, "NMF\nlearn", LEARN, LEARN_E)
box(52, 78, 14, 11, "$W_{knock}$\nknock patterns", KEEP, KEEP_E)

box(1,  60, 15, 11, "Water example\n(separate recording)", LEARN, LEARN_E)
box(20, 60, 12, 11, "STFT\n|magnitude|", LEARN, LEARN_E)
box(36, 60, 12, 11, "NMF\nlearn", LEARN, LEARN_E)
box(52, 60, 14, 11, "$W_{water}$\nwater patterns", KEEP, KEEP_E)

box(72, 69, 20, 11, "Fixed dictionary\n$W=[\\,W_{knock}\\mid W_{water}\\,]$", KEEP, KEEP_E, 11)

for y in (83.5, 65.5):
    arrow(16, y, 20, y); arrow(32, y, 36, y); arrow(48, y, 52, y)
arrow(66, 83.5, 72, 76)      # W_knock -> dictionary
arrow(66, 65.5, 72, 73)      # W_water -> dictionary

# ---- Inference lane (bottom)
box(1,  28, 15, 11, "Mixture\n(knock + water)", INFER, INFER_E)
box(20, 28, 12, 11, "STFT", INFER, INFER_E)
box(37, 33, 16, 10, "magnitude $V$", INFER, INFER_E)
box(37, 17, 16, 10, "complex $Z_{mix}$\n(keep the phase)", KEEP, KEEP_E)
box(58, 33, 18, 11, "Solve activations $H$\n$V\\approx W H$  ($W$ fixed)", INFER, INFER_E, 10)
box(58, 14, 18, 12, "Soft mask\n$m=\\dfrac{W_{knock}H_{knock}}{W_{knock}H_{knock}+W_{water}H_{water}}$",
    INFER, INFER_E, 9)
box(82, 23, 16, 12, "Apply mask to $Z_{mix}$,\nthen iSTFT\n(mixture phase reused)", KEEP, KEEP_E, 9)
box(82, 3,  16, 11, "Recovered\nknock audio", INFER, INFER_E)

arrow(16, 33.5, 20, 33.5)                 # mixture -> STFT
arrow(32, 33.5, 37, 38)                   # STFT -> magnitude V
arrow(32, 33.5, 37, 22)                   # STFT -> complex Z_mix
arrow(53, 38, 58, 38.5)                   # V -> solve H
arrow(82, 74, 67, 44)                     # W dictionary -> solve H
arrow(67, 33, 67, 26)                     # H -> mask
arrow(76, 20, 82, 27)                     # mask -> apply
arrow(53, 20, 82, 29, ec=KEEP_E)          # Z_mix -> apply (phase)
arrow(90, 23, 90, 14)                     # apply -> recovered audio

fig.tight_layout()
fig.savefig("/Users/katiankurunzizagwaneza/workspace/github.com/katian28/cs156-katia/"
            "Assignments/Final Pipeline - Knock from Water/architecture_diagram.png", dpi=140)
print("saved architecture_diagram.png")
