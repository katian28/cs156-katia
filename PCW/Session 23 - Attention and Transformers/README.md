# Session 23 PCW: Attention and Transformers

Code workbook for Session 23, implementing the attention mechanism from *Attention Is All You Need*
(Vaswani et al., 2017) from scratch in NumPy. See `pcw_lesson_23.ipynb` for the full, executed
notebook.

## What's implemented

- **Core Q1, scaled dot-product attention** ($\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V$, the paper's
  Eq. 1), with a small interpretable self-attention example showing similar tokens attend to each
  other and every attention row summing to 1.
- **Core Q2, one encoder block** (the left half of Figure 1): multi-head self-attention attached to a
  position-wise feed-forward network, each wrapped in a residual connection and layer norm, plus
  sinusoidal positional encoding. Runs on a toy 5-token sequence and preserves shape.
- **Extension, reusable classes**: `MultiHeadAttention`, `EncoderLayer`, and `TransformerEncoder`
  (a stack of N encoder layers), demonstrated at 1, 3, and 6 layers.

Everything is a NumPy forward pass with random (untrained) weights: the goal is a correct, runnable
mechanism with sensible shapes and attention patterns, not a trained model.

## Concepts the workbook asks to be ready to explain

Each is explained in the notebook beside the code it maps to: softmax attention (Core Q1), multi-head
attention (Core Q2), how attention replaces an RNN's fixed recurrent weight matrix with data-dependent
mixing (Core Q2 markdown), and the paper's major findings (final section).

## Files

```
PCW/Session 23 - Attention and Transformers/
├── README.md             (this file)
├── pcw_lesson_23.ipynb   (full notebook, executed)
└── pcw_lesson_23.html / .pdf
```

## How to run

```bash
cd "PCW/Session 23 - Attention and Transformers"
jupyter nbconvert --to notebook --execute --inplace pcw_lesson_23.ipynb
```

Needs only `numpy` and `scipy` (for `scipy.special.softmax`).

## References

- Vaswani, A., et al. (2017). [*Attention Is All You Need*](https://papers.nips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf). NeurIPS 30. The source of the attention equation, multi-head attention, and the encoder architecture (Figure 1) implemented here.
- 3Blue1Brown, [*What is a Transformer?*](https://www.youtube.com/watch?v=wjZofJX0v4M) and [*Attention in Transformers*](https://www.youtube.com/watch?v=eMlx5fFNoYc), for visual intuition.
