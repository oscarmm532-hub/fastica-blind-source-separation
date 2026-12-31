import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from fastica import align_and_score_sources, run_fastica
from signals import generate_mixed_signals

st.set_page_config(
    page_title="FastICA Blind Source Separation Lab",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ FastICA: Blind Source Separation (Cocktail Party Lab)")
st.markdown(
    "From-scratch **Independent Component Analysis (FastICA)** workstation built with **Python**,"
    " **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**, featuring **whitening**,"
    " **negentropy contrast functions** (`logcosh`, `exp`, `cube`), and **symmetric vs. deflation**"
    " orthogonalization."
)

with st.sidebar:
  st.header("FastICA Controls")
  n_sources = st.slider("Number of Independent Sources", 2, 5, 3, 1)
  n_samples = st.slider("Signal Length (Samples)", 400, 1600, 1000, 100)
  contrast_fn = st.selectbox("Contrast Function g(u)", ["logcosh", "exp", "cube"], index=0)
  algorithm = st.selectbox("Orthogonalization Mode", ["symmetric", "deflation"], index=0)
  noise_std = st.slider("Additive Sensor Noise σ", 0.00, 0.45, 0.08, 0.02)
  tol = st.select_slider("Convergence Tolerance", options=[1e-2, 1e-3, 1e-4, 1e-5], value=1e-4)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

data = generate_mixed_signals(
    n_samples=n_samples,
    n_sources=n_sources,
    noise_std=noise_std,
    seed=int(seed),
)

ica = run_fastica(
    data["X_mixed"],
    n_components=n_sources,
    fun=contrast_fn,
    algorithm=algorithm,
    max_iter=200,
    tol=float(tol),
    seed=int(seed) + 5,
)

scored = align_and_score_sources(data["S_true"], ica["S_est"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Mean |Corr| Recovery", f"{scored['mean_abs_corr'] * 100:.2f}%")
m2.metric("Contrast Function", contrast_fn)
m3.metric("Iterations to Converge", f"{ica['iters']}")
m4.metric("FastICA Runtime", f"{ica['runtime_ms']:.2f} ms")

st.subheader("1. Source Signals: Original vs. Mixed Observations vs. Recovered (ICA)")
t = data["t"]
show = slice(0, min(400, n_samples))
palette = ["#1e293b", "#2563eb", "#dc2626", "#10b981", "#7c3aed"]

fig1, axes = plt.subplots(n_sources, 3, figsize=(12.0, 2.05 * n_sources), dpi=120, sharex=True)
if n_sources == 1:
  axes = np.array([axes])

col_titles = ["Original Independent Sources", "Mixed Sensor Observations (X = S·Aᵀ)", "FastICA Recovered (Aligned)"]
for i in range(n_sources):
  # Original
  axes[i, 0].plot(t[show], data["S_true"][show, i], color=palette[i % 5], linewidth=1.4)
  axes[i, 0].set_ylabel(data["names"][i], fontsize=7.8, fontweight="bold")
  axes[i, 0].grid(True, linestyle="--", alpha=0.3)

  # Mixed
  axes[i, 1].plot(t[show], data["X_mixed"][show, i], color="#64748b", linewidth=1.3)
  axes[i, 1].set_ylabel(f"Mic {i + 1}", fontsize=7.8)
  axes[i, 1].grid(True, linestyle="--", alpha=0.3)

  # Recovered
  axes[i, 2].plot(t[show], scored["S_aligned"][show, i], color=palette[i % 5], linewidth=1.4, linestyle="-")
  axes[i, 2].set_ylabel(f"|r|={scored['per_source_corr'][i]:.3f}", fontsize=7.8, fontweight="bold")
  axes[i, 2].grid(True, linestyle="--", alpha=0.3)

  if i == 0:
    for c_idx in range(3):
      axes[i, c_idx].set_title(col_titles[c_idx], fontsize=9.2, fontweight="bold")
  if i == n_sources - 1:
    for c_idx in range(3):
      axes[i, c_idx].set_xlabel("Time (s)", fontsize=8.0)

fig1.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.08, hspace=0.25, wspace=0.24)
st.pyplot(fig1)
plt.close(fig1)

col_hm, col_conv = st.columns([1.0, 1.15])

with col_hm:
  st.subheader("2. Cross-Correlation Matrix |Corr(S_true, S_aligned)|")
  fig2, ax2 = plt.subplots(figsize=(5.3, 4.1), dpi=120)
  cm = scored["corr_matrix"]
  im = ax2.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0)
  ax2.set_xticks(range(n_sources))
  ax2.set_yticks(range(n_sources))
  ax2.set_xticklabels([f"ICA {j + 1}" for j in range(n_sources)], fontsize=8.0)
  ax2.set_yticklabels([f"Src {i + 1}" for i in range(n_sources)], fontsize=8.0)
  for i in range(n_sources):
    for j in range(n_sources):
      val = cm[i, j]
      ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.55 else "#111827", fontsize=8.5, fontweight="bold")
  fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
  ax2.set_title("Ideal Diagonal = 1.00 (Perfect Separation)", fontsize=9.4, fontweight="bold")
  fig2.subplots_adjust(left=0.14, right=0.92, top=0.88, bottom=0.12)
  st.pyplot(fig2)
  plt.close(fig2)

with col_conv:
  st.subheader("3. Fixed-Point Convergence Curve")
  fig3, ax3 = plt.subplots(figsize=(5.8, 4.1), dpi=120)
  conv = np.maximum(ica["convergence"], 1e-12)
  ax3.semilogy(np.arange(1, len(conv) + 1), conv, color="#2563eb", marker="o", markersize=3.5, linewidth=1.9, label="Max | |w_newᵀ w| - 1 |")
  ax3.axhline(float(tol), color="#dc2626", linestyle="--", linewidth=1.3, label=f"Tolerance ({tol})")
  ax3.set_xlabel("Iteration")
  ax3.set_ylabel("Alignment Delta (log scale)")
  ax3.set_title(f"Convergence ({algorithm.capitalize()} • {contrast_fn})", fontsize=9.4, fontweight="bold")
  ax3.legend(fontsize=8.0, loc="upper right")
  ax3.grid(True, which="both", linestyle="--", alpha=0.35)
  fig3.subplots_adjust(left=0.14, right=0.97, top=0.88, bottom=0.14)
  st.pyplot(fig3)
  plt.close(fig3)

summary_rows = []
for i in range(n_sources):
  summary_rows.append({
      "Source": data["names"][i],
      "Matched ICA Component": f"ICA {int(scored['perm'][i]) + 1}",
      "Sign Flip": "−1" if scored["signs"][i] < 0 else "+1",
      "|Pearson r|": round(float(scored["per_source_corr"][i]), 4),
  })
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
