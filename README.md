# FastICA: Blind Source Separation (Cocktail Party Lab)

A from-scratch **Independent Component Analysis (FastICA)** workstation built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** to solve the **Cocktail Party Problem** (Blind Source Separation), featuring **eigendecomposition whitening**, **negentropy contrast functions** (`logcosh`, `exp`, `cube`), and **symmetric vs. deflation** orthogonalization.

🚀 **Live Demo:** [Try the FastICA Blind Source Separation Lab Here](https://oscar-fastica-bss.streamlit.app/)

## Modular FastICA Architecture
```mermaid
flowchart LR
    A["Independent Sources S<br/>Sine • Square • Sawtooth • AM • Laplace"] --> B["Linear Mixing + Noise<br/>X = S·Aᵀ + ε"]
    B --> C["Centering & Whitening<br/>Eigendecomposition (Cov = I)"]
    C --> D["Fixed-Point FastICA<br/>logcosh • exp • cube"]
    D --> E["Orthogonalization<br/>Symmetric / Deflation"]
    E --> F["Alignment & Diagnostics<br/>|Corr| Heatmap • Convergence"]
```

## Project Structure
* `src/fastica.py` — Implements **centering and whitening (`whiten_signals`)**, the fixed-point **FastICA engine (`run_fastica`)** with `logcosh`, `exp`, and `cube` contrast functions, **symmetric** and **deflation** decorrelation, and greedy permutation/sign alignment (`align_and_score_sources`).
* `src/signals.py` — Generates up to five synthetic independent source signals (`Sine Wave`, `Square Wave`, `Sawtooth Wave`, `AM Modulated`, `Laplace Pulse`) and applies a well-conditioned random mixing matrix $A$ with configurable additive sensor noise.
* `app.py` — Interactive Streamlit workstation with controls for number of sources, signal length, contrast function ($g$), orthogonalization mode, sensor noise ($\sigma$), and tolerance, plotting original vs. mixed vs. recovered waveforms, the absolute cross-correlation heatmap, the log-scale convergence curve, and a per-source recovery table.
* `requirements.txt` — Lightweight project dependencies (`numpy`, `pandas`, `matplotlib`, `streamlit`).

## Key Technical Highlights
* **Pure NumPy Higher-Order Statistics:** Recovers statistically independent non-Gaussian sources by maximizing approximated negentropy without `scikit-learn` or `scipy`.
* **Dual Orthogonalization Modes:** Switches between simultaneous **symmetric decorrelation** ($(WW^\top)^{-1/2}W$) and sequential **deflation** (Gram-Schmidt projection) while tracking convergence speed.
* **Quantitative Separation Recovery:** Automatically resolves ICA's inherent permutation and sign ambiguities via absolute Pearson correlation to report per-source $|r|$ recovery fidelity.
<img width="929" height="399" alt="image" src="https://github.com/user-attachments/assets/18f7c7a3-ea98-4311-99a3-74b22376a1a0" />

