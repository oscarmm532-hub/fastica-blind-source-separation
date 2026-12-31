import time
import numpy as np


def _contrast_fn(u: np.ndarray, fun: str = "logcosh", a1: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
  """Evalúa la derivada g(u) y segunda derivada g'(u) de la función de contraste."""
  if fun == "exp":
    e = np.exp(-0.5 * (u**2))
    g = u * e
    g_prime = (1.0 - u**2) * e
    return g, g_prime
  if fun == "cube":
    g = u**3
    g_prime = 3.0 * (u**2)
    return g, g_prime
  # logcosh (tanh) por defecto
  gx = np.tanh(a1 * u)
  g_prime = a1 * (1.0 - gx**2)
  return gx, g_prime


def _sym_decorrelation(W: np.ndarray) -> np.ndarray:
  """Ortogonalización simétrica W <- (W W^T)^(-1/2) W."""
  eigvals, eigvecs = np.linalg.eigh(W @ W.T)
  eigvals = np.maximum(eigvals, 1e-12)
  inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
  return inv_sqrt @ W


def whiten_signals(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Centra y blanquea la matriz de mezclas X (n_samples, n_features) vía eigendecomposition."""
  mean = np.mean(X, axis=0, keepdims=True)
  X_c = X - mean
  cov = (X_c.T @ X_c) / max(len(X_c) - 1, 1)
  eigvals, eigvecs = np.linalg.eigh(cov)
  eigvals = np.maximum(eigvals, 1e-10)
  K = np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T  # matriz de blanqueamiento
  Z = X_c @ K.T
  return Z, mean, K


def run_fastica(
    X: np.ndarray,
    n_components: int | None = None,
    fun: str = "logcosh",
    algorithm: str = "symmetric",
    max_iter: int = 200,
    tol: float = 1e-4,
    seed: int = 42,
) -> dict:
  """Ejecuta FastICA de punto fijo para separación ciega de fuentes."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed)
  n_samples, n_features = X.shape
  k = n_components if n_components is not None else n_features

  Z, mean, K = whiten_signals(X)
  W_init = rng.normal(0.0, 1.0, size=(k, n_features))
  convergence_history: list[float] = []

  if algorithm == "deflation":
    W = np.zeros((k, n_features), dtype=float)
    for p in range(k):
      w = W_init[p].copy()
      w /= max(float(np.linalg.norm(w)), 1e-12)
      for _ in range(max_iter):
        u = Z @ w
        g, g_prime = _contrast_fn(u, fun=fun)
        w_new = (g[:, None] * Z).mean(axis=0) - g_prime.mean() * w
        # Proyección ortogonal contra componentes previos
        if p > 0:
          proj = (W[:p] @ w_new)[:, None] * W[:p]
          w_new -= proj.sum(axis=0)
        norm = max(float(np.linalg.norm(w_new)), 1e-12)
        w_new /= norm
        lim = abs(abs(float(np.dot(w_new, w))) - 1.0)
        w = w_new
        if p == 0:
          convergence_history.append(float(lim))
        if lim < tol:
          break
      W[p] = w
    iters_run = len(convergence_history)
  else:
    W = _sym_decorrelation(W_init)
    iters_run = 0
    for it in range(1, max_iter + 1):
      U = Z @ W.T  # (n_samples, k)
      G, G_prime = _contrast_fn(U, fun=fun)
      W_new = (G.T @ Z) / n_samples - (G_prime.mean(axis=0)[:, None] * W)
      W_new = _sym_decorrelation(W_new)
      lim = float(np.max(np.abs(np.abs(np.diag(W_new @ W.T)) - 1.0)))
      convergence_history.append(lim)
      W = W_new
      iters_run = it
      if lim < tol:
        break

  S_est = Z @ W.T
  # Normalizar cada fuente recuperada a varianza unitaria
  stds = np.maximum(np.std(S_est, axis=0, keepdims=True), 1e-12)
  S_est = S_est / stds
  unmixing = W @ K
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  return {
      "S_est": S_est,
      "unmixing_matrix": unmixing,
      "whitening_matrix": K,
      "mean": mean,
      "convergence": np.array(convergence_history, dtype=float),
      "iters": int(iters_run),
      "runtime_ms": float(elapsed_ms),
  }


def align_and_score_sources(S_true: np.ndarray, S_est: np.ndarray) -> dict:
  """Alinea permutación y signo de S_est contra S_true usando correlación absoluta."""
  k = S_true.shape[1]
  # Matriz de correlación (k x k)
  St = (S_true - S_true.mean(axis=0, keepdims=True)) / np.maximum(S_true.std(axis=0, keepdims=True), 1e-12)
  Se = (S_est - S_est.mean(axis=0, keepdims=True)) / np.maximum(S_est.std(axis=0, keepdims=True), 1e-12)
  corr = (St.T @ Se) / len(St)

  # Emparejamiento greedy por mayor |r|
  used_est = set()
  perm = np.zeros(k, dtype=int)
  signs = np.ones(k, dtype=float)
  matched_corr = np.zeros(k, dtype=float)

  for i in range(k):
    candidates = [(abs(float(corr[i, j])), j) for j in range(k) if j not in used_est]
    best_abs, best_j = max(candidates, key=lambda x: x[0])
    perm[i] = best_j
    signs[i] = 1.0 if corr[i, best_j] >= 0.0 else -1.0
    matched_corr[i] = best_abs
    used_est.add(best_j)

  S_aligned = S_est[:, perm] * signs[None, :]
  corr_aligned = (St.T @ ((S_aligned - S_aligned.mean(axis=0, keepdims=True)) / np.maximum(S_aligned.std(axis=0, keepdims=True), 1e-12))) / len(St)

  return {
      "S_aligned": S_aligned,
      "corr_matrix": np.abs(corr_aligned),
      "mean_abs_corr": float(np.mean(matched_corr)),
      "per_source_corr": matched_corr,
      "perm": perm,
      "signs": signs,
  }
