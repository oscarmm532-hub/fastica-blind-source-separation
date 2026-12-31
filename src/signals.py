import numpy as np


def generate_mixed_signals(
    n_samples: int = 1000,
    n_sources: int = 3,
    noise_std: float = 0.08,
    seed: int = 42,
) -> dict:
  """Genera señales independientes sintéticas y las mezcla linealmente con ruido."""
  rng = np.random.default_rng(seed)
  t = np.linspace(0.0, 8.0, n_samples)

  s_sine = np.sin(2.5 * t)
  s_square = np.sign(np.sin(3.3 * t))
  s_saw = 2.0 * (0.9 * t - np.floor(0.5 + 0.9 * t))
  s_am = np.sin(10.0 * t) * np.sin(0.8 * t)
  s_laplace = rng.laplace(0.0, 0.7, size=n_samples)

  all_names = ["Sine Wave", "Square Wave", "Sawtooth Wave", "AM Modulated", "Laplace Pulse"]
  all_signals = np.column_stack([s_sine, s_square, s_saw, s_am, s_laplace])

  S = all_signals[:, :n_sources]
  names = all_names[:n_sources]
  # Estandarizar fuentes a media 0 y varianza 1
  S = (S - S.mean(axis=0, keepdims=True)) / np.maximum(S.std(axis=0, keepdims=True), 1e-12)

  # Matriz de mezcla bien condicionada
  A = rng.uniform(0.35, 1.35, size=(n_sources, n_sources))
  signs = rng.choice([-1.0, 1.0], size=(n_sources, n_sources))
  A = A * signs
  if abs(np.linalg.det(A)) < 0.25:
    A += np.eye(n_sources) * 0.9

  X = S @ A.T + rng.normal(0.0, noise_std, size=(n_samples, n_sources))
  return {
      "t": t,
      "S_true": S,
      "X_mixed": X,
      "mixing_matrix": A,
      "names": names,
  }
