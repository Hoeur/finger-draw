"""Signal filters for jitter-free fingertip input."""
import math


class OneEuro:
    """One Euro filter (Casiez et al. 2012): low lag when moving fast, heavy smoothing when slow.

    Units are whatever you feed it (we use pixels / seconds).
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.015, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self.t_prev is None:
            self.x_prev, self.t_prev, self.dx_prev = x, t, 0.0
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class PointFilter:
    """2-D One Euro filter."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.015):
        self.fx = OneEuro(min_cutoff, beta)
        self.fy = OneEuro(min_cutoff, beta)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def __call__(self, p, t: float) -> tuple[float, float]:
        return self.fx(float(p[0]), t), self.fy(float(p[1]), t)
