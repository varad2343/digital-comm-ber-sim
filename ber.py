"""Bit-error-rate simulation of BPSK, QPSK and 16-QAM over AWGN and flat Rayleigh fading."""
import numpy as np
from scipy.special import erfc

BITS_PER_SYMBOL = {"bpsk": 1, "qpsk": 2, "16qam": 4}
GRAY4 = np.array([-3, -1, 3, 1])  # index = 2*b0 + b1 -> Gray-coded amplitude


def modulate(bits, scheme):
    """Map bits to unit-average-energy symbols."""
    if scheme == "bpsk":
        return (2 * bits - 1).astype(complex)
    if scheme == "qpsk":
        pairs = (2 * bits - 1).reshape(-1, 2)
        return (pairs[:, 0] + 1j * pairs[:, 1]) / np.sqrt(2)
    if scheme == "16qam":
        g = bits.reshape(-1, 4)
        i = GRAY4[2 * g[:, 0] + g[:, 1]]
        q = GRAY4[2 * g[:, 2] + g[:, 3]]
        return (i + 1j * q) / np.sqrt(10)
    raise ValueError(f"unknown scheme: {scheme}")


def demodulate(symbols, scheme):
    """Hard-decision demapper."""
    if scheme == "bpsk":
        return (symbols.real > 0).astype(int)
    if scheme == "qpsk":
        return np.stack([symbols.real > 0, symbols.imag > 0], axis=1).astype(int).ravel()
    if scheme == "16qam":
        i, q = symbols.real * np.sqrt(10), symbols.imag * np.sqrt(10)
        return np.stack([i > 0, np.abs(i) < 2, q > 0, np.abs(q) < 2], axis=1).astype(int).ravel()
    raise ValueError(f"unknown scheme: {scheme}")


def simulate(scheme, ebn0_db, channel="awgn", n_bits=400_000, seed=0):
    """Return the measured bit error rate."""
    rng = np.random.default_rng(seed)
    k = BITS_PER_SYMBOL[scheme]
    bits = rng.integers(0, 2, n_bits - n_bits % k)
    s = modulate(bits, scheme)
    n0 = 1 / (k * 10 ** (ebn0_db / 10))
    noise = np.sqrt(n0 / 2) * (rng.standard_normal(s.size) + 1j * rng.standard_normal(s.size))
    if channel == "awgn":
        r = s + noise
    elif channel == "rayleigh":
        h = (rng.standard_normal(s.size) + 1j * rng.standard_normal(s.size)) / np.sqrt(2)
        r = (h * s + noise) / h  # coherent receiver with perfect channel knowledge
    else:
        raise ValueError(f"unknown channel: {channel}")
    return np.mean(demodulate(r, scheme) != bits)


def theory(scheme, ebn0_db, channel="awgn"):
    """Closed-form bit error rate."""
    g = 10 ** (np.asarray(ebn0_db, dtype=float) / 10)
    if channel == "awgn":
        if scheme in ("bpsk", "qpsk"):
            return 0.5 * erfc(np.sqrt(g))
        if scheme == "16qam":
            def q(x):
                return 0.5 * erfc(x / np.sqrt(2))
            a = np.sqrt(0.8 * g)
            return 0.75 * q(a) + 0.5 * q(3 * a) - 0.25 * q(5 * a)  # exact for Gray 16-QAM
    if channel == "rayleigh" and scheme in ("bpsk", "qpsk"):
        return 0.5 * (1 - np.sqrt(g / (1 + g)))
    raise ValueError("no closed form for this case")
