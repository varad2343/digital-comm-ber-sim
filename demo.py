"""Sweep Eb/N0, compare with theory and save the BER plot."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ber import simulate, theory

snr = np.arange(0, 15, 2)
plt.figure(figsize=(9, 6))
for scheme, channel in (("bpsk", "awgn"), ("16qam", "awgn"), ("bpsk", "rayleigh")):
    sim = np.array([simulate(scheme, s, channel, n_bits=2_000_000) for s in snr])
    line, = plt.semilogy(snr, theory(scheme, snr, channel), label=f"{scheme.upper()} {channel} (theory)")
    mask = sim > 0
    plt.semilogy(snr[mask], sim[mask], "o", color=line.get_color(), label=f"{scheme.upper()} {channel} (sim)")
    print(scheme, channel, " ".join(f"{v:.2e}" for v in sim))
plt.ylim(1e-6, 1)
plt.grid(True, which="both", alpha=0.3)
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Bit error rate")
plt.legend()
plt.tight_layout()
Path("docs").mkdir(exist_ok=True)
plt.savefig("docs/ber.png", dpi=120)
