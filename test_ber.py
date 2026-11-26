import numpy as np
import pytest

from ber import BITS_PER_SYMBOL, modulate, demodulate, simulate, theory


@pytest.mark.parametrize("scheme", BITS_PER_SYMBOL)
def test_noiseless_round_trip_and_unit_energy(scheme):
    bits = np.random.default_rng(1).integers(0, 2, 40_000)
    symbols = modulate(bits, scheme)
    assert np.array_equal(demodulate(symbols, scheme), bits)
    assert np.mean(np.abs(symbols) ** 2) == pytest.approx(1, rel=0.02)


@pytest.mark.parametrize("scheme,db,channel", [
    ("bpsk", 4, "awgn"), ("qpsk", 4, "awgn"), ("16qam", 8, "awgn"),
    ("bpsk", 10, "rayleigh"), ("qpsk", 10, "rayleigh"),
])
def test_simulation_matches_theory(scheme, db, channel):
    measured = simulate(scheme, db, channel, n_bits=1_000_000)
    assert measured == pytest.approx(theory(scheme, db, channel), rel=0.08)


def test_unknown_channel_rejected():
    with pytest.raises(ValueError):
        simulate("bpsk", 5, "optical")
