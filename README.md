# Digital Communication BER Simulator

![digital-comm-ber-sim technical overview](docs/figure.jpg)

Monte Carlo bit-error-rate simulation of **BPSK, QPSK and Gray-coded 16-QAM** over **AWGN** and **flat Rayleigh fading** channels, checked against closed-form theory.

![BER curves](docs/ber.png)

## What it covers
- Gray-coded constellation mapping with unit average symbol energy
- Noise scaled from Eb/N0 and bits per symbol
- Coherent detection with perfect channel knowledge for Rayleigh fading
- Theory curves: BPSK/QPSK (AWGN, Rayleigh) and exact Gray 16-QAM (AWGN)

The tests require simulation and theory to agree within 8 % at the tested points.

## Run
```bash
pip install -r requirements.txt
python -m pytest
python demo.py
```

## Next steps
- OFDM with cyclic prefix over a multipath channel
- Channel coding (Hamming, convolutional with Viterbi)
- Pilot-based channel estimation
