# DSP Final Assignment — Space Travel (Group 25)

**Course:** DTU 22051 — Signals and Linear Systems in Discrete Time  
**GitHub:** https://github.com/Asgila/DSP-Final-assignment-Group-25


This repository contains the complete Digital Signal Processing (DSP) pipeline, modular effect implementations, tests, and generated assets for the *"Andromeda-Bohr-Pauli Zone"* sci-fi audio production assignment. The pipeline assembles a **40–60 second stereo WAV soundtrack** (`final_soundtrack.wav`, 44.1 kHz, 16-bit) simulating spaceship radio communications through multiple space-phenomena phases, along with a visualized spacecraft camera feed (`Spaceship_Image.png`).

---
`DSP_final_assignment_G25.pdf` Holds the report

`Video_Presentation.mp4` Holds the video presentation

---

## Repository Structure

| File / Folder | Description |
| :--- | :--- |
| `main.ipynb` | Master audio pipeline notebook assembling all scenes, generating diagnostic plots (spectrogram, IIR/FIR responses, z-plane pole-zero plot, Welch/periodogram PSD), and exporting `final_soundtrack.wav`. |
| `spaceship.py` | Camera feed visualization — envelope extraction and mirrored graphical rendering of the ship's name (`Spaceship_Image.png`). |
| `synth.py` | Opening calm synthesizer transmission (`Clean_Transmission_Sound.wav`) and instrument-detector confirmation chirp. |
| `tune.py` | Instrument detection — autocorrelation $f_0$ estimation, pitch deviation (cents), spectral centroid, ZCR, zero-phase envelope attack time, and rule-based classifier. |
| `bandpass.py` | 6–8 kHz narrowband anomaly interference + IIR Butterworth (bilinear transform with pre-warping) and FIR Hamming band-stop filters. |
| `broadband.py` | Radiation storm broadband noise generation, spectral shaping, and PSD estimation (Welch's method & periodogram). |
| `Moon_entry.py` | Moon shadow entry — pre-warped Chebyshev Type I low-pass bandwidth cut, quantization reduction, and Hann-windowed progressive dropouts. |
| `blackout.py` | Complete 2.0 s blackout simulation, uniform quantization bit-depth reduction, empirical SNR analysis, and linear/cubic/spline dropout interpolation. |
| `Recovery.py` | Audio loading/anti-alias resampling, step-wise signal recovery, raised-cosine cross-fades, and stereo mastering. |
| `testing/` | Unit and verification scripts (`tune_testing.py`, `blackout_testing.py`) and instrument test recordings (`instrument_sounds/`). |
| `final_soundtrack.wav` | Final mastered 44.1 kHz 16-bit stereo soundtrack. |

---



## Audio Pipeline Phases

1. **Camera Feed:** Mirrored visualization of the spacecraft name from `Spaceship_name.wav` (`Spaceship_Image.png`).
2. **Opening Transmission:** Clean synthesized radio broadcast (`synth.py`).
3. **Instrument Detection:** Recorded instrument classification and pitch-deviation analysis with acoustic confirmation beep (`tune.py`).
4. **Anomaly Interference:** Gradual 6–8 kHz narrowband interference with IIR & FIR band-stop filter analysis (`bandpass.py`).
5. **Radiation Storm:** Broadband noise overlay near the Chebyshev-moon with Welch vs. periodogram PSD comparison (`broadband.py`).
6. **Moon Shadow Entry:** Progressive signal degradation using Chebyshev Type I low-pass filtering, reduced quantization, and Hann-windowed dropouts (`Moon_entry.py`).
7. **Complete Blackout:** 2.0 s complete signal loss with 4-bit quantization SNR and spline-interpolation evaluation (`blackout.py`).
8. **Signal Return & Mastering:** Step-wise restoration to full bandwidth, smooth cross-fades, and stereo export (`Recovery.py`).

---

## How to Run

### 1. Prerequisites
Install the required Python packages (Python 3.10+):
```bash
pip install numpy scipy matplotlib jupyter
```

### 2. Run the Full Pipeline
Open and execute all cells in `main.ipynb` to regenerate `final_soundtrack.wav` and all analysis plots:
```bash
jupyter notebook main.ipynb
```



---

## Group 25 Contributions

- **Asger Frimor:** Instrument detection (`tune.py`) & Complete blackout (`blackout.py`)
- **Asger Johansen:** Narrowband anomaly & IIR/FIR band-stop filters (`bandpass.py`), Anomaly Interference
- **Alexander:** Moon shadow entry & Chebyshev filter (`Moon_entry.py`), Step-wise signal recovery (`Recovery.py`)
- **Dmitrii:** Camera feed visualization (`spaceship.py`), Opening synthesizer transmission (`synth.py`), clear radio broadcast
