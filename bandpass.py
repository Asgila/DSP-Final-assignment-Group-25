"""Narrowband anomaly (6-8 kHz) noise, IIR bilinear band-pass/band-stop, and FIR band-stop."""

import numpy as np
import scipy.signal as signal


def prewarp_frequency(f, fs):
    """Pre-warp digital frequency f (Hz) to analog angular frequency (rad/s) for bilinear transform."""
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive.")
    if not (0 < f < fs / 2):
        raise ValueError("Frequency must be between 0 and Nyquist frequency.")

    Ts = 1.0 / fs # Convert sampling frequency to sampling period
    w = 2.0 * np.pi * f # Convert frequency to angular frequency
    return (2.0 / Ts) * np.tan(w * Ts / 2.0) # return the pre-warped analog frequency (rad/s)


def _design_bilinear_band(band, fs, order, btype):
    f1, f2 = band 
    # design an analog lowpass prototype filter with a cutoff at 1 rad/s
    b_proto, a_proto = signal.iirfilter(Wn=1.0, N=order, analog=True, ftype="butter", btype="low")

    # Pre-warp the frequencies
    w1 = prewarp_frequency(f1, fs) 
    w2 = prewarp_frequency(f2, fs)
    w0 = np.sqrt(w1 * w2) # calculate the center frequency for bandpass/bandstop using the geometric mean
    bw = w2 - w1 # calculate the bandwidth for bandpass/bandstop

    # Transform the analog lowpass filter to the desired band type
    if btype == "bandpass":
        b_analog, a_analog = signal.lp2bp(b_proto, a_proto, w0, bw)
    elif btype == "bandstop":
        b_analog, a_analog = signal.lp2bs(b_proto, a_proto, w0, bw)
    else:
        raise ValueError("btype must be 'bandpass' or 'bandstop'.")
    # Use the bilinear transform to convert the analog filter to a digital filter,
    # and return the digital filter coefficients.
    return signal.bilinear(b_analog, a_analog, fs=fs)


def design_iir_bandpass(passband=(6000.0, 8000.0), fs=44100, order=4):
    """Design an IIR Butterworth bandpass filter via analog prototype + pre-warped bilinear transform."""
    return _design_bilinear_band(passband, fs, order, "bandpass")


def design_iir_bandstop(stopband=(6000.0, 8000.0), fs=44100, order=4):
    """Design an IIR Butterworth band-stop filter via analog prototype + pre-warped bilinear transform."""
    return _design_bilinear_band(stopband, fs, order, "bandstop")


def design_fir_bandstop(stopband=(6000.0, 8000.0), fs=44100, numtaps=401, window="hamming"):
    """Design a linear-phase FIR band-stop filter using the window method (firwin)."""
    if numtaps % 2 == 0:
        numtaps += 1  # Odd length ensures Type I symmetric FIR for band-stop
    # Design the FIR band-stop filter
    b = signal.firwin(numtaps, list(stopband), pass_zero="bandstop", window=window, fs=fs)
    return b, np.array([1.0]) # return the FIR filter coefficients and a0=1 for the denominator of the FIR filter

def design_fir_bandpass(passband=(6000.0, 8000.0), fs=44100, numtaps=401, window="hamming"):
    """Design a linear-phase FIR band-pass filter using the window method (firwin)."""
    if numtaps % 2 == 0:
        numtaps += 1  # Odd length ensures Type I symmetric FIR for band-pass
    # Design the FIR band-pass filter
    b = signal.firwin(numtaps, list(passband), pass_zero="bandpass", window=window, fs=fs)
    return b, np.array([1.0]) # return the FIR filter coefficients and a0=1 for the denominator of the FIR filter




def generate_narrowband_noise(n_samples, fs=44100, band=(6000.0, 8000.0), order=4, numtaps=401, window="hamming", filter_type="iir", seed=42):
    """Generate unit-RMS narrowband noise confined to the specified frequency band."""
    # Generate white noise
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples)
    # create a bandpass filter to isolate the desired frequency band
    if filter_type == "iir":
        b_bp, a_bp = design_iir_bandpass(band, fs=fs, order=order)
        narrow = signal.lfilter(b_bp, a_bp, white) # Apply the bandpass filter to the white noise
    elif filter_type == "fir":
        b_bp, a_bp = design_fir_bandpass(band, fs=fs, numtaps=401, window=window)
        narrow = signal.filtfilt(b_bp, a_bp, white) # Use filtfilt for zero-phase filtering with FIR
    else:
        raise ValueError("filter_type must be 'iir' or 'fir'.")
    
    # Normalize the narrowband noise to have unity RMS
    rms = np.sqrt(np.mean(narrow**2))
    return narrow / rms if rms > 0 else narrow


def apply_anomaly_phase(
    clean_signal,
    fs=44100,
    band=(6000.0, 8000.0), # 6-8 kHz narrowband interference
    noise_level=0.18,
    order_noise=4, # order of the IIR filter for generating narrowband noise
    order=4, # order of the IIR filters
    fir_numtaps=401, # number of taps for the FIR filter
    cleanup_fraction=0.45, # fraction of the signal to clean up
    noise_filter_type="iir", # type of filter to use for generating narrowband noise
    filter_type="iir", # type of filter to use for cleaning up the interference
    seed=42,
):
    """
    Simulate entering the 6-8 kHz anomaly zone and engaging a band-stop filter to remove it.

    First (1 - cleanup_fraction) of the segment ramps in the 6-8 kHz narrowband interference;
    the remaining cleanup_fraction demonstrates removing the interference with IIR or FIR band-stop.
    """
    x = np.asarray(clean_signal, dtype=float)
    n = len(x)
    noise = generate_narrowband_noise(n, fs=fs, band=band, order=order_noise, filter_type=noise_filter_type, seed=seed)

    # Gradual fade-in of the 6-8 kHz hum over the first half, then steady interference
    split = int((1.0 - cleanup_fraction) * n) # calculate the split index for the fade-in and cleanup phases
    env = np.ones(n, dtype=float) # create an array of ones to hold the envelope for ramping the noise.
    ramp_len = max(1, int(0.6 * split)) # calculate the length of the ramp for the fade-in phase
    env[:ramp_len] = np.linspace(0.0, 1.0, ramp_len) # apply a linear ramp from 0 to 1, to the envelope for the fade-in phase

    # add the ramped narrowband noise to the clean signal, scaled by the specified noise level. 
    noisy_signal = x + noise_level * env * noise

    # Design the band-stop filters (IIR and FIR) for removing the 6-8 kHz interference
    b_iir_bs, a_iir_bs = design_iir_bandstop(band, fs=fs, order=order)
    b_fir_bs, a_fir_bs = design_fir_bandstop(band, fs=fs, numtaps=fir_numtaps)

    # Apply the selected band-stop filter to the noisy signal to remove the interference.
    if filter_type.lower() == "iir":
        cleaned_full = signal.lfilter(b_iir_bs, a_iir_bs, noisy_signal)
    elif filter_type.lower() == "fir":
        cleaned_full = signal.filtfilt(b_fir_bs, a_fir_bs, noisy_signal) # Use filtfilt for zero-phase filtering with FIR
    else:
        raise ValueError("filter_type must be 'iir' or 'fir'.")

     
    output = np.copy(noisy_signal)
    # At split point, replace the noisy signal with the cleaned signal to demonstrate the effect of the band-stop filter.
    output[split:] = cleaned_full[split:] 

    filters = {
        "iir_bandstop": (b_iir_bs, a_iir_bs),
        "fir_bandstop": (b_fir_bs, a_fir_bs),
    }
    # We want to return the output signal, 
    # the generated narrowband noise for plotting with welch,
    # and the filter coefficients to plot and analyse stability.
    return output, noise, filters # also return the band-stop filter coefficients so they can be plotted.
