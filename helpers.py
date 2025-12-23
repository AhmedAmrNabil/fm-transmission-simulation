import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
import warnings
warnings.filterwarnings('ignore')


def pre_emphasis(signal, pre_emphasis_coeff=0.3):
    return np.append(signal[0], signal[1:] - pre_emphasis_coeff * signal[:-1])


def de_emphasis(signal, pre_emphasis_coeff=0.3):
    de_emphasized = np.zeros_like(signal)
    de_emphasized[0] = signal[0]
    for n in range(1, len(signal)):
        de_emphasized[n] = pre_emphasis_coeff * de_emphasized[n-1] + signal[n]
    return de_emphasized


def dsb_sc_modulate(carrier_freq, fs, message_signal):
    t = np.arange(len(message_signal)) / fs
    carrier = np.cos(2 * np.pi * carrier_freq * t)
    return message_signal * carrier


def fm_modulate(time_vector, data_signal, freq_deviation):

    carrier_freq = 100e6

    kf = 2 * np.pi * freq_deviation
    phi = kf * np.cumsum(data_signal) * (time_vector[1] - time_vector[0])
    wc = 2 * np.pi * carrier_freq

    phase = wc * time_vector + phi

    fm_signal = np.cos(phase)
    return fm_signal


def lowpass_fft(x, cutoff_hz, fs):
    x = np.asarray(x)
    N = x.size

    # FFT of the signal
    X = np.fft.rfft(x)  # only non-negative freqs for real input [web:26]

    # Frequency vector for these bins
    freqs = np.fft.rfftfreq(N, d=1.0/fs)  # [0 .. fs/2] [web:26]

    # Zero out frequencies above cutoff
    X[freqs > cutoff_hz] = 0

    # Back to time domain, force real to drop tiny imag noise
    y = np.fft.irfft(X, n=N).real  # [web:26]

    return y


def bandpass_fft(x, f_low, f_high, fs):
    x = np.asarray(x)
    N = x.size

    # Safety: ordered cutoffs
    if f_low < 0 or f_high <= f_low or f_high > fs / 2:
        raise ValueError("Need 0 <= f_low < f_high <= fs/2")

    # FFT (only non-negative freqs for real input)
    X = np.fft.rfft(x)  # [web:26]

    # Frequency vector for these bins
    freqs = np.fft.rfftfreq(N, d=1.0/fs)  # [0 .. fs/2] [web:26][web:39]

    # Create band-pass mask: keep only f_low <= f <= f_high
    mask = (freqs >= f_low) & (freqs <= f_high)
    X[~mask] = 0  # zero everything outside the band [web:38][web:43]

    # Back to time domain
    y = np.fft.irfft(X, n=N).real  # [web:26]

    return y


def fm_demodulate_simple(sig_fm, time, fs, fd, cutoff_freq=53000, order=8):
    analytic_signal = signal.hilbert(sig_fm)
    phase = np.angle(analytic_signal)
    unwrapped_phase = np.unwrap(phase)
    # Frequency is the derivative of phase
    demodulated_signal = np.gradient(
        unwrapped_phase, time) / (2 * np.pi * fd)  # Scale by freq deviation
    # remove dc offset
    demodulated_signal -= np.mean(demodulated_signal)

    # low pass filter
    demodulated_signal = lowpass_fft(
        demodulated_signal, cutoff_freq, fs)

    # remove the start 100 and end 100 samples to avoid edge effects
    demodulated_signal = demodulated_signal[100:-100]
    # pad with zeros to match original length
    demodulated_signal = np.pad(demodulated_signal, (100, 100), 'constant')

    return -demodulated_signal
