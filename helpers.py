import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from librosa.effects import preemphasis, deemphasis
import warnings
warnings.filterwarnings('ignore')

CARRIER_FREQ = 100e3  # FM carrier frequency (100khz for simulation)


def apply_preemphasis(data_signal):
    return preemphasis(data_signal)


def apply_deemphasis(data_signal):
    return deemphasis(data_signal)


def lowpass_filter(fs, data_signal, cutoff_hz, order=8):
    b, a = signal.butter(order, cutoff_hz, btype='low', fs=fs)
    return signal.filtfilt(b, a, data_signal)


def bandpass_filter(fs, x, f_low, f_high, order=8):
    x = np.asarray(x)
    if np.any(~np.isfinite(x)):
        raise ValueError("Input contains NaN/Inf")
    if not (0 < f_low < f_high < fs/2):
        raise ValueError("Cutoffs must satisfy 0 < f_low < f_high < fs/2")

    sos = signal.butter(order, [f_low, f_high],
                        btype='bandpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x)


def dsb_sc_modulate(fs, data_signal, carrier_freq=38000):
    t = np.arange(len(data_signal)) / fs
    carrier = np.cos(2 * np.pi * carrier_freq * t)
    return data_signal * carrier


def fm_modulate(fs, data_signal, freq_deviation):

    t = np.arange(len(data_signal)) / fs
    carrier = 2 * np.pi * CARRIER_FREQ

    kf = 2 * np.pi * freq_deviation
    phi = kf * np.cumsum(data_signal) / fs

    fm_signal = np.cos(carrier * t + phi)
    return fm_signal


def fm_demodulate(fs, fm_signal, freq_deviation=None):
    # Make analytic signal from real passband
    z = signal.hilbert(fm_signal)                       # complex analytic
    t = np.arange(len(fm_signal)) / fs

    # Mix down to (near) baseband so carrier term doesn't dominate
    z_bb = z * np.exp(-1j * 2*np.pi*CARRIER_FREQ * t)

    # Instantaneous phase -> unwrap -> discrete-time derivative
    phase = np.unwrap(np.angle(z_bb))
    dphase = np.diff(phase, prepend=phase[0])           # rad/sample
    inst_freq = (fs / (2*np.pi)) * dphase               # Hz (baseband)

    if freq_deviation is not None:
        inst_freq /= freq_deviation       # ~= original data_signal

    return inst_freq - np.mean(inst_freq)
