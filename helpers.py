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


def bandpass_filter(fs, data_signal, f_low, f_high, order=8):
    b, a = signal.butter(order, [f_low, f_high], btype='band', fs=fs)
    return signal.filtfilt(b, a, data_signal)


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


def fm_demodulate(fs, fm_signal):
    # Step 1: Differentiator (approximate derivative)
    diff_signal = np.diff(fm_signal, prepend=fm_signal[0]) * fs  # df/dt

    # Step 2: Envelope detection using Hilbert transform
    analytic_signal = signal.hilbert(diff_signal)
    envelope = np.abs(analytic_signal)

    # Step 3: Remove DC offset
    demodulated_signal = envelope - np.mean(envelope)

    return demodulated_signal
