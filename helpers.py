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


def lowpass_filter(fs, data_signal, fc, order=8):
    sos = signal.butter(order, fc, btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, data_signal)


def bandpass_filter(fs, data_signal, f1, f2, order=6):
    sos = signal.butter(order, [f1, f2], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, data_signal)


def dsb_sc_modulate(fs, data_signal, carrier_freq=38000):
    t = np.arange(len(data_signal)) / fs
    carrier = np.cos(2 * np.pi * carrier_freq * t)
    return data_signal * carrier


def fm_modulate(fs, m, deviation_hz):
    m = np.asarray(m, np.float64)
    phase = 2 * np.pi * deviation_hz * np.cumsum(m) / fs
    n = np.arange(len(m))
    return np.cos(2 * np.pi * CARRIER_FREQ * n / fs + phase)


def fm_demodulate(fs, x, deviation_hz):
    x = np.asarray(x, np.float64)
    z = signal.hilbert(x)
    n = np.arange(len(z))
    z *= np.exp(-1j * 2 * np.pi * CARRIER_FREQ * n / fs)

    prod = z[1:] * np.conj(z[:-1])
    dphi = np.angle(prod)
    inst_freq = np.concatenate([[0.0], (fs/(2*np.pi))*dphi])

    m_hat = inst_freq / deviation_hz
    m_hat -= np.mean(m_hat)
    return m_hat
