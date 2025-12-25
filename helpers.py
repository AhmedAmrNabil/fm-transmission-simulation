import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
import warnings
warnings.filterwarnings('ignore')

CARRIER_FREQ = 100e3  # FM carrier frequency (100kHz for simulation)
TAU = 50e-6  # FM pre-emphasis time constant (50 microseconds)


def apply_preemphasis(fs, data_signal, tau=TAU):
    alpha = np.exp(-1/(fs*tau))
    y = np.zeros_like(data_signal)
    for n in range(1, len(data_signal)):
        y[n] = data_signal[n] - alpha*data_signal[n-1]
    return y


def apply_deemphasis(fs, data_signal, tau=TAU):
    alpha = np.exp(-1/(fs*tau))
    y = np.zeros_like(data_signal)
    for n in range(1, len(data_signal)):
        y[n] = alpha*y[n-1] + (1-alpha)*data_signal[n]
    return y


def lowpass_filter(fs, data_signal, fc, order=5):
    b, a = signal.butter(order, fc/(fs/2), btype='lowpass')
    return signal.filtfilt(b, a, data_signal)


def bandpass_filter(fs, data_signal, f1, f2, order=2):
    # Use second-order sections for numerical stability at high orders
    sos = signal.butter(order, [f1/(fs/2), f2/(fs/2)], btype='bandpass', output='sos')
    return signal.sosfiltfilt(sos, data_signal)


def fm_modulate(fs, m, deviation_hz):
    kf = 2 * np.pi * deviation_hz
    t = np.arange(len(m)) / fs
    phase = np.cumsum(m) / fs
    return np.cos(2 * np.pi * CARRIER_FREQ * t + kf * phase)


def fm_demodulate(fs, x):
    analytic = signal.hilbert(x)
    phase = np.unwrap(np.angle(analytic))
    demod = np.diff(phase)
    return demod
