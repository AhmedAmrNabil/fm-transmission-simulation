import numpy as np
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

CARRIER_FREQ = 100e3  # FM carrier frequency (100kHz just for simulation)
TAU = 50e-6  # time constant for pre-emphasis and deemphasis


def apply_preemphasis(fs, data_signal, tau=TAU):
    alpha = np.exp(-1/(fs*tau))

    y = np.zeros_like(data_signal)
    y[0] = data_signal[0]

    for n in range(1, len(data_signal)):
        y[n] = data_signal[n] - alpha*data_signal[n-1]

    return y


def apply_deemphasis(fs, data_signal, tau=TAU):
    alpha = np.exp(-1/(fs*tau))

    y = np.zeros_like(data_signal)
    y[0] = data_signal[0]

    for n in range(1, len(data_signal)):
        y[n] = alpha*y[n-1] + (1-alpha)*data_signal[n]

    return y


def lowpass_filter(fs, data, fc, order=5):
    nyq = 0.5 * fs
    sos = signal.butter(order, fc/nyq, btype='low', output='sos')

    return signal.sosfiltfilt(sos, data)


def bandpass_filter(fs, data, f1, f2, order=2):
    nyq = 0.5 * fs
    sos = signal.butter(order, [f1 / nyq, f2 / nyq], btype='band', output='sos')

    return signal.sosfiltfilt(sos, data)


def fm_modulate(fs, m, deviation_hz):
    kf = 2 * np.pi * deviation_hz

    # Integrate the message signal
    integral_of_m = np.cumsum(m) / fs
    t = np.arange(len(m)) / fs
    x = np.cos(2 * np.pi * CARRIER_FREQ * t + kf * integral_of_m)
    return x


def fm_demodulate(fs, x):
    # differentiate
    y_d = np.gradient(x, 1/fs)

    # envelope detection
    y_envelop = np.abs(signal.hilbert(y_d)) # hilbert is used for envelope detection

    return y_envelop
