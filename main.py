from scipy.signal import envelope, butter, lfilter, hilbert
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt


class FMModulator:
    def __init__(self, carrier_freq, fs, pre_emphasis_coeff=0.95):
        self.carrier_freq = carrier_freq
        self.fs = fs  # sampling frequency
        self.pre_emphasis_coeff = pre_emphasis_coeff
        self.pilot_freq = 19000  # 19 kHz pilot tone for stereo
        self.carrier_amplitude = 1.0

    @staticmethod
    def modulate_am_dsb_sc(signal, carrier_freq, sampling_freq):
        t = np.arange(len(signal)) / sampling_freq
        carrier = np.cos(2 * np.pi * carrier_freq * t)
        return signal * carrier

    def pre_emphasis(self, signal):
        emphasized_signal = np.append(
            signal[0], signal[1:] - self.pre_emphasis_coeff * signal[:-1])
        return emphasized_signal

    def module_fm(self, signal, carrier_freq, sampling_freq, k_f):
        t = np.arange(len(signal)) / sampling_freq
        integral_of_signal = np.cumsum(signal) / sampling_freq
        return self.carrier_amplitude * np.cos(2 * np.pi * carrier_freq * t + k_f * integral_of_signal)

    def modulate(self, signal, delta_f=75000):
        L = signal[:, 0]
        R = signal[:, 1]

        baseband = L + R
        modulated_l_r_diff = self.modulate_am_dsb_sc(
            L - R, self.pilot_freq * 2, self.fs)
        pilot_tone = 0.1 * np.cos(2 * np.pi * self.pilot_freq *
                                  np.arange(len(baseband)) / self.fs)
        m = baseband + modulated_l_r_diff + pilot_tone
        m = self.pre_emphasis(m)

        # Compute k_f from delta_f
        A_max = np.max(np.abs(m))
        k_f = 2 * np.pi * delta_f / A_max

        fm_signal = self.module_fm(m, self.carrier_freq, self.fs, k_f)
        return fm_signal


if __name__ == "__main__":
    # --- Read WAV once ---
    fs, data = wavfile.read('test.wav')
    data = data / np.max(np.abs(data))

    # FM modulation using your FMModulator class
    modulator = FMModulator(carrier_freq=100e3, fs=fs)
    fm_signal = modulator.modulate(signal=data, delta_f=75000)
    
    wavfile.write('fm_modulated.wav', fs, fm_signal.astype(np.float32))
