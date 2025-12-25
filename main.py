
import numpy as np
from scipy.io import wavfile
from helpers import (apply_preemphasis, apply_deemphasis,
                     lowpass_filter, fm_modulate, fm_demodulate, bandpass_filter)

from scipy import signal
import matplotlib.pyplot as plt


def plot_signal(time_vector, data_signal, title="Signal", xlabel="Time (s)", ylabel="Amplitude"):
    plt.figure(figsize=(10, 4))
    if isinstance(data_signal, list):
        for idx, sig in enumerate(data_signal):
            plt.plot(time_vector, sig, label=f'Signal {idx+1}', alpha=0.7)
        plt.legend()
    else:
        plt.plot(time_vector, data_signal)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid()
    plt.tight_layout()


def stereo_mpx_encode(fs, L, R, audio_lpf_hz=15000, pilot_level=0.1):
    L = np.asarray(L, np.float64)
    R = np.asarray(R, np.float64)

    # Apply pre-emphasis first
    L_pre = apply_preemphasis(fs, L)
    R_pre = apply_preemphasis(fs, R)

    # Create L+R and L-R signals
    LpR = L_pre + R_pre
    LmR = L_pre - R_pre

    # Generate time vector
    t = np.arange(len(L)) / fs

    # Create pilot tone at 19 kHz
    pilot = pilot_level * np.sin(2*np.pi*19000*t)

    # Create DSB-SC modulated subcarrier at 38 kHz
    subcarrier = np.cos(2*np.pi*38000*t)
    dsb = LmR * subcarrier

    # Composite multiplex signal
    mpx = LpR + pilot + dsb

    return mpx


def stereo_mpx_decode(fs, mpx, audio_lpf_hz=15000):
    mpx = np.asarray(mpx, np.float64)

    # Remove DC offset
    mpx = mpx - np.mean(mpx)

    # Recover pilot tone (19 kHz)
    pilot_filtered = bandpass_filter(fs, mpx, 18000, 20000, order=2)

    # Double the pilot frequency to get 38 kHz subcarrier
    pilot_squared = pilot_filtered**2
    pilot_squared -= np.mean(pilot_squared)  # Remove DC component
    subcarrier_recovered = bandpass_filter(
        fs, pilot_squared, 36000, 40000, order=2)

    # Normalize subcarrier
    subcarrier_recovered /= (np.max(np.abs(subcarrier_recovered)) + 1e-12)

    # Extract L+R (lowpass filter the MPX)
    LpR = lowpass_filter(fs, mpx, audio_lpf_hz, order=5)

    # Demodulate L-R by multiplying with recovered subcarrier
    LmR_raw = mpx * subcarrier_recovered * -2
    LmR = lowpass_filter(fs, LmR_raw, audio_lpf_hz, order=5)

    # Matrix decoding
    L_rec = LpR + LmR
    R_rec = LpR - LmR

    # Apply de-emphasis
    L_final = apply_deemphasis(fs, L_rec)
    R_final = apply_deemphasis(fs, R_rec)

    L_final = lowpass_filter(fs, L_final, audio_lpf_hz, order=5)
    R_final = lowpass_filter(fs, R_final, audio_lpf_hz, order=5)

    # Normalize
    peak = np.max(np.abs([L_final, R_final])) + 1e-12
    L_final /= peak
    R_final /= peak

    return L_final, R_final, LpR


if __name__ == "__main__":

    fs = 1200000  # 1.2 MHz sampling frequency
    pilot_freq = 19000  # 19 kHz pilot tone frequency
    freq_dev = 75000   # 75 kHz frequency deviation

    fs_input, data = wavfile.read('test.wav')
    data = data.astype(np.float32) / (np.max(np.abs(data)) + 1e-12)

    # Extract left and right channels
    L = data[:, 0]
    R = data[:, 1]

    num_samples = int(len(L) * fs / fs_input)
    t_old = np.arange(len(L)) / fs_input
    t_new = np.arange(num_samples) / fs
    L = np.interp(t_new, t_old, L)
    R = np.interp(t_new, t_old, R)
    t = t_new

    mpx = stereo_mpx_encode(fs, L, R, pilot_level=0.10)
    fm = fm_modulate(fs, mpx, freq_dev)
    mpx_hat = fm_demodulate(fs, fm)
    L_rec, R_rec, LpR_rec = stereo_mpx_decode(fs, mpx_hat)

    # remove the start and the end values for transient effects
    transient = 200
    L_rec = L_rec[transient:-transient]
    R_rec = R_rec[transient:-transient]
    L = L[transient:len(L_rec)+transient]
    R = R[transient:len(R_rec)+transient]
    L = L[:len(L_rec)]
    R = R[:len(R_rec)]

    L /= (np.max(np.abs(L)) + 1e-12)
    R /= (np.max(np.abs(R)) + 1e-12)
    L_rec /= (np.max(np.abs(L_rec)) + 1e-12)
    R_rec /= (np.max(np.abs(R_rec)) + 1e-12)

    t = t[:len(L_rec)]

    print("Saving output files...")
    downsample_factor = int(fs / fs_input)
    L_out = L_rec[::downsample_factor]
    R_out = R_rec[::downsample_factor]

    # Ensure equal length
    min_len = min(len(L_out), len(R_out))
    stereo_signal = np.column_stack((L_out[:min_len], R_out[:min_len]))
    wavfile.write('stereo_recovered.wav', fs_input,
                  (stereo_signal * 32767).astype(np.int16))

    mono_signal = LpR_rec[::downsample_factor][:min_len]
    mono_signal /= (np.max(np.abs(mono_signal)) + 1e-12)
    wavfile.write('mono_recovered.wav', fs_input,
                  (mono_signal * 32767).astype(np.int16))