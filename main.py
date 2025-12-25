
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
from scipy import signal

import warnings
warnings.filterwarnings('ignore')


def apply_preemphasis(fs, data_signal, tau=50e-6):
    # it is a high-pass filter
    alpha = np.exp(-1/(fs*tau))

    y = np.zeros_like(data_signal)
    y[0] = data_signal[0]

    for n in range(1, len(data_signal)):
        y[n] = data_signal[n] - alpha*data_signal[n-1]

    return y


def apply_deemphasis(fs, data_signal, tau=50e-6):
    # same as lowpass filter with RC time constant tau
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


def fm_modulate(fs, m, deviation_hz, carrier_freq):
    kf = 2 * np.pi * deviation_hz

    # integrate the message signal
    integral_of_m = np.cumsum(m) / fs
    t = np.arange(len(m)) / fs
    x = np.cos(2 * np.pi * carrier_freq * t + kf * integral_of_m)

    return x


def fm_demodulate(fs, x):
    # hilbert helps get signal with phase shift of 90 degrees as a complex signal so we can get the envelope correctly without distortion because of zero crossings
    # why? https://dsp.stackexchange.com/questions/74677/envelope-detection-using-matlab-hilbert-function/74679#74679
    # the question was about matlab but same applied to our python implementation too
    analytic = signal.hilbert(x)

    # unwrap phase to avoid discontinuities of angle
    instantaneous_phase = np.unwrap(np.angle(analytic))

    # differentiate phase to get frequency deviation
    y = np.gradient(instantaneous_phase, 1/fs) / (2 * np.pi)

    # dc blocker
    y = y - np.mean(y)

    return y

def plot_spectrum(fs, data):
    N = len(data)
    freqs = np.fft.fftfreq(N, 1/fs)
    fft_data = np.fft.fft(data)
    magnitude = np.abs(fft_data) / N

    # plot only positive frequencies
    freqs_pos = freqs[freqs >= 0]
    magnitude_pos = magnitude[freqs >= 0] * 2

    return freqs_pos, magnitude_pos


def plot_signal(time, data, title="Signal", xlabel="Time (s)", ylabel="Amplitude", fs=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # time domain plot
    axes[0].plot(time, data)
    axes[0].set_title(f"{title} (Time Domain)")
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    axes[0].grid(True)

    if fs is None:
        fs = 1 / (time[1] - time[0]) if len(time) > 1 else 1

    # frequency domain plot
    freqs, magnitude = plot_spectrum(fs, data)

    magnitude_db = 20 * np.log10(magnitude + 1e-12)

    axes[1].plot(freqs / 1000, magnitude_db)  # convert Hz to kHz
    axes[1].set_title(f"{title} (Frequency Domain)")
    axes[1].set_xlabel("Frequency (kHz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].grid(True)
    axes[1].set_xlim([0, fs/2000]) # limit x-axis to fs/2 in kHz

    plt.tight_layout()


def stereo_mpx_encode(fs, L, R, pilot_level=0.1):
    L = np.asarray(L, np.float64)
    R = np.asarray(R, np.float64)

    # pre emphasis to each of the channels separately
    L_pre = apply_preemphasis(fs, L)
    R_pre = apply_preemphasis(fs, R)

    # L+R & L-R
    LpR = L_pre + R_pre
    LmR = L_pre - R_pre

    t = np.arange(len(L)) / fs

    # pilot tone at 19 kHz
    pilot = pilot_level * np.cos(2*np.pi*19000*t)

    # DSB-SC for L-R at 38 kHz
    dsb = LmR * np.cos(2*np.pi*38000*t)

    return LpR + pilot + dsb


def stereo_mpx_decode(fs, mpx, audio_lpf_hz=15000):
    mpx = np.asarray(mpx, np.float64)

    # pilot tone filter
    pilot_filtered = bandpass_filter(fs, mpx, 18500, 19500, order=4)
    pilot_filtered /= (np.max(np.abs(pilot_filtered)) + 1e-12) # normalize to 1

    # double the filtered pilot to get subcarrier of 38 kHz
    pilot_squared = pilot_filtered**2
    subcarrier_recovered = bandpass_filter(fs, pilot_squared, 37500, 39500, order=4)
    subcarrier_recovered /= (np.max(np.abs(subcarrier_recovered)) + 1e-12)

    # L+R filter
    LpR = lowpass_filter(fs, mpx, audio_lpf_hz, order=5)

    # L-R demodulation
    LmR_demod = mpx * subcarrier_recovered * 2 # multiply by 2 to restore amplitude
    LmR = lowpass_filter(fs, LmR_demod, audio_lpf_hz, order=4)

    # restore L and R
    L = LpR + LmR
    R = LpR - LmR

    # de emphasis to each of the channels separately and the L+R signal
    L_final = apply_deemphasis(fs, L)
    R_final = apply_deemphasis(fs, R)
    LpR_final = apply_deemphasis(fs, LpR)

    L_final = lowpass_filter(fs, L_final, audio_lpf_hz, order=5)
    R_final = lowpass_filter(fs, R_final, audio_lpf_hz, order=5)
    LpR_final = lowpass_filter(fs, LpR_final, audio_lpf_hz, order=5)

    # return left, right and mono (L+R)
    return L_final, R_final, LpR_final


if __name__ == "__main__":

    # taking the max Δf required in the doc which is 100kHz
    # and composite maximum frequency fm = 53kHz
    # Bandwidth of FM using Carson's rule = 2 (Δf + fm) = 2 (100k + 53k) = 306kHz
    # so we can take fs = 2 * 306k = 612kHz which we might round it to 620kHz

    fs = 620e3
    pilot_freq = 19e3
    freq_dev = 100e3   # Δf

    fs_input, data = wavfile.read('test.wav')

    # normalize data to be float in range [-1, 1]
    data = data.astype(np.float32) / (np.max(np.abs(data)) + 1e-12)

    L = data[:, 0]
    R = data[:, 1]

    # lowpass filter the input audio to 15kHz to simulate FM broadcast audio bandwidth limitation
    L = lowpass_filter(fs_input, L, 15000, order=5)
    R = lowpass_filter(fs_input, R, 15000, order=5)

    orig_bandpassed = np.column_stack((L, R))
    wavfile.write('orig_filtered.wav', fs_input, (orig_bandpassed * 32767).astype(np.int16))

    plot_signal(np.arange(len(L)) / fs_input, L, title="Original Left Channel", xlabel="Time (s)", ylabel="Amplitude", fs=fs_input)
    #plt.show()
    plot_signal(np.arange(len(R)) / fs_input, R, title="Original Right Channel", xlabel="Time (s)", ylabel="Amplitude", fs=fs_input)
    #plt.show()

    # we need to resample the input signal to fs since the wav file probably is sampled at 44.1kHz or 48kHz
    num_samples = int(len(L) * fs / fs_input)
    t_old = np.arange(len(L)) / fs_input
    t_new = np.arange(num_samples) / fs
    L = np.interp(t_new, t_old, L)
    R = np.interp(t_new, t_old, R)
    t = t_new

    # at transmitter
    mpx = stereo_mpx_encode(fs, L, R, pilot_level=0.10)
    plot_signal(t, mpx, title="Stereo MPX Signal", xlabel="Time (s)", ylabel="Amplitude", fs=fs)
    #plt.show()

    # carrier freq in real life is in MHz but here we use smaller freq for simulation to avoid high sampling rates
    fm = fm_modulate(fs, mpx, freq_dev, carrier_freq=100e3)
    plot_signal(t, fm, title="FM Modulated Signal", xlabel="Time (s)", ylabel="Amplitude", fs=fs)
    #plt.show()

    # at receiver
    mpx_demod = fm_demodulate(fs, fm)
    plot_signal(t, mpx_demod, title="Demodulated MPX Signal", xlabel="Time (s)", ylabel="Amplitude", fs=fs)
    #plt.show()

    L_rec, R_rec, LpR_rec = stereo_mpx_decode(fs, mpx_demod)
    t = t[:len(L_rec)]

    plot_signal(t, L_rec, title="Recovered Left Channel", xlabel="Time (s)", ylabel="Amplitude", fs=fs)
    #plt.show()
    plot_signal(t, R_rec, title="Recovered Right Channel", xlabel="Time (s)", ylabel="Amplitude", fs=fs)
    #plt.show()
    plot_signal(t, LpR_rec, title="Recovered Mono Channel (L+R)", xlabel="Time (s)", ylabel="Amplitude", fs=fs)
    #plt.show()

    # remove 10ms from start and end to avoid transient effects from the filters making the normalization inaccurate
    trim_samples = int(0.01 * fs)
    L_rec = L_rec[trim_samples:-trim_samples]
    R_rec = R_rec[trim_samples:-trim_samples]
    LpR_rec = LpR_rec[trim_samples:-trim_samples]
    t = t[trim_samples:-trim_samples]

    # normalize recovered signals
    L_rec /= (np.max(np.abs(L_rec)) + 1e-12)
    R_rec /= (np.max(np.abs(R_rec)) + 1e-12)
    LpR_rec /= (np.max(np.abs(LpR_rec)) + 1e-12)

    # resample back to original fs_input
    downsample_factor = int(fs / fs_input)
    L_out = L_rec[::downsample_factor]
    R_out = R_rec[::downsample_factor]
    LpR_out = LpR_rec[::downsample_factor]

    # write output wav files
    min_len = min(len(L_out), len(R_out)) # in case lengths differ slightly

    stereo_signal = np.column_stack((L_out[:min_len], R_out[:min_len]))
    wavfile.write('stereo_recovered.wav', fs_input, (stereo_signal * 32767).astype(np.int16))

    mono_signal = LpR_out[:min_len]
    wavfile.write('mono_recovered.wav', fs_input, (mono_signal * 32767).astype(np.int16))
