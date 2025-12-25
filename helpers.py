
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
    instantaneous_phase = np.unwrap(np.angle(np.asarray(analytic)))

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


def stereo_mpx_encode(fs, L, R, pilot_level=0.1, pilot_freq=19000):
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
    pilot = pilot_level * np.cos(2*np.pi*pilot_freq*t)

    # DSB-SC for L-R at 38 kHz
    dsb = LmR * np.cos(2*np.pi*2*pilot_freq*t)

    return LpR + pilot + dsb


def stereo_mpx_decode(fs, mpx, audio_lpf_hz=15000, pilot_filter_order=4, pilot_freq=19e3):
    mpx = np.asarray(mpx, np.float64)

    # pilot tone filter
    pilot_filtered = bandpass_filter(fs, mpx, pilot_freq - 500, pilot_freq + 500, order=pilot_filter_order)
    pilot_filtered /= (np.max(np.abs(pilot_filtered)) + 1e-12) # normalize to 1

    # double the filtered pilot to get subcarrier of 38 kHz
    pilot_squared = pilot_filtered**2
    subcarrier_recovered = bandpass_filter(fs, pilot_squared, 2*pilot_freq - 500, 2*pilot_freq + 500, order=pilot_filter_order)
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

def add_awgn(signal, snr_db):
    signal_power = np.mean(signal ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power) * np.random.randn(len(signal))
    return signal + noise

def run_fm_system(L, R, fs, freq_dev, input_snr_db=None, pilot_freq=19000, pilot_filter_order=4):
    # transimitter
    mpx = stereo_mpx_encode(fs, L, R, pilot_level=0.10, pilot_freq=pilot_freq)
    fm = fm_modulate(fs, mpx, freq_dev, carrier_freq=100e3)

    # add noise
    if input_snr_db is not None:
        fm = add_awgn(fm, input_snr_db)

    # receiver
    mpx_demod = fm_demodulate(fs, fm)
    L_rec, R_rec, LpR_rec = stereo_mpx_decode(fs, mpx_demod, pilot_filter_order=pilot_filter_order, pilot_freq=pilot_freq)

    return L_rec, R_rec, LpR_rec, fm, mpx, mpx_demod

def load_sample_stereo(filepath, target_fs):
    fs_input, data = wavfile.read(filepath)

    # normalize data to be float in range [-1, 1]
    data = data.astype(np.float32) / (np.max(np.abs(data)) + 1e-12)

    L = data[:, 0]
    R = data[:, 1]

    # lowpass filter the input audio to 15kHz to simulate FM broadcast audio bandwidth limitation
    L = lowpass_filter(fs_input, L, 15000, order=5)
    R = lowpass_filter(fs_input, R, 15000, order=5)

    # we need to resample the input signal to fs since the wav file probably is sampled at 44.1kHz or 48kHz
    num_samples = int(len(L) * target_fs / fs_input)
    t_old = np.arange(len(L)) / fs_input
    t_new = np.arange(num_samples) / target_fs
    L = np.interp(t_new, t_old, L)
    R = np.interp(t_new, t_old, R)


    return L, R, t_new, fs_input

def generate_test_tone(fs, duration, freq, amplitude=0.5):
    t = np.arange(int(fs * duration)) / fs
    return amplitude * np.sin(2 * np.pi * freq * t), t


def calculate_snr(original, recovered):
    # make sure they are the same length and normalize them
    min_len = min(len(original), len(recovered))
    original = original[:min_len]
    recovered = recovered[:min_len]

    original = original / (np.max(np.abs(original)) + 1e-12)
    recovered = recovered / (np.max(np.abs(recovered)) + 1e-12)

    # remove 1% from start and end to avoid filter transients
    trim = int(0.01 * len(original))
    original = original[trim:-trim]
    recovered = recovered[trim:-trim]

    # calculate SNR
    signal_power = np.mean(original ** 2)
    noise = original - recovered
    noise_power = np.mean(noise ** 2)

    # to avoid division by zero, this just means very high SNR
    if noise_power < 1e-12:
        return 100.0

    return 10 * np.log10(signal_power / noise_power)


def measure_bandwidth_99(fs, signal):
    N = len(signal)
    freqs = np.fft.fftfreq(N, 1/fs)
    fft_sig = np.fft.fft(signal)
    power = np.abs(fft_sig) ** 2

    # get positive frequencies only
    freqs_pos = freqs[freqs >= 0]
    power_pos = power[freqs >= 0]

    # sort the frequencies
    sort_idx = np.argsort(freqs_pos)
    freqs_sorted = freqs_pos[sort_idx]
    power_sorted = power_pos[sort_idx]

    total_power = np.sum(power_sorted)
    cumulative = np.cumsum(power_sorted)

    # find frequency where cumulative power reaches 99%
    threshold = 0.99 * total_power
    idx_99 = np.searchsorted(cumulative, threshold)

    if idx_99 >= len(freqs_sorted):
        idx_99 = len(freqs_sorted) - 1

    return freqs_sorted[idx_99]

def measure_thd(signal, fs, fundamental_freq=1000, num_harmonics=5):
    fft_sig = np.abs(np.fft.fft(signal))

    # get fundamental frequency power and harmonic powers
    freq_resolution = fs / len(signal)
    fundamental_idx = int(fundamental_freq / freq_resolution)
    window = max(1, int(50 / freq_resolution))

    fundamental_power = np.max(fft_sig[max(0, fundamental_idx-window):fundamental_idx+window]) ** 2

    # calculate harmonic powers
    harmonic_power = 0
    for h in range(2, num_harmonics + 1):
        harm_freq = h * fundamental_freq
        if harm_freq >= fs / 2:
            break
        harm_idx = int(harm_freq / freq_resolution)
        harm_power = np.max(fft_sig[max(0, harm_idx-window):harm_idx+window]) ** 2
        harmonic_power += harm_power

    # to avoid division by zero
    if fundamental_power < 1e-12:
        return 0.0

    thd = np.sqrt(harmonic_power / fundamental_power) * 100
    return thd


def measure_channel_separation(L_recovered, R_recovered):
    L_power = np.mean(L_recovered ** 2)
    R_power = np.mean(R_recovered ** 2)

    # to avoid division by zero
    if R_power < 1e-12:
        return 100.0

    return 10 * np.log10(L_power / R_power)
