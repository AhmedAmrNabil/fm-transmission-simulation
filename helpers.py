
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
from scipy import signal

import warnings
warnings.filterwarnings('ignore')


def apply_preemphasis(fs, data_signal, tau=50e-6):
    # it is a high-pass filter
    # Pre-emphasis: H(z) = 1 - alpha*z^(-1)
    alpha = np.exp(-1/(fs*tau))

    b = [1, -alpha]
    a = [1]
    y = signal.lfilter(b, a, data_signal)

    return y


def apply_deemphasis(fs, data_signal, tau=50e-6):
    # De-emphasis is the inverse of pre-emphasis
    # De-emphasis: H(z) = 1 / (1 - alpha*z^(-1))
    # This is a first-order IIR lowpass filter: y[n] = alpha*y[n-1] + x[n]
    alpha = np.exp(-1/(fs*tau))

    b = [1]
    a = [1, -alpha]
    y = signal.lfilter(b, a, data_signal)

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
    pilot_filtered = bandpass_filter(fs, mpx, pilot_freq - 200, pilot_freq + 200, order=pilot_filter_order)

    # use Hilbert transform to get the instantaneous phase of the pilot
    analytic_pilot = signal.hilbert(pilot_filtered)
    pilot_phase = np.unwrap(np.angle(analytic_pilot))

    # generate the 38 kHz subcarrier by doubling the pilot phase
    subcarrier_recovered = np.cos(2 * pilot_phase)

    # L+R filter
    LpR = lowpass_filter(fs, mpx, audio_lpf_hz, order=5)

    # L-R demodulation
    LmR_demod = mpx * subcarrier_recovered * 2  # multiply by 2 to restore amplitude
    LmR = lowpass_filter(fs, LmR_demod, audio_lpf_hz, order=4)

    # restore L and R
    L = (LpR + LmR) / 2
    R = (LpR - LmR) / 2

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
    # transmitter
    mpx = stereo_mpx_encode(fs, L, R, pilot_level=0.10, pilot_freq=pilot_freq)

    # normalize MPX to ensure full deviation is used
    mpx_peak = np.max(np.abs(mpx))
    if mpx_peak > 0:
        mpx_normalized = mpx / mpx_peak
    else:
        mpx_normalized = mpx

    fm = fm_modulate(fs, mpx_normalized, freq_dev, carrier_freq=100e3)

    # add noise
    if input_snr_db is not None:
        fm = add_awgn(fm, input_snr_db)

    # receiver
    mpx_demod = fm_demodulate(fs, fm)
    mpx_demod_scaled = (mpx_demod / freq_dev) * mpx_peak

    L_rec, R_rec, LpR_rec = stereo_mpx_decode(fs, mpx_demod_scaled, pilot_filter_order=pilot_filter_order, pilot_freq=pilot_freq)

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
    # make sure they are the same length
    min_len = min(len(original), len(recovered))
    original = original[:min_len].copy()
    recovered = recovered[:min_len].copy()

    # remove 5% from start and end to avoid filter transients
    trim = int(0.05 * len(original))
    if trim > 0:
        original = original[trim:-trim]
        recovered = recovered[trim:-trim]

    # remove DC
    original = original - np.mean(original)
    recovered = recovered - np.mean(recovered)

    # recover amplitude scaling
    scale = np.sum(original * recovered) / (np.sum(recovered ** 2) + 1e-12)
    recovered_scaled = recovered * scale

    # calculate SNR
    signal_power = np.mean(original ** 2)
    noise = original - recovered_scaled
    noise_power = np.mean(noise ** 2)

    # to avoid division by zero
    if noise_power < 1e-12:
        return 100.0
    if signal_power < 1e-12:
        return 0.0

    return 10 * np.log10(signal_power / noise_power)


def measure_bandwidth_99(fs, signal, carrier_freq=100e3):
    N = len(signal)
    freqs = np.fft.fftfreq(N, 1/fs)
    fft_sig = np.fft.fft(signal)
    power = np.abs(fft_sig) ** 2

    # only consider positive frequencies
    freqs_pos = freqs[freqs >= 0]
    power_pos = power[freqs >= 0]

    # total power in positive frequencies
    total_power_pos = np.sum(power_pos)

    # frequency offset from carrier
    freq_offset = np.abs(freqs_pos - carrier_freq)

    # sort by frequency offset
    sort_idx = np.argsort(freq_offset)
    freq_offset_sorted = freq_offset[sort_idx]
    power_sorted = power_pos[sort_idx]

    # cumulative power
    cumulative_power = np.cumsum(power_sorted)

    # search for bandwidth containing 99% of power
    for k in range(len(power_sorted)):
        if cumulative_power[k] >= 0.99 * total_power_pos:
            bw = 2 * freq_offset_sorted[k]
            return bw

    return fs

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
