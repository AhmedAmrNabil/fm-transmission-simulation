import json
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile

from helpers import (
    apply_preemphasis,
    apply_deemphasis,
    lowpass_filter,
    bandpass_filter,
    fm_modulate,
    fm_demodulate,
    CARRIER_FREQ,
    TAU,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ----------------------------- Utility Functions -----------------------------

def add_awgn(x, snr_db):
    x = np.asarray(x, np.float64)
    p_sig = np.mean(x**2) + 1e-12
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    n = np.random.randn(len(x)) * np.sqrt(p_noise)
    return x + n


def resample_stereo(L, R, fs_in, fs_out):
    num_samples = int(len(L) * fs_out / fs_in)
    t_old = np.arange(len(L)) / fs_in
    t_new = np.arange(num_samples) / fs_out
    Lr = np.interp(t_new, t_old, L)
    Rr = np.interp(t_new, t_old, R)
    return Lr, Rr, t_new


def measure_bandwidth_99(x, fs):
    x = np.asarray(x, np.float64)
    X = np.fft.rfft(x * np.hanning(len(x)))
    f = np.fft.rfftfreq(len(x), d=1.0 / fs)
    P = np.abs(X) ** 2
    total = np.sum(P)
    peak_idx = np.argmax(P)
    cum_power = P[peak_idx]
    left = right = peak_idx
    while cum_power / total < 0.99:
        if left > 0:
            left -= 1
            cum_power += P[left]
        if cum_power / total >= 0.99:
            break
        if right < len(P) - 1:
            right += 1
            cum_power += P[right]
        if left == 0 and right == len(P) - 1:
            break
    bw_hz = f[right] - f[left]
    return bw_hz, (f[left], f[right])


def carsons_rule_bw(delta_f_hz, f_m_hz):
    return 2 * (delta_f_hz + f_m_hz)


def rms(x):
    x = np.asarray(x, np.float64)
    return np.sqrt(np.mean(x**2) + 1e-20)


def measure_snr_db(reference, test):
    reference = np.asarray(reference, np.float64)
    test = np.asarray(test, np.float64)
    # Align lengths
    n = min(len(reference), len(test))
    reference = reference[:n]
    test = test[:n]
    # Normalize to consistent scale
    ref_norm = reference / (np.max(np.abs(reference)) + 1e-12)
    test_norm = test / (np.max(np.abs(test)) + 1e-12)
    noise = ref_norm - test_norm
    return 20 * np.log10(rms(ref_norm) / (rms(noise) + 1e-20))


def measure_separation_db(L_rec, R_rec):
    # Separation L->R: ratio of RMS(L) to RMS(crosstalk in R)
    Lr = rms(L_rec)
    Rr = rms(R_rec)
    # Avoid division by zero
    sep_L_to_R = 20 * np.log10((Lr + 1e-12) / (Rr + 1e-12))
    sep_R_to_L = 20 * np.log10((Rr + 1e-12) / (Lr + 1e-12))
    return sep_L_to_R, sep_R_to_L


def estimate_thd_db(x, fs, fund_hz=None, max_harm=5):
    x = np.asarray(x, np.float64)
    N = len(x)
    X = np.fft.rfft(x * np.hanning(N))
    f = np.fft.rfftfreq(N, d=1.0 / fs)
    P = np.abs(X) ** 2
    if fund_hz is None:
        fund_idx = np.argmax(P)
        fund_hz = f[fund_idx]
    else:
        fund_idx = np.argmin(np.abs(f - fund_hz))
    fund_power = P[fund_idx]
    harm_power = 0.0
    for k in range(2, max_harm + 1):
        idx = np.argmin(np.abs(f - k * fund_hz))
        harm_power += P[idx]
    thd = np.sqrt(harm_power / (fund_power + 1e-20))
    return 20 * np.log10(thd + 1e-20)

# ----------------------------- Encode/Decode -----------------------------

def stereo_mpx_encode(fs, L, R, pilot_level=0.1, pilot_freq=19000, sub_freq=38000):
    L = np.asarray(L, np.float64)
    R = np.asarray(R, np.float64)
    L_pre = apply_preemphasis(fs, L)
    R_pre = apply_preemphasis(fs, R)
    LpR = L_pre + R_pre
    LmR = L_pre - R_pre
    t = np.arange(len(LpR)) / fs
    pilot = pilot_level * np.sin(2 * np.pi * pilot_freq * t)
    subcarrier = np.cos(2 * np.pi * sub_freq * t)
    dsb = LmR * subcarrier
    mpx = LpR + pilot + dsb
    return mpx


def stereo_mpx_decode(fs, mpx, audio_lpf_hz=15000, pilot_bp_order=2):
    mpx = np.asarray(mpx, np.float64)
    mpx = mpx - np.mean(mpx)
    # Pilot extraction
    pilot_filt = bandpass_filter(fs, mpx, 18000, 20000, order=pilot_bp_order)
    pilot_sq = pilot_filt ** 2
    pilot_sq -= np.mean(pilot_sq)
    sub_rec = bandpass_filter(fs, pilot_sq, 36000, 40000, order=pilot_bp_order)
    sub_rec /= (np.max(np.abs(sub_rec)) + 1e-12)
    # Baseband paths
    LpR = lowpass_filter(fs, mpx, audio_lpf_hz, order=5)
    LmR_raw = mpx * sub_rec * -2
    LmR = lowpass_filter(fs, LmR_raw, audio_lpf_hz, order=5)
    # Matrix
    L_rec = LpR + LmR
    R_rec = LpR - LmR
    # De-emphasis
    L_final = apply_deemphasis(fs, L_rec)
    R_final = apply_deemphasis(fs, R_rec)
    L_final = lowpass_filter(fs, L_final, audio_lpf_hz, order=5)
    R_final = lowpass_filter(fs, R_final, audio_lpf_hz, order=5)
    peak = np.max(np.abs([L_final, R_final])) + 1e-12
    return L_final / peak, R_final / peak, LpR

# ----------------------------- Experiments -----------------------------

def exp_frequency_deviation_effects(wav_path, fs_proc=1200000, deviations=(50000, 75000, 100000)):
    fs_in, data = wavfile.read(wav_path)
    data = data.astype(np.float32) / (np.max(np.abs(data)) + 1e-12)
    L, R = data[:, 0], data[:, 1]
    L, R, t = resample_stereo(L, R, fs_in, fs_proc)

    fm_max = 53000  # composite bandwidth limit
    rows = []
    for df in deviations:
        mpx = stereo_mpx_encode(fs_proc, L, R, pilot_level=0.10)
        fm = fm_modulate(fs_proc, mpx, df)
        bw99, span = measure_bandwidth_99(fm, fs_proc)
        bw_carson = carsons_rule_bw(df, fm_max)
        # Add AWGN with 25 dB input SNR and compute output SNR
        fm_noisy = add_awgn(fm, 25.0)
        mpx_hat = fm_demodulate(fs_proc, fm_noisy)
        L_rec, R_rec, LpR_rec = stereo_mpx_decode(fs_proc, mpx_hat)
        # Align to original
        n = min(len(L_rec), len(L))
        out_snr_L = measure_snr_db(L[:n], L_rec[:n])
        out_snr_R = measure_snr_db(R[:n], R_rec[:n])
        out_snr = (out_snr_L + out_snr_R) / 2.0
        rows.append({
            "deviation_hz": df,
            "bw99_hz": bw99,
            "bw99_span": span,
            "carson_bw_hz": bw_carson,
            "output_snr_db": out_snr,
        })
    return rows


def exp_noise_immunity(wav_path, fs_proc=1200000, deviation=75000, snr_list=(5, 10, 15, 20, 25)):
    fs_in, data = wavfile.read(wav_path)
    data = data.astype(np.float32) / (np.max(np.abs(data)) + 1e-12)
    L, R = data[:, 0], data[:, 1]
    L, R, t = resample_stereo(L, R, fs_in, fs_proc)

    results = []
    # Also prepare 1 kHz tone for separation/THD measurement
    dur = len(L) / fs_proc
    t1 = np.arange(len(L)) / fs_proc
    tone = np.sin(2 * np.pi * 1000 * t1)

    for snr_in in snr_list:
        mpx = stereo_mpx_encode(fs_proc, L, R, pilot_level=0.10)
        fm = fm_modulate(fs_proc, mpx, deviation)
        fm_noisy = add_awgn(fm, snr_in)
        mpx_hat = fm_demodulate(fs_proc, fm_noisy)
        L_rec, R_rec, LpR_rec = stereo_mpx_decode(fs_proc, mpx_hat)
        n = min(len(L_rec), len(L))
        out_snr_L = measure_snr_db(L[:n], L_rec[:n])
        out_snr_R = measure_snr_db(R[:n], R_rec[:n])
        out_snr = (out_snr_L + out_snr_R) / 2.0

        # Separation with left-only 1 kHz tone under same noise
        L_tone, R_silent = tone, np.zeros_like(tone)
        mpx_tone = stereo_mpx_encode(fs_proc, L_tone, R_silent)
        fm_tone = fm_modulate(fs_proc, mpx_tone, deviation)
        fm_tone_noisy = add_awgn(fm_tone, snr_in)
        mpx_hat_tone = fm_demodulate(fs_proc, fm_tone_noisy)
        Lr_tone, Rr_tone, _ = stereo_mpx_decode(fs_proc, mpx_hat_tone)
        sep_L_to_R, sep_R_to_L = measure_separation_db(Lr_tone, Rr_tone)
        thd_db = estimate_thd_db(Lr_tone, fs_proc, fund_hz=1000)

        results.append({
            "input_snr_db": snr_in,
            "output_snr_db": out_snr,
            "separation_L_to_R_db": sep_L_to_R,
            "separation_R_to_L_db": sep_R_to_L,
            "thd_db": thd_db,
        })
    return results


def exp_channel_separation(fs_proc=1200000, deviation=75000):
    # 1 kHz tone only in Left
    dur_s = 5.0
    t = np.arange(int(fs_proc * dur_s)) / fs_proc
    L = np.sin(2 * np.pi * 1000 * t)
    R = np.zeros_like(L)
    mpx = stereo_mpx_encode(fs_proc, L, R)
    fm = fm_modulate(fs_proc, mpx, deviation)
    mpx_hat = fm_demodulate(fs_proc, fm)
    L_rec, R_rec, _ = stereo_mpx_decode(fs_proc, mpx_hat)
    sep_L_to_R, sep_R_to_L = measure_separation_db(L_rec, R_rec)
    return {
        "separation_L_to_R_db": sep_L_to_R,
        "separation_R_to_L_db": sep_R_to_L,
    }


def exp_filter_design_impact(fs_proc=1200000, deviation=75000, orders=(4, 8, 12)):
    dur_s = 5.0
    t = np.arange(int(fs_proc * dur_s)) / fs_proc
    L = np.sin(2 * np.pi * 1000 * t)
    R = np.zeros_like(L)
    results = []
    # Plot frequency responses
    w = np.linspace(0, np.pi, 2048)
    plt.figure(figsize=(8, 5))
    for order in orders:
        b, a = signal.butter(order, [18000/(fs_proc/2), 20000/(fs_proc/2)], btype='bandpass')
        w_resp, h = signal.freqz(b, a, worN=w)
        f = w_resp * fs_proc / (2 * np.pi)
        plt.plot(f, 20*np.log10(np.abs(h) + 1e-9), label=f"order {order}")
    plt.title("Pilot Bandpass Filter Responses")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "pilot_filters_response.png"))
    plt.close()

    for order in orders:
        mpx = stereo_mpx_encode(fs_proc, L, R)
        fm = fm_modulate(fs_proc, mpx, deviation)
        mpx_hat = fm_demodulate(fs_proc, fm)
        L_rec, R_rec, _ = stereo_mpx_decode(fs_proc, mpx_hat, pilot_bp_order=order)
        sep_L_to_R, sep_R_to_L = measure_separation_db(L_rec, R_rec)
        results.append({
            "order": order,
            "separation_L_to_R_db": sep_L_to_R,
            "separation_R_to_L_db": sep_R_to_L,
        })
    return results


def exp_system_robustness(fs_proc=1200000, deviation=75000, pilot_shifts=(-500, -250, 0, 250, 500)):
    dur_s = 5.0
    t = np.arange(int(fs_proc * dur_s)) / fs_proc
    L = np.sin(2 * np.pi * 1000 * t)
    R = np.zeros_like(L)

    sep_results = []
    for df in pilot_shifts:
        mpx = stereo_mpx_encode(fs_proc, L, R, pilot_freq=19000 + df)
        fm = fm_modulate(fs_proc, mpx, deviation)
        mpx_hat = fm_demodulate(fs_proc, fm)
        L_rec, R_rec, _ = stereo_mpx_decode(fs_proc, mpx_hat)
        sep_L_to_R, sep_R_to_L = measure_separation_db(L_rec, R_rec)
        sep_results.append({"pilot_shift_hz": df, "separation_db": sep_L_to_R})

    # Plot recovered audio spectrum for +500 Hz shift
    df = 500
    mpx = stereo_mpx_encode(fs_proc, L, R, pilot_freq=19000 + df)
    fm = fm_modulate(fs_proc, mpx, deviation)
    mpx_hat = fm_demodulate(fs_proc, fm)
    L_rec, R_rec, _ = stereo_mpx_decode(fs_proc, mpx_hat)
    # Spectrum plot
    N = len(L_rec)
    X = np.fft.rfft(L_rec * np.hanning(N))
    f = np.fft.rfftfreq(N, d=1.0 / fs_proc)
    plt.figure(figsize=(10, 4))
    plt.plot(f, 20*np.log10(np.abs(X) + 1e-9))
    plt.title("Recovered Left Audio Spectrum (+500 Hz pilot shift)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "recovered_spectrum_pilot_plus_500.png"))
    plt.close()

    return sep_results

# ----------------------------- Orchestrator -----------------------------

def run_all(wav_path="test.wav", fs_proc=1200000):
    results = {}
    print("Running Experiment 1: Frequency Deviation Effects...")
    results["exp1_frequency_deviation"] = exp_frequency_deviation_effects(wav_path, fs_proc)

    print("Running Experiment 2: Noise Immunity Analysis...")
    results["exp2_noise_immunity"] = exp_noise_immunity(wav_path, fs_proc)

    print("Running Experiment 3: Channel Separation Analysis...")
    results["exp3_channel_separation"] = exp_channel_separation(fs_proc)

    print("Running Experiment 4: Filter Design Impact...")
    results["exp4_filter_design"] = exp_filter_design_impact(fs_proc)

    print("Running Experiment 5: System Robustness Test...")
    results["exp5_system_robustness"] = exp_system_robustness(fs_proc)

    # Save JSON results
    out_json = os.path.join(RESULTS_DIR, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"All results saved to {out_json}")
    return results


if __name__ == "__main__":
    run_all()
