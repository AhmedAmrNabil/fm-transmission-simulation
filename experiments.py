import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import os
import warnings
warnings.filterwarnings('ignore')

from helpers import (
    run_fm_system,
    fm_modulate, fm_demodulate,
    stereo_mpx_encode, stereo_mpx_decode,
    plot_spectrum, lowpass_filter, bandpass_filter,
    load_sample_stereo, generate_test_tone,
    calculate_snr, measure_bandwidth_99,
    measure_channel_separation, measure_thd, stereo_mpx_encode
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def experiment_1():
    print("\n\n")
    print("EXPERIMENT 1")

    # taking the max Δf required in the doc which is 100kHz
    # and composite maximum frequency fm = 53kHz
    # Bandwidth of FM using Carson's rule = 2 (Δf + fm) = 2 (100k + 53k) = 306kHz
    # so we can take fs = 2 * 306k = 612kHz which we might round it to 620kHz
    # so that why I made the default fs = 620kHz

    fs = 1e6
    L, R, t, fs_input = load_sample_stereo('sample.wav', target_fs=fs)

    freq_deviations = [50e3, 75e3, 100e3]

    results = {
        'deviation': [],
        'theoretical_bw': [],
        'measured_bw': [],
        'output_snr': []
    }

    for freq_dev in freq_deviations:
        print(f"\nTesting delta_f = {freq_dev/1000:.0f} kHz...")

        # Run system with noise
        L_rec, R_rec, LpR_rec, fm, mpx, mpx_demod = run_fm_system(L, R, fs, freq_dev, input_snr_db=25)

        measured_bw = measure_bandwidth_99(fs, fm)
        theoretical_bw = 2 * (freq_dev + 53e3) # carson's rule

        # use L channel for SNR calculation
        output_snr = calculate_snr(L, L_rec)

        results['deviation'].append(freq_dev / 1000)
        results['theoretical_bw'].append(theoretical_bw / 1000)
        results['measured_bw'].append(measured_bw / 1000)
        results['output_snr'].append(output_snr)

        print(f"  Theoretical BW (Carson): {theoretical_bw/1000:.1f} kHz")
        print(f"  Measured BW (99% power): {measured_bw/1000:.1f} kHz")
        print(f"  Output SNR: {output_snr:.2f} dB")

    # plot results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # bandwidth comparison
    x = np.arange(len(freq_deviations))
    width = 0.35
    axes[0].bar(x - width/2, results['theoretical_bw'], width, label='Theoretical (Carson)', color='steelblue')
    axes[0].bar(x + width/2, results['measured_bw'], width, label='Measured (99% power)', color='coral')
    axes[0].set_xlabel('Frequency Deviation (kHz)')
    axes[0].set_ylabel('Bandwidth (kHz)')
    axes[0].set_title('Theoretical vs Measured FM Bandwidth')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'{d:.0f}' for d in results['deviation']])
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # output SNR vs frequency deviation
    axes[1].plot(results['deviation'], results['output_snr'], 'bo-', linewidth=2, markersize=10)
    axes[1].set_xlabel('Frequency Deviation (kHz)')
    axes[1].set_ylabel('Output SNR (dB)')
    axes[1].set_title('Output SNR vs Frequency Deviation (Input SNR = 25 dB)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp1_frequency_deviation.png'), dpi=150)
    plt.close()

    return results

def experiment_2():
    print("\n\n")
    print("EXPERIMENT 2")

    fs = 1e6
    freq_dev = 75e3

    L, R, t, fs_input = load_sample_stereo('sample.wav', target_fs=fs)

    input_snrs = [5, 10, 15, 20, 25]

    results = {
        'input_snr': [],
        'output_snr': [],
        'separation_L_to_R': [],
        'separation_R_to_L': [],
        'thd': []
    }

    for snr in input_snrs:
        print(f"\nTesting Input SNR = {snr} dB...")

        L_rec, R_rec, LpR_rec, fm, mpx, mpx_demod = run_fm_system(L, R, fs, freq_dev, input_snr_db=snr)

        output_snr = calculate_snr(L, L_rec)

        # L only test for separation
        L_only = L.copy()
        R_silent = np.zeros_like(R)
        L_rec_sep, R_rec_sep, LpR_rec_sep, fm_sep, mpx_sep, mpx_demod_sep = run_fm_system(L_only, R_silent, fs, freq_dev, input_snr_db=snr)
        sep_L_to_R = measure_channel_separation(L_rec_sep, R_rec_sep)

        # R only test for separation
        R_only = R.copy()
        L_silent = np.zeros_like(L)
        L_rec_sep2, R_rec_sep2, LpR_rec_sep2, fm_sep2, mpx_sep2, mpx_demod_sep2 = run_fm_system(L_silent, R_only, fs, freq_dev, input_snr_db=snr)
        sep_R_to_L = measure_channel_separation(R_rec_sep2, L_rec_sep2)

        thd = measure_thd(L_rec, fs, fundamental_freq=1000)

        results['input_snr'].append(snr)
        results['output_snr'].append(output_snr)
        results['separation_L_to_R'].append(sep_L_to_R)
        results['separation_R_to_L'].append(sep_R_to_L)
        results['thd'].append(thd)

        print(f"  Output SNR: {output_snr:.2f} dB")
        print(f"  Channel Separation L->R: {sep_L_to_R:.2f} dB")
        print(f"  Channel Separation R->L: {sep_R_to_L:.2f} dB")
        print(f"  THD: {thd:.2f}%")

    # plot results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Input vs Output SNR
    axes[0].plot(results['input_snr'], results['output_snr'], 'bo-', linewidth=2, markersize=10)
    axes[0].plot(results['input_snr'], results['input_snr'], 'k--', label='Unity line', alpha=0.5)
    axes[0].set_xlabel('Input SNR (dB)')
    axes[0].set_ylabel('Output SNR (dB)')
    axes[0].set_title('Input SNR vs Output SNR (delta_f = 75 kHz)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Channel Separation vs Input SNR
    axes[1].plot(results['input_snr'], results['separation_L_to_R'], 'go-', linewidth=2, markersize=10, label='L->R Separation')
    axes[1].plot(results['input_snr'], results['separation_R_to_L'], 'rs-', linewidth=2, markersize=10, label='R->L Separation')
    axes[1].axhline(y=20, color='r', linestyle='--', alpha=0.5, label='20 dB threshold')
    axes[1].set_xlabel('Input SNR (dB)')
    axes[1].set_ylabel('Channel Separation (dB)')
    axes[1].set_title('Channel Separation vs Input SNR')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp2_noise_immunity.png'), dpi=150)
    plt.close()

    return results

def experiment_3():
    print("\n\n")
    print("EXPERIMENT 3")

    fs = 1e6
    freq_dev = 75e3

    # 1kHz tone in L only
    L, t = generate_test_tone(fs, duration=5, freq=1000, amplitude=0.5)
    R = np.zeros_like(L)

    L_rec, R_rec, LpR_rec, fm, mpx, mpx_demod = run_fm_system(L, R, fs, freq_dev)

    # mesure separation
    L_power = np.mean(L_rec ** 2)
    R_power = np.mean(R_rec ** 2)
    separation_db = 20 * np.log10(np.sqrt(L_power) / (np.sqrt(R_power) + 1e-12))

    print(f"\nLeft channel power: {10*np.log10(L_power+1e-12):.2f} dB")
    print(f"Right channel power: {10*np.log10(R_power+1e-12):.2f} dB")
    print(f"Channel Separation: {separation_db:.2f} dB")

    # plot results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Time domain
    trim = int(0.01 * fs)
    t_plot = t[trim:trim+int(0.02*fs)]
    L_plot = L_rec[trim:trim+int(0.02*fs)]
    R_plot = R_rec[trim:trim+int(0.02*fs)]

    axes[0].plot(t_plot * 1000, L_plot, 'b-', label='Left (signal)', alpha=0.8)
    axes[0].plot(t_plot * 1000, R_plot, 'r-', label='Right (crosstalk)', alpha=0.8)
    axes[0].set_xlabel('Time (ms)')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title('Recovered Channels (1kHz tone in L only)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Frequency domain
    freqs_L, mag_L = plot_spectrum(fs, L_rec)
    freqs_R, mag_R = plot_spectrum(fs, R_rec)

    mag_L_db = 20 * np.log10(mag_L + 1e-12)
    mag_R_db = 20 * np.log10(mag_R + 1e-12)

    axes[1].plot(freqs_L / 1000, mag_L_db, 'b-', label='Left', alpha=0.8)
    axes[1].plot(freqs_R / 1000, mag_R_db, 'r-', label='Right', alpha=0.8)
    axes[1].set_xlabel('Frequency (kHz)')
    axes[1].set_ylabel('Magnitude (dB)')
    axes[1].set_title('Spectrum of Recovered Channels')
    axes[1].set_xlim([0, 20])
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp3_channel_separation.png'), dpi=150)
    plt.close()

    return {'separation_db': separation_db}

def experiment_4():
    print("\n\n")
    print("EXPERIMENT 4")

    fs = 1e6
    freq_dev = 75e3

    # 1kHz tone in L only
    L, t = generate_test_tone(fs, duration=5, freq=1000, amplitude=0.5)
    R = np.zeros_like(L)

    filter_orders = [4, 8, 12]

    results = {
        'order': [],
        'separation': []
    }

    for order in filter_orders:
        print(f"\nTesting filter order = {order}...")

        L_rec, R_rec, LpR_rec, fm, mpx, mpx_demod = run_fm_system(L, R, fs, freq_dev, pilot_filter_order=order)

        L_power = np.mean(L_rec ** 2)
        R_power = np.mean(R_rec ** 2)
        separation = 20 * np.log10(np.sqrt(L_power) / (np.sqrt(R_power) + 1e-12))

        results['order'].append(order)
        results['separation'].append(separation)

        print(f"  Channel Separation: {separation:.2f} dB")

    # plot results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Filter frequency responses
    colors = ['blue', 'green', 'red']
    for i, order in enumerate(filter_orders):
        nyq = fs / 2
        sos = signal.butter(order, [18500/nyq, 19500/nyq], btype='band', output='sos')
        w, h = signal.sosfreqz(sos, worN=2000, fs=fs)

        axes[0].plot(w / 1000, 20 * np.log10(np.abs(h) + 1e-12), color=colors[i], linewidth=2, label=f'Order {order}')

    axes[0].set_xlabel('Frequency (kHz)')
    axes[0].set_ylabel('Magnitude (dB)')
    axes[0].set_title('Pilot Extraction Filter Frequency Response')
    axes[0].set_xlim([15, 25])
    axes[0].set_ylim([-80, 5])
    axes[0].axvline(x=19, color='k', linestyle='--', alpha=0.3, label='19 kHz pilot')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Separation vs Filter Order
    axes[1].bar(results['order'], results['separation'], color='steelblue', width=2)
    axes[1].set_xlabel('Filter Order')
    axes[1].set_ylabel('Channel Separation (dB)')
    axes[1].set_title('Channel Separation vs Pilot Filter Order')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp4_filter_design.png'), dpi=150)
    plt.close()

    return results


def experiment_5():
    print("\n\n")
    print("EXPERIMENT 5")

    fs = 1e6
    freq_dev = 75e3

    # 1kHz tone in L only, so anything in R is leakage
    L, t = generate_test_tone(fs, duration=5, freq=1000, amplitude=0.5)
    R = np.zeros_like(L)

    # test pilot frequency offsets from -500 Hz to +500 Hz in steps of 100 Hz
    pilot_offsets = np.arange(-500, 501, 100)

    results = {
        'offset': [],
        'separation': []
    }

    for offset in pilot_offsets:
        pilot_freq = 19000 + offset

        # encode with offset pilot frequency
        mpx = stereo_mpx_encode(fs, L, R, pilot_level=0.10, pilot_freq=pilot_freq)
        fm = fm_modulate(fs, mpx, freq_dev, carrier_freq=300e3)
        mpx_demod = fm_demodulate(fs, fm)

        # decode expecting 19kHz pilot
        L_rec, R_rec, LpR_rec = stereo_mpx_decode(fs, mpx_demod, pilot_freq=19000)

        L_power = np.mean(L_rec ** 2)
        R_power = np.mean(R_rec ** 2)
        separation = 20 * np.log10(np.sqrt(L_power) / (np.sqrt(R_power) + 1e-12))

        results['offset'].append(offset)
        results['separation'].append(separation)

        if offset in [-500, 0, 500]:
            print(f"  Pilot offset = {offset:+4d} Hz: Separation = {separation:.2f} dB")

    # find offset where separation drops below 20 dB
    threshold_offset = None
    for i, sep in enumerate(results['separation']):
        if sep < 20:
            threshold_offset = results['offset'][i]
            break

    if threshold_offset:
        print(f"\nSeparation drops below 20 dB at pilot offset: {threshold_offset} Hz")
    else:
        print(f"\nSeparation stays above 20 dB for all tested offsets")

    # plot results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Separation vs Offset
    axes[0].plot(results['offset'], results['separation'], 'bo-', linewidth=2, markersize=6)
    axes[0].axhline(y=20, color='r', linestyle='--', alpha=0.7, label='20 dB threshold')
    axes[0].set_xlabel('Pilot Frequency Offset (Hz)')
    axes[0].set_ylabel('Channel Separation (dB)')
    axes[0].set_title('Channel Separation vs Pilot Frequency Error')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # spectrum of recovered audio for +500 Hz offset
    pilot_freq = 19500
    mpx = stereo_mpx_encode(fs, L, R, pilot_level=0.10, pilot_freq=pilot_freq)
    fm = fm_modulate(fs, mpx, freq_dev, carrier_freq=300e3)
    mpx_demod = fm_demodulate(fs, fm)
    L_rec_500, R_rec_500, LpR_rec_500 = stereo_mpx_decode(fs, mpx_demod, pilot_freq=19000)

    freqs, mag = plot_spectrum(fs, L_rec_500)
    mag_db = 20 * np.log10(mag + 1e-12)

    axes[1].plot(freqs / 1000, mag_db, 'b-', linewidth=1)
    axes[1].set_xlabel('Frequency (kHz)')
    axes[1].set_ylabel('Magnitude (dB)')
    axes[1].set_title('Recovered Audio Spectrum (Pilot at +500 Hz error)')
    axes[1].set_xlim([0, 20])
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp5_robustness.png'), dpi=150)
    plt.close()

    return results


if __name__ == "__main__":
    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()
    experiment_5()
