
from helpers import fm_demodulate_simple, lowpass_fft, fm_modulate, pre_emphasis, dsb_sc_modulate, de_emphasis, bandpass_fft
import numpy as np
from scipy.io import wavfile

def modulate_fm_stereo(audio, fs, freq_dev=50000):

    L = audio[:, 0]
    R = audio[:, 1]
    t = np.arange(len(L)) / fs

    baseband = (L + R) / 2  # L+R component

    pilot_tone_freq = 19000
    pilot_amplitude = 0.1
    pilot_signal = pilot_amplitude * np.sin(2 * np.pi * pilot_tone_freq * t)

    L_minus_R = (L - R) / 2  # L-R component
    modulated_L_minus_R = dsb_sc_modulate(38000, fs, L_minus_R)

    m = baseband + pilot_signal + modulated_L_minus_R

    pre_emphasized_m = pre_emphasis(m, pre_emphasis_coeff=0.6)
    modulated = fm_modulate(t, pre_emphasized_m, freq_dev)

    return modulated


def demodulate_fm_stereo(sig_fm, fs, freq_dev=50000, cutoff_freq=15000, order=8):

    t = np.arange(len(sig_fm)) / fs

    demodulated_signal = fm_demodulate_simple(
        sig_fm, t, fs, freq_dev, cutoff_freq=cutoff_freq, order=order)

    # de-emphasis filter
    de_emphasized_signal = de_emphasis(
        demodulated_signal, pre_emphasis_coeff=0.6)

    # extract L+R
    L_plus_R = lowpass_fft(de_emphasized_signal, 15000, fs)

    # extract pilot tone
    pilot_tone_freq = 19000
    pilot_band = bandpass_fft(de_emphasized_signal,
                              pilot_tone_freq - 200, pilot_tone_freq + 200, fs)
    # regenerate 38kHz carrier from pilot tone
    regenerated_carrier = 2 * np.cos(2 * np.pi * 2 * pilot_tone_freq * t)

    # extract L-R
    L_minus_R_band = bandpass_fft(
        de_emphasized_signal, 23000, 53000, fs)
    L_minus_R = L_minus_R_band * regenerated_carrier
    L_minus_R = lowpass_fft(L_minus_R, 15000, fs)
    # reconstruct L and R
    L = L_plus_R + L_minus_R
    R = L_plus_R - L_minus_R
    return L, R


if __name__ == "__main__":
    # modulating fm stereo signal
    input_wav_file = "test.wav"

    fs, audio = wavfile.read(input_wav_file)
    audio = audio / np.max(np.abs(audio))
    
    fm_signal = modulate_fm_stereo(audio, fs, freq_dev=50000)
    
    # demodulating fm stereo signal
    L, R = demodulate_fm_stereo(fm_signal, fs, freq_dev=50000,
                                cutoff_freq=15000, order=8)
    
    stereo_out = np.stack([L, R], axis=0).T
    stereo_out /= np.max(np.abs(stereo_out) + 1e-12)

    wavfile.write("recovered_stereo.wav", fs,
                (stereo_out * 32767).astype(np.int16))
    