import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt


# reading and splitting the stereo channels
fs, data = wavfile.read('test.wav')
data = data / np.max(np.abs(data))
L = data[:, 0]
R = data[:, 1]

# write mono WAV files
wavfile.write('left_channel.wav', fs, (L * 2 ** 15).astype(np.int16))
wavfile.write('right_channel.wav', fs, (R * 2 ** 15).astype(np.int16))
