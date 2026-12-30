# FM Stereo Radio Simulation

Send a song through a pretend FM radio station and see how well it survives. It's all Python, no radio needed.

![A stereo song is mixed into one signal, sent over FM with noise added, then split back into left and right](docs/how-it-works.svg)

## How do you fit stereo into one signal?

A radio station sends one signal, but stereo needs two: left and right. The obvious idea is to send left as normal and tuck right in at a higher frequency. But then an old radio with one speaker would only play the left side, and half the band would go missing.

> It is important that stereo broadcasts be compatible with mono receivers. For this reason, the left (L) and right (R) channels are algebraically encoded into sum (L+R) and difference (L−R) signals.
>
> *From [FM broadcasting](https://en.wikipedia.org/wiki/FM_broadcasting) on Wikipedia, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)*

So the station sends the sum and the difference instead. Say that at some moment left is 5 and right is 3:

- The station sends the sum, 5 + 3 = **8**, and the difference, 5 - 3 = **2**.
- A stereo radio gets left back with (8 + 2) / 2 = **5**, and right with (8 - 2) / 2 = **3**.

An old radio plays the sum, which is the whole song. A stereo radio uses both and gets left and right back.

**Keeping them apart.** The sum and the difference cover the same sound frequencies, so adding them directly would jumble them for good. The station first shifts the difference up, too high for anyone to hear:

| Frequency | What's there |
|---|---|
| 0 to 15 kHz | Sum |
| 19 kHz | Pilot tone |
| 23 to 53 kHz | Difference |

An old radio doesn't need to know the upper part exists.

**Getting it back down.** To undo the shift, the radio needs a 38 kHz wave that is exactly in step with the station's. If it drifts, left and right leak into each other. The station could send that wave too, but 38 kHz is right in the middle of the difference signal. So it sends a quiet tone at half of that, 19 kHz, where there is an empty gap. The radio picks it out easily and doubles it. The same tone also tells the radio that the station is in stereo.

## The math

**1. Mix.** Left and right become a sum and a difference. The difference is moved up to 38 kHz so the two don't overlap, and a quiet 19 kHz tone (the "pilot") is added to help the receiver.

$$m(t) = (L + R) + 0.1\cos(2\pi \cdot 19000\,t) + (L - R)\cos(2\pi \cdot 38000\,t)$$

**2. Transmit.** FM means the message changes the frequency of a wave, not its height. We scale $m(t)$ to stay between -1 and 1, then send:

$$s(t) = \cos\left(2\pi f_c t + 2\pi \Delta f \int_0^t m(\tau)\,d\tau\right)$$

$f_c$ is the station's frequency (300 kHz here). $\Delta f$ is how far the message can push it, usually 75 kHz.

**3. Receive.** If $\phi(t)$ is the angle inside that cosine, its slope gives the message back:

$$m(t) = \frac{1}{\Delta f}\left(\frac{1}{2\pi}\frac{d\phi}{dt} - f_c\right)$$

**4. Split.** A filter that keeps only the low frequencies gives $L + R$. To get $L - R$, the receiver needs the 38 kHz wave again:

> The receiver doubles the frequency of the pilot tone and uses it as a frequency and phase reference to demodulate the stereo information.
>
> *From [Pilot signal](https://en.wikipedia.org/wiki/Pilot_signal) on Wikipedia, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)*

Multiplying by that wave brings the difference back down:

$$(L - R)\cos(\theta) \cdot 2\cos(\theta) = (L - R) + (L - R)\cos(2\theta)$$

The last term is at 76 kHz, so a filter removes it. Then it's just adding and subtracting:

$$L = \frac{(L+R) + (L-R)}{2} \qquad R = \frac{(L+R) - (L-R)}{2}$$

**How much room does it need?** Carson's rule gives an estimate. The highest frequency in $m(t)$ is 38 + 15 = 53 kHz, so with $\Delta f$ = 75 kHz:

$$B \approx 2(\Delta f + f_{max}) = 2(75 + 53) = 256 \text{ kHz}$$

## Listen

- [Before](orig_filtered.wav)
- [After, in stereo](stereo_recovered.wav)
- [After, in mono](mono_recovered.wav)

## Run it

```bash
git clone https://github.com/AhmedAmrNabil/fm-transmission-simulation.git
cd fm-transmission-simulation
pip install numpy scipy matplotlib
python experiments.py
```

It takes a few minutes. The plots end up in `results/`.

To try your own song, replace `sample.wav` with a short stereo WAV file.

## What we found

A station that takes up more room on the dial sounds cleaner. In the right-hand plot, higher is better.

![Left: signal width at three settings. Right: sound quality going up with each setting](docs/wider-signal.png)

## The code

- `helpers.py` is the radio: transmitter, noise and receiver.
- `experiments.py` runs the five experiments and draws the plots.
