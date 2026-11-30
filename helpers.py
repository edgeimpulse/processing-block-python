import numpy as np
from scipy import signal


def _filter(signal_data, sampling_freq, cutoff, filter_type, filter_order):
    """Apply a short-window-safe, zero-phase Butterworth filter."""
    nyquist = sampling_freq / 2.0
    if len(signal_data) < 12 or cutoff <= 0 or cutoff >= nyquist:
        return signal_data.copy()

    sos = np.asarray(signal.butter(filter_order, cutoff, btype=filter_type, fs=sampling_freq, output='sos'))
    pad_length = min(len(signal_data) - 1, 3 * (2 * len(sos) + 1))
    return signal.sosfiltfilt(sos, signal_data, padlen=pad_length)


def _statistics(values):
    """Return robust statistics in a stable, documented order."""
    centered = values - np.mean(values)
    return [
        np.mean(values),
        np.std(values),
        np.sqrt(np.mean(values * values)),
        np.min(values),
        np.max(values),
        np.median(values),
        np.percentile(values, 10),
        np.percentile(values, 90),
        np.percentile(values, 75) - np.percentile(values, 25),
        np.mean(np.abs(centered)),
        np.sqrt(np.mean(centered ** 4)) / (np.std(values) ** 2 + 1e-12),
    ]


def _power_spectrum(values, sampling_freq, spectral_window, fft_lengths_used=None):
    """Return frequencies and normalized power from a Hann-windowed spectrum."""
    windows = {
        'hanning': np.hanning,
        'hamming': np.hamming,
        'blackman': np.blackman,
        'rectangular': lambda length: np.ones(length),
    }
    try:
        window = windows[spectral_window](len(values))
    except KeyError as error:
        raise ValueError('spectral_window must be hanning, hamming, blackman, or rectangular') from error
    windowed = (values - np.mean(values)) * window
    fft_length = 1 << (len(windowed) - 1).bit_length()
    if fft_lengths_used is not None:
        fft_lengths_used.append(fft_length)
    spectrum = np.abs(np.fft.rfft(windowed, n=fft_length)) ** 2
    frequencies = np.fft.rfftfreq(fft_length, 1.0 / sampling_freq)
    if len(spectrum) > 1:
        spectrum = spectrum[1:]
        frequencies = frequencies[1:]
    return frequencies, spectrum / (np.sum(spectrum) + 1e-12)


def _spectral_features(values, sampling_freq, spectral_window, fft_lengths_used=None):
    """Summarize a Hann-windowed one-sided power spectrum."""
    frequencies, probabilities = _power_spectrum(
        values, sampling_freq, spectral_window, fft_lengths_used
    )

    band_edges = (0.0, 0.5, 2.0, 5.0, 10.0, 20.0)
    band_power = []
    for lower, upper in zip(band_edges[:-1], band_edges[1:]):
        band_power.append(np.sum(probabilities[(frequencies >= lower) & (frequencies < upper)]))

    if len(probabilities) <= 1:
        spectral_entropy = 0.0
    else:
        spectral_entropy = -np.sum(probabilities * np.log(probabilities + 1e-12)) / np.log(len(probabilities))
    return [
        *band_power,
        frequencies[np.argmax(probabilities)] if len(probabilities) else 0.0,
        np.sum(frequencies * probabilities),
        spectral_entropy,
        np.max(probabilities) if len(probabilities) else 0.0,
    ]
