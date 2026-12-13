"""Procedural environmental sounds and captions tied to their sound recipes."""
import numpy as np
from scipy.signal import butter, sosfilt

RATE = 24_000

# Each scene uses five references grounded in the events the recipe emits.
CAPTIONS = {
    "rain": (
        "A steady layer of rain patters with individual drops audible above it.",
        "Many light taps blend into a continuous wash of falling rain.",
        "Falling rain rustles steadily while scattered drops make sharper tapping sounds.",
        "A constant rainy sound is punctuated by small uneven impacts.",
        "Drops patter irregularly over the sustained sound of rain.",
    ),
    "wind": (
        "A broad rushing sound swells and recedes like gusts of wind.",
        "Wind makes a soft whooshing sound that repeatedly rises and falls.",
        "Several gusts grow louder before subsiding into a quieter rush.",
        "The sound of blowing wind changes strength gradually over time.",
        "A low airy rush pulses and fades as the gusts pass.",
    ),
    "surf": (
        "Waves produce successive washes of noise that build and trail away.",
        "A soft surf sound repeatedly swells and then recedes.",
        "Water surges in several waves, each followed by a fading wash.",
        "The rushing sound of surf rises and falls in a series of waves.",
        "Each wave swells audibly before a long softer wash follows it.",
    ),
    "birds": (
        "Short high pitched chirps occur in clusters separated by quiet gaps.",
        "Birdlike calls repeat in bursts with brief pauses between the groups.",
        "Several thin chirps rise and fall quickly before the sound briefly quiets.",
        "The sound alternates between groups of quick chirps and quiet intervals.",
        "A series of short birdlike whistles repeats intermittently throughout the recording.",
    ),
    "steps": (
        "A succession of footstep like thuds lands at a roughly even pace.",
        "Muffled impacts repeat in a rhythm resembling someone taking successive steps.",
        "The sound of feet landing repeats with small variations in timing.",
        "Closely spaced muted thumps follow each other in a walking rhythm.",
        "A repeating series of low footstep sounds continues through the recording.",
    ),
    "metal": (
        "Sharp metallic strikes ring briefly and repeat at uneven intervals.",
        "A series of clanks comes through with a short ringing tail.",
        "Hard metal like impacts punctuate the otherwise quiet intervals.",
        "Several bright ringing knocks occur one at a time.",
        "Metallic taps recur, with a brief vibration lingering after each impact.",
    ),
    "clock": (
        "A quiet ticking sound repeats at very regular intervals.",
        "Small dry clicks follow one another in a steady ticking rhythm.",
        "The sound resembles a clock ticking repeatedly at an even pace.",
        "A recurring light tick keeps the same timing throughout the clip.",
        "Single short clicks are spaced evenly across the recording.",
    ),
    "engine": (
        "A low engine like drone rises in pitch and then settles again.",
        "A motor hum grows higher and stronger before dropping back.",
        "A vibrating mechanical tone gradually changes pitch as it revs.",
        "The sound swells upward like an engine revving and then quiets.",
        "Low motor tones climb and fall together over the recording.",
    ),
    "siren": (
        "A prominent siren like tone sweeps repeatedly upward and downward.",
        "A clear wail rises and falls in pitch several times.",
        "The recording contains an oscillating alarm tone with repeated pitch changes.",
        "A loud tonal signal keeps bending higher and then lower.",
        "A repeating rising and falling wail resembles the sound of a siren.",
    ),
    "beeps": (
        "Short electronic beeps repeat in groups with pauses in between.",
        "A sequence of clean tones sounds briefly and then falls quiet.",
        "The recording alternates between bursts of beeping and quiet gaps.",
        "Several smoothly shaped digital beeps come in regularly spaced groups.",
        "Brief high tones repeat with the rhythm of an electronic alert.",
    ),
    "drips": (
        "Individual water drops land with short widely spaced plinking sounds.",
        "Soft watery plops occur repeatedly with uneven gaps between them.",
        "A series of isolated dripping sounds breaks the quiet at irregular intervals.",
        "Each drop makes a brief plink before the sound dies away.",
        "Sporadic liquid sounding taps recur throughout the otherwise quiet recording.",
    ),
    "knocks": (
        "Several low knocks sound in short groups with quiet spaces between.",
        "A low knocking sound repeats in clusters of closely spaced taps.",
        "Short dull impacts are heard in bunches separated by pauses.",
        "The sound resembles repeated knocks against a hard hollow surface.",
        "Small groups of hollow thumps occur at intervals throughout the clip.",
    ),
}


def noise(rng, size, low, high):
    sos = butter(2, (low, high), btype="bandpass", fs=RATE, output="sos")
    samples = sosfilt(sos, rng.standard_normal(size))
    return samples / max(samples.std(), 1e-8)


def times(rng, duration, min_gap, max_gap):
    t = float(rng.uniform(0.25, 0.6))
    while t < duration - 0.3:
        yield t
        t += rng.uniform(min_gap, max_gap)


def mix_clip(signal, clip, start, gain):
    i = int(start * RATE)
    length = min(len(clip), len(signal) - i)
    if length > 0:
        signal[i:i + length] += gain * clip[:length]


def transient(rng, scene):
    if scene == "rain":
        t = np.arange(int(RATE * rng.uniform(.013, .045))) / RATE
        return noise(rng, len(t), 1200, 7500) * np.exp(-130 * t) * (1 - np.exp(-2800 * t))
    if scene == "steps":
        t = np.arange(int(RATE * rng.uniform(.15, .26))) / RATE
        thud = np.sin(2 * np.pi * rng.uniform(55, 115) * t) * np.exp(-24 * t)
        scuff = noise(rng, len(t), 110, 1250) * np.exp(-17 * t)
        return (.75 * thud + .22 * scuff) * (1 - np.exp(-160 * t))
    if scene == "clock":
        t = np.arange(int(RATE * .043)) / RATE
        return noise(rng, len(t), 1500, 6500) * np.exp(-220 * t) * (1 - np.exp(-3000 * t))
    if scene == "metal":
        t = np.arange(int(RATE * rng.uniform(.26, .65))) / RATE
        f = rng.uniform(360, 750)
        ring = sum(np.sin(2 * np.pi * f * ratio * t) * np.exp(-decay * t) / ratio
                   for ratio, decay in ((1, 7), (2.19, 13), (3.77, 21), (5.16, 29)))
        return ring * (1 - np.exp(-900 * t))
    if scene == "knocks":
        t = np.arange(int(RATE * .18)) / RATE
        f = rng.uniform(130, 310)
        return (np.sin(2 * np.pi * f * t) + np.sin(2 * np.pi * f * 2.45 * t) * .32) * np.exp(-39 * t) * (1 - np.exp(-650 * t))
    if scene == "drips":
        t = np.arange(int(RATE * rng.uniform(.085, .15))) / RATE
        phase = np.cumsum(rng.uniform(750, 1550) + 650 * np.exp(-t * 35)) / RATE
        return np.sin(2 * np.pi * phase) * np.exp(-35 * t) * (1 - np.exp(-350 * t))
    if scene == "birds":
        duration = rng.uniform(.075, .23)
        t = np.arange(int(RATE * duration)) / RATE
        pitch = rng.uniform(2100, 3900)
        phase = pitch * t + rng.uniform(-1300, 1300) * t * t / (2 * duration)
        return (np.sin(2 * np.pi * phase) + .17 * np.sin(4 * np.pi * phase)) * np.sin(np.pi * t / duration) ** 2
    duration = rng.uniform(.13, .29)
    t = np.arange(int(RATE * duration)) / RATE
    pitch = rng.choice([520, 650, 780, 940])
    return np.sin(2 * np.pi * pitch * t) * np.minimum(1, np.minimum(t, duration - t) / .018)


def render(scene, seed):
    rng = np.random.default_rng(seed)
    duration = rng.uniform(15.15, 29.8)
    t = np.arange(int(RATE * duration)) / RATE
    signal = noise(rng, len(t), 75, 1200) * rng.uniform(.0015, .005)

    if scene == "rain":
        signal += noise(rng, len(t), 400, 8000) * .052
        taps = [transient(rng, scene) for _ in range(12)]
        for start in times(rng, duration, .025, .17):
            mix_clip(signal, taps[rng.integers(len(taps))], start, rng.uniform(.024, .17))
    elif scene in {"wind", "surf"}:
        low, high = (40, 390) if scene == "wind" else (110, 3200)
        air = noise(rng, len(t), low, high)
        envelope = np.full(len(t), .017)
        for start in times(rng, duration, 1.8, 4.7):
            width = rng.uniform(.45, 1.3)
            envelope += rng.uniform(.035, .11) * np.exp(-.5 * ((t - start) / width) ** 2)
        signal += air * envelope
    elif scene in {"engine", "siren"}:
        center = rng.uniform(46, 75) if scene == "engine" else rng.uniform(550, 690)
        depth = rng.uniform(.20, .58)
        rate = rng.uniform(.10, .24) if scene == "engine" else rng.uniform(.24, .63)
        cycle = .5 + .5 * np.sin(2 * np.pi * t * rate)
        phase = 2 * np.pi * np.cumsum(center * (1 + depth * cycle)) / RATE
        harmonics = .12 if scene == "siren" else .45
        signal += (.06 + .20 * cycle) * (np.sin(phase) + harmonics * np.sin(2 * phase) + .095 * np.sin(3 * phase))
    else:
        if scene == "clock":
            starts = np.arange(.4, duration - .1, rng.uniform(.60, 1.15))
        elif scene in {"birds", "beeps", "knocks"}:
            starts = [start + i * rng.uniform(.17, .24)
                      for start in times(rng, duration, 1.45, 3.3) for i in range(rng.integers(2, 5))]
        else:
            gaps = {"steps": (.36, .69), "metal": (.64, 1.85), "drips": (.50, 1.65)}
            starts = times(rng, duration, *gaps[scene])
        for start in starts:
            mix_clip(signal, transient(rng, scene), start, rng.uniform(.13, .48))

    fade = int(RATE * .040)
    signal[:fade] *= np.linspace(0, 1, fade)
    signal[-fade:] *= np.linspace(1, 0, fade)
    peak = np.max(np.abs(signal))
    return (signal * (rng.uniform(.62, .84) / peak)).astype(np.float32)
