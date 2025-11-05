# End-to-end pipeline: raw text -> topic modelling -> topic intensity over time ->
# repeated peak/trough spell detection and visualization
#
# Design:
# 1) Simulate a raw text corpus with timestamps.
# 2) Vectorize text (bag-of-words).
# 3) Topic modelling (LDA) to get per-document topic proportions.
# 4) Identify which LDA components match our two seeded themes (A and B).
# 5) Aggregate per time bin to get topic intensities.
# 6) Smooth and detect repeated spells (peaks/troughs).
# 7) Plot and tabulate results.
#
# Notes for the environment:
# - If scikit-learn is not available, we fall back to a seed-keyword based "topic score".
# - Charts: matplotlib only, one chart per figure, no explicit colors/styles set.
# - You can tweak parameters in the CONFIG section near the top.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
from datetime import datetime
from dateutil.relativedelta import relativedelta
from fontTools.unicodedata import block

# -------------------------------
# CONFIG
# -------------------------------
np.random.seed(123)
T_MONTHS = 72
DOCS_PER_MONTH = 40
TOPIC_A_SEEDS = ["policy", "regulation", "governance", "compliance", "minister", "bill", "parliament", "framework", "guideline", "oversight"]
TOPIC_B_SEEDS = ["model", "training", "dataset", "neural", "embedding", "inference", "pipeline", "architecture", "optimizer", "gradient"]
NOISE_WORDS = ["weather", "music", "coffee", "travel", "garden", "movie", "weekend", "recipe", "sports", "festival"]

# Planned bursts for A and B (months indexed from 0..T-1)
BURSTS_A = [(15, 3, 1.0), (28, 3, 0.6), (50, 4, 0.9)]  # (center, width, amplitude)
BURSTS_B = [(10, 2, 0.8), (35, 3, 1.2), (60, 2, 0.7)]

# Spell detection thresholds
W_CONSEC = 2
EMERGE_FRAC = 0.10
DEATH_FRAC  = 0.05
PEAK_MIN_DIST = 4
PEAK_MIN_PROM_FRAC = 0.08

# -------------------------------
# 0) Simulate a raw corpus with timestamps
# -------------------------------

def month_range(start_year=2020, start_month=1, periods=72):
    start_dt = datetime(start_year, start_month, 1)
    return [start_dt + relativedelta(months=i) for i in range(periods)]

def gaussian_burst_curve(T, bursts):
    t = np.arange(T)
    curve = np.zeros(T, dtype=float)
    for center, width, amp in bursts:
        curve += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
    return curve

def simulate_corpus(T, docs_per_month, seeds_A, seeds_B, noise_words):
    # time-varying probabilities for topic A and B
    curve_A = gaussian_burst_curve(T, BURSTS_A)
    curve_B = gaussian_burst_curve(T, BURSTS_B)
    # normalize to 0..1 range for sampling weights
    curve_A = (curve_A - curve_A.min()) / (curve_A.max() - curve_A.min() + 1e-9)
    curve_B = (curve_B - curve_B.min()) / (curve_B.max() - curve_B.min() + 1e-9)

    timestamps = month_range(periods=T)
    rows = []
    doc_id = 0
    for m in range(T):
        for _ in range(docs_per_month):
            # Choose topic mixture
            wA = 0.2 + 0.8 * curve_A[m]  # baseline + burst
            wB = 0.2 + 0.8 * curve_B[m]
            wN = 0.4  # noise weight
            # Normalize mixture for sampling sentences
            mix = np.array([wA, wB, wN], dtype=float)
            mix = mix / mix.sum()

            # Generate sentences (simple bag-of-words)
            n_sent = np.random.randint(3, 7)
            words = []
            for _s in range(n_sent):
                comp = np.random.choice(["A", "B", "N"], p=mix)
                if comp == "A":
                    tokens = np.random.choice(seeds_A, size=np.random.randint(5, 10))
                elif comp == "B":
                    tokens = np.random.choice(seeds_B, size=np.random.randint(5, 10))
                else:
                    tokens = np.random.choice(noise_words, size=np.random.randint(5, 10))
                words.extend(tokens.tolist())
            text = " ".join(words)
            rows.append({"doc_id": doc_id, "timestamp": timestamps[m], "text": text})
            doc_id += 1

    return pd.DataFrame(rows)

df = simulate_corpus(T_MONTHS, DOCS_PER_MONTH, TOPIC_A_SEEDS, TOPIC_B_SEEDS, NOISE_WORDS)

# -------------------------------
# 1) Vectorize text (bag-of-words)
# -------------------------------
use_sklearn = True
try:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
except Exception as e:
    use_sklearn = False

if use_sklearn:
    vectorizer = CountVectorizer(lowercase=True, token_pattern=r"[a-z]+", min_df=2)
    X = vectorizer.fit_transform(df["text"].values)
    vocab = np.array(vectorizer.get_feature_names_out())
else:
    # Minimal tokenization for fallback
    def simple_tokenize(s):
        return re.findall(r"[a-z]+", s.lower())
    vocab_list = sorted(set(w for txt in df["text"].values for w in simple_tokenize(txt)))
    vocab_index = {w:i for i,w in enumerate(vocab_list)}
    vocab = np.array(vocab_list)
    # Build a sparse-like dense matrix (small corpus so OK)
    X = np.zeros((len(df), len(vocab)), dtype=int)
    for i, txt in enumerate(df["text"].values):
        for w in simple_tokenize(txt):
            if w in vocab_index:
                X[i, vocab_index[w]] += 1

# -------------------------------
# 2) Fit a topic model to get per-doc topic proportions
# -------------------------------
K = 6  # a few components; not necessarily equal to true number
if use_sklearn:
    lda = LatentDirichletAllocation(
        n_components=K,
        learning_method="batch",
        max_iter=30,
        random_state=123,
        doc_topic_prior=0.1,
        topic_word_prior=0.01
    )
    lda.fit(X)
    doc_topic = lda.transform(X)  # shape: (n_docs, K), rows sum ~1
    topic_word = lda.components_   # shape: (K, V)
else:
    # Fallback: compute seed-based soft scores per doc.
    # Score_A = normalized frequency of A seeds; Score_B likewise.
    # Build two "pseudo-topics" + extras (zeros).
    seedA_set = set(TOPIC_A_SEEDS)
    seedB_set = set(TOPIC_B_SEEDS)

    def score_doc(text):
        toks = re.findall(r"[a-z]+", text.lower())
        if not toks:
            return 0.0, 0.0
        cA = sum(1 for w in toks if w in seedA_set)
        cB = sum(1 for w in toks if w in seedB_set)
        total = len(toks)
        return cA / total, cB / total

    scores = np.array([score_doc(t) for t in df["text"].values])  # (n_docs, 2)
    # Create K=6 with first two being A, B and others near zero
    doc_topic = np.hstack([scores, np.zeros((scores.shape[0], K-2))])
    topic_word = np.zeros((K, len(vocab)))  # not used downstream in fallback

# -------------------------------
# 3) Map LDA components to our two target topics using seed overlap
# -------------------------------
def map_components_to_seed_topics(topic_word, vocab, seeds_A, seeds_B):
    # Score each component by how much probability mass it assigns to seed sets
    seedA_mask = np.isin(vocab, np.array(seeds_A))
    seedB_mask = np.isin(vocab, np.array(seeds_B))
    mass_A = topic_word[:, seedA_mask].sum(axis=1) + 1e-12
    mass_B = topic_word[:, seedB_mask].sum(axis=1) + 1e-12
    k_A = int(np.argmax(mass_A))
    # To avoid reusing the same component, zero out k_A and pick B from the rest
    tmp = mass_B.copy()
    tmp[k_A] = -np.inf
    k_B = int(np.argmax(tmp))
    return k_A, k_B, mass_A, mass_B

if use_sklearn:
    k_A, k_B, mass_A, mass_B = map_components_to_seed_topics(topic_word, vocab, TOPIC_A_SEEDS, TOPIC_B_SEEDS)
else:
    k_A, k_B = 0, 1

# -------------------------------
# 4) Aggregate per time bin (monthly) to get topic intensities
# -------------------------------
df["year_month"] = df["timestamp"].dt.to_period("M").dt.to_timestamp()
grouped = df.groupby("year_month").agg(doc_ids=("doc_id","count")).reset_index()

# Sum of topic proportions across docs in the bin (= attention mass)
# Alternatively, could take average, but sum is fine if volume is interesting.
def bin_topic_intensity(df, doc_topic, comp_idx, time_col="year_month"):
    sums = []
    times = []
    for ym, idxs in df.groupby(time_col).groups.items():
        times.append(ym)
        sums.append(doc_topic[list(idxs), comp_idx].sum())
    return pd.Series(sums, index=pd.Index(times, name="year_month")).sort_index()

I_A = bin_topic_intensity(df, doc_topic, k_A)
I_B = bin_topic_intensity(df, doc_topic, k_B)
ts = pd.DataFrame({
    "time": I_A.index,
    "I_A": I_A.values,
    "I_B": I_B.values
}).sort_values("time").reset_index(drop=True)

# -------------------------------
# 5) Smooth with EMA
# -------------------------------
def ema(x, alpha=0.35):
    y = np.empty_like(x, dtype=float)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
    return y

ts["I_A_sm"] = ema(ts["I_A"].values, alpha=0.35)
ts["I_B_sm"] = ema(ts["I_B"].values, alpha=0.35)

# -------------------------------
# 6) Peak detection + spell extraction (as in prior example)
# -------------------------------
def find_local_maxima(x):
    peaks = []
    for i in range(1, len(x)-1):
        if x[i-1] < x[i] and x[i] >= x[i+1]:
            peaks.append(i)
    return np.array(peaks, dtype=int)

def enforce_min_distance(x, peaks, min_distance):
    peaks_sorted = sorted(peaks, key=lambda i: x[i], reverse=True)
    chosen = []
    for p in peaks_sorted:
        if all(abs(p - c) >= min_distance for c in chosen):
            chosen.append(p)
    return np.array(sorted(chosen), dtype=int)

def filter_by_prominence(x, peaks, min_prom_frac):
    if len(peaks) == 0:
        return peaks
    global_peak = np.max(x) if len(x) else 0.0
    min_prom = min_prom_frac * global_peak
    kept = []
    for p in peaks:
        left = x[p] - np.min(x[:p+1]) if p > 0 else x[p]
        right = x[p] - np.min(x[p:]) if p < len(x)-1 else x[p]
        prom = min(left, right)
        if prom >= min_prom:
            kept.append(p)
    return np.array(kept, dtype=int)

def detect_peaks_simple(x, min_distance=3, min_prom_frac=0.05):
    raw = find_local_maxima(x)
    raw = filter_by_prominence(x, raw, min_prom_frac)
    peaks = enforce_min_distance(x, raw, min_distance)
    return peaks

def detect_spells_from_series(xs, w=2, em_frac=0.10, death_frac=0.05, min_dist=3, min_prom_frac=0.05):
    xs = np.asarray(xs, dtype=float)
    if xs.size == 0:
        return []

    peaks = detect_peaks_simple(xs, min_distance=min_dist, min_prom_frac=min_prom_frac)

    m = np.max(xs) if xs.size else 0.0
    tau_em = em_frac * m
    tau_de = death_frac * m

    spells = []
    for p in peaks:
        # Left boundary (emergence)
        i_left = p
        consec = 0
        start_idx = 0
        while i_left > 0:
            if xs[i_left] >= tau_em:
                consec += 1
            else:
                consec = 0
            if consec >= w and xs[i_left-1] < tau_em:
                start_idx = i_left
                break
            i_left -= 1

        # Right boundary (death)
        i_right = p
        consec = 0
        end_idx = len(xs) - 1
        while i_right < len(xs) - 1:
            if xs[i_right] <= tau_de:
                consec += 1
            else:
                consec = 0
            if consec >= w:
                end_idx = i_right
                break
            i_right += 1

        censored = (end_idx == len(xs) - 1) and (np.mean(xs[-w:]) > tau_de)

        # Half-life (post-peak)
        half_level = 0.5 * xs[p]
        half_life = None
        for i in range(p, len(xs) - w + 1):
            if np.all(xs[i:i+w] <= half_level):
                half_life = i - p
                break

        auc = float(np.trapz(xs[start_idx:end_idx+1]))

        spells.append({
            'start_idx': start_idx,
            'peak_idx': p,
            'end_idx': end_idx,
            'duration_bins': int(end_idx - start_idx),
            'censored': bool(censored),
            'half_life_bins': None if half_life is None else int(half_life),
            'peak_height': float(xs[p]),
            'auc': auc,
        })

    # Inter-peak gaps
    for i in range(1, len(spells)):
        spells[i]['inter_peak_left'] = int(spells[i]['peak_idx'] - spells[i-1]['peak_idx'])
    if len(spells) > 0 and 'inter_peak_left' not in spells[0]:
        spells[0]['inter_peak_left'] = None

    return spells

spells_A = detect_spells_from_series(ts["I_A_sm"].values, w=W_CONSEC, em_frac=EMERGE_FRAC, death_frac=DEATH_FRAC, min_dist=PEAK_MIN_DIST, min_prom_frac=PEAK_MIN_PROM_FRAC)
spells_B = detect_spells_from_series(ts["I_B_sm"].values, w=W_CONSEC, em_frac=EMERGE_FRAC, death_frac=DEATH_FRAC, min_dist=PEAK_MIN_DIST, min_prom_frac=PEAK_MIN_PROM_FRAC)

def spells_to_df(spells, topic_name, time_index):
    rows = []
    for s in spells:
        rows.append({
            'topic': topic_name,
            't_start': time_index[s['start_idx']],
            't_peak':  time_index[s['peak_idx']],
            't_end':   time_index[s['end_idx']],
            'duration_bins': s['duration_bins'],
            'half_life_bins': s['half_life_bins'],
            'peak_height': round(s['peak_height'], 4),
            'auc': round(s['auc'], 4),
            'censored': s['censored'],
            'inter_peak_left': s.get('inter_peak_left', None),
        })
    return pd.DataFrame(rows)

spells_A_df = spells_to_df(spells_A, "A", ts["time"].values)
spells_B_df = spells_to_df(spells_B, "B", ts["time"].values)

# -------------------------------
# 7) Visualization
# -------------------------------
def plot_topic(ts, col_raw, col_sm, spells_df, title):
    plt.figure(figsize=(10, 4))
    x = ts['time'].values
    plt.plot(x, ts[col_raw].values, label='Raw intensity')
    plt.plot(x, ts[col_sm].values, label='Smoothed (EMA)')
    for _, row in spells_df.iterrows():
        plt.axvline(row['t_start'], linestyle='--', linewidth=1)
        plt.axvline(row['t_peak'], linestyle=':', linewidth=1)
        plt.axvline(row['t_end'], linestyle='--', linewidth=1)
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Topic intensity')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show(block=True)

plot_topic(ts, "I_A", "I_A_sm", spells_A_df, "Topic A: intensity, smoothing, and detected spells")
plot_topic(ts, "I_B", "I_B_sm", spells_B_df, "Topic B: intensity, smoothing, and detected spells")

# -------------------------------
# 8) Show the detected spells table
# -------------------------------
spells_summary = pd.concat([spells_A_df, spells_B_df], ignore_index=True)
# Return head so you see something inline too
spells_summary.head(10)
