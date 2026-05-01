import os
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import pickle


EPS = 1e-9



def logsumexp(x, axis=None, keepdims=False):
    m = np.max(x, axis=axis, keepdims=True)
    y = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True) + EPS)
    if not keepdims and axis is not None:
        y = np.squeeze(y, axis=axis)
    return y


def parse_name(filename):
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) != 3:
        return None
    try:
        digit = int(parts[0])
        speaker = parts[1]
        sample_id = int(parts[2])
    except ValueError:
        return None
    return digit, speaker, sample_id


def load_items(data_dir):
    items = []
    for name in os.listdir(data_dir):
        if not name.endswith(".wav"):
            continue
        parsed = parse_name(name)
        if parsed is None:
            continue
        digit, speaker, sample_id = parsed
        items.append(
            {
                "path": os.path.join(data_dir, name),
                "digit": digit,
                "speaker": speaker,
                "sample_id": sample_id,
            }
        )
    items.sort(key=lambda x: (x["digit"], x["speaker"], x["sample_id"]))
    return items


def extract_features(path, sr=8000, n_mfcc=16, n_mels=64, top_db=25):
    x, _ = librosa.load(path, sr=sr)
    if len(x) < 10:
        return None

    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    x, _ = librosa.effects.trim(x, top_db=top_db)
    if len(x) < int(0.03 * sr):
        return None

    max_abs = np.max(np.abs(x))
    if max_abs < EPS:
        return None
    x = x / max_abs

    mfcc = librosa.feature.mfcc(
        y=x,
        sr=sr,
        n_mfcc=n_mfcc,
        n_mels=n_mels,
        fmax=sr / 2,
        n_fft=int(0.025 * sr),
        hop_length=int(0.010 * sr),
        win_length=int(0.025 * sr),
        center=False,
    )

    width = min(9, mfcc.shape[1])
    if width % 2 == 0:
        width -= 1
    if width < 3:
        return None

    d1 = librosa.feature.delta(mfcc, width=width)
    d2 = librosa.feature.delta(mfcc, order=2, width=width)
    feat = np.vstack([mfcc, d1, d2]).T

    m = feat.mean(axis=0, keepdims=True)
    s = feat.std(axis=0, keepdims=True) + 1e-6
    feat = (feat - m) / s
    return feat


def build_dataset(items, sr=8000, n_mfcc=16, n_mels=64, top_db=25):
    feats = []
    labels = []
    speakers = []
    ids = []

    total = len(items)
    for i, it in enumerate(items, start=1):
        f = extract_features(it["path"], sr=sr, n_mfcc=n_mfcc, n_mels=n_mels, top_db=top_db)
        if f is None:
            continue
        feats.append(f)
        labels.append(it["digit"])
        speakers.append(it["speaker"])
        ids.append(it["sample_id"])

        if i % 300 == 0 or i == total:
            print(f"[extract] processed {i}/{total} files")

    return feats, np.array(labels), np.array(speakers), np.array(ids)


def split_by_sample_id(labels, speakers, sample_ids, train_count=35):
    train_idx, test_idx = [], []

    for d in range(10):
        for s in sorted(np.unique(speakers)):
            mask = (labels == d) & (speakers == s)
            idxs = np.where(mask)[0]
            if len(idxs) == 0:
                continue
            ordered = idxs[np.argsort(sample_ids[idxs])]
            cut = min(train_count, len(ordered) - 1)
            train_idx.extend(ordered[:cut])
            test_idx.extend(ordered[cut:])

    return np.array(train_idx), np.array(test_idx)


def init_hmm_params(sequences, n_states, seed=42):
    rng = np.random.default_rng(seed)
    D = sequences[0].shape[1]

    pi = np.zeros(n_states)
    pi[0] = 1.0

    A = np.zeros((n_states, n_states))
    for i in range(n_states):
        if i == n_states - 1:
            A[i, i] = 1.0
        else:
            A[i, i] = 0.6
            A[i, i + 1] = 0.4

    all_frames = np.vstack(sequences)
    pick = rng.choice(len(all_frames), size=n_states, replace=len(all_frames) < n_states)
    means = all_frames[pick].copy()

    var = np.var(all_frames, axis=0) + 1e-2
    vars_ = np.tile(var, (n_states, 1))

    return pi, A, means, vars_


def emission_logprob(X, means, vars_):
    # X: (T, D), means/vars: (N, D), returns (T, N)
    T, D = X.shape
    N = means.shape[0]
    out = np.zeros((T, N))

    c = -0.5 * D * np.log(2.0 * np.pi)
    for j in range(N):
        diff = X - means[j]
        term = -0.5 * np.sum(np.log(vars_[j] + EPS) + (diff * diff) / (vars_[j] + EPS), axis=1)
        out[:, j] = c + term
    return out


def forward_backward(X, pi, A, means, vars_):
    T = X.shape[0]
    N = len(pi)

    logB = emission_logprob(X, means, vars_)
    logA = np.log(A + EPS)
    logpi = np.log(pi + EPS)

    alpha = np.full((T, N), -np.inf)
    alpha[0] = logpi + logB[0]
    for t in range(1, T):
        alpha[t] = logB[t] + logsumexp(alpha[t - 1][:, None] + logA, axis=0)

    beta = np.full((T, N), -np.inf)
    beta[T - 1] = 0.0
    for t in range(T - 2, -1, -1):
        beta[t] = logsumexp(logA + logB[t + 1][None, :] + beta[t + 1][None, :], axis=1)

    loglik = float(logsumexp(alpha[T - 1], axis=0))

    gamma = alpha + beta
    gamma = gamma - logsumexp(gamma, axis=1, keepdims=True)
    gamma = np.exp(gamma)

    xi_sum = np.zeros((N, N))
    for t in range(T - 1):
        log_xi_t = (
            alpha[t][:, None]
            + logA
            + logB[t + 1][None, :]
            + beta[t + 1][None, :]
            - loglik
        )
        xi_sum += np.exp(log_xi_t)

    return loglik, gamma, xi_sum


def baum_welch_train(sequences, n_states=5, n_iters=15, seed=42):
    pi, A, means, vars_ = init_hmm_params(sequences, n_states=n_states, seed=seed)

    for it in range(n_iters):
        pi_acc = np.zeros_like(pi)
        A_num = np.zeros_like(A)

        mean_num = np.zeros_like(means)
        var_num = np.zeros_like(vars_)
        gamma_sum = np.zeros(n_states)
        total_loglik = 0.0

        for X in sequences:
            loglik, gamma, xi_sum = forward_backward(X, pi, A, means, vars_)
            total_loglik += loglik
            pi_acc += gamma[0]
            A_num += xi_sum

            for j in range(n_states):
                w = gamma[:, j][:, None]
                mean_num[j] += np.sum(w * X, axis=0)
                gamma_sum[j] += np.sum(gamma[:, j])

        pi = pi_acc + 1e-3
        pi /= np.sum(pi)

        A = A_num + 1e-3
        # Keep left-to-right topology: only self and next transitions.
        mask = np.zeros_like(A)
        for i in range(n_states):
            mask[i, i] = 1.0
            if i + 1 < n_states:
                mask[i, i + 1] = 1.0
        A *= mask
        A /= np.sum(A, axis=1, keepdims=True) + EPS

        means = mean_num / (gamma_sum[:, None] + EPS)

        for X in sequences:
            _, gamma, _ = forward_backward(X, pi, A, means, vars_)
            for j in range(n_states):
                d = X - means[j]
                var_num[j] += np.sum(gamma[:, j][:, None] * (d * d), axis=0)

        vars_ = var_num / (gamma_sum[:, None] + EPS)
        vars_ = np.maximum(vars_, 1e-3)
        var_num.fill(0.0)

        avg_ll = total_loglik / max(len(sequences), 1)
        print(f"    [baum-welch] iter {it + 1}/{n_iters} avg_loglik={avg_ll:.4f}")

    return pi, A, means, vars_


def viterbi_score(X, pi, A, means, vars_):
    T = X.shape[0]
    N = len(pi)

    logB = emission_logprob(X, means, vars_)
    logA = np.log(A + EPS)
    logpi = np.log(pi + EPS)

    delta = np.full((T, N), -np.inf)
    delta[0] = logpi + logB[0]

    for t in range(1, T):
        for j in range(N):
            delta[t, j] = np.max(delta[t - 1] + logA[:, j]) + logB[t, j]

    return float(np.max(delta[T - 1]))


def train_models(train_feats, train_labels, n_states=5, n_iters=15, seed=42):
    models = {}
    print("[train] training one HMM per digit")
    for d in range(10):
        seqs = [x for x, y in zip(train_feats, train_labels) if y == d]
        if not seqs:
            print(f"  [train] digit {d}: no sequences, skipped")
            continue
        print(f"  [train] digit {d}: {len(seqs)} sequences")
        models[d] = baum_welch_train(seqs, n_states=n_states, n_iters=n_iters, seed=seed + d)
        print(f"  [train] digit {d}: done")
    return models


def predict(models, feats):
    preds = []
    total = len(feats)
    for i, X in enumerate(feats, start=1):
        best_digit = None
        best_score = -np.inf
        for d, params in models.items():
            pi, A, means, vars_ = params
            s = viterbi_score(X, pi, A, means, vars_)
            s /= max(len(X), 1)
            if s > best_score:
                best_score = s
                best_digit = d
        preds.append(best_digit)

        if i % 100 == 0 or i == total:
            print(f"[predict] decoded {i}/{total} utterances")
    return np.array(preds)


def evaluate(y_true, y_pred, speakers):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(f"Macro-F1: {f1 * 100:.2f}%")

    print("\nSpeaker Classification Report:")
    print(f"{'speaker':12s} {'accuracy':>10s} {'precision':>10s} {'recall':>10s} {'macro_f1':>10s}")

    speaker_cms = []
    for speaker in sorted(np.unique(speakers)):
        mask = speakers == speaker
        spk_true = y_true[mask]
        spk_pred = y_pred[mask]
        spk_acc = accuracy_score(spk_true, spk_pred)
        spk_precision = precision_score(spk_true, spk_pred, average="macro", zero_division=0)
        spk_recall = recall_score(spk_true, spk_pred, average="macro", zero_division=0)
        spk_f1 = f1_score(spk_true, spk_pred, average="macro")
        cm = confusion_matrix(spk_true, spk_pred, labels=np.arange(10))
        speaker_cms.append((speaker, cm))

        print(
            f"{speaker:12s} {spk_acc * 100:9.2f}% {spk_precision * 100:9.2f}% "
            f"{spk_recall * 100:9.2f}% {spk_f1 * 100:9.2f}%"
        )


    # Matplotlib confusion matrices for each speaker.
    n = len(speaker_cms)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).reshape(rows, cols)

    for idx, (speaker, cm) in enumerate(speaker_cms):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"Speaker: {speaker}")
        ax.set_xlabel("Predicted Digit")
        ax.set_ylabel("True Digit")
        ax.set_xticks(np.arange(10))
        ax.set_yticks(np.arange(10))

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] > 0:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].axis("off")

    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=150, bbox_inches='tight')
    print("Confusion matrices saved to confusion_matrices.png")
    # plt.show()



if __name__ == "__main__":
    data_dir = "recordings"
    sr = 8000
    n_mfcc = 16
    n_mels = 64
    top_db = 25.0
    train_count = 35
    n_states = 5
    n_iters = 12
    seed = 42

    print("[start] loading dataset")
    items = load_items(data_dir)
    print(f"[start] found {len(items)} wav files")

    print("[extract] building features")
    print(
        f"[extract] MFCC params: sr={sr}, n_mfcc={n_mfcc}, "
        f"n_mels={n_mels}, top_db={top_db}"
    )
    feats, labels, speakers, sample_ids = build_dataset(
        items,
        sr=sr,
        n_mfcc=n_mfcc,
        n_mels=n_mels,
        top_db=top_db,
    )

    if len(feats) == 0:
        raise RuntimeError("No usable audio samples found.")

    print("[split] creating train/test split")
    train_idx, test_idx = split_by_sample_id(
        labels,
        speakers,
        sample_ids,
        train_count=train_count,
    )

    train_feats = [feats[i] for i in train_idx]
    test_feats = [feats[i] for i in test_idx]
    y_train = labels[train_idx]
    y_test = labels[test_idx]
    test_speakers = speakers[test_idx]

    print(f"Usable samples: {len(feats)}")
    print(f"Train samples: {len(train_feats)} | Test samples: {len(test_feats)}")
    print("Pipeline: extraction -> forward-backward -> baum-welch -> viterbi")

    print("[train] starting Baum-Welch training")
    model_file = "hmm_models.pkl"
    if os.path.exists(model_file):
        print(f"[load] loading trained models from {model_file}")
        with open(model_file, "rb") as f:
            models = pickle.load(f)
    else:
        models = train_models(
            train_feats,
            y_train,
            n_states=n_states,
            n_iters=n_iters,
            seed=seed,
        )

        print(f"[save] saving trained models to {model_file}")
        with open(model_file, "wb") as f:
            pickle.dump(models, f)

    print("[predict] running Viterbi decoding")
    y_pred = predict(models, test_feats)
    print("[done] evaluation")
    evaluate(y_test, y_pred, test_speakers)
