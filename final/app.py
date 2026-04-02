"""
app.py — EDM Section Analyzer backend
Flask server that accepts an audio upload and returns segment predictions.

Run:  python app.py
Then open: http://localhost:5000
"""

import os, sys, tempfile, warnings
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

warnings.filterwarnings('ignore')

# ── Audio / ML ────────────────────────────────────────────────────────────────
import librosa
import joblib
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import mode
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, os.path.dirname(__file__))
from models.cnn_bilstm import EDMSegmentNet, predict_frames

# ── Config ────────────────────────────────────────────────────────────────────
SR          = 22050
HOP         = 1024
SMOOTH_SEC  = 4.0
INT_LABEL   = {0: 'calm', 1: 'breakdown', 2: 'buildup', 3: 'drop'}
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), 'output')
BUNDLE_PATH = os.path.join(OUTPUT_DIR, 'edm_cnn_lstm_stage2_bundle.joblib')
MODEL_PATH  = os.path.join(OUTPUT_DIR, 'edm_cnn_lstm_stage2.pt')

# ── Load model once at startup ────────────────────────────────────────────────
print('Loading model...')
bundle = joblib.load(BUNDLE_PATH)
scaler = bundle['scaler']

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model  = EDMSegmentNet(n_features=22, n_classes=4, lstm_hidden=128, dropout=0.3)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
model.to(device)
print(f'Model ready on {device}')

# ── Feature extraction (mirrors notebook) ────────────────────────────────────

def extract_features(y, sr=SR, hop=HOP):
    S     = np.abs(librosa.stft(y, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)

    rms            = librosa.feature.rms(y=y, hop_length=hop)[0]
    onset_env      = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    sub_bass       = S[freqs < 80,  :].mean(axis=0)
    bass           = S[(freqs >= 80)  & (freqs < 250),  :].mean(axis=0)
    mid            = S[(freqs >= 250) & (freqs < 4000), :].mean(axis=0)
    high           = S[freqs >= 4000, :].mean(axis=0)
    spec_centroid  = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    mfcc           = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
    chroma         = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)

    return {
        'times': times,
        'rms': rms, 'onset_env': onset_env,
        'sub_bass': sub_bass, 'bass': bass, 'mid': mid, 'high': high,
        'spectral_centroid': spec_centroid,
        'mfcc': mfcc, 'chroma': chroma,
    }


def features_to_matrix(features):
    def norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    chroma_mean = features['chroma'].mean(axis=0)
    chroma_std  = features['chroma'].std(axis=0)

    # 22 features — must match training order exactly
    X = np.column_stack([
        norm(features['sub_bass']),          # 0
        norm(features['bass']),              # 1
        norm(features['mid']),               # 2
        norm(features['high']),              # 3
        norm(features['rms']),               # 4
        norm(features['onset_env']),         # 5
        norm(features['spectral_centroid']), # 6
        features['mfcc'].T,                  # 7-19 (13 cols)
        chroma_mean,                         # 20
        chroma_std,                          # 21
    ])
    return X.astype(np.float32)


def smooth_predictions(preds, sr=SR, hop=HOP, smooth_sec=SMOOTH_SEC):
    win    = max(1, int(smooth_sec * sr / hop))
    padded = np.pad(preds, win // 2, mode='edge')
    wins   = sliding_window_view(padded, window_shape=win)
    result = mode(wins, axis=1, keepdims=False).mode.astype(int)
    return result[:len(preds)]


def preds_to_segments(times, smoothed, rms):
    """Convert frame-level predictions to [{start, end, label, energy}, ...] list."""
    rms_max = rms.max() + 1e-8
    segments = []
    prev_label = INT_LABEL[smoothed[0]]
    seg_start  = float(times[0])
    seg_start_i = 0

    for i in range(1, len(smoothed)):
        lbl = INT_LABEL[smoothed[i]]
        if lbl != prev_label:
            seg_rms = rms[seg_start_i:i]
            energy_pct = int(round(float(seg_rms.mean()) / rms_max * 100))
            segments.append({'start': round(seg_start, 2),
                             'end':   round(float(times[i]), 2),
                             'label': prev_label,
                             'energy': energy_pct})
            seg_start   = float(times[i])
            seg_start_i = i
            prev_label  = lbl

    seg_rms = rms[seg_start_i:]
    energy_pct = int(round(float(seg_rms.mean()) / rms_max * 100))
    segments.append({'start': round(seg_start, 2),
                     'end':   round(float(times[-1]), 2),
                     'label': prev_label,
                     'energy': energy_pct})
    return segments


# ── Key detection (Krumhansl-Kessler profiles) ────────────────────────────────
_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
_NOTE_NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']

# Camelot wheel mapping  key_name → (number, letter)
_CAMELOT = {
    'C major':  (8,'B'),  'G major':  (9,'B'),  'D major':  (10,'B'),
    'A major':  (11,'B'), 'E major':  (12,'B'), 'B major':  (1,'B'),
    'F# major': (2,'B'),  'Db major': (3,'B'),  'Ab major': (4,'B'),
    'Eb major': (5,'B'),  'Bb major': (6,'B'),  'F major':  (7,'B'),
    'A minor':  (8,'A'),  'E minor':  (9,'A'),  'B minor':  (10,'A'),
    'F# minor': (11,'A'), 'C# minor': (12,'A'), 'G# minor': (1,'A'),
    'D# minor': (2,'A'),  'Bb minor': (3,'A'),  'F minor':  (4,'A'),
    'C minor':  (5,'A'),  'G minor':  (6,'A'),  'D minor':  (7,'A'),
}

def detect_key(chroma):
    """Return (key_name, camelot_str, confidence_pct)."""
    mean_chroma = chroma.mean(axis=1)
    mean_chroma = mean_chroma / (mean_chroma.sum() + 1e-8)

    best_score, best_key = -np.inf, 'C major'
    for root in range(12):
        for mode_name, profile in [('major', _MAJOR), ('minor', _MINOR)]:
            shifted = np.roll(mean_chroma, -root)
            score   = np.corrcoef(shifted, profile / profile.sum())[0, 1]
            if score > best_score:
                best_score = score
                note = _NOTE_NAMES[root]
                # Use enharmonic spellings expected by Camelot table
                note = {'C#': 'C#', 'D#': 'D#', 'F#': 'F#', 'G#': 'G#', 'A#': 'Bb'}.get(note, note)
                if mode_name == 'minor':
                    note = {'C#': 'C#', 'D#': 'D#', 'G#': 'G#', 'A#': 'Bb'}.get(note, note)
                best_key = f'{note} {mode_name}'

    cam = _CAMELOT.get(best_key, (0, '?'))
    camelot_str = f'{cam[0]}{cam[1]}'
    confidence  = int(round((best_score + 1) / 2 * 100))  # corr [-1,1] → [0,100]
    return best_key, camelot_str, confidence


# ── Mix point suggestions ─────────────────────────────────────────────────────
def suggest_mix_points(segments, duration):
    """
    Return mix-out and mix-in candidate timestamps.
    Mix-out: end of a breakdown (energy is low, easy to blend out).
    Mix-in:  start of a buildup or calm (low-energy entry point).
    """
    mix_out, mix_in = [], []
    for i, seg in enumerate(segments):
        # Best mix-out: end of a breakdown (before a drop) or end of a calm
        if seg['label'] in ('breakdown', 'calm'):
            mix_out.append({'time': seg['end'], 'reason': f'End of {seg["label"]}'})
        # Best mix-in: start of a buildup or start of a calm
        if seg['label'] in ('buildup', 'calm'):
            mix_in.append({'time': seg['start'], 'reason': f'Start of {seg["label"]}'})

    # Keep top 3 candidates each, spaced > 10 s apart
    def dedupe(pts):
        out, last = [], -999
        for p in pts:
            if p['time'] - last > 10:
                out.append(p)
                last = p['time']
            if len(out) == 3:
                break
        return out

    return dedupe(mix_out), dedupe(mix_in)


# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)


@app.route('/')
def index():
    return send_from_directory('.', 'analyzer.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    f = request.files['audio']
    if not f.filename:
        return jsonify({'error': 'Empty filename'}), 400

    suffix = os.path.splitext(f.filename)[1] or '.mp3'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        f.save(tmp.name)
        tmp_path = tmp.name

    try:
        y, sr = librosa.load(tmp_path, sr=SR, mono=True)
        duration = float(len(y) / sr)

        feats    = extract_features(y, sr)
        times    = feats['times']
        X        = features_to_matrix(feats)

        preds_raw = predict_frames(X, model, scaler, device=device)
        smoothed  = smooth_predictions(preds_raw)
        rms_full  = feats['rms']
        segments  = preds_to_segments(times, smoothed, rms_full)

        # BPM
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP)
        bpm = round(float(np.atleast_1d(tempo)[0]), 1)

        # Key + Camelot
        key_name, camelot, key_conf = detect_key(feats['chroma'])

        # Mix points
        mix_out, mix_in = suggest_mix_points(segments, duration)

        # Energy curve for waveform display (downsample to ~500 points)
        n_points     = 500
        indices      = np.linspace(0, len(rms_full) - 1, n_points).astype(int)
        energy_curve = (rms_full[indices] / (rms_full.max() + 1e-8)).tolist()

        return jsonify({
            'duration': round(duration, 2),
            'segments': segments,
            'energy':   energy_curve,
            'bpm':      bpm,
            'key':      key_name,
            'camelot':  camelot,
            'key_conf': key_conf,
            'mix_out':  mix_out,
            'mix_in':   mix_in,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        os.unlink(tmp_path)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
