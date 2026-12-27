"""
Pain-from-speech (TAME Pain)   
=============================================================================================
Strict subject-independent evaluation. COND only builds the detection target, selects the
no-pain ENROLMENT utterances and feeds explicitly labelled baselines; it is never an input feature.


PERFORMANCE
 1. MORE / STRONGER SSL ENCODERS: WavLM-base-plus, WavLM-large, HuBERT-large and an emotion-tuned
    wav2vec2 (audeering MSP-Podcast). Every encoder gets its own in-fold deep head in the stack.
 2. MEAN + STD POOLING of every hidden layer (paralinguistic cues live in the variability).
 3. FUSION DEEP HEAD ("deepfuse"): one learnable layer-weighting per encoder, concatenated, one MLP.
 4. SCALED ENROLMENT VIEW ("@enz"): classic features centred AND scaled by the speaker's baseline
    spread (shrunk toward the pooled baseline spread). Both views enter the stack; the
    meta-learner decides inside every fold how much to trust each, so nothing is tuned on test data.
 5. LOGIT-SPACE STACKING for detection; deeper ensembles.
 6. Helpers to pre-download the encoders (DOWNLOAD_ONLY) or load them from a local folder / mirror.

ANALYSES REQUESTED FOR THE PAPER
 7. Gender labels harmonised (e.g. "Male" + "Man").
 8. CROSS-HAND TRANSFER: train on one hand's trials, test on the other hand of unseen speakers.
 9. DEEP-HEAD ABLATIONS: adversary on/off, learned vs uniform vs single-layer weighting, each encoder alone.
10. LITERATURE COMPARISON: (a) cluster-bootstrap CI of accuracy / macro-F1 against the published
    83.86 %, (b) the same model under a RANDOM UTTERANCE split (the leaky protocol), showing how much
    speaker leakage inflates scores, (c) paired participant-bootstrap AUC differences between protocols.

v7 ADD-ONS (run automatically at the end of a full run; section "v7 ADD-ONS")
11. PERSONALISED CALIBRATION from k patient self-ratings per state (separate, clearly labelled setting).
12. MONITORING WINDOWS: causal sliding window over the last w utterances of the same recording.
13. PAIN vs COLD: rating-based label, within-cold-trial rating discrimination, optional retraining.
14. PUBLISHED BASELINE (GRU-Mixer-style log-Mel GRU) under participant-independent vs random splits.
Modes: full run (default) | ADDONS_ONLY = True (re-uses an earlier final_predictions.csv) |
       QUICK_CHECKS_ONLY = True (shortcut checks only) | SHAP_ONLY = True.

Presets: PRESET = "fast" (one quick pass) or "full" (everything; GPU strongly recommended).

Install
-------
pip install numpy pandas scipy scikit-learn librosa matplotlib seaborn joblib lightgbm catboost \
            praat-parselmouth opensmile shap torch transformers
"""
import os
import re
import time
import sys
import json
import pickle
import hashlib
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("USE_TF", "0")       # keep transformers away from TensorFlow/Keras
os.environ.setdefault("USE_TORCH", "1")

import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed

from scipy.stats import pearsonr, spearmanr, skew, wilcoxon
from sklearn.base import clone, BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (cohen_kappa_score, roc_auc_score, average_precision_score,
                             roc_curve, brier_score_loss)
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier

warnings.filterwarnings("ignore")

try:
    import parselmouth          # 'call' is imported INSIDE the function (it cannot be pickled by joblib)
    PRAAT_OK = True
except ImportError:
    PRAAT_OK = False
    print("[warn] parselmouth missing -> no true jitter/shimmer/HNR/formants (pip install praat-parselmouth)")
try:
    import opensmile
    OPENSMILE_OK = True
except ImportError:
    OPENSMILE_OK = False
    print("[warn] opensmile missing -> eGeMAPS block disabled (pip install opensmile)")
try:
    import torch
    from transformers import AutoModel
    TORCH_OK = True
except Exception:
    TORCH_OK = False
    print("[warn] torch/transformers unavailable -> SSL embedding block disabled")
try:
    import shap
    SHAP_OK = True
except Exception:
    SHAP_OK = False
    print("[warn] shap unavailable -> plain bar plots will be used")

from scipy.special import expit
from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, balanced_accuracy_score

try:
    import torch.nn as nn
    import torch.nn.functional as TF
    NN_OK = True
except Exception:
    NN_OK = False

# =============================================================================
# CONFIG
# =============================================================================
if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    DATASET_DIR = Path("/content/drive/MyDrive/TAME_Pain_Dataset")
    LOCAL_AUDIO_DIR = Path("/content/audio_data")
else:
    DATASET_DIR = Path(r"D:\Lectures\Research\pain-from-speech\TAME_Pain_Dataset")
    LOCAL_AUDIO_DIR = DATASET_DIR / "mic1_trim_v2"     # mic1_trim_v2 is mic1_trim_v1, it has only be renamed.

META_AUDIO_PATH = DATASET_DIR / "meta_audio.csv"
META_PARTICIPANT_PATH = DATASET_DIR / "meta_participant.csv"
OUT_DIR = DATASET_DIR / "results_v7"
CACHE_DIR = DATASET_DIR / "cache_v2"      # this can be available if need 

PRESET = "full"               # "fast" | "full"

SR = 16000
RANDOM_STATE = 42
F0_MIN, F0_MAX = 75.0, 500.0

PAIN_COND_SUFFIX = "C"        # conditions ending with this letter = painful (cold); None -> rating threshold
PAIN_RATING_THRESHOLD = 3
THREE_CLASS_EDGES = (3.5, 6.5)   # mild <=3 | moderate 4-6 | severe >=7  (check against the data descriptor)

# ---- features
USE_HAND = True
USE_EGEMAPS = True and OPENSMILE_OK
USE_SSL = True and TORCH_OK
# every encoder is cached separately; add e.g. "facebook/hubert-large-ll60k" or an emotion-pretrained
# wav2vec2 if you have a GPU. The FIRST entry also feeds the tabular learners (PCA view).
SSL_MODELS = ("microsoft/wavlm-base-plus", "microsoft/wavlm-large")   # the two encoders of the final reported run
# optional pre-planned extension: + "facebook/hubert-large-ll60k", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
SSL_POOL = "meanstd"          # "meanstd" (v6, needs one new extraction pass) | "mean" (reuses the v5 cache)
SSL_LOCAL_DIR = None          # e.g. DATASET_DIR / "ssl_models": models saved there as "<org>__<name>" are used offline
HF_MIRROR = None              # e.g. "https://hf-mirror.com" if huggingface.co is blocked on your network
DOWNLOAD_ONLY = False         # True: download / save every encoder in SSL_MODELS, then stop
SSL_MAX_SEC = 20
SSL_PCA_COMPONENTS = 64
SSL_TAB_FRACS = (0.5, 0.75)   # relative depth of the layers given to the tabular learners

# ---- in-fold deep head on the layer-wise SSL embeddings
USE_DEEP = True and NN_OK
DEEP_HIDDEN = 256
DEEP_DROPOUT = 0.3
DEEP_IN_DROPOUT = 0.2
DEEP_EPOCHS = 30
DEEP_LR = 1e-3
DEEP_W_LR_MULT = 30.0         # learning-rate multiplier for the layer weights
DEEP_WD = 1e-2
DEEP_ADV_LAMBDA = 0.1         # weight of the speaker-adversarial (gradient reversal) loss; 0 disables it
DEEP_ENSEMBLE = 3             # seeds averaged per fit
ENROLL_ZVIEW = True           # add the scaled-enrolment view ("@enz") to the final stacks
ENROLL_SHRINK_K0 = 10         # pseudo-count shrinking each speaker's baseline SD toward the pooled SD
DEEP_BATCH = 256

# ---- evaluation protocol
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 4
N_REPEATS = 3                 # repeated grouped CV (different random participant partitions)
REPEAT_ALL_PROTOCOLS = False  # False: repeats only for the headline protocol (others: 1 pass)
N_BOOT = 1000
N_JOBS_EXTRACT = max(1, (os.cpu_count() or 2) - 1)

HEADLINE_PROTOCOL = "enroll"                      # "none" | "enroll" | "transductive"
FINAL_PROTOCOLS = ("enroll", "none", "transductive")
ENROLL_K = 10                 # no-pain baseline utterances per speaker for the headline model
ENROLL_KS = (1, 3, 5, 10, 20)  # enrolment curve
ENROLL_SEEDS = 2              # random enrolment draws per k in the curve
ENROLL_PICK = "random"        # "random" | "first" (first k no-pain rows in metadata order)
TRANSDUCTIVE_MODE = "zscore"  # fixed a priori (v4 showed zscore/robust/rank differ by < 0.002 AUC)
RUN_NORM_SENSITIVITY = False  # also report robust / rank transductive variants (never used for selection)

# ---- model sets ("name@view": view in {all, classic, ssl, rowid}; classic = handcrafted + eGeMAPS;
#      deepK = layer-weighted adversarial head on encoder K of SSL_MODELS)
BASE_REG_LIGHT = ("ridge", "svr", "lgb")
BASE_CLF_LIGHT = ("logreg", "lgb")
BASE_PAIN_LIGHT = ("ridge", "lgb")
#      "deep*" expands to one head per available encoder, "deepfuse" fuses all encoders)
BASE_REG_FULL = ("ridge", "svr", "lgb", "cat", "ridge@ssl", "svr@classic", "svr@enz", "lgb@enz",
                 "deep*@rowid", "deepfuse@rowid")
BASE_CLF_FULL = ("logreg", "lgb", "cat", "logreg@ssl", "lgb@classic", "logreg@enz", "lgb@enz",
                 "deep*@rowid", "deepfuse@rowid")
BASE_PAIN_FULL = ("ridge", "svr", "lgb", "ridge@ssl", "deep0@rowid")
BASE_ABLATION_REG = ("ridge", "lgb")
BASE_ABLATION_CLF = ("logreg", "lgb")
TUNE_LGB = True

# ---- analyses
RUN_PROTOCOL_STUDY = True
RUN_FAMILY_COMPARISON = True
RUN_ABLATION = True
RUN_ROBUSTNESS = False        # each noise level needs a new extraction pass (all blocks)
ROBUST_SNRS = (20, 10, 5, 0)
RUN_AUGMENT = False
AUG_SNRS = (10,)
RUN_LOSO = False
TRIAL_KEYS = "auto"           # "auto" | None | list like ["PID", "UTTNUM"]  (never include COND)
CONFOUND_CAT_COLS = ("UTTID",)    # columns that may encode WHAT was said (sentence identity)
CONFOUND_NUM_COLS = ("UTTNUM",)   # columns that may encode WHEN it was said (order / time)
SUBGROUP_COLS = ("GENDER", "HAND")
GENDER_MAP = {"male": "Man", "man": "Man", "m": "Man", "female": "Woman", "woman": "Woman", "f": "Woman"}
RUN_CROSS_HAND = True
RUN_DEEP_ABLATION = True
DEEP_ABLATION_NAMES = ("deep0", "deep0-noadv", "deep0-uniform", "deep0-mid", "deep0-last",
                       "deep*", "deepfuse")      # each trained ALONE for detection on the headline view
RUN_LIT_COMPARISON = True
CROSS_HAND_CLF = ("logreg", "lgb", "lgb@enz", "deep0@rowid", "deepfuse@rowid")
LIT_ACC = 0.8386              # GRU-Mixer (Diagnostics 2025) binary accuracy, random/unclear speaker split   # HAND is derived from the first letter of COND; add annotation columns here
FEWSHOT_KS = (1, 3, 5, 10)
FEWSHOT_DRAWS = 20
FEATURE_VERSION = 3
SHAP_ONLY = False
QUICK_CHECKS_ONLY = False     # True: run ONLY the shortcut / set-up checks below (minutes, cached features), then stop
RUN_SHORTCUT_TEST = True      # also run them at the end of a full run

# ---- v7 add-ons (run automatically at the end of a full run; outputs in OUT_DIR / "addons")
ADDONS_ONLY = False           # True: skip the main pipeline, run only the add-ons on ADDONS_FROM/final_predictions.csv
ADDONS_FROM = DATASET_DIR / "results_v6"   # folder of an earlier full run (used only by ADDONS_ONLY)
RUN_PERSONALISATION = True
PERS_KS = (1, 3, 5, 10)          # self-ratings per state (pain and no-pain) given by the patient
PERS_DRAWS = 50

RUN_WINDOWS = True
WINDOWS = (1, 3, 5, 8)           # w = 1 is the per-utterance headline
COMBINED_K = 5                   # personalisation k used in the "window + personalisation" rows

RUN_PAIN_VS_COLD = True
RATING_THR = 4                   # rating-based label: rating >= 4 = pain
RETRAIN_RATING_LABEL = True      # retrain the detector with the rating label (one full-stack CV run)
RETRAIN_CLF_NAMES = None    # None -> BASE_CLF_FULL

RUN_BASELINE_GRU = True
GRU_ONLY = False                 # True (with ADDONS_ONLY): run ONLY the GRU baseline comparison
GRU_SR = 8000
GRU_SEC = 3.0
GRU_MELS = 64
GRU_EPOCHS = 15                  # fixed in advance (no early stopping on test folds)
GRU_BATCH = 64
GRU_LR = 1e-3
GRU_SEEDS = 1                    # >1 averages several trainings per fold


if PRESET == "fast":
    BASE_REG_FULL = BASE_REG_LIGHT + ("lgb@enz", "deep0@rowid")
    BASE_CLF_FULL = BASE_CLF_LIGHT + ("lgb@enz", "deep0@rowid")
    BASE_PAIN_FULL = BASE_PAIN_LIGHT
    SSL_MODELS = SSL_MODELS[:1]
    FINAL_PROTOCOLS = (HEADLINE_PROTOCOL,)
    N_REPEATS = 1
    RUN_PROTOCOL_STUDY = RUN_FAMILY_COMPARISON = RUN_ABLATION = False
    RUN_CROSS_HAND = RUN_DEEP_ABLATION = RUN_LIT_COMPARISON = False
    TUNE_LGB = False
    RETRAIN_RATING_LABEL = RUN_BASELINE_GRU = False

if HF_MIRROR:
    os.environ["HF_ENDPOINT"] = HF_MIRROR
ADDON_OUT = OUT_DIR / "addons"
REQUIRE_FULL_FEATURES = True  # stop at once if parselmouth / openSMILE are missing (results would not be comparable)

ROW_BASE = 10_000_000         # rowid = store_id * ROW_BASE + row
_STORES = []                  # layer-wise SSL tensors (one list of arrays per registered view)
N_DEEP_MODELS = 0


# =============================================================================
# DATA
# =============================================================================
def prepare_audio_directory():
    if LOCAL_AUDIO_DIR.exists() and any(LOCAL_AUDIO_DIR.iterdir()):
        return LOCAL_AUDIO_DIR
    for d in (DATASET_DIR / "mic1_trim_v2", DATASET_DIR / "mic1_trim_v1"):   # unzipped folder on Drive
        if d.is_dir() and next(d.rglob("*.wav"), None) is not None:
            print(f"Using audio folder '{d}' (a .zip on Drive is much faster in Colab)")
            return d
    candidates = [DATASET_DIR / "mic1_trim_v2.zip", DATASET_DIR / "mic1_trim_v1.zip",
                  DATASET_DIR / "mic1_trim_v2", DATASET_DIR / "mic1_trim_v1"]
    src = next((c for c in candidates if c.exists() and c.is_file()), None)
    if src:
        print(f"Extracting '{src.name}' ...")
        LOCAL_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as z:
            z.extractall(LOCAL_AUDIO_DIR)
        return LOCAL_AUDIO_DIR
    if LOCAL_AUDIO_DIR.is_dir():
        return LOCAL_AUDIO_DIR
    raise FileNotFoundError(f"Audio files not found inside {DATASET_DIR}")


def load_and_clean_metadata():
    a = pd.read_csv(META_AUDIO_PATH)
    p = pd.read_csv(META_PARTICIPANT_PATH)
    df = pd.merge(a, p, on="PID", how="inner")
    df = df.dropna(subset=["REVISED PAIN"]).copy()
    df["REVISED PAIN"] = df["REVISED PAIN"].astype(float)
    if "GENDER" in df.columns:
        raw = df["GENDER"].astype(str).str.strip()
        df["GENDER"] = raw.str.lower().map(GENDER_MAP).fillna(raw)
        print("Gender labels after harmonisation:", df.groupby("GENDER")["PID"].nunique().to_dict())
    return df


def resolve_paths(df, audio_dir):
    root = Path(audio_dir)
    all_wavs = None
    paths = []
    for _, r in df.iterrows():
        pid, cond = str(r["PID"]).strip(), str(r["COND"]).strip()
        name = f"{pid}.{cond}.{int(r['UTTNUM'])}.{int(r['UTTID'])}.wav"
        p = root / pid / name
        if not p.exists():
            p = root / name
        if not p.exists():
            if all_wavs is None:
                all_wavs = {w.name: w for w in root.rglob("*.wav")}
            p = all_wavs.get(name, p)
        paths.append(str(p) if Path(p).exists() else None)
    df = df.copy()
    df["file_path"] = paths
    df = df.dropna(subset=["file_path"]).reset_index(drop=True)
    print(f"Resolved {len(df)} audio files for {df['PID'].nunique()} participants.")
    return df


def make_binary_target(df):
    if PAIN_COND_SUFFIX:
        yb = df["COND"].astype(str).str.strip().str.upper().str.endswith(PAIN_COND_SUFFIX.upper()).astype(int).values
        how = f"COND ends with '{PAIN_COND_SUFFIX}'"
    else:
        yb = (df["REVISED PAIN"].values >= PAIN_RATING_THRESHOLD).astype(int)
        how = f"rating >= {PAIN_RATING_THRESHOLD}"
    s = pd.Series(df["REVISED PAIN"].values).groupby(yb).agg(["size", "mean", "std"])
    print(f"Pain-detection target ({how}):\n{s.round(2).to_string()}")
    print("-> verify that class 1 really is the painful class (higher mean rating).")
    return yb


def resolve_trial_keys(df):
    """Find keys that identify a trial WITHOUT using COND. Returns list or None."""
    if TRIAL_KEYS is None:
        return None
    if TRIAL_KEYS != "auto":
        return list(TRIAL_KEYS)
    if "UTTNUM" not in df.columns:
        return None
    keys = ["PID", "UTTNUM"]
    g = df.groupby(keys)
    frac_cond = float((g["COND"].nunique() == 1).mean())
    frac_rating = float((g["REVISED PAIN"].std(ddof=0).fillna(0) < 1e-9).mean())
    n_med = float(g.size().median())
    print(f"[trial detection] keys={keys}: groups={g.ngroups}, median size={n_med:.0f}, "
          f"single-condition={frac_cond:.2%}, constant-rating={frac_rating:.2%}")
    if frac_cond > 0.99 and n_med > 1 and frac_rating > 0.8:
        print("  -> (PID, UTTNUM) looks like a trial id; trial-level pooling enabled (secondary result).")
        return keys
    print("  -> not a clean trial id; trial-level pooling skipped (set TRIAL_KEYS manually if you know better).")
    return None


# =============================================================================
# AUDIO HELPERS
# =============================================================================
def add_noise(y, snr_db, seed):
    rng = np.random.default_rng(seed)
    p_sig = np.mean(y ** 2) + 1e-12
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    return y + rng.normal(0.0, np.sqrt(p_noise), size=y.shape).astype(y.dtype)


def load_audio(path, snr=None, seed=0):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if snr is not None and len(y) > 0:
        y = add_noise(y, snr, seed)
    return y


# =============================================================================
# FEATURE BLOCK 1: interpretable acoustics (librosa + Praat)
# =============================================================================
def _praat_voice_quality(snd, pitch, f0):
    from parselmouth.praat import call   # local import keeps the C-function out of the pickled globals
    out = {}

    def safe(fn):
        try:
            v = fn()
            return float(v) if v is not None and np.isfinite(v) else np.nan
        except Exception:
            return np.nan

    pp = None
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", F0_MIN, F0_MAX)
    except Exception:
        pass
    if pp is not None:
        out["jitter_local"] = safe(lambda: call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        out["jitter_rap"] = safe(lambda: call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3))
        out["jitter_ppq5"] = safe(lambda: call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3))
        out["shimmer_local"] = safe(lambda: call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        out["shimmer_apq11"] = safe(lambda: call([snd, pp], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    out["hnr_mean_db"] = safe(lambda: call(call(snd, "To Harmonicity (cc)", 0.01, F0_MIN, 0.1, 1.0), "Get mean", 0, 0))
    try:
        formant = call(snd, "To Formant (burg)", 0.0, 5.0, 5500.0, 0.025, 50.0)
        times = pitch.xs()[f0 > 0]
        if len(times) > 100:
            times = times[np.linspace(0, len(times) - 1, 100).astype(int)]
        for k in (1, 2, 3):
            vals = np.array([call(formant, "Get value at time", k, float(t), "Hertz", "Linear") for t in times], float)
            vals = vals[np.isfinite(vals)]
            out[f"formant_f{k}_mean"] = float(np.mean(vals)) if len(vals) > 2 else np.nan
            out[f"formant_f{k}_std"] = float(np.std(vals)) if len(vals) > 2 else np.nan
    except Exception:
        pass
    return out


def hand_features(y, sr=SR):
    f = {}
    f["dur_sec"] = len(y) / sr
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=160)[0]
    f["rms_mean"], f["rms_std"], f["rms_max"] = float(rms.mean()), float(rms.std()), float(rms.max())
    rms_db = 20 * np.log10(rms + 1e-8)
    f["rms_db_range_p5_p95"] = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))
    f["lowenergy_ratio"] = float(np.mean(rms < 0.1 * rms.max()))
    f["rms_delta_abs_mean"] = float(np.mean(np.abs(np.diff(rms)))) if len(rms) > 1 else np.nan

    snd = pitch = None
    f0 = None
    if PRAAT_OK:
        try:
            snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
            pitch = snd.to_pitch(time_step=0.01, pitch_floor=F0_MIN, pitch_ceiling=F0_MAX)
            f0 = pitch.selected_array["frequency"]
        except Exception:
            snd = pitch = f0 = None
    if f0 is None:
        f0, _, _ = librosa.pyin(y, fmin=F0_MIN, fmax=F0_MAX, sr=sr, frame_length=1024)
        f0 = np.nan_to_num(f0, nan=0.0)
    voiced = f0 > 0
    f["voiced_frac"] = float(voiced.mean()) if len(f0) else np.nan
    if voiced.sum() >= 3:
        v = f0[voiced]
        st = 12 * np.log2(v / np.median(v))
        f["f0_mean"], f["f0_std"] = float(v.mean()), float(v.std())
        f["f0_range_p5_p95"] = float(np.percentile(v, 95) - np.percentile(v, 5))
        f["f0_skew"] = float(skew(v)) if v.std() > 1e-3 else np.nan
        f["f0_semitone_std"] = float(st.std())
        f["f0_delta_abs_st"] = float(np.mean(np.abs(np.diff(st)))) if len(st) > 1 else np.nan

    mag = np.abs(librosa.stft(y, n_fft=512, hop_length=160))
    pw = mag ** 2
    fr = librosa.fft_frequencies(sr=sr, n_fft=512)
    lo = pw[(fr >= 50) & (fr < 1000)].sum()
    hi = pw[(fr >= 1000) & (fr < 5000)].sum()
    f["alpha_ratio_db"] = float(10 * np.log10((lo + 1e-10) / (hi + 1e-10)))
    p_lo = pw[fr < 2000].max() if np.any(fr < 2000) else np.nan
    p_hi = pw[(fr >= 2000) & (fr < 5000)].max() if np.any((fr >= 2000) & (fr < 5000)) else np.nan
    f["hammarberg_db"] = float(10 * np.log10((p_lo + 1e-10) / (p_hi + 1e-10)))
    f["spec_centroid_mean"] = float(np.mean(librosa.feature.spectral_centroid(S=mag, sr=sr, n_fft=512)))
    f["spec_bandwidth_mean"] = float(np.mean(librosa.feature.spectral_bandwidth(S=mag, sr=sr, n_fft=512)))
    f["spec_flatness_mean"] = float(np.mean(librosa.feature.spectral_flatness(S=mag)))
    f["spec_rolloff85_mean"] = float(np.mean(librosa.feature.spectral_rolloff(S=mag, sr=sr, roll_percent=0.85)))
    nm = mag / (mag.sum(0, keepdims=True) + 1e-10)
    f["spec_flux_mean"] = float(np.mean(np.sqrt((np.diff(nm, axis=1) ** 2).sum(0)))) if nm.shape[1] > 1 else np.nan
    f["zcr_mean"] = float(np.mean(librosa.feature.zero_crossing_rate(y, frame_length=512, hop_length=160)))

    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=512, hop_length=160, n_mels=40)
    d = librosa.feature.delta(mf) if mf.shape[1] >= 9 else np.zeros_like(mf)
    for i in range(13):
        f[f"mfcc_{i + 1}_mean"] = float(mf[i].mean())
        f[f"mfcc_{i + 1}_std"] = float(mf[i].std())
        f[f"mfcc_d{i + 1}_mean"] = float(np.abs(d[i]).mean())
    if PRAAT_OK and snd is not None:
        f.update(_praat_voice_quality(snd, pitch, f0))
    return f


def hand_group(col):
    if col.startswith(("f0_", "rms_", "voiced_", "lowenergy_", "dur_")):
        return "prosody"
    if col.startswith(("jitter", "shimmer", "hnr")):
        return "voice_quality"
    if col.startswith("formant_"):
        return "formants"
    if col.startswith(("spec_", "alpha_", "hammarberg", "zcr")):
        return "spectral"
    if col.startswith("mfcc_"):
        return "mfcc"
    return "other"


def feature_group(col):
    return "eGeMAPS" if col.startswith("egemaps__") else hand_group(col)


# =============================================================================
# FEATURE BLOCK 2: eGeMAPS      FEATURE BLOCK 3: SSL
# =============================================================================
class _LazySmile:
    """Holds the (unpicklable) openSMILE object. Pickles as an EMPTY holder, so joblib/loky can ship
    functions that reference it even if it was already created in the main process (e.g. in a notebook)."""

    def __init__(self):
        self.obj = None

    def get(self):
        if self.obj is None:
            self.obj = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                       feature_level=opensmile.FeatureLevel.Functionals)
        return self.obj

    def __reduce__(self):
        return (_LazySmile, ())


_SMILE_HOLDER = _LazySmile()


def egemaps_features(y, sr=SR):
    try:
        df = _SMILE_HOLDER.get().process_signal(y.astype(np.float32), sr)
        return {f"egemaps__{c}": float(v) for c, v in df.iloc[0].items()}
    except Exception:
        return {}


def _model_source(model_name):
    """Local copy if SSL_LOCAL_DIR holds one, else the hub name (cached by transformers after the first download)."""
    if SSL_LOCAL_DIR:
        loc = Path(SSL_LOCAL_DIR) / model_name.replace("/", "__")
        if loc.is_dir():
            return str(loc)
    return model_name


def download_models():
    """Run once on a machine with internet access (or with HF_MIRROR set)."""
    for m in SSL_MODELS:
        print(f"Downloading {m} ...")
        mdl = AutoModel.from_pretrained(m)
        if SSL_LOCAL_DIR:
            dest = Path(SSL_LOCAL_DIR) / m.replace("/", "__")
            dest.mkdir(parents=True, exist_ok=True)
            mdl.save_pretrained(dest)
            print(f"  saved to {dest}")
        del mdl
    print("Done. Set DOWNLOAD_ONLY = False and run again.")


class SSLLayerExtractor:
    """Pooled hidden state of EVERY layer -> [n_layers + 1, dim] ("mean") or [n_layers + 1, 2*dim] ("meanstd")."""

    def __init__(self, model_name):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {model_name} on {self.device} ...")
        self.model = AutoModel.from_pretrained(_model_source(model_name),
                                               output_hidden_states=True).to(self.device).eval()

    def __call__(self, y):
        with torch.no_grad():
            y = y[: SR * SSL_MAX_SEC]
            if len(y) < 1600:
                y = np.pad(y, (0, 1600 - len(y)))
            y = (y - y.mean()) / (y.std() + 1e-7)
            x = torch.from_numpy(np.asarray(y, dtype=np.float32))[None].to(self.device)
            hs = self.model(x).hidden_states
            if SSL_POOL == "meanstd":
                feats = [torch.cat([h[0].mean(0), h[0].std(0) if h.shape[1] > 1 else torch.zeros_like(h[0, 0])])
                         for h in hs]
            else:
                feats = [h[0].mean(0) for h in hs]
            return torch.stack(feats).float().cpu().numpy().astype(np.float16)


# =============================================================================
# EXTRACTION DRIVER (separate caches; an SSL model that cannot be loaded is skipped)
# =============================================================================
_SSL_FAILED = set()


def _worker(path, snr, blocks, seed):
    try:
        y = load_audio(path, snr, seed)
        if y is None or len(y) < SR * 0.1:
            return None
        out = {}
        if "hand" in blocks:
            out["hand"] = hand_features(y)
        if "egemaps" in blocks:
            out["egemaps"] = egemaps_features(y)
        return out
    except Exception:
        return None


def _cache_load(path):
    if path.exists():
        print(f"[cache] loading {path.name}")
        with open(path, "rb") as fh:
            return pickle.load(fh)
    return None


def _cache_save(obj, path):
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def _files_key(paths):
    return hashlib.md5("|".join(Path(p).name for p in paths).encode()).hexdigest()[:8]


def _extract_layers(paths, seeds, ok, snr, tag, model_name):
    tagp = "layer-means" if SSL_POOL == "mean" else f"layer-{SSL_POOL}"     # "mean" key == v5 cache
    key = hashlib.md5(json.dumps([SR, model_name, SSL_MAX_SEC, tagp, 5, _files_key(paths)]
                                 ).encode()).hexdigest()[:10]
    cpath = CACHE_DIR / f"ssl5_{tag}_{key}.npy"
    if cpath.exists():
        print(f"[cache] loading {cpath.name}  ({model_name})")
        return np.load(cpath)
    if model_name in _SSL_FAILED:
        return None
    try:
        ext = SSLLayerExtractor(model_name)
    except Exception as e:
        print(f"\n[WARN] Could not load '{model_name}' -> skipped.\n       Reason: {str(e).splitlines()[0][:200]}\n")
        _SSL_FAILED.add(model_name)
        return None
    arr = None
    for i, (p, s) in enumerate(zip(paths, seeds)):
        if ok[i]:
            try:
                v = ext(load_audio(p, snr, s))
                if arr is None:
                    arr = np.full((len(paths),) + v.shape, np.nan, dtype=np.float16)
                arr[i] = v
            except Exception as e:
                print(f"SSL failed on {p}: {e}")
        if (i + 1) % 500 == 0:
            print(f"  {model_name}: {i + 1}/{len(paths)}")
    del ext
    if arr is not None:
        np.save(cpath, arr)
    return arr


def extract_all(df, snr, tag):
    """Returns (blocks: {'hand','egemaps'} DataFrames, ok mask, layers: list of [N, L, D] float16 arrays)."""
    paths = df["file_path"].tolist()
    seeds = [int(s) for s in df.index]
    wblocks = [b for b, on in (("hand", USE_HAND), ("egemaps", USE_EGEMAPS)) if on]

    # key identical to v4 -> the existing handcrafted/eGeMAPS cache is reused
    k1 = hashlib.md5(json.dumps([SR, wblocks, FEATURE_VERSION] + (["praat"] if PRAAT_OK else [])
                                ).encode()).hexdigest()[:8]
    c1 = CACHE_DIR / f"feats_{tag}_worker_{k1}.pkl"
    cached = _cache_load(c1)
    if cached is not None and len(cached[1]) != len(paths):
        print("[cache] row count changed -> re-extracting")
        cached = None
    if cached is not None:
        blocks, ok = cached
    else:
        print(f"Extracting [{tag}] blocks={wblocks} for {len(paths)} files ...")
        res = (Parallel(n_jobs=N_JOBS_EXTRACT, verbose=5)(
            delayed(_worker)(p, snr, wblocks, s) for p, s in zip(paths, seeds)) if wblocks
               else [{} for _ in paths])
        ok = np.array([r is not None for r in res])
        blocks = {b: pd.DataFrame([(r[b] if r is not None else {}) for r in res], index=df.index)
                  for b in wblocks}
        _cache_save((blocks, ok), c1)
    blocks = dict(blocks)

    layers = []
    if USE_SSL:
        for m in SSL_MODELS:
            arr = _extract_layers(paths, seeds, ok, snr, tag, m)
            if arr is not None:
                layers.append(arr)
    return blocks, ok, layers


def tab_ssl_block(arr):
    """A few intermediate layers of the first encoder for the tabular learners (PCA'd inside the folds)."""
    L = arr.shape[1]
    pick = sorted({int(round(f * (L - 1))) for f in SSL_TAB_FRACS})
    cols = [f"ssl_L{l}_{i}" for l in pick for i in range(arr.shape[2])]
    return pd.DataFrame(np.concatenate([arr[:, l, :] for l in pick], axis=1).astype(np.float32), columns=cols)


# =============================================================================
# MATRIX ASSEMBLY + LABEL-FREE SPEAKER NORMALISATION (zscore | robust | rank)
# =============================================================================
def speaker_normalize(X, pids, mode="zscore", min_n=5):
    """Per-participant normalisation from that participant's UNLABELED features only."""
    g = pd.Series(pids, index=X.index)
    cnt = X.groupby(g)[X.columns[0]].transform("size").values
    small = cnt < min_n
    if mode == "rank":
        R = X.groupby(g).rank(pct=True).sub(0.5)
        R.loc[small, :] = np.nan
        return R
    if mode == "robust":
        med = X.groupby(g).transform("median")
        mad = (X - med).abs().groupby(g).transform("median") * 1.4826
        gmad = (X - X.median()).abs().median() * 1.4826
        sd, mu = mad.values, med.values
        gsd = gmad.values
    else:
        mu = X.groupby(g).transform("mean").values
        sd = X.groupby(g).transform("std").values
        gsd = X.std().values
    bad = np.isnan(sd) | (sd < 1e-8) | small[:, None]
    sd = np.where(bad, gsd[None, :], sd)
    sd = np.where((sd < 1e-8) | np.isnan(sd), 1.0, sd)
    return pd.DataFrame((X.values - mu) / sd, index=X.index, columns=X.columns)


def build_meta_matrix(df):
    M = pd.DataFrame(index=df.index)
    g = pd.factorize(df["GENDER"])[0].astype(float)
    g[g < 0] = np.nan
    M["meta_gender"] = g
    if "AGE" in df.columns:
        M["meta_age"] = pd.to_numeric(df["AGE"], errors="coerce")
    return M


# =============================================================================
# SPEAKER-INFORMATION PROTOCOLS  (none | enroll | transductive)  ->  "views"
# =============================================================================
def pick_enrollment(pids, ybin, k, seed):
    """k NO-PAIN utterances per speaker used as that speaker's baseline voice."""
    rng = np.random.default_rng(seed)
    m = np.zeros(len(pids), bool)
    for pid in np.unique(pids):
        idx = np.where((pids == pid) & (ybin == 0))[0]
        if len(idx) == 0:
            continue
        kk = min(k, max(1, len(idx) - 2))           # keep at least two no-pain rows for evaluation
        sel = idx[:kk] if ENROLL_PICK == "first" else rng.choice(idx, size=kk, replace=False)
        m[sel] = True
    return m


def _protocol_df(X, pids, protocol, enroll, mode):
    if protocol == "none":
        return X
    if protocol == "transductive":
        return speaker_normalize(X, pids, mode or TRANSDUCTIVE_MODE)
    g = pd.Series(pids, index=X.index)
    mu = X[enroll].groupby(g[enroll]).mean()
    missing = sorted(set(np.unique(pids)) - set(mu.index))
    if missing:                                      # speaker without any no-pain utterance
        print(f"[warn] {len(missing)} speaker(s) without enrolment data -> centred on their own mean")
        mu = pd.concat([mu, X[g.isin(missing)].groupby(g[g.isin(missing)]).mean()])
    return pd.DataFrame(X.values - mu.reindex(g.values).values, index=X.index, columns=X.columns)


def _enroll_scaled(X, pids, enroll):
    """Centre on the speaker's k baseline utterances AND divide by their SD, shrunk toward the pooled
    within-speaker baseline SD (k is small, so raw per-speaker SDs would be noisy)."""
    g = pd.Series(pids, index=X.index)
    Xe, ge = X[enroll], g[enroll]
    mu = Xe.groupby(ge).mean()
    var = Xe.groupby(ge).var(ddof=1)
    n1 = (Xe.groupby(ge).size() - 1).clip(lower=0).astype(float)
    pooled = var.mean()
    shr = var.fillna(0).mul(n1, axis=0).add(ENROLL_SHRINK_K0 * pooled, axis=1).div(n1 + ENROLL_SHRINK_K0, axis=0)
    missing = sorted(set(np.unique(pids)) - set(mu.index))
    if missing:
        own = X[g.isin(missing)].groupby(g[g.isin(missing)]).mean()
        mu = pd.concat([mu, own])
        shr = pd.concat([shr, pd.DataFrame([pooled.values] * len(own), index=own.index, columns=X.columns)])
    sd = np.sqrt(shr.reindex(g.values).values)
    sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
    out = (X.values - mu.reindex(g.values).values) / sd
    return pd.DataFrame(out, index=X.index, columns=[f"enz__{c}" for c in X.columns])


def _protocol_arr(A, pids, protocol, enroll):
    out = np.nan_to_num(A.astype(np.float32))
    if protocol == "none":
        return out
    for pid in np.unique(pids):
        ii = np.where(pids == pid)[0]
        if protocol == "enroll":
            bi = ii[enroll[ii]]
            out[ii] -= (out[bi] if len(bi) else out[ii]).mean(0, keepdims=True)
        else:
            mu, sd = out[ii].mean(0, keepdims=True), out[ii].std(0, keepdims=True)
            out[ii] = (out[ii] - mu) / np.where(sd < 1e-6, 1.0, sd)
    return out.astype(np.float16)          # halves memory for the large encoders


def register_store(arrays):
    _STORES.append(arrays)
    return len(_STORES) - 1


def free_store(sid):
    if sid is not None and 0 <= sid < len(_STORES):
        _STORES[sid] = None


def make_bundle(df, blocks, layers):
    global N_DEEP_MODELS
    blocks = dict(blocks)
    if layers:
        blocks["ssl"] = tab_ssl_block(layers[0])
    N_DEEP_MODELS = len(layers) if USE_DEEP else 0
    return {"df": df, "blocks": blocks, "layers": layers, "y": df["REVISED PAIN"].values.astype(float),
            "ybin": make_binary_target(df), "groups": df["PID"].astype(str).values,
            "cond": df["COND"].astype(str).str.strip().values}


def make_view(D, protocol, names, k=None, seed=RANDOM_STATE, mode=None, deep=False, X=None, zview=False):
    """Feature matrix + targets under one protocol. Enrolment rows are removed from the view
    (they are neither trained on nor evaluated). X: use this ready-made matrix instead of blocks."""
    pids, n = D["groups"], len(D["y"])
    enroll = pick_enrollment(pids, D["ybin"], k or ENROLL_K, seed) if protocol == "enroll" else np.zeros(n, bool)
    sid = None
    if X is None:
        parts = []
        for b in names:
            Xb = D["blocks"][b].replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
            parts.append(_protocol_df(Xb, pids, protocol, enroll, mode))
            if zview and protocol == "enroll" and b in ("hand", "egemaps"):
                parts.append(_enroll_scaled(Xb, pids, enroll))
        X = pd.concat(parts, axis=1)
        if deep and USE_DEEP and D["layers"]:
            sid = register_store([_protocol_arr(a, pids, protocol, enroll) for a in D["layers"]])
            X["rowid__"] = sid * ROW_BASE + np.arange(n)
    keep = ~enroll
    return {"X": X[keep].reset_index(drop=True), "y": D["y"][keep], "ybin": D["ybin"][keep],
            "groups": pids[keep], "cond": D["cond"][keep], "keep": keep, "sid": sid, "protocol": protocol}


def protocol_tag(protocol, k=None):
    return {"none": "no speaker info", "enroll": f"enrolment k={k or ENROLL_K}",
            "transductive": "transductive, upper bound"}[protocol]



# =============================================================================
# MODELS
# =============================================================================
def build_preprocessor(columns):
    ssl_idx = [i for i, c in enumerate(columns) if c.startswith("ssl_")]
    rid_idx = [i for i, c in enumerate(columns) if c.startswith("rowid__")]
    enz_idx = [i for i, c in enumerate(columns) if c.startswith("enz__")]
    oth_idx = [i for i, c in enumerate(columns) if not c.startswith(("ssl_", "rowid__", "enz__"))]
    tr = []
    if oth_idx:
        tr.append(("num", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                                    ("sc", StandardScaler())]), oth_idx))
    if ssl_idx:
        tr.append(("ssl", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                                    ("sc", StandardScaler()),
                                    ("pca", PCA(n_components=min(SSL_PCA_COMPONENTS, len(ssl_idx)),
                                                random_state=RANDOM_STATE)),
                                    ("sc2", StandardScaler())]), ssl_idx))
    if enz_idx:
        tr.append(("enz", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                                    ("sc", StandardScaler())]), enz_idx))
    if rid_idx:
        tr.append(("rowid", "passthrough", rid_idx))     # pointer into the layer-wise SSL store
    return ColumnTransformer(tr, sparse_threshold=0.0)


def _fit(est, X, y, g=None):
    return est.fit(X, y, groups=g) if getattr(est, "needs_groups", False) else est.fit(X, y)


class ColSubset(BaseEstimator):
    """Wrap an estimator so it only sees a subset of columns (a 'view')."""

    def __init__(self, est=None, idx=None):
        self.est = est
        self.idx = idx

    @property
    def needs_groups(self):
        return getattr(self.est, "needs_groups", False)

    def fit(self, X, y, groups=None):
        self.est_ = _fit(clone(self.est), X[:, self.idx], y, groups)
        return self

    def predict(self, X):
        return self.est_.predict(X[:, self.idx])

    def predict_proba(self, X):
        return self.est_.predict_proba(X[:, self.idx])


# ---- deep head: learnable layer weights (one per encoder) + MLP + speaker-adversarial branch --------
def _gather_one(v, model_idx):
    sid, row = v // ROW_BASE, v % ROW_BASE
    out = None
    for s in np.unique(sid):
        A = _STORES[int(s)][model_idx]
        if out is None:
            out = np.empty((len(v),) + A.shape[1:], dtype=np.float32)
        out[sid == s] = A[row[sid == s]]
    return out


def _gather(rowid, model_idxs):
    v = np.rint(np.asarray(rowid).ravel()).astype(np.int64)
    return [_gather_one(v, m) for m in model_idxs]


def parse_deep(name):
    """'deep0' | 'deepfuse' | 'deep0-noadv' | 'deep0-uniform' | 'deep0-mid' | 'deep0-last'
    -> (list of encoder indices, variant)."""
    m = re.fullmatch(r"deep(\d+|fuse)(?:-(noadv|uniform|mid|last))?", name)
    if m is None:
        raise ValueError(f"bad deep-head name: {name}")
    enc = list(range(N_DEEP_MODELS)) if m.group(1) == "fuse" else [int(m.group(1))]
    return enc, (m.group(2) or "full")


def expand_names(names):
    out = []
    for n in names:
        base, view = _split_name(n)
        if base == "deep*":
            out += [f"deep{i}" + ("" if view == "all" else f"@{view}") for i in range(N_DEEP_MODELS)]
        elif base.startswith("deepfuse") and N_DEEP_MODELS < 2:
            continue                                  # fusion of a single encoder == deep0
        else:
            out.append(n)
    return list(dict.fromkeys(out))


if NN_OK:
    class _GradRev(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return -ctx.lam * grad, None

    class _HeadNet(nn.Module):
        def __init__(self, shapes, hidden, n_spk, variant="full"):
            super().__init__()
            self.variant = variant
            self.w = nn.ParameterList([nn.Parameter(torch.zeros(L), requires_grad=(variant in ("full", "noadv")))
                                       for L, _ in shapes])
            self.L = [L for L, _ in shapes]
            self.drop_in = nn.Dropout(DEEP_IN_DROPOUT)
            dim = sum(d for _, d in shapes)
            self.body = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                      nn.Dropout(DEEP_DROPOUT), nn.Linear(hidden, hidden // 2), nn.GELU(),
                                      nn.Dropout(DEEP_DROPOUT))
            self.out = nn.Linear(hidden // 2, 1)
            self.adv = (nn.Sequential(nn.Linear(hidden // 2, hidden // 2), nn.GELU(),
                                      nn.Linear(hidden // 2, n_spk)) if n_spk > 1 else None)

        def _pool(self, x, j):
            if self.variant == "mid":
                return x[:, self.L[j] // 2]
            if self.variant == "last":
                return x[:, -1]
            return (torch.softmax(self.w[j], 0)[None, :, None] * x).sum(1)

        def forward(self, xs, lam=0.0):
            z = torch.cat([self._pool(x, j) for j, x in enumerate(xs)], dim=1)
            h = self.body(self.drop_in(z))
            a = self.adv(_GradRev.apply(h, lam)) if (self.adv is not None and lam > 0) else None
            return self.out(h).squeeze(-1), a

        def layer_weights(self):
            return [torch.softmax(w, 0).detach().cpu().numpy() for w in self.w]


class DeepHead(BaseEstimator):
    """Trained from scratch inside every (inner and outer) fold on cached layer-wise SSL statistics.
    X is the single 'rowid' column; `groups` (speaker ids of the TRAINING rows) drive the adversary."""
    needs_groups = True

    def __init__(self, task="clf", name="deep0", seed=RANDOM_STATE):
        self.task = task
        self.name = name
        self.seed = seed

    def _norm(self, Fs):
        for F_, mu, sd in zip(Fs, self.mu_, self.sd_):
            F_ -= mu
            F_ /= sd
        return [torch.from_numpy(F_) for F_ in Fs]

    def fit(self, X, y, groups=None):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.enc_, self.variant_ = parse_deep(self.name)
        Fs = _gather(X[:, 0], self.enc_)
        self.mu_ = [F_.mean(0, keepdims=True) for F_ in Fs]
        self.sd_ = [F_.std(0, keepdims=True) + 1e-6 for F_ in Fs]
        Xs = [t.to(dev) for t in self._norm(Fs)]
        del Fs
        y = np.asarray(y, float)
        if self.task == "reg":
            self.ym_, self.ys_ = float(y.mean()), float(y.std() + 1e-9)
            t = torch.tensor((y - self.ym_) / self.ys_, dtype=torch.float32, device=dev)
        else:
            t = torch.tensor(y, dtype=torch.float32, device=dev)
        adv_lam = 0.0 if self.variant_ == "noadv" else DEEP_ADV_LAMBDA
        if groups is not None and adv_lam > 0:
            spk = torch.tensor(pd.factorize(np.asarray(groups))[0], dtype=torch.long, device=dev)
            n_spk = int(spk.max().item()) + 1
        else:
            spk, n_spk = None, 0
        n = len(y)
        nb = max(1, n // DEEP_BATCH)
        steps = DEEP_EPOCHS * nb
        shapes = [(x.shape[1], x.shape[2]) for x in Xs]
        self.nets_ = []
        for e in range(DEEP_ENSEMBLE):
            torch.manual_seed(self.seed + 1000 * e)
            net = _HeadNet(shapes, DEEP_HIDDEN, n_spk, self.variant_).to(dev)
            wid = {id(p) for p in net.w}
            groups_ = [{"params": [p for p in net.parameters() if id(p) not in wid], "lr": DEEP_LR,
                        "weight_decay": DEEP_WD}]
            lw = [p for p in net.w if p.requires_grad]
            if lw:      # layer weights: faster, no decay, otherwise they barely leave the uniform start
                groups_.append({"params": lw, "lr": DEEP_LR * DEEP_W_LR_MULT, "weight_decay": 0.0})
            opt = torch.optim.AdamW(groups_)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g_["lr"] for g_ in groups_], total_steps=steps)
            gen = torch.Generator(device="cpu").manual_seed(self.seed + e)
            step = 0
            net.train()
            for _ in range(DEEP_EPOCHS):
                perm = torch.randperm(n, generator=gen).to(dev)
                for b in range(nb):
                    ii = perm[b * DEEP_BATCH:(b + 1) * DEEP_BATCH]
                    lam = adv_lam * (2.0 / (1.0 + np.exp(-10.0 * step / steps)) - 1.0) if n_spk > 1 else 0.0
                    out, adv = net([x[ii] for x in Xs], lam)
                    if self.task == "reg":
                        loss = TF.smooth_l1_loss(out, t[ii])
                        if len(ii) > 8:                       # concordance term
                            vo, vt = out - out.mean(), t[ii] - t[ii].mean()
                            c = 2 * (vo * vt).mean() / (vo.pow(2).mean() + vt.pow(2).mean()
                                                        + (out.mean() - t[ii].mean()) ** 2 + 1e-8)
                            loss = loss + 0.5 * (1 - c)
                    else:
                        loss = TF.binary_cross_entropy_with_logits(out, t[ii])
                    if adv is not None:
                        loss = loss + TF.cross_entropy(adv, spk[ii])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()
                    step += 1
            self.nets_.append(net.eval())
        self.dev_ = dev
        return self

    def _raw(self, X):
        Xs = self._norm(_gather(X[:, 0], self.enc_))
        outs = []
        with torch.no_grad():
            for net in self.nets_:
                outs.append(torch.cat([net([x[i:i + 2048].to(self.dev_) for x in Xs])[0].cpu()
                                       for i in range(0, len(Xs[0]), 2048)]).numpy())
        return np.mean(outs, axis=0)

    def predict(self, X):
        r = self._raw(X)
        return r * self.ys_ + self.ym_ if self.task == "reg" else (r > 0).astype(int)

    def predict_proba(self, X):
        p = expit(self._raw(X))
        return np.column_stack([1 - p, p])


_LGB_COMMON = dict(subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                   random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)
_LGB_GRID = [{"num_leaves": [7], "min_child_samples": [60]},
             {"num_leaves": [15], "min_child_samples": [40]},
             {"num_leaves": [31], "min_child_samples": [30]}]


def fit_template(name, X, y, g, task):
    """Unfitted estimator with tuned hyper-parameters (grouped inner CV)."""
    scoring = "neg_mean_absolute_error" if task == "reg" else "roc_auc"
    if name.startswith("deep"):
        return DeepHead(task=task, name=name)
    if name == "ridge" and task == "reg":
        gs = GridSearchCV(Ridge(), {"alpha": [1, 10, 100, 1000, 5000]}, cv=GroupKFold(3),
                          scoring=scoring).fit(X, y, groups=g)
        return clone(gs.best_estimator_)
    if name == "svr" and task == "reg":
        gs = GridSearchCV(SVR(kernel="rbf", epsilon=0.3, gamma="scale"), {"C": [0.5, 2.0, 8.0]},
                          cv=GroupKFold(3), scoring=scoring).fit(X, y, groups=g)
        return clone(gs.best_estimator_)
    if name == "logreg" and task == "clf":
        gs = GridSearchCV(LogisticRegression(max_iter=3000), {"C": [0.003, 0.03, 0.3]},
                          cv=GroupKFold(3), scoring=scoring).fit(X, y, groups=g)
        return clone(gs.best_estimator_)
    if name == "lgb":
        Est = lgb.LGBMRegressor if task == "reg" else lgb.LGBMClassifier
        base = Est(n_estimators=350, learning_rate=0.035, num_leaves=15, min_child_samples=40, **_LGB_COMMON)
        if not TUNE_LGB:
            return base
        gs = GridSearchCV(base, _LGB_GRID, cv=GroupKFold(3), scoring=scoring).fit(X, y, groups=g)
        return clone(gs.best_estimator_)
    if name == "cat":
        if task == "reg":
            return CatBoostRegressor(iterations=400, learning_rate=0.04, depth=5, l2_leaf_reg=5.0,
                                     random_seed=RANDOM_STATE, verbose=0, thread_count=-1)
        return CatBoostClassifier(iterations=400, learning_rate=0.04, depth=5, l2_leaf_reg=5.0,
                                  random_seed=RANDOM_STATE, verbose=0, thread_count=-1)
    raise ValueError(f"{task}/{name}")


def _pred(model, X, task):
    return model.predict_proba(X)[:, 1] if task == "clf" else model.predict(X)


def _split_name(name):
    parts = name.split("@")
    return parts[0], (parts[1] if len(parts) > 1 else "all")


def _name_ok(name, views):
    base, view = _split_name(name)
    if view not in views or len(views[view]) == 0:
        return False
    if base.startswith("deep"):
        if not (USE_DEEP and view == "rowid" and N_DEEP_MODELS > 0):
            return False
        enc, _ = parse_deep(base)
        return len(enc) > 0 and max(enc) < N_DEEP_MODELS
    return True


class StackModel:
    """Base learners (full matrix and/or view-specific) -> TRUE out-of-fold predictions
    (inner GroupKFold) -> meta-learner. Names whose view is unavailable are dropped."""

    def __init__(self, names, task, views):
        self.task, self.views = task, views
        self.names = [n for n in expand_names(names) if _name_ok(n, views)]

    def fit(self, X, y, g):
        t = self.task
        templates = {}
        for n in self.names:
            base, view = _split_name(n)
            idx = self.views[view]
            tmpl = fit_template(base, X[:, idx], y, g, t)
            templates[n] = tmpl if view == "all" else ColSubset(tmpl, idx)
        if "all" in self.views:                      # plain learners must never see the rowid pointer
            ia = self.views["all"]
            templates = {n: (ColSubset(m, ia) if _split_name(n)[1] == "all" else m) for n, m in templates.items()}
        inner = GroupKFold(n_splits=min(N_INNER_FOLDS, len(np.unique(g))))
        oof = np.zeros((len(y), len(self.names)))
        for itr, iva in inner.split(X, y, g):
            for j, n in enumerate(self.names):
                oof[iva, j] = _pred(_fit(clone(templates[n]), X[itr], y[itr], g[itr]), X[iva], t)
        self.meta = (Ridge(alpha=1.0, positive=True) if t == "reg"
                     else LogisticRegression(C=1.0, max_iter=1000))
        self.meta.fit(self._meta_in(oof), y)
        if t == "reg":                               # variance matching, learned on training speakers only
            po = self.meta.predict(self._meta_in(oof))
            self.cal_ = (float(po.mean()), float(po.std() + 1e-9), float(np.mean(y)), float(np.std(y)))
        self.finals = {n: _fit(clone(templates[n]), X, y, g) for n in self.names}
        self.y_lo, self.y_hi = float(np.min(y)), float(np.max(y))
        return self

    def _meta_in(self, P):
        if self.task == "clf":                       # stack in logit space
            P = np.clip(P, 1e-4, 1 - 1e-4)
            return np.log(P / (1 - P))
        return P

    def predict(self, X, return_base=False, calibrated=False):
        P = np.column_stack([_pred(self.finals[n], X, self.task) for n in self.names])
        if self.task == "reg":
            raw = self.meta.predict(P)
            if calibrated:
                mp, sp, my, sy = self.cal_
                raw = my + (raw - mp) * sy / sp
            out = np.clip(raw, self.y_lo, self.y_hi)
        else:
            out = self.meta.predict_proba(self._meta_in(P))[:, 1]
        return (out, P) if return_base else out


def group_folds(groups, n_splits, seed):
    """Random, size-balanced participant partition (repeatable with `seed`)."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    n_splits = min(n_splits, len(uniq))
    order = np.random.default_rng(seed).permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind="stable")]
    load, assign = np.zeros(n_splits), {}
    for i in order:
        f = int(np.argmin(load))
        assign[uniq[i]] = f
        load[f] += counts[i]
    fold = np.array([assign[g] for g in groups])
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(n_splits)]


def run_cv(X, y, ybin, groups, tasks, reg_names=None, clf_names=None, pain_names=None,
           alt_X=None, aug_X=None, aug_names=(), n_splits=None, seed=RANDOM_STATE, label="",
           train_mask=None, eval_mask=None):
    """Subject-independent CV with true out-of-fold stacking.
    tasks subset of {'reg','clf','pain','painz'}:
      reg   direct regression on all utterances   (+ 'reg_cal': CCC-calibrated version)
      clf   pain detection
      pain  intensity model trained on painful utterances only (raw rating target)
      painz same, but per-subject z-scored target mapped back with population statistics
    'hurdle' = p*mu_pain + (1-p)*mean_warm and 'hurdle_z' (with painz) are derived automatically.
    alt_X: alternative validation inputs (e.g. noisy). aug_X/aug_names: noisy copies of TRAINING rows.
    train_mask / eval_mask: restrict training / evaluated rows (e.g. cross-hand transfer); other rows stay NaN."""
    reg_names = reg_names or BASE_REG_LIGHT
    clf_names = clf_names or BASE_CLF_LIGHT
    pain_names = pain_names or BASE_PAIN_LIGHT
    n_splits = n_splits or N_OUTER_FOLDS
    alt_X, aug_X = alt_X or {}, aug_X or {}
    y = np.asarray(y, float)
    ybin = np.asarray(ybin).astype(int)
    groups = np.asarray(groups)
    n = len(y)
    y_lo, y_hi = y.min(), y.max()
    keys = ["clean"] + list(alt_X)
    out_tasks = list(tasks)
    if "reg" in tasks:
        out_tasks.append("reg_cal")
    if "clf" in tasks and "pain" in tasks:
        out_tasks.append("hurdle")
    if "clf" in tasks and "painz" in tasks:
        out_tasks.append("hurdle_z")
    preds = {k: {t: np.full(n, np.nan) for t in out_tasks} for k in keys}
    base = {}
    cols = list(X.columns)
    n_rid = sum(c.startswith("rowid__") for c in cols)
    n_enz = sum(c.startswith("enz__") for c in cols)
    folds = group_folds(groups, n_splits, seed)

    for fold, (tr, va) in enumerate(folds):
        if train_mask is not None:
            tr = tr[np.asarray(train_mask)[tr]]
        if eval_mask is not None:
            va = va[np.asarray(eval_mask)[va]]
        if len(va) == 0 or len(tr) == 0:
            continue
        print(f"  [{label}] fold {fold + 1}/{len(folds)}  (train={len(tr)}, val={len(va)})")
        parts = [X.iloc[tr]] + [aug_X[k][cols].iloc[tr] for k in aug_names]
        Xtr_df = pd.concat(parts, axis=0)
        reps = len(parts)
        ytr, btr, gtr = np.tile(y[tr], reps), np.tile(ybin[tr], reps), np.tile(groups[tr], reps)

        pre = build_preprocessor(cols)
        Xtr = np.asarray(pre.fit_transform(Xtr_df), dtype=np.float64)
        evals = {"clean": np.asarray(pre.transform(X.iloc[va]), dtype=np.float64)}
        for k, v in alt_X.items():
            evals[k] = np.asarray(pre.transform(v[cols].iloc[va]), dtype=np.float64)

        n_ssl = (pre.named_transformers_["ssl"].named_steps["pca"].n_components_
                 if "ssl" in pre.named_transformers_ else 0)
        # column order of the ColumnTransformer output: num | ssl (PCA) | enz | rowid
        n_feat = Xtr.shape[1] - n_rid - n_enz
        n_num = n_feat - n_ssl
        views = {"all": np.arange(n_feat)}
        if n_ssl > 0 and n_num > 0:
            views["classic"] = np.arange(n_num)
            views["ssl"] = np.arange(n_num, n_feat)
        if n_enz:
            views["enz"] = np.arange(n_feat, n_feat + n_enz)
        if n_rid:
            views["rowid"] = np.arange(n_feat + n_enz, Xtr.shape[1])

        m_reg = StackModel(reg_names, "reg", views).fit(Xtr, ytr, gtr) if "reg" in tasks else None
        m_clf = StackModel(clf_names, "clf", views).fit(Xtr, btr, gtr) if "clf" in tasks else None
        m_pain = m_painz = None
        mean_warm = float(ytr[btr == 0].mean()) if (btr == 0).any() else float(ytr.mean())
        msk = btr == 1
        if "pain" in tasks:
            m_pain = StackModel(pain_names, "reg", views).fit(Xtr[msk], ytr[msk], gtr[msk])
        if "painz" in tasks:
            dz = pd.DataFrame({"g": gtr[msk], "y": ytr[msk]})
            pop_mu, pop_sd = float(ytr[msk].mean()), float(ytr[msk].std() + 1e-9)
            mu_s = dz.groupby("g")["y"].transform("mean").values
            sd_s = dz.groupby("g")["y"].transform("std").fillna(0).values
            sd_s = np.where(sd_s < 0.5, pop_sd, sd_s)
            m_painz = StackModel(pain_names, "reg", views).fit(Xtr[msk], (ytr[msk] - mu_s) / sd_s, gtr[msk])

        for k, Xe in evals.items():
            if m_reg is not None:
                p, P = m_reg.predict(Xe, return_base=True)
                preds[k]["reg"][va] = p
                preds[k]["reg_cal"][va] = m_reg.predict(Xe, calibrated=True)
                if k == "clean":
                    for j, b in enumerate(m_reg.names):
                        base.setdefault(b, np.full(n, np.nan))[va] = np.clip(P[:, j], y_lo, y_hi)
            pc = m_clf.predict(Xe) if m_clf is not None else None
            if pc is not None:
                preds[k]["clf"][va] = pc
            if m_pain is not None:
                mu = np.clip(m_pain.predict(Xe), y_lo, y_hi)
                preds[k]["pain"][va] = mu
                if "hurdle" in out_tasks:
                    preds[k]["hurdle"][va] = np.clip(pc * mu + (1 - pc) * mean_warm, y_lo, y_hi)
            if m_painz is not None:
                muz = np.clip(pop_mu + pop_sd * m_painz.predict(Xe), y_lo, y_hi)
                preds[k]["painz"][va] = muz
                if "hurdle_z" in out_tasks:
                    preds[k]["hurdle_z"][va] = np.clip(pc * muz + (1 - pc) * mean_warm, y_lo, y_hi)
    return {"preds": preds, "base": base}


def baseline_cv(y, groups, cond, n_splits=None, seed=RANDOM_STATE):
    y, groups, cond = np.asarray(y, float), np.asarray(groups), np.asarray(cond)
    p_mean, p_cond = np.zeros(len(y)), np.zeros(len(y))
    for tr, va in group_folds(groups, n_splits or N_OUTER_FOLDS, seed):
        p_mean[va] = y[tr].mean()
        s = pd.Series(y[tr]).groupby(cond[tr]).mean()
        p_cond[va] = pd.Series(cond[va]).map(s).fillna(y[tr].mean()).values
    return p_mean, p_cond


def single_feature_cv(v, ybin, groups, kind, seed=RANDOM_STATE):
    """Out-of-fold pain probability from ONE nuisance variable (confound-only baseline)."""
    ybin, groups = np.asarray(ybin).astype(int), np.asarray(groups)
    p = np.full(len(ybin), np.nan)
    for tr, va in group_folds(groups, N_OUTER_FOLDS, seed):
        if kind == "cat":
            s = pd.DataFrame({"c": np.asarray(v)[tr], "y": ybin[tr]}).groupby("c")["y"].agg(["sum", "count"])
            prior = ybin[tr].mean()
            enc = (s["sum"] + 5 * prior) / (s["count"] + 5)
            p[va] = pd.Series(np.asarray(v)[va]).map(enc).fillna(prior).values
        else:
            x = np.asarray(v, float)
            med = np.nanmedian(x[tr])
            xt, xv = np.nan_to_num(x[tr], nan=med), np.nan_to_num(x[va], nan=med)
            mu, sd = xt.mean(), xt.std() + 1e-9
            xt, xv = (xt - mu) / sd, (xv - mu) / sd
            m = LogisticRegression(max_iter=1000).fit(np.column_stack([xt, xt ** 2]), ybin[tr])
            p[va] = m.predict_proba(np.column_stack([xv, xv ** 2]))[:, 1]
    return p


# =============================================================================
# METRICS
# =============================================================================
def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return 2 * np.mean((y - my) * (p - mp)) / (y.var() + p.var() + (my - mp) ** 2 + 1e-12)


def _ci_str(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def cluster_ci(g, stat_fns, n_boot=None, seed=RANDOM_STATE):
    """Participant-level (cluster) bootstrap 95% CIs."""
    n_boot = n_boot or N_BOOT
    rng = np.random.default_rng(seed)
    g = np.asarray(g)
    idx = {k: np.where(g == k)[0] for k in np.unique(g)}
    ks = list(idx)
    store = {k: [] for k in stat_fns}
    for _ in range(n_boot):
        ii = np.concatenate([idx[k] for k in rng.choice(ks, size=len(ks), replace=True)])
        for name, fn in stat_fns.items():
            try:
                store[name].append(fn(ii))
            except Exception:
                store[name].append(np.nan)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in store.items()}


def point_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    out = {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
           "MedAE": float(np.median(np.abs(e))),
           "R2": float(1 - np.sum(e ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)),
           "CCC": float(ccc(y, p))}
    if p.std() > 1e-9 and y.std() > 1e-9:
        out["Pearson"] = float(pearsonr(y, p)[0])
        out["Spearman"] = float(spearmanr(y, p)[0])
    else:
        out["Pearson"] = out["Spearman"] = np.nan
    yi = np.rint(y).astype(int)
    pi = np.rint(np.clip(p, y.min(), y.max())).astype(int)
    out["QWK"] = float(cohen_kappa_score(yi, pi, weights="quadratic")) if len(np.unique(yi)) > 1 else np.nan
    out["Within1"] = float(np.mean(np.abs(yi - pi) <= 1))
    return out


def subject_metrics(y, p, g, min_n=5):
    df = pd.DataFrame({"y": y, "p": p, "g": g})
    maes, rs = {}, []
    for pid, d in df.groupby("g"):
        maes[pid] = float(np.mean(np.abs(d["y"] - d["p"])))
        if len(d) >= min_n and d["y"].std() > 0 and d["p"].std() > 1e-9:
            rs.append(pearsonr(d["y"], d["p"])[0])
    return {"subj_MAE_mean": float(np.mean(list(maes.values()))), "subj_MAE_sd": float(np.std(list(maes.values()))),
            "subj_r_mean": float(np.mean(rs)) if rs else np.nan,
            "subj_r_sd": float(np.std(rs)) if rs else np.nan}, maes


def within_cond_r(y, p, cond):
    d = pd.DataFrame({"y": y, "p": p, "c": cond})
    yr = d["y"] - d.groupby("c")["y"].transform("mean")
    pr = d["p"] - d.groupby("c")["p"].transform("mean")
    return float(np.corrcoef(yr, pr)[0, 1]) if pr.std() > 1e-9 else np.nan


def subj_spearman(y, p, g, min_n=8):
    """Mean per-subject Spearman (removes rater scale bias); use on painful trials."""
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float), "g": np.asarray(g)})
    rs = [spearmanr(x["y"], x["p"])[0] for _, x in d.groupby("g")
          if len(x) >= min_n and x["y"].nunique() > 1 and x["p"].std() > 1e-9]
    return (float(np.mean(rs)), float(np.std(rs)), len(rs)) if rs else (np.nan, np.nan, 0)


def summarize(name, y, p, g, cond=None):
    y, p, g = np.asarray(y, float), np.asarray(p, float), np.asarray(g)
    pm = point_metrics(y, p)
    sm, maes = subject_metrics(y, p, g)
    ci = cluster_ci(g, {"CCC": lambda ii: ccc(y[ii], p[ii]),
                        "MAE": lambda ii: np.mean(np.abs(y[ii] - p[ii])),
                        "RMSE": lambda ii: np.sqrt(np.mean((y[ii] - p[ii]) ** 2)),
                        "Pearson": lambda ii: np.corrcoef(y[ii], p[ii])[0, 1]})
    row = {"Experiment": name, **pm, **sm, "CCC_CI": _ci_str(ci["CCC"]), "MAE_CI": _ci_str(ci["MAE"]),
           "RMSE_CI": _ci_str(ci["RMSE"]), "Pearson_CI": _ci_str(ci["Pearson"]),
           "_CCC_lo": ci["CCC"][0], "_CCC_hi": ci["CCC"][1]}
    if cond is not None:
        row["withinCond_r"] = within_cond_r(y, p, cond)
    return row, maes


def ece_score(yb, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(np.mean(idx == b) * abs(yb[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if np.any(idx == b)))


def clf_metrics(yb, p, thr=0.5):
    yb, p = np.asarray(yb).astype(int), np.asarray(p, float)
    pred = (p >= thr).astype(int)
    sens = float(np.mean(pred[yb == 1])) if (yb == 1).any() else np.nan
    spec = float(np.mean(1 - pred[yb == 0])) if (yb == 0).any() else np.nan
    s90 = float(np.mean(p[yb == 1] > np.quantile(p[yb == 0], 0.90))) if (yb == 0).any() and (yb == 1).any() else np.nan
    return {"AUC": float(roc_auc_score(yb, p)), "AP": float(average_precision_score(yb, p)),
            "BalAcc": float((sens + spec) / 2), "Acc": float(accuracy_score(yb, pred)),
            "F1_pain": float(f1_score(yb, pred, zero_division=0)),
            "MacroF1": float(f1_score(yb, pred, average="macro", zero_division=0)),
            "MCC": float(matthews_corrcoef(yb, pred)), "Sens": sens, "Spec": spec, "Sens@Spec90": s90,
            "Brier": float(brier_score_loss(yb, p)), "ECE": ece_score(yb, p)}


def subject_aucs(yb, p, g):
    return {k: float(roc_auc_score(yb[g == k], p[g == k])) for k in np.unique(g) if len(np.unique(yb[g == k])) == 2}


def summarize_clf(name, yb, p, g):
    yb, p, g = np.asarray(yb).astype(int), np.asarray(p, float), np.asarray(g)
    m = clf_metrics(yb, p)
    aucs = subject_aucs(yb, p, g)
    a = np.array(list(aucs.values()))
    ci = cluster_ci(g, {"AUC": lambda ii: roc_auc_score(yb[ii], p[ii]),
                        "BalAcc": lambda ii: clf_metrics(yb[ii], p[ii])["BalAcc"]})
    try:
        p_sub = float(wilcoxon(a - 0.5, alternative="greater")[1])
    except Exception:
        p_sub = np.nan
    row = {"Experiment": name, **m, "AUC_CI": _ci_str(ci["AUC"]), "BalAcc_CI": _ci_str(ci["BalAcc"]),
           "subj_AUC_mean": float(a.mean()), "subj_AUC_sd": float(a.std()), "subj_AUC_min": float(a.min()),
           "frac_subj_AUC_gt_0.5": float(np.mean(a > 0.5)), "Wilcoxon_p_subjAUC_gt_0.5": p_sub,
           "n": int(len(yb)), "_AUC_lo": ci["AUC"][0], "_AUC_hi": ci["AUC"][1]}
    return row, aucs


def paired_auc_boot(yb, p1, p2, g, n_boot=None, seed=RANDOM_STATE):
    """Participant-bootstrap of AUC(p1) - AUC(p2) on the SAME rows. Returns diff, CI, two-sided p."""
    yb, p1, p2, g = np.asarray(yb).astype(int), np.asarray(p1, float), np.asarray(p2, float), np.asarray(g)
    d0 = roc_auc_score(yb, p1) - roc_auc_score(yb, p2)
    rng = np.random.default_rng(seed)
    idx = {k: np.where(g == k)[0] for k in np.unique(g)}
    ks = list(idx)
    ds = []
    for _ in range(n_boot or N_BOOT):
        ii = np.concatenate([idx[k] for k in rng.choice(ks, size=len(ks), replace=True)])
        if len(np.unique(yb[ii])) == 2:
            ds.append(roc_auc_score(yb[ii], p1[ii]) - roc_auc_score(yb[ii], p2[ii]))
    ds = np.array(ds)
    p = float(min(1.0, 2 * min(np.mean(ds <= 0), np.mean(ds >= 0))))
    return float(d0), (float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))), p


def acc_vs_literature(yb, p, g, lit=None, n_boot=None, seed=RANDOM_STATE):
    lit = LIT_ACC if lit is None else lit
    yb, p, g = np.asarray(yb).astype(int), np.asarray(p, float), np.asarray(g)
    pred = (p >= 0.5).astype(int)
    rng = np.random.default_rng(seed)
    idx = {k: np.where(g == k)[0] for k in np.unique(g)}
    ks = list(idx)
    acc, mf1 = [], []
    for _ in range(n_boot or N_BOOT):
        ii = np.concatenate([idx[k] for k in rng.choice(ks, size=len(ks), replace=True)])
        acc.append(accuracy_score(yb[ii], pred[ii]))
        mf1.append(f1_score(yb[ii], pred[ii], average="macro"))
    return {"Acc": float(accuracy_score(yb, pred)), "Acc_CI": _ci_str(np.percentile(acc, [2.5, 97.5])),
            "MacroF1": float(f1_score(yb, pred, average="macro")), "MacroF1_CI": _ci_str(np.percentile(mf1, [2.5, 97.5])),
            "published_acc": lit, "P(boot Acc >= published)": float(np.mean(np.array(acc) >= lit))}


def three_class_metrics(y, p):
    """Mild / moderate / severe from the continuous prediction (comparable with classification papers)."""
    yc, pc = np.digitize(y, THREE_CLASS_EDGES), np.digitize(p, THREE_CLASS_EDGES)
    return {"Acc3": float(accuracy_score(yc, pc)), "MacroF1_3": float(f1_score(yc, pc, average="macro", zero_division=0)),
            "BalAcc3": float(balanced_accuracy_score(yc, pc))}


def fewshot_personalisation(y, p, g, ks=None, draws=None, seed=RANDOM_STATE, min_query=5):
    """Painful utterances only. k labelled 'support' utterances per speaker:
         model            the subject-independent prediction as is
         kshot_mean       the speaker's mean support rating (no acoustics at all)  <- the baseline to beat
         model+offset     prediction shifted by the speaker's mean support residual
    Scored on the remaining 'query' utterances, averaged over random draws."""
    ks, draws = ks or FEWSHOT_KS, draws or FEWSHOT_DRAWS
    y, p, g = np.asarray(y, float), np.asarray(p, float), np.asarray(g)
    rng = np.random.default_rng(seed)
    idx = {k: np.where(g == k)[0] for k in np.unique(g)}
    rows = []
    for k in ks:
        acc = []
        for _ in range(draws):
            Y, M, B, C = [], [], [], []
            for ii in idx.values():
                if len(ii) < k + min_query:
                    continue
                s = rng.choice(ii, size=k, replace=False)
                q = np.setdiff1d(ii, s)
                Y.append(y[q])
                M.append(p[q])
                B.append(np.full(len(q), y[s].mean()))
                C.append(p[q] + (y[s] - p[s]).mean())
            if not Y:
                continue
            Y, M, B, C = (np.concatenate(v) for v in (Y, M, B, C))
            C = np.clip(C, y.min(), y.max())
            acc.append({"n_query": len(Y),
                        "MAE_model": np.mean(np.abs(Y - M)), "CCC_model": ccc(Y, M),
                        "MAE_kshot_mean": np.mean(np.abs(Y - B)), "CCC_kshot_mean": ccc(Y, B),
                        "MAE_model+offset": np.mean(np.abs(Y - C)), "CCC_model+offset": ccc(Y, C)})
        if acc:
            rows.append({"k": k, **pd.DataFrame(acc).mean().to_dict()})
    return pd.DataFrame(rows)


def subgroup_table(levels, y, yb, g, p_reg, p_clf, col):
    rows = []
    levels = np.asarray(levels).astype(str)
    for lv in sorted(np.unique(levels)):
        ii = np.where(levels == lv)[0]
        if len(ii) < 30 or len(np.unique(yb[ii])) < 2:
            continue
        ci = cluster_ci(g[ii], {"AUC": lambda jj: roc_auc_score(yb[ii][jj], p_clf[ii][jj])}, n_boot=min(N_BOOT, 500))
        rows.append({"variable": col, "level": lv, "n": len(ii), "n_participants": len(np.unique(g[ii])),
                     "AUC": roc_auc_score(yb[ii], p_clf[ii]), "AUC_CI": _ci_str(ci["AUC"]),
                     "BalAcc": clf_metrics(yb[ii], p_clf[ii])["BalAcc"],
                     "MAE": np.mean(np.abs(y[ii] - p_reg[ii])), "CCC": ccc(y[ii], p_reg[ii])})
    return rows


def within_condition_tables(name, y, p, cond, g):
    y, p, cond, g = np.asarray(y, float), np.asarray(p, float), np.asarray(cond), np.asarray(g)
    rows = []
    for c in np.unique(cond):
        ii = np.where(cond == c)[0]
        r = pearsonr(y[ii], p[ii])[0] if y[ii].std() > 0 and p[ii].std() > 1e-9 else np.nan
        rows.append({"Model": name, "COND": c, "n": len(ii), "y_mean": y[ii].mean(), "pred_mean": p[ii].mean(),
                     "r_within": r, "MAE": np.mean(np.abs(y[ii] - p[ii]))})
    ci = cluster_ci(g, {"r": lambda ii: within_cond_r(y[ii], p[ii], cond[ii])})
    d = pd.DataFrame({"y": y, "p": p, "c": cond, "g": g})
    d["yr"] = d["y"] - d.groupby("c")["y"].transform("mean")
    d["pr"] = d["p"] - d.groupby("c")["p"].transform("mean")
    subj = [np.corrcoef(x["yr"], x["pr"])[0, 1] for _, x in d.groupby("g")
            if len(x) >= 5 and x["yr"].std() > 0 and x["pr"].std() > 1e-9]
    summ = {"Model": name, "withinCond_r": within_cond_r(y, p, cond), "withinCond_r_CI": _ci_str(ci["r"]),
            "subj_withinCond_r_mean": float(np.mean(subj)), "subj_withinCond_r_sd": float(np.std(subj)),
            "frac_subj_r_gt_0": float(np.mean(np.array(subj) > 0))}
    return pd.DataFrame(rows), summ


def wilcoxon_vs(ref, other):
    ks = sorted(set(ref) & set(other))
    a, b = np.array([ref[k] for k in ks]), np.array([other[k] for k in ks])
    if len(ks) < 6 or np.allclose(a, b):
        return np.nan
    try:
        return float(wilcoxon(a, b)[1])
    except Exception:
        return np.nan


# =============================================================================
# PLOTS
# =============================================================================
def plot_dashboard(y, p, path, title_tag=""):
    sns.set_theme(style="whitegrid")
    y, p = np.asarray(y, float), np.asarray(p, float)
    res = y - p
    m = point_metrics(y, p)
    fig, ax = plt.subplots(3, 2, figsize=(14, 15))
    rng = np.random.default_rng(0)
    ax[0, 0].scatter(y + rng.uniform(-0.15, 0.15, len(y)), p, s=8, alpha=0.2, color="teal")
    lims = np.array([y.min(), y.max()])
    ax[0, 0].plot(lims, lims, "k--", lw=2, label="Ideal")
    sl, ic = np.polyfit(y, p, 1)
    ax[0, 0].plot(lims, sl * lims + ic, color="darkred", lw=2, label=f"Linear fit (slope={sl:.2f})")
    mp = pd.Series(p).groupby(np.rint(y)).mean()
    ax[0, 0].plot(mp.index, mp.values, "o-", color="orange", label="Mean prediction per level")
    ax[0, 0].set(title=f"A: Actual vs. predicted pain {title_tag}", xlabel="Actual pain rating",
                 ylabel="Predicted pain rating")
    ax[0, 0].legend()
    ax[0, 1].scatter(p, res, s=8, alpha=0.25, color="purple")
    ax[0, 1].axhline(0, color="red", ls="--")
    ax[0, 1].set(title="B: Residual vs. predicted", xlabel="Predicted", ylabel="Actual - predicted")
    sns.histplot(res, kde=True, ax=ax[1, 0], color="darkgreen", bins=35)
    ax[1, 0].axvline(0, color="red", ls="--")
    ax[1, 0].set(title="C: Residual distribution", xlabel="Residual")
    d1 = {"RMSE": m["RMSE"], "MAE": m["MAE"], "MedAE": m["MedAE"], "R²": m["R2"]}
    b1 = ax[1, 1].bar(d1.keys(), d1.values(), color=["#2b5c8f", "#3690c0", "#67a9cf", "#02818a"])
    ax[1, 1].set_title("D: Error and variance measures")
    ax[1, 1].bar_label(b1, fmt="%.3f", fontweight="bold")
    d2 = {"Lin CCC": m["CCC"], "Pearson r": m["Pearson"], "Spearman ρ": m["Spearman"], "QWK": m["QWK"],
          "Within ±1": m["Within1"]}
    b2 = ax[2, 0].bar(d2.keys(), d2.values(), color=["#d95f02", "#7570b3", "#e7298a", "#66a61e", "#1b9e77"])
    ax[2, 0].set_title("E: Agreement and correlation")
    ax[2, 0].bar_label(b2, fmt="%.3f", fontweight="bold")
    de = pd.DataFrame({"Actual": np.rint(y).astype(int), "AbsErr": np.abs(res)})
    sns.boxplot(data=de, x="Actual", y="AbsErr", hue="Actual", palette="crest", legend=False, ax=ax[2, 1])
    ax[2, 1].set(title="F: Absolute error per pain level", xlabel="Actual pain rating",
                 ylabel="|Actual - predicted|")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_detection(yb, p, g, y, mu, mask, path):
    sns.set_theme(style="whitegrid")
    yb, p, g = np.asarray(yb).astype(int), np.asarray(p, float), np.asarray(g)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    fpr, tpr, _ = roc_curve(yb, p)
    ax[0].plot(fpr, tpr, color="#d95f02", lw=2, label=f"AUC = {roc_auc_score(yb, p):.3f}")
    ax[0].plot([0, 1], [0, 1], "k--")
    ax[0].set(title="A: Pain detection ROC (subject-independent)", xlabel="False-positive rate",
              ylabel="True-positive rate")
    ax[0].legend(loc="lower right")
    aucs = [roc_auc_score(yb[g == k], p[g == k]) for k in np.unique(g) if len(np.unique(yb[g == k])) == 2]
    ax[1].hist(aucs, bins=15, color="#3690c0", edgecolor="white")
    ax[1].axvline(0.5, color="red", ls="--")
    ax[1].set(title="B: Per-participant AUC", xlabel="AUC", ylabel="Participants")
    yy, mm = np.asarray(y)[mask], np.asarray(mu)[mask]
    rng = np.random.default_rng(0)
    ax[2].scatter(yy + rng.uniform(-0.15, 0.15, len(yy)), mm, s=8, alpha=0.2, color="teal")
    mp = pd.Series(mm).groupby(np.rint(yy)).mean()
    ax[2].plot(mp.index, mp.values, "o-", color="orange", label="Mean prediction per level")
    r = pearsonr(yy, mm)[0] if mm.std() > 1e-9 else np.nan
    ax[2].set(title=f"C: Intensity within painful trials (r = {r:.2f})", xlabel="Actual rating",
              ylabel="Predicted rating (pain-only model)")
    ax[2].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_experiments(table, path):
    t = table.copy().iloc[::-1]
    err = np.clip(np.vstack([t["CCC"] - t["_CCC_lo"], t["_CCC_hi"] - t["CCC"]]), 0, None)
    plt.figure(figsize=(10, 0.42 * len(t) + 2))
    plt.barh(t["Experiment"], t["CCC"], xerr=err, color="#3690c0", capsize=3)
    plt.xlabel("Lin CCC (participant-bootstrap 95% CI)")
    plt.title("Subject-independent intensity estimation by experiment")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_robustness(rob, path):
    names = list(rob.index)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for col, lab in (("CCC_twostage", "two-stage"), ("CCC_direct", "direct")):
        if col in rob:
            ax[0].plot(names, rob[col], "o-", label=lab)
    if "CCC_twostage_aug" in rob:
        ax[0].plot(names, rob["CCC_twostage_aug"], "s--", label="two-stage, noise-augmented training")
    ax[0].set(title="Intensity CCC vs. test-time noise", ylabel="Lin CCC")
    ax[0].legend()
    ax[1].plot(names, rob["MAE_twostage"], "o-", color="#2b5c8f")
    if "MAE_twostage_aug" in rob:
        ax[1].plot(names, rob["MAE_twostage_aug"], "s--", color="#d95f02")
    ax[1].set(title="MAE vs. test-time noise", ylabel="MAE")
    ax[2].plot(names, rob["AUC"], "o-", color="#d95f02", label="clean-trained")
    if "AUC_aug" in rob:
        ax[2].plot(names, rob["AUC_aug"], "s--", color="#2b5c8f", label="noise-augmented")
        ax[2].legend()
    ax[2].set(title="Pain-detection AUC vs. test-time noise", ylabel="AUC")
    for a in ax:
        a.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


# =============================================================================
# INTERPRETABILITY (acoustic features only; SHAP straight from LightGBM)
# =============================================================================
def _importance_outputs(Xi, sv, tag):
    imp = np.abs(sv).mean(0)
    try:
        if not SHAP_OK:
            raise RuntimeError("shap unavailable")
        plt.figure(figsize=(10, 7))
        shap.summary_plot(sv, Xi, max_display=20, show=False)
        plt.title(f"SHAP: {tag} (speaker-normalised acoustic features)")
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"shap_{tag}.png", dpi=300)
        plt.close()
    except Exception:
        plt.close("all")
        top = pd.Series(imp, index=Xi.columns).sort_values().tail(20)
        plt.figure(figsize=(8, 7))
        top.plot.barh(color="#02818a")
        plt.xlabel("mean |SHAP value|")
        plt.title(f"Top acoustic features: {tag}")
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"shap_{tag}.png", dpi=300)
        plt.close()
    fi = pd.DataFrame({"feature": Xi.columns, "importance": imp})
    fi["group"] = fi["feature"].map(feature_group)
    fi.sort_values("importance", ascending=False).to_csv(OUT_DIR / f"feature_importance_{tag}.csv", index=False)
    gi = fi.groupby("group")["importance"].sum().sort_values()
    plt.figure(figsize=(7, 4))
    (gi / gi.sum()).plot.barh(color="#02818a")
    plt.xlabel("Share of total importance")
    plt.title(f"Acoustic feature-group importance: {tag}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"group_importance_{tag}.png", dpi=300)
    plt.close()



def plot_enrolment(pt, path):
    """Detection AUC and intensity CCC as a function of the number of no-pain enrolment utterances."""
    e = pt[pt["protocol"] == "enroll"].groupby("k")[["AUC", "CCC"]].agg(["mean", "std"]).fillna(0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, met in zip(ax, ("AUC", "CCC")):
        if len(e):
            a.errorbar(e.index, e[(met, "mean")], yerr=e[(met, "std")], fmt="o-", color="#2b5c8f", capsize=3,
                       label="enrolment (k no-pain utterances)")
        for proto, col, lab in (("none", "#d95f02", "no speaker info"),
                                ("transductive", "#1b9e77", "transductive (upper bound)")):
            v = pt[(pt["protocol"] == proto) & (pt["mode"].isin(["", TRANSDUCTIVE_MODE]))][met]
            if len(v):
                a.axhline(float(v.iloc[0]), color=col, ls="--", label=lab)
        a.set(xlabel="k enrolment utterances per speaker", ylabel=met, title=f"{met} vs. enrolment size")
        a.set_xscale("log")
        if len(e):
            a.set_xticks(list(e.index))
            a.set_xticklabels([str(int(v)) for v in e.index])
            a.minorticks_off()
        a.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def interpretability(V, seed=RANDOM_STATE):
    """OUT-OF-FOLD SHAP: every utterance is explained by a model that never saw its speaker."""
    cols = [c for c in V["X"].columns if not c.startswith(("ssl_", "rowid__", "enz__"))]
    if not cols:
        return
    X, y, yb, g = V["X"][cols], V["y"], V["ybin"], V["groups"]
    common = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, **_LGB_COMMON)

    def oof(mask, target, Est, tag):
        Xs, ts, gs = X[mask].reset_index(drop=True), np.asarray(target)[mask], g[mask]
        sv = np.zeros(Xs.shape)
        Xi = np.zeros(Xs.shape)
        for tr, va in group_folds(gs, N_OUTER_FOLDS, seed):
            imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(Xs.iloc[tr])
            a, b = pd.DataFrame(imp.transform(Xs.iloc[tr]), columns=cols), pd.DataFrame(imp.transform(Xs.iloc[va]), columns=cols)
            sv[va] = Est(**common).fit(a, ts[tr]).predict(b, pred_contrib=True)[:, :-1]
            Xi[va] = b.values
        _importance_outputs(pd.DataFrame(Xi, columns=cols), sv, tag)

    oof(np.ones(len(y), bool), yb, lgb.LGBMClassifier, "detection")
    oof(yb == 1, y, lgb.LGBMRegressor, "intensity_within_pain")


# =============================================================================
# HELPERS
# =============================================================================
def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def reg_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "MAE": float(np.mean(np.abs(y - p))), "CCC": float(ccc(y, p))}


def auc_ci(yb, p, g):
    yb, p, g = np.asarray(yb).astype(int), np.asarray(p, float), np.asarray(g)
    ci = cluster_ci(g, {"AUC": lambda ii: roc_auc_score(yb[ii], p[ii])}, n_boot=N_BOOT)
    return float(roc_auc_score(yb, p)), _ci_str(ci["AUC"])


def warm_mean_lpo(fp):
    """Population no-pain rating, leave-participant-out (no participant sees its own labels)."""
    w = fp[fp.y_pain == 0]
    tot, cnt = w.y_true.sum(), len(w)
    s = w.groupby("PID").y_true.agg(["sum", "count"])
    out = {pid: (tot - s.loc[pid, "sum"]) / (cnt - s.loc[pid, "count"]) if pid in s.index else tot / cnt
           for pid in fp.PID.unique()}
    return fp.PID.map(out).values


def hurdle(p, mu, mw, lo=1.0, hi=10.0):
    return np.clip(p * mu + (1 - p) * mw, lo, hi)


# =============================================================================
# v7 ADD-ONS: prediction frame
# =============================================================================
def prediction_frame(df_h, ybin, P):
    """Headline predictions + utterance order, aligned row by row with the headline view."""
    return pd.DataFrame({"PID": df_h["PID"].astype(str).values, "COND": df_h["COND"].astype(str).str.strip().values,
                         "UTTNUM": pd.to_numeric(df_h["UTTNUM"], errors="coerce").values,
                         "y_true": df_h["REVISED PAIN"].values.astype(float), "y_pain": np.asarray(ybin).astype(int),
                         "p_pain": P["clf"], "mu_pain": P["pain"]})


def load_previous_predictions(df, D):
    """ADDONS_ONLY mode: re-use final_predictions.csv of an earlier full run (same settings)."""
    Vk = make_view(D, HEADLINE_PROTOCOL, [], k=ENROLL_K, seed=RANDOM_STATE, X=build_meta_matrix(df))
    fp = pd.read_csv(ADDONS_FROM / "final_predictions.csv")
    meta = df.iloc[np.where(Vk["keep"])[0]].reset_index(drop=True)
    ok = (len(fp) == len(meta) and (fp.PID.astype(str).values == meta.PID.astype(str).values).all()
          and (fp.COND.astype(str).values == meta.COND.astype(str).str.strip().values).all())
    if not ok:
        raise RuntimeError(f"{ADDONS_FROM / 'final_predictions.csv'} does not match the current metadata / enrolment "
                           "rows. Use the same ENROLL_K and RANDOM_STATE as the run that produced it.")
    fp["UTTNUM"] = pd.to_numeric(meta["UTTNUM"], errors="coerce").values
    fp["PID"] = fp.PID.astype(str)
    print(f"[add-ons] aligned {len(fp)} headline predictions from {ADDONS_FROM}")
    return fp


# =============================================================================
# A. PERSONALISED CALIBRATION
# =============================================================================
def personalise(fp, p, ks=PERS_KS, draws=PERS_DRAWS, seed=RANDOM_STATE):
    """k labelled self-ratings per state per patient -> patient's own mean pain / no-pain rating.
    prediction = p * own_pain_mean + (1 - p) * own_nopain_mean. Scored on the remaining utterances."""
    rng = np.random.default_rng(seed)
    y, yb, g = fp.y_true.values, fp.y_pain.values, fp.PID.values
    idx = {k: np.where(g == k)[0] for k in np.unique(g)}
    rows = []
    for k in ks:
        acc = []
        for _ in range(draws):
            Y, P, G = [], [], []
            for pid, ii in idx.items():
                pi, wi = ii[yb[ii] == 1], ii[yb[ii] == 0]
                if len(pi) < k + 5 or len(wi) < k + 5:
                    continue
                sp, sw = rng.choice(pi, k, replace=False), rng.choice(wi, k, replace=False)
                q = np.setdiff1d(ii, np.r_[sp, sw])
                Y.append(y[q])
                P.append(hurdle(p[q], y[sp].mean(), y[sw].mean()))
                G.append(g[q])
            Y, P = np.concatenate(Y), np.concatenate(P)
            acc.append(reg_metrics(Y, P))
        a = pd.DataFrame(acc)
        rows.append({"k_per_state": k, **{f"{c}_mean": a[c].mean() for c in a}, **{f"{c}_sd": a[c].std() for c in a}})
    return pd.DataFrame(rows)


# =============================================================================
# B. MONITORING WINDOWS (causal, within one recording)
# =============================================================================
def window_probs(fp, w):
    lg = logit(fp.p_pain.values)
    out = np.empty(len(fp))
    for _, g in fp.groupby(["PID", "COND"], sort=False):
        order = g.sort_values("UTTNUM", kind="stable").index.values
        out[order] = pd.Series(lg[order]).rolling(w, min_periods=1).mean().values
    return expit(out)


def run_windows(fp):
    mw = warm_mean_lpo(fp)
    rows, curves = [], {}
    for w in WINDOWS:
        p = window_probs(fp, w)
        auc, ci = auc_ci(fp.y_pain, p, fp.PID)
        c = clf_metrics(fp.y_pain.values, p)
        two = hurdle(p, fp.mu_pain.values, mw)
        rm = reg_metrics(fp.y_true, two)
        row = {"window_utterances": w, "AUC": auc, "AUC_CI": ci, "BalAcc": c["BalAcc"], "MCC": c["MCC"],
               "two_stage_RMSE": rm["RMSE"], "two_stage_MAE": rm["MAE"], "two_stage_CCC": rm["CCC"]}
        pers = personalise(fp, p, ks=(COMBINED_K,), draws=max(10, PERS_DRAWS // 2))
        row.update({f"personalised_k{COMBINED_K}_RMSE": pers.RMSE_mean.iloc[0],
                    f"personalised_k{COMBINED_K}_MAE": pers.MAE_mean.iloc[0],
                    f"personalised_k{COMBINED_K}_CCC": pers.CCC_mean.iloc[0]})
        rows.append(row)
        curves[w] = row
        print(f"==> window w={w}: AUC={auc:.3f} {ci}  BalAcc={c['BalAcc']:.3f}  two-stage RMSE={rm['RMSE']:.3f} "
              f"CCC={rm['CCC']:.3f} | +personalised(k={COMBINED_K}) RMSE={row[f'personalised_k{COMBINED_K}_RMSE']:.3f} "
              f"CCC={row[f'personalised_k{COMBINED_K}_CCC']:.3f}")
    t = pd.DataFrame(rows)
    t.to_csv(ADDON_OUT / "results_windows.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(t.window_utterances, t.AUC, "o-", color="#2b5c8f")
    ax[0].set(xlabel="causal window (utterances, same recording)", ylabel="AUC", title="Detection vs window")
    ax[1].plot(t.window_utterances, t.two_stage_RMSE, "o-", label="population model")
    ax[1].plot(t.window_utterances, t[f"personalised_k{COMBINED_K}_RMSE"], "s--", label=f"+ {COMBINED_K} self-ratings/state")
    ax[1].set(xlabel="causal window (utterances, same recording)", ylabel="RMSE", title="Intensity error vs window")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(ADDON_OUT / "windows.png", dpi=300)
    plt.close()
    return t


# =============================================================================
# C. PAIN vs COLD
# =============================================================================
def pain_vs_cold(fp, D=None, df=None):
    rows = []
    yr = (fp.y_true.values >= RATING_THR).astype(int)
    auc, ci = auc_ci(yr, fp.p_pain, fp.PID)
    rows.append({"analysis": f"headline detector vs rating label (rating >= {RATING_THR}), all utterances",
                 "AUC": auc, "AUC_CI": ci, "n": len(fp)})
    cold = fp[fp.y_pain == 1].copy()
    m = cold.y_true >= RATING_THR
    if m.any() and (~m).any():
        auc, ci = auc_ci(m.astype(int), cold.p_pain, cold.PID)
        rows.append({"analysis": f"within COLD trials: rating >= {RATING_THR} vs < {RATING_THR} (pooled)",
                     "AUC": auc, "AUC_CI": ci, "n": len(cold)})
    # per participant: utterances above vs below the participant's own median cold rating
    sa, rs = [], []
    for pid, g in cold.groupby("PID"):
        med = g.y_true.median()
        lab = (g.y_true > med).astype(int)
        if lab.nunique() == 2:
            sa.append(roc_auc_score(lab, g.p_pain))
        if g.y_true.nunique() > 1 and g.p_pain.std() > 1e-9:
            rs.append(spearmanr(g.y_true, g.p_pain)[0])
    sa, rs = np.array(sa), np.array(rs)
    from scipy.stats import wilcoxon
    p_sa = float(wilcoxon(sa - 0.5)[1]) if len(sa) > 5 else np.nan
    rows.append({"analysis": "within COLD trials, per participant: above vs below own median rating (mean subject AUC)",
                 "AUC": float(sa.mean()), "AUC_CI": f"SD {sa.std():.3f}; Wilcoxon p vs 0.5 = {p_sa:.4f}",
                 "n": int(len(sa))})
    rows.append({"analysis": "within COLD trials, per participant: Spearman(rating, p_pain) (mean)",
                 "AUC": float(rs.mean()), "AUC_CI": f"SD {rs.std():.3f}; frac > 0 = {np.mean(rs > 0):.2f}",
                 "n": int(len(rs))})
    for r in rows:
        print(f"==> pain-vs-cold: {r['analysis']:95s} {r['AUC']:.3f}  {r['AUC_CI']}")

    if RETRAIN_RATING_LABEL and D is not None:
        avail = [b for b in ("hand", "egemaps", "ssl") if b in D["blocks"]]
        V = make_view(D, HEADLINE_PROTOCOL, avail, k=ENROLL_K, seed=RANDOM_STATE, deep=True, zview=ENROLL_ZVIEW)
        ylab = (V["y"] >= RATING_THR).astype(int)
        rr = run_cv(V["X"], V["y"], ylab, V["groups"], {"clf"}, clf_names=RETRAIN_CLF_NAMES or BASE_CLF_FULL,
                      label=f"retrain: rating >= {RATING_THR}")
        p2 = rr["preds"]["clean"]["clf"]
        free_store(V["sid"])
        auc, ci = auc_ci(ylab, p2, V["groups"])
        c = clf_metrics(ylab, p2)
        rows.append({"analysis": f"RETRAINED detector, rating label (>= {RATING_THR}), all utterances",
                     "AUC": auc, "AUC_CI": ci, "n": len(ylab), "BalAcc": c["BalAcc"], "MCC": c["MCC"]})
        cm = V["ybin"] == 1
        lab = ylab[cm]
        if 0 < lab.sum() < len(lab):
            auc, ci = auc_ci(lab, p2[cm], V["groups"][cm])
            rows.append({"analysis": f"RETRAINED detector, within COLD trials: rating >= {RATING_THR} vs lower",
                         "AUC": auc, "AUC_CI": ci, "n": int(cm.sum())})
        for r in rows[-2:]:
            print(f"==> pain-vs-cold: {r['analysis']:95s} {r['AUC']:.3f}  {r['AUC_CI']}")
    pd.DataFrame(rows).to_csv(ADDON_OUT / "results_pain_vs_cold.csv", index=False)
    return rows


# =============================================================================
# D. PUBLISHED BASELINE (GRU-Mixer-style log-Mel GRU) UNDER YOUR PROTOCOL
# =============================================================================
def logmel_features(df):
    import hashlib
    import librosa
    key = hashlib.md5(f"{GRU_SR}|{GRU_SEC}|{GRU_MELS}|{_files_key(df.file_path.tolist())}".encode()).hexdigest()[:10]
    path = CACHE_DIR / f"logmel_gru_{key}.npy"
    if path.exists():
        print(f"[cache] loading {path.name}")
        return np.load(path)
    n_len = int(GRU_SR * GRU_SEC)
    hop = GRU_SR // 100
    out = None
    t0 = time.time()
    for i, fpth in enumerate(df.file_path):
        y, _ = librosa.load(fpth, sr=GRU_SR, mono=True)
        y = np.pad(y[:n_len], (0, max(0, n_len - len(y))))
        S = librosa.feature.melspectrogram(y=y, sr=GRU_SR, n_fft=256, hop_length=hop, n_mels=GRU_MELS, fmax=GRU_SR // 2)
        S = np.log(S + 1e-6).astype(np.float16)
        if out is None:
            out = np.zeros((len(df),) + S.shape, np.float16)
        out[i] = S
        if (i + 1) % 1000 == 0:
            print(f"  log-mel {i + 1}/{len(df)}  ({time.time() - t0:.0f}s)")
    np.save(path, out)
    return out


def _gru_net():
    import torch
    import torch.nn as nn

    class GRUNet(nn.Module):
        def __init__(self, n_mels):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
            self.gru = nn.GRU(32 * (n_mels // 4), 64, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(256, 1)

        def forward(self, x):                       # x: [B, mels, T]
            h = self.conv(x[:, None])               # [B, 32, mels/4, T/4]
            h = h.permute(0, 3, 1, 2).flatten(2)    # [B, T/4, 32*mels/4]
            h, _ = self.gru(h)
            z = self.drop(torch.cat([h.mean(1), h.amax(1)], 1))
            return self.fc(z).squeeze(-1)

    return GRUNet


def train_gru(Xtr, ytr, Xte, seed):
    import torch
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu = Xtr.mean((0, 2), keepdims=True)
    sd = Xtr.std((0, 2), keepdims=True) + 1e-5
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    xe = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    torch.manual_seed(seed)
    net = _gru_net()(Xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=GRU_LR, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(seed)
    n = len(yt)
    for ep in range(GRU_EPOCHS):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for b in range(0, n, GRU_BATCH):
            ii = perm[b:b + GRU_BATCH]
            loss = F.binary_cross_entropy_with_logits(net(xt[ii].to(dev)), yt[ii].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(xe[i:i + 512].to(dev))).cpu() for i in range(0, len(xe), 512)]).numpy()


def enrol_normalise_logmel(X, groups, enroll, floor=-13.0):
    """Speaker normalisation for the GRU, identical in spirit to the headline protocol: subtract each speaker's
    mean log-Mel spectrum (per band) estimated from the SAME k no-pain enrolment utterances. Padded frames are
    excluded from the mean and set to 0 afterwards."""
    X = X.astype(np.float32).copy()
    valid = X > floor
    for spk in np.unique(groups):
        ii = np.where(groups == spk)[0]
        bi = ii[enroll[ii]] if enroll[ii].any() else ii
        v = valid[bi]
        mu = (X[bi] * v).sum((0, 2)) / np.maximum(v.sum((0, 2)), 1)
        X[ii] -= mu[None, :, None]
        X[ii] = np.where(valid[ii], X[ii], 0.0)
    return X


def _gru_cv(X, yb, gg, label, rows_mask=None):
    """Out-of-fold GRU predictions; rows outside rows_mask are neither trained on nor scored."""
    idx_all = np.arange(len(yb)) if rows_mask is None else np.where(rows_mask)[0]
    p = np.full(len(yb), np.nan)
    for f, (tr, te) in enumerate(group_folds(gg[idx_all], N_OUTER_FOLDS, RANDOM_STATE)):
        tr, te = idx_all[tr], idx_all[te]
        t0 = time.time()
        p[te] = np.mean([train_gru(X[tr], yb[tr], X[te], RANDOM_STATE + s) for s in range(GRU_SEEDS)], axis=0)
        print(f"  [GRU | {label[:40]}] fold {f + 1}/{N_OUTER_FOLDS} ({time.time() - t0:.0f}s)")
    return p


def run_baseline_gru(df, D, fp=None):
    """Published-style log-Mel GRU under four settings:
       1 raw, participant-independent, all utterances          (what the published model achieves fairly)
       2 raw, RANDOM utterance split, all utterances            (the leaky protocol of prior work)
       3 raw, participant-independent, headline rows            (same rows as your model -> paired test)
       4 + enrolment normalisation (same k=10 no-pain utterances as your model), headline rows -> paired test
    Predictions are saved to gru_predictions.csv."""
    X = logmel_features(df).astype(np.float32)
    yb, g = np.asarray(D["ybin"]).astype(int), np.asarray(D["groups"])
    enroll = pick_enrollment(g, yb, ENROLL_K, RANDOM_STATE)
    keep = ~enroll
    rand = np.array([str(i) for i in range(len(yb))])
    settings = [
        ("raw log-Mel, participant-independent, all utterances", X, g, None),
        ("raw log-Mel, RANDOM utterance split (leaky, as in prior work)", X, rand, None),
        (f"raw log-Mel, participant-independent, headline rows (enrolment k={ENROLL_K} removed)", X, g, keep),
        (f"log-Mel + enrolment normalisation (k={ENROLL_K}), participant-independent, headline rows",
         enrol_normalise_logmel(X, g, enroll), g, keep),
    ]
    rows, preds = [], {"PID": g, "COND": D["cond"], "y_pain": yb, "enrolment_row": enroll.astype(int)}
    head = None
    if fp is not None and len(fp) == int(keep.sum()) and (fp.PID.astype(str).values == g[keep]).all():
        head = np.full(len(yb), np.nan)
        head[keep] = fp.p_pain.values
        preds["headline_p_pain"] = head
    elif fp is not None:
        print("[GRU] headline predictions could not be aligned -> paired tests skipped")
    for name, Xs, gg, mask in settings:
        p = _gru_cv(Xs, yb, gg, name, mask)
        m = ~np.isnan(p)
        auc, ci = auc_ci(yb[m], p[m], g[m])
        pred = (p[m] >= 0.5).astype(int)
        row = {"model": "log-Mel GRU baseline (GRU-Mixer style)", "setting": name, "AUC": auc, "AUC_CI": ci,
               "Acc": accuracy_score(yb[m], pred), "MacroF1": f1_score(yb[m], pred, average="macro"), "n": int(m.sum())}
        if head is not None and mask is not None:
            d, dci, pv = paired_auc_boot(yb[m], head[m], p[m], g[m])
            row.update({"headline_AUC_same_rows": float(roc_auc_score(yb[m], head[m])),
                        "headline_minus_GRU_AUC": d, "diff_CI": _ci_str(dci), "p_boot": pv})
        rows.append(row)
        preds[f"gru: {name}"] = p
        extra = (f" | headline minus GRU = {row['headline_minus_GRU_AUC']:+.3f} {row['diff_CI']} p={row['p_boot']:.4f}"
                 if "p_boot" in row else "")
        print(f"==> GRU [{name}]  AUC={auc:.3f} {ci}  Acc={row['Acc']:.3f}{extra}")
    pd.DataFrame(rows).to_csv(ADDON_OUT / "results_baseline_gru.csv", index=False)
    pd.DataFrame(preds).to_csv(ADDON_OUT / "gru_predictions.csv", index=False)
    return rows


def run_addons(df, D, fp):
    ADDON_OUT.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 130 + "\nv7 ADD-ONS (personalisation, monitoring windows, pain vs cold, published baseline)")
    if GRU_ONLY:
        run_baseline_gru(df, D, fp)
        print(f"v7 add-on outputs saved to: {ADDON_OUT}")
        return
    if RUN_PERSONALISATION:
        mw = warm_mean_lpo(fp)
        base = reg_metrics(fp.y_true, hurdle(fp.p_pain.values, fp.mu_pain.values, mw))
        print(f"==> population two-stage: RMSE={base['RMSE']:.3f} MAE={base['MAE']:.3f} CCC={base['CCC']:.3f}")
        pt = personalise(fp, fp.p_pain.values)
        pt.insert(0, "setting", "headline detector + k self-ratings per state")
        pd.concat([pd.DataFrame([{"setting": "population model (no personal data)", "k_per_state": 0,
                                  "RMSE_mean": base["RMSE"], "MAE_mean": base["MAE"], "CCC_mean": base["CCC"]}]), pt]
                  ).to_csv(ADDON_OUT / "results_personalisation.csv", index=False)
        for _, r in pt.iterrows():
            print(f"==> personalised k={int(r.k_per_state):2d}/state: RMSE={r.RMSE_mean:.3f} MAE={r.MAE_mean:.3f} "
                  f"CCC={r.CCC_mean:.3f}")
    if RUN_WINDOWS:
        run_windows(fp)
    if RUN_PAIN_VS_COLD:
        pain_vs_cold(fp, D if RETRAIN_RATING_LABEL else None, df)
    if RUN_BASELINE_GRU and NN_OK:
        run_baseline_gru(df, D, fp)
    print(f"v7 add-on outputs saved to: {ADDON_OUT}")


def main_addons_only():
    df, blocks, layers = _prepare()
    D = make_bundle(df, blocks, layers if (RUN_PAIN_VS_COLD and RETRAIN_RATING_LABEL and not GRU_ONLY) else [])
    run_addons(df, D, load_previous_predictions(df, D))


# =============================================================================
# MAIN
# =============================================================================
def _prepare():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_STATE)
    df = resolve_paths(load_and_clean_metadata(), prepare_audio_directory())
    blocks, ok, layers = extract_all(df, snr=None, tag="clean")
    keep = np.where(ok)[0]
    df = df.iloc[keep].reset_index(drop=True)
    blocks = {k: v.iloc[keep].reset_index(drop=True) for k, v in blocks.items()}
    layers = [a[keep] for a in layers]
    print(f"Usable utterances: {len(df)} | participants: {df['PID'].nunique()} | SSL encoders: {len(layers)}")
    return df, blocks, layers


COND_PAIRS = (("LC", "LW"), ("RC", "RW"), ("LC", "RW"), ("RC", "LW"), ("LC", "RC"), ("LW", "RW"))


def condition_pair_aucs(cond, p, g, tag):
    """AUC of the pain score for every pair of conditions. LC-vs-RW and RC-vs-LW compare cold with warm while the
    arm/container configuration is matched on a diagonal; LC-vs-RC and LW-vs-RW should be ~0.5 for a pure pain score."""
    cond, p, g = np.asarray(cond).astype(str), np.asarray(p, float), np.asarray(g)
    rows = []
    for a, b in COND_PAIRS:
        m = np.isin(cond, [a, b])
        if m.sum() == 0 or len(np.unique(cond[m])) < 2:
            continue
        t = (cond[m] == a).astype(int)
        ci = cluster_ci(g[m], {"AUC": lambda ii: roc_auc_score(t[ii], p[m][ii])}, n_boot=min(N_BOOT, 500))
        kind = ("same hand" if a[0] == b[0] else
                "same temperature (should be ~0.5)" if a[1] == b[1] else "cold vs warm, other hand")
        rows.append({"model": tag, "pair": f"{a} vs {b}", "type": kind, "AUC": roc_auc_score(t, p[m]),
                     "AUC_CI": _ci_str(ci["AUC"]), "n": int(m.sum())})
        print(f"==> [{tag}] {a} vs {b:3s} ({kind:34s}) AUC={rows[-1]['AUC']:.3f} {rows[-1]['AUC_CI']}")
    return rows


def shortcut_checks(D, avail, p_head=None, keep_head=None):
    """Is the recording set-up audible? Light stack, participant-independent, label-free (transductive z-score)
    normalisation. Targets: temperature (cold vs warm, reference), hand (L vs R) and the 'diagonal'
    (LC+RW vs LW+RC = hand x temperature interaction). Hand or diagonal >> 0.5 means a set-up cue exists."""
    cond = D["cond"]
    hand = pd.Series(cond).str[0].str.upper().values
    temp = pd.Series(cond).str[1].str.upper().values
    targets = {"temperature (cold vs warm)": (temp == "C").astype(int),
               "hand (left vs right)": (hand == "L").astype(int),
               "diagonal (LC+RW vs LW+RC)": np.isin(cond, ["LC", "RW"]).astype(int)}
    rows = []
    for proto in ("transductive", "none"):
        V = make_view(D, proto, avail)
        for name, t in targets.items():
            rr = run_cv(V["X"], V["y"], t, V["groups"], {"clf"}, label=f"shortcut [{proto}] {name}")
            r_, _ = summarize_clf(name, t, rr["preds"]["clean"]["clf"], V["groups"])
            rows.append({"protocol": protocol_tag(proto), "target": name, "AUC": r_["AUC"], "AUC_CI": r_["AUC_CI"],
                         "subj_AUC_mean": r_["subj_AUC_mean"], "frac_subj_AUC_gt_0.5": r_["frac_subj_AUC_gt_0.5"]})
            print(f"==> shortcut test [{protocol_tag(proto)}] {name:28s} AUC={r_['AUC']:.3f} {r_['AUC_CI']}")
    pd.DataFrame(rows).to_csv(OUT_DIR / "results_shortcut_test.csv", index=False)

    pair_rows = []
    if p_head is not None:
        k = np.asarray(keep_head)
        pair_rows += condition_pair_aucs(cond[k], p_head, D["groups"][k], "headline detector")
    Vh = make_view(D, HEADLINE_PROTOCOL, avail, k=ENROLL_K, seed=RANDOM_STATE)
    rr = run_cv(Vh["X"], Vh["y"], Vh["ybin"], Vh["groups"], {"clf"}, label="light detector (pooled hands)")
    pair_rows += condition_pair_aucs(Vh["cond"], rr["preds"]["clean"]["clf"], Vh["groups"], "light detector, both hands")
    hv = pd.Series(Vh["cond"]).str[0].str.upper().values
    for h in ("L", "R"):                            # single-hand training, scored on both hands
        rr = run_cv(Vh["X"], Vh["y"], Vh["ybin"], Vh["groups"], {"clf"}, train_mask=hv == h,
                    label=f"light detector trained on {h} hand only")
        pair_rows += condition_pair_aucs(Vh["cond"], rr["preds"]["clean"]["clf"], Vh["groups"],
                                         f"light detector, trained on {h} hand only")
    pd.DataFrame(pair_rows).to_csv(OUT_DIR / "results_condition_pairs.csv", index=False)
    return rows, pair_rows


def main_quick_checks():
    df, blocks, layers = _prepare()
    D_ssl = make_bundle(df, blocks, layers[:1])    # light stack only (no deep heads): fast
    avail = [b for b in ("hand", "egemaps", "ssl") if b in D_ssl["blocks"]]
    pf = OUT_DIR / "final_predictions.csv"          # headline predictions of an earlier full run, if present
    p_head = keep = None
    if pf.exists():
        fp = pd.read_csv(pf)
        Vk = make_view(D_ssl, HEADLINE_PROTOCOL, [], k=ENROLL_K, seed=RANDOM_STATE, X=build_meta_matrix(df))
        if len(fp) == int(Vk["keep"].sum()) and (fp["PID"].astype(str).values == Vk["groups"]).all():
            p_head, keep = fp["p_pain"].values, Vk["keep"]
            print(f"[quick checks] using headline predictions from {pf.name}")
    shortcut_checks(D_ssl, avail, p_head, keep)
    print(f"Quick-check outputs saved to: {OUT_DIR}  (results_shortcut_test.csv, results_condition_pairs.csv)")


def main_shap_only():
    df, blocks, layers = _prepare()
    D = make_bundle(df, blocks, [])
    interpretability(make_view(D, HEADLINE_PROTOCOL, [b for b in ("hand", "egemaps") if b in D["blocks"]]))
    print(f"SHAP outputs saved to: {OUT_DIR}")


def confound_baselines(D):
    """How well can pain be 'detected' from nuisance variables alone? All should sit near AUC 0.5."""
    df, yb, g = D["df"], D["ybin"], D["groups"]
    cands = {}
    if "hand" in D["blocks"] and "dur_sec" in D["blocks"]["hand"]:
        dur = D["blocks"]["hand"]["dur_sec"].values.astype(float)
        cands["utterance duration (raw)"] = ("num", dur)
        cands["utterance duration (speaker-centred)"] = ("num", dur - pd.Series(dur).groupby(g).transform("mean").values)
    for c in CONFOUND_NUM_COLS:
        if c in df.columns:
            cands[f"{c} (order / time), numeric"] = ("num", pd.to_numeric(df[c], errors="coerce").values)
    for c in CONFOUND_CAT_COLS:
        if c in df.columns:
            cands[f"{c} (sentence identity), categorical"] = ("cat", df[c].astype(str).values)
            tab = pd.crosstab(df[c].astype(str), yb)
            both = float(((tab > 0).sum(axis=1) == 2).mean())
            print(f"[confound] {c}: {len(tab)} distinct values, {both:.1%} occur in BOTH pain and no-pain trials")
    rows = []
    for name, (kind, v) in cands.items():
        p = single_feature_cv(v, yb, g, kind)
        ci = cluster_ci(g, {"AUC": lambda ii: roc_auc_score(yb[ii], p[ii])}, n_boot=min(N_BOOT, 500))
        rows.append({"nuisance variable only": name, "AUC": roc_auc_score(yb, p), "AUC_CI": _ci_str(ci["AUC"])})
        print(f"==> confound-only: {name:50s} AUC={rows[-1]['AUC']:.3f} {rows[-1]['AUC_CI']}")
    if rows:
        pd.DataFrame(rows).to_csv(OUT_DIR / "confound_baselines.csv", index=False)


def repeat_rows(tag, V, reps):
    y, yb, g, cond = V["y"], V["ybin"], V["groups"], V["cond"]
    pm = yb == 1
    rows = []
    for r, res in enumerate(reps):
        P = res["preds"]["clean"]
        row = {"protocol": tag, "repeat": r}
        for key, lab in (("reg", "direct"), ("reg_cal", "direct_cal"), ("hurdle", "twostage"), ("hurdle_z", "twostage_z")):
            if key in P:
                m = point_metrics(y, P[key])
                row.update({f"CCC_{lab}": m["CCC"], f"MAE_{lab}": m["MAE"], f"RMSE_{lab}": m["RMSE"],
                            f"Pearson_{lab}": m["Pearson"], f"withinCond_r_{lab}": within_cond_r(y, P[key], cond)})
        if "clf" in P:
            c = clf_metrics(yb, P["clf"])
            row.update({k: c[k] for k in ("AUC", "BalAcc", "Acc", "MacroF1", "MCC", "ECE")})
            row["subj_AUC_mean"] = float(np.mean(list(subject_aucs(yb, P["clf"], g).values())))
        if "pain" in P:
            row["r_within_pain"] = float(pearsonr(y[pm], P["pain"][pm])[0])
            row["subj_spearman_within_pain"] = subj_spearman(y[pm], P["pain"][pm], g[pm])[0]
        rows.append(row)
    return rows


def main():
    if DOWNLOAD_ONLY:
        download_models()
        return
    df, blocks, layers = _prepare()
    D = make_bundle(df, blocks, layers)
    avail = [b for b in ("hand", "egemaps", "ssl") if b in D["blocks"]]
    print("Feature blocks:", {b: D["blocks"][b].shape[1] for b in avail},
          "| layer-wise SSL stores:", [a.shape[1:] for a in layers])

    reg_rows, clf_rows, subj_maes, subj_auc = [], [], {}, {}

    def rec_reg(name, V, p):
        row, maes = summarize(name, V["y"], p, V["groups"], V["cond"])
        row.update(three_class_metrics(V["y"], p))
        row["n"] = len(V["y"])
        reg_rows.append(row)
        subj_maes[name] = maes
        print(f"==> {name:66s} CCC={row['CCC']:.3f} {row['CCC_CI']}  MAE={row['MAE']:.3f}  "
              f"r={row['Pearson']:.3f}  withinCond_r={row['withinCond_r']:.3f}")
        return row

    def rec_clf(name, V, p):
        row, aucs = summarize_clf(name, V["ybin"], p, V["groups"])
        clf_rows.append(row)
        subj_auc[name] = aucs
        print(f"==> {name:66s} AUC={row['AUC']:.3f} {row['AUC_CI']}  BalAcc={row['BalAcc']:.3f}  "
              f"subjAUC={row['subj_AUC_mean']:.3f}")
        return row

    def cv(V, tasks, **kw):
        return run_cv(V["X"], V["y"], V["ybin"], V["groups"], tasks, **kw)

    def hview(names, deep=False, X=None):
        return make_view(D, HEADLINE_PROTOCOL, names, k=ENROLL_K, seed=RANDOM_STATE, deep=deep, X=X)

    htag = protocol_tag(HEADLINE_PROTOCOL)

    # ---- 1. baselines, metadata, confound-only predictors (all rows, no acoustics)
    V0 = make_view(D, "none", [], X=build_meta_matrix(df))
    p_mean, p_cond = baseline_cv(V0["y"], V0["groups"], V0["cond"])
    rec_reg("Baseline: training mean", V0, p_mean)
    rec_reg("Baseline: per-condition mean (USES task label)", V0, p_cond)
    r = cv(V0, {"reg", "clf"}, label="metadata-only")
    rec_reg("Metadata only (age, gender)", V0, r["preds"]["clean"]["reg"])
    rec_clf("Metadata only (age, gender)", V0, r["preds"]["clean"]["clf"])
    confound_baselines(D)

    # ---- 2. speaker-information protocols (light stack) + enrolment curve
    if RUN_PROTOCOL_STUDY:
        prow = []

        def proto_run(protocol, k=None, seed=RANDOM_STATE, mode=None, record=True):
            lab = f"All acoustic [{protocol_tag(protocol, k)}{'/' + mode if mode else ''}] [light stack]"
            V = make_view(D, protocol, avail, k=k, seed=seed, mode=mode)
            rr = cv(V, {"reg", "clf"}, label=lab)
            pr, pc = rr["preds"]["clean"]["reg"], rr["preds"]["clean"]["clf"]
            if record:
                rec_reg(lab, V, pr)
                rec_clf(lab, V, pc)
            c, m = clf_metrics(V["ybin"], pc), point_metrics(V["y"], pr)
            prow.append({"protocol": protocol, "k": k if protocol == "enroll" else np.nan, "seed": seed,
                         "mode": mode or (TRANSDUCTIVE_MODE if protocol == "transductive" else ""),
                         "AUC": c["AUC"], "BalAcc": c["BalAcc"], "CCC": m["CCC"], "MAE": m["MAE"],
                         "withinCond_r": within_cond_r(V["y"], pr, V["cond"]), "n_eval": len(V["y"])})
            print(f"    [{lab}] AUC={c['AUC']:.3f}  CCC={m['CCC']:.3f}")

        proto_run("none")
        proto_run("transductive")
        if RUN_NORM_SENSITIVITY:
            for mode in ("robust", "rank"):
                if mode != TRANSDUCTIVE_MODE:
                    proto_run("transductive", mode=mode)
        for k in ENROLL_KS:
            for s in range(ENROLL_SEEDS):
                proto_run("enroll", k=k, seed=RANDOM_STATE + s, record=False)
        pt = pd.DataFrame(prow)
        pt.to_csv(OUT_DIR / "results_protocols.csv", index=False)
        plot_enrolment(pt, OUT_DIR / "enrolment_curve.png")

    # ---- 3. feature families under the headline protocol (light stack)
    if RUN_FAMILY_COMPARISON:
        plan = [(f"{nm} [{htag}]", [b]) for nm, b in (("Handcrafted", "hand"), ("eGeMAPS", "egemaps"),
                                                       ("SSL (PCA view)", "ssl")) if b in avail]
        for name, bl in plan:
            V = hview(bl)
            rr = cv(V, {"reg", "clf"}, label=name)
            rec_reg(name, V, rr["preds"]["clean"]["reg"])
            rec_clf(name, V, rr["preds"]["clean"]["clf"])
        V = hview(avail)
        if "dur_sec" in V["X"].columns:                      # is the detector leaning on utterance length?
            V = dict(V, X=V["X"].drop(columns=["dur_sec"]))
            rr = cv(V, {"reg", "clf"}, label="no duration")
            rec_reg(f"All acoustic WITHOUT duration [{htag}] [light stack]", V, rr["preds"]["clean"]["reg"])
            rec_clf(f"All acoustic WITHOUT duration [{htag}] [light stack]", V, rr["preds"]["clean"]["clf"])

    # ---- 4. FINAL models, one per protocol (headline: repeated CV)
    snrs = sorted(set((ROBUST_SNRS if RUN_ROBUSTNESS else ()) + (AUG_SNRS if RUN_AUGMENT else ())), reverse=True)
    rep_rows, HV, HP, Hres, alt = [], None, None, None, {}
    names, final_clf, head_sid = {}, {}, None
    for proto in FINAL_PROTOCOLS:
        tag = protocol_tag(proto)
        V = make_view(D, proto, avail, k=ENROLL_K, seed=RANDOM_STATE, deep=True, zview=ENROLL_ZVIEW)
        sids = [V["sid"]]
        alt_p = {}
        if proto == HEADLINE_PROTOCOL:
            for snr in snrs:
                bn, _, ln = extract_all(df, snr=snr, tag=f"snr{snr}")
                keep = np.arange(len(df))
                Vn = make_view(make_bundle(df, {k: v.iloc[keep].reset_index(drop=True) for k, v in bn.items()}, ln),
                               proto, avail, k=ENROLL_K, seed=RANDOM_STATE, deep=True, zview=ENROLL_ZVIEW)
                alt_p[f"SNR {snr} dB"] = Vn["X"].reindex(columns=V["X"].columns)
                sids.append(Vn["sid"])
        n_rep = N_REPEATS if (proto == HEADLINE_PROTOCOL or REPEAT_ALL_PROTOCOLS) else 1
        reps = []
        for rp in range(n_rep):
            reps.append(cv(V, {"reg", "clf", "pain", "painz"}, reg_names=BASE_REG_FULL, clf_names=BASE_CLF_FULL,
                           pain_names=BASE_PAIN_FULL, alt_X=alt_p if rp == 0 else None,
                           seed=RANDOM_STATE + rp, label=f"FINAL [{tag}] repeat {rp + 1}/{n_rep}"))
        P = reps[0]["preds"]["clean"]
        hl = " [headline]" if proto == HEADLINE_PROTOCOL else ""
        names[proto] = {"A": f"FINAL-A direct regression stack [{tag}]",
                        "Acal": f"FINAL-A direct, CCC-calibrated [{tag}]",
                        "B": f"FINAL-B two-stage (detect x intensity) [{tag}]{hl}",
                        "C": f"FINAL-C two-stage, subject-normalised target [{tag}]",
                        "D": f"FINAL pain detection (cold vs warm) [{tag}]{hl}"}
        rec_reg(names[proto]["A"], V, P["reg"])
        rec_reg(names[proto]["Acal"], V, P["reg_cal"])
        rec_reg(names[proto]["B"], V, P["hurdle"])
        rec_reg(names[proto]["C"], V, P["hurdle_z"])
        rec_clf(names[proto]["D"], V, P["clf"])
        if proto == HEADLINE_PROTOCOL:
            for b, pb in reps[0]["base"].items():
                rec_reg(f"  base learner alone: {b}", V, pb)
            HV, HP, Hres, alt = V, P, reps[0], alt_p
            if RUN_AUGMENT and alt_p:
                aug_names = [f"SNR {s} dB" for s in AUG_SNRS]
                res_a = cv(V, {"clf", "pain"}, clf_names=BASE_CLF_FULL, pain_names=BASE_PAIN_FULL, alt_X=alt_p,
                           aug_X=alt_p, aug_names=aug_names, label="FINAL + noise-augmented training")
                Hres["aug"] = res_a
                rec_reg("FINAL-B + noise-augmented training (clean test)", V, res_a["preds"]["clean"]["hurdle"])
        rep_rows += repeat_rows(tag, V, reps)
        fc = np.full(len(df), np.nan)
        fc[np.where(V["keep"])[0]] = P["clf"]
        final_clf[proto] = fc
        if proto == HEADLINE_PROTOCOL:
            head_sid, sids = sids[0], sids[1:]           # keep the headline deep store for section 4b
        for s_ in sids:
            free_store(s_)

    rt = pd.DataFrame(rep_rows)
    rt.to_csv(OUT_DIR / "results_repeats_raw.csv", index=False)
    agg = rt.drop(columns=["repeat"]).groupby("protocol").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.insert(0, "n_repeats", rt.groupby("protocol").size())
    agg.to_csv(OUT_DIR / "results_repeats_summary.csv")

    if HV is None:
        raise RuntimeError("HEADLINE_PROTOCOL must be one of FINAL_PROTOCOLS")
    V, P = HV, HP
    y, ybin, groups, cond = V["y"], V["ybin"], V["groups"], V["cond"]
    pm = ybin == 1
    df_h = df.iloc[np.where(V["keep"])[0]].reset_index(drop=True)
    head = names[HEADLINE_PROTOCOL]["B"]

    # ---- 4b. protocol pairs, literature comparison, cross-hand transfer, deep-head ablations
    g_all, yb_all = D["groups"], D["ybin"]
    pair_rows = []
    for proto, fc in final_clf.items():
        if proto == HEADLINE_PROTOCOL:
            continue
        m = ~np.isnan(final_clf[HEADLINE_PROTOCOL]) & ~np.isnan(fc)
        d, ci, pv = paired_auc_boot(yb_all[m], final_clf[HEADLINE_PROTOCOL][m], fc[m], g_all[m])
        pair_rows.append({"comparison": f"{protocol_tag(HEADLINE_PROTOCOL)} minus {protocol_tag(proto)}",
                          "n_rows": int(m.sum()), "AUC_diff": d, "AUC_diff_CI": _ci_str(ci), "p_boot": pv})
        print(f"==> paired AUC: {pair_rows[-1]['comparison']:60s} diff={d:+.3f} {_ci_str(ci)} p={pv:.4f}")
    if pair_rows:
        pd.DataFrame(pair_rows).to_csv(OUT_DIR / "results_protocol_pairs.csv", index=False)

    if RUN_LIT_COMPARISON:
        lit = [{"setting": f"headline [{htag}], participant-independent CV",
                **acc_vs_literature(ybin, P["clf"], groups)}]
        for proto in ("none", HEADLINE_PROTOCOL):
            Vr = make_view(D, proto, avail, k=ENROLL_K, seed=RANDOM_STATE)
            for split in ("participant-independent", "RANDOM utterance split (leaky)"):
                gg = Vr["groups"] if split.startswith("participant") else np.array([str(i) for i in range(len(Vr["y"]))])
                rr = run_cv(Vr["X"], Vr["y"], Vr["ybin"], gg, {"clf"}, label=f"lit [{proto}] {split}")
                pc_ = rr["preds"]["clean"]["clf"]
                c = clf_metrics(Vr["ybin"], pc_)
                lit.append({"setting": f"light stack [{protocol_tag(proto)}], {split}", "AUC": c["AUC"],
                            "Acc": c["Acc"], "MacroF1": c["MacroF1"], "published_acc": LIT_ACC})
                print(f"==> literature check: {lit[-1]['setting']:75s} AUC={c['AUC']:.3f} Acc={c['Acc']:.3f}")
        pd.DataFrame(lit).to_csv(OUT_DIR / "results_literature_comparison.csv", index=False)

    if RUN_CROSS_HAND:
        hand = pd.Series(V["cond"]).str[0].str.upper().values
        ch_rows, Pch = [], {}
        for a in ("L", "R"):
            for b in ("L", "R"):
                rr = run_cv(V["X"], V["y"], V["ybin"], V["groups"], {"clf"}, clf_names=CROSS_HAND_CLF,
                            train_mask=hand == a, eval_mask=hand == b, label=f"train {a}-hand -> test {b}-hand")
                m = hand == b
                pc_ = rr["preds"]["clean"]["clf"][m]
                Pch[(a, b)] = pc_
                r_, _ = summarize_clf(f"train {a} -> test {b}", ybin[m], pc_, groups[m])
                ch_rows.append({"train_hand": a, "test_hand": b, "AUC": r_["AUC"], "AUC_CI": r_["AUC_CI"],
                                "BalAcc": r_["BalAcc"], "subj_AUC_mean": r_["subj_AUC_mean"]})
                print(f"==> cross-hand: train {a} -> test {b}  AUC={r_['AUC']:.3f} {r_['AUC_CI']}")
        for b, a_same, a_other in (("R", "R", "L"), ("L", "L", "R")):
            m = hand == b
            d, ci, pv = paired_auc_boot(ybin[m], Pch[(a_same, b)], Pch[(a_other, b)], groups[m])
            ch_rows.append({"train_hand": f"{a_same} minus {a_other}", "test_hand": b, "AUC": d,
                            "AUC_CI": _ci_str(ci), "BalAcc": np.nan, "subj_AUC_mean": np.nan, "p_boot": pv})
        pd.DataFrame(ch_rows).to_csv(OUT_DIR / "results_cross_hand.csv", index=False)

    if RUN_DEEP_ABLATION and USE_DEEP and N_DEEP_MODELS > 0:
        ab_rows = []
        for nm in expand_names(DEEP_ABLATION_NAMES):
            try:
                parse_deep(nm)
            except ValueError:
                continue
            if max(parse_deep(nm)[0] or [99]) >= N_DEEP_MODELS:
                continue
            rr = run_cv(V["X"], V["y"], V["ybin"], V["groups"], {"clf"}, clf_names=(f"{nm}@rowid",),
                        label=f"deep ablation {nm}")
            r_, _ = summarize_clf(nm, ybin, rr["preds"]["clean"]["clf"], groups)
            enc, var = parse_deep(nm)
            ab_rows.append({"deep head": nm, "encoders": "+".join(Path(SSL_MODELS[i]).name for i in enc),
                            "variant": var, "AUC": r_["AUC"], "AUC_CI": r_["AUC_CI"], "BalAcc": r_["BalAcc"]})
            print(f"==> deep ablation {nm:16s} [{ab_rows[-1]['encoders']}, {var}]  AUC={r_['AUC']:.3f} {r_['AUC_CI']}")
        pd.DataFrame(ab_rows).to_csv(OUT_DIR / "results_deep_ablation.csv", index=False)
        # learned layer weights (one model on all headline rows; descriptive only)
        Xid = V["X"][["rowid__"]].values.astype(float)
        fig, axw = plt.subplots(1, N_DEEP_MODELS, figsize=(4.5 * N_DEEP_MODELS, 3.4), squeeze=False)
        lw_rows = []
        for i in range(N_DEEP_MODELS):
            h = DeepHead(task="clf", name=f"deep{i}").fit(Xid, ybin, groups)
            w = np.mean([net.layer_weights()[0] for net in h.nets_], axis=0)
            lw_rows += [{"encoder": Path(SSL_MODELS[i]).name, "layer": l, "weight": float(v)} for l, v in enumerate(w)]
            axw[0, i].bar(np.arange(len(w)), w, color="#2b5c8f")
            axw[0, i].set(title=Path(SSL_MODELS[i]).name, xlabel="layer", ylabel="softmax weight")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "ssl_layer_weights.png", dpi=300)
        plt.close()
        pd.DataFrame(lw_rows).to_csv(OUT_DIR / "ssl_layer_weights.csv", index=False)
    free_store(head_sid)
    if RUN_SHORTCUT_TEST:
        shortcut_checks(D, avail, P["clf"], V["keep"])

    # ---- 5. within-condition, intensity-within-pain, few-shot personalisation, subgroups
    within_tabs, within_sums = [], []
    for nm, pr in (("FINAL-A direct", P["reg"]), ("FINAL-B two-stage", P["hurdle"]),
                   ("FINAL-C two-stage (subject-z)", P["hurdle_z"]),
                   ("pain-only model (raw target)", P["pain"]), ("pain-only model (subject-z target)", P["painz"])):
        t, s = within_condition_tables(nm, y, pr, cond, groups)
        within_tabs.append(t)
        within_sums.append(s)
    pd.concat(within_tabs).to_csv(OUT_DIR / "per_condition.csv", index=False)
    pd.DataFrame(within_sums).to_csv(OUT_DIR / "within_condition_summary.csv", index=False)

    pain_rows = []
    for nm, pr in (("raw target", P["pain"]), ("subject-z target", P["painz"])):
        row, _ = summarize(f"Intensity within PAINFUL trials only [{nm}]", y[pm], pr[pm], groups[pm])
        sp_m, sp_sd, sp_n = subj_spearman(y[pm], pr[pm], groups[pm])
        row.update({"subj_spearman_mean": sp_m, "subj_spearman_sd": sp_sd, "n_subj_spearman": sp_n})
        pain_rows.append(row)
        print(f"==> {row['Experiment']}: CCC={row['CCC']:.3f} {row['CCC_CI']}  r={row['Pearson']:.3f} "
              f"{row['Pearson_CI']}  per-subject Spearman={sp_m:.3f}")
    pd.DataFrame(pain_rows).drop(columns=["_CCC_lo", "_CCC_hi"]).to_csv(OUT_DIR / "intensity_within_pain.csv",
                                                                         index=False)

    fs = fewshot_personalisation(y[pm], P["pain"][pm], groups[pm])
    if len(fs):
        fs.to_csv(OUT_DIR / "fewshot_personalisation.csv", index=False)
        print("\nFew-shot personalisation of intensity (painful trials; query utterances only)\n"
              + fs.round(3).to_string(index=False))

    sg = []
    for c in SUBGROUP_COLS:
        lev = pd.Series(cond).str[0].values if c == "HAND" else (df_h[c].values if c in df_h.columns else None)
        if lev is not None:
            sg += subgroup_table(lev, y, ybin, groups, P["hurdle"], P["clf"], c)
    if sg:
        pd.DataFrame(sg).to_csv(OUT_DIR / "subgroups.csv", index=False)
        print("\nSubgroups (headline model)\n" + pd.DataFrame(sg).round(3).to_string(index=False))

    # ---- 6. trial-level pooling (secondary; condition never used as a key)
    tkeys = resolve_trial_keys(df_h)
    if tkeys:
        tk = df_h[tkeys].astype(str).agg("|".join, axis=1).values
        ag = pd.DataFrame({"k": tk, "g": groups, "y": y, "yb": ybin, "direct": P["reg"], "two": P["hurdle"],
                           "twoz": P["hurdle_z"], "pc": P["clf"]}).groupby("k").agg(
            g=("g", "first"), y=("y", "mean"), yb=("yb", "max"), direct=("direct", "mean"), two=("two", "mean"),
            twoz=("twoz", "mean"), pc=("pc", "mean"))
        trows = []
        for nm, col in (("direct", "direct"), ("two-stage", "two"), ("two-stage subject-z", "twoz")):
            row, _ = summarize(f"Trial-level pooled ({'+'.join(tkeys)}), {nm}", ag["y"], ag[col], ag["g"])
            trows.append(row)
            print(f"==> {row['Experiment']}: CCC={row['CCC']:.3f} {row['CCC_CI']}  MAE={row['MAE']:.3f}")
        rc, _ = summarize_clf(f"Trial-level pooled ({'+'.join(tkeys)}), pain detection", ag["yb"], ag["pc"], ag["g"])
        print(f"==> {rc['Experiment']}: AUC={rc['AUC']:.3f} {rc['AUC_CI']}  BalAcc={rc['BalAcc']:.3f}")
        pd.DataFrame(trows).drop(columns=["_CCC_lo", "_CCC_hi"]).to_csv(OUT_DIR / "results_trial_level.csv", index=False)
        pd.DataFrame([rc]).drop(columns=["_AUC_lo", "_AUC_hi"]).to_csv(OUT_DIR / "results_trial_level_detection.csv",
                                                                       index=False)

    # ---- 7. age/gender added (light stack, headline protocol)
    Vh = hview(avail)
    Vm = dict(Vh, X=pd.concat([Vh["X"], build_meta_matrix(df)[Vh["keep"]].reset_index(drop=True)], axis=1))
    rr = cv(Vm, {"reg"}, label="all+meta")
    rec_reg(f"All acoustic + age/gender [{htag}] [light stack]", Vm, rr["preds"]["clean"]["reg"])

    # ---- 8. robustness (+ optional noise-augmented training)
    if alt:
        def rob_row(Pk, tg=""):
            return {f"CCC_direct{tg}": point_metrics(y, Pk["reg"])["CCC"] if "reg" in Pk else np.nan,
                    f"CCC_twostage{tg}": point_metrics(y, Pk["hurdle"])["CCC"],
                    f"MAE_twostage{tg}": point_metrics(y, Pk["hurdle"])["MAE"],
                    f"AUC{tg}": roc_auc_score(ybin, Pk["clf"])}
        rob = pd.DataFrame({k: rob_row(v) for k, v in Hres["preds"].items()}).T
        if "aug" in Hres:
            rob_a = pd.DataFrame({k: rob_row(v, "_aug") for k, v in Hres["aug"]["preds"].items()}).T
            rob = rob.join(rob_a.drop(columns=["CCC_direct_aug"], errors="ignore"))
        rob.round(4).to_csv(OUT_DIR / "robustness.csv")
        plot_robustness(rob, OUT_DIR / "robustness.png")

    # ---- 9. feature-group ablation (headline protocol)
    if RUN_ABLATION and ("hand" in D["blocks"]):
        Va = hview([b for b in ("hand", "egemaps") if b in D["blocks"]])
        Xa = Va["X"]
        gmap = pd.Series({c: feature_group(c) for c in Xa.columns})

        def ab_run(cols_, label):
            rr_ = cv(dict(Va, X=Xa[cols_]), {"reg", "clf"}, reg_names=BASE_ABLATION_REG,
                     clf_names=BASE_ABLATION_CLF, label=label)
            return {**point_metrics(y, rr_["preds"]["clean"]["reg"]),
                    "AUC": roc_auc_score(ybin, rr_["preds"]["clean"]["clf"]),
                    "withinCond_r": within_cond_r(y, rr_["preds"]["clean"]["reg"], cond)}

        ab = [{"setting": "all (hand + eGeMAPS)", "n_features": Xa.shape[1], **ab_run(list(Xa.columns), "ablation: all")}]
        for g_ in sorted(gmap.unique()):
            only, drop = list(gmap[gmap == g_].index), list(gmap[gmap != g_].index)
            if len(only) >= 2:
                ab.append({"setting": f"only {g_}", "n_features": len(only), **ab_run(only, f"only {g_}")})
            if len(drop) >= 2 and len(only) >= 1:
                ab.append({"setting": f"without {g_}", "n_features": len(drop), **ab_run(drop, f"w/o {g_}")})
        pd.DataFrame(ab).to_csv(OUT_DIR / "feature_group_ablation.csv", index=False)

    # ---- 10. optional LOSO (light stack, headline protocol)
    if RUN_LOSO:
        rr = cv(Vh, {"reg", "clf"}, n_splits=len(np.unique(groups)), label="LOSO")
        rec_reg(f"LOSO [{htag}] (light stack)", Vh, rr["preds"]["clean"]["reg"])
        rec_clf(f"LOSO [{htag}] (light stack)", Vh, rr["preds"]["clean"]["clf"])

    # ---- 11. tables, significance, plots
    reg_t = pd.DataFrame(reg_rows)
    reg_t["Wilcoxon_p_vs_headline(subj MAE)"] = [
        np.nan if n == head else wilcoxon_vs(subj_maes[head], subj_maes[n]) for n in reg_t["Experiment"]]
    reg_t.drop(columns=["_CCC_lo", "_CCC_hi"]).to_csv(OUT_DIR / "results_regression.csv", index=False)
    clf_t = pd.DataFrame(clf_rows)
    hd = names[HEADLINE_PROTOCOL]["D"]
    clf_t["Wilcoxon_p_vs_headline(subj AUC)"] = [
        np.nan if n == hd else wilcoxon_vs(subj_auc[hd], subj_auc[n]) for n in clf_t["Experiment"]]
    clf_t.drop(columns=["_AUC_lo", "_AUC_hi"]).to_csv(OUT_DIR / "results_detection.csv", index=False)
    plot_experiments(reg_t[~reg_t["Experiment"].str.startswith("  base")], OUT_DIR / "experiments_ccc.png")

    pd.DataFrame({"PID": groups, "COND": cond, "y_true": y, "y_pain": ybin, "pred_direct": P["reg"],
                  "pred_direct_cal": P["reg_cal"], "pred_twostage": P["hurdle"], "pred_twostage_z": P["hurdle_z"],
                  "p_pain": P["clf"], "mu_pain": P["pain"], "mu_pain_z": P["painz"]}
                 ).to_csv(OUT_DIR / "final_predictions.csv", index=False)
    plot_dashboard(y, P["hurdle"], OUT_DIR / "final_dashboard_twostage.png", "(two-stage)")
    plot_dashboard(y, P["reg_cal"], OUT_DIR / "final_dashboard_direct_cal.png", "(direct, CCC-calibrated)")
    plot_detection(ybin, P["clf"], groups, y, P["pain"], pm, OUT_DIR / "final_detection.png")
    interpretability(hview([b for b in ("hand", "egemaps") if b in D["blocks"]]))

    print("\n" + "=" * 130 + "\nINTENSITY (regression)")
    print(reg_t[["Experiment", "RMSE", "MAE", "CCC", "CCC_CI", "Pearson", "QWK", "withinCond_r"]
                ].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nPAIN DETECTION")
    print(clf_t[["Experiment", "AUC", "AUC_CI", "BalAcc", "MacroF1", "MCC", "ECE", "subj_AUC_mean", "subj_AUC_min"]
                ].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nREPEATED CV (mean / SD over random participant partitions)")
    print(agg.T.round(3).to_string())
    print("=" * 130 + f"\nAll outputs saved to: {OUT_DIR}")
    if any((RUN_PERSONALISATION, RUN_WINDOWS, RUN_PAIN_VS_COLD, RUN_BASELINE_GRU)):
        run_addons(df, D, prediction_frame(df_h, ybin, P))


def _preflight():
    mode = ("QUICK_CHECKS_ONLY" if QUICK_CHECKS_ONLY else "ADDONS_ONLY" if ADDONS_ONLY
            else "SHAP_ONLY" if SHAP_ONLY else "FULL RUN")
    gpu = torch.cuda.get_device_name(0) if (TORCH_OK and torch.cuda.is_available()) else "none (CPU)"
    print("=" * 90 + f"\nAcoustics7 | MODE: {mode} | GPU: {gpu} | encoders: {[m.split('/')[-1] for m in SSL_MODELS]}"
          f" | pooling: {SSL_POOL}\nOUT_DIR: {OUT_DIR}" + (f"\nADDONS_FROM: {ADDONS_FROM}" if ADDONS_ONLY else "")
          + "\n" + "=" * 90)
    if REQUIRE_FULL_FEATURES and not (PRAAT_OK and OPENSMILE_OK):
        missing = [n for n, ok in (("praat-parselmouth", PRAAT_OK), ("opensmile", OPENSMILE_OK)) if not ok]
        raise SystemExit(f"\nSTOPPED: missing package(s) {missing}. Without them the cached features do not match "
                         "and the results are not comparable.\nIn Colab run:  !pip install -q praat-parselmouth "
                         "opensmile lightgbm catboost shap   then  Runtime -> Restart session, and run again.")
    if ADDONS_ONLY and not (ADDONS_FROM / "final_predictions.csv").exists():
        raise SystemExit(f"\nSTOPPED: {ADDONS_FROM / 'final_predictions.csv'} not found (needed by ADDONS_ONLY).")


if __name__ == "__main__":
    _preflight()
    if META_AUDIO_PATH.exists() and META_PARTICIPANT_PATH.exists():
        if QUICK_CHECKS_ONLY:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            main_quick_checks()
        elif ADDONS_ONLY:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            main_addons_only()
        elif SHAP_ONLY:
            main_shap_only()
        else:
            main()
    else:
        print(f"Error: metadata CSVs not found inside {DATASET_DIR}")
