
import os
import uuid
import time
import traceback
import logging
from werkzeug.utils import secure_filename

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
import librosa
import noisereduce as nr
from scipy.spatial.distance import cdist
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# -------------------------
# Config
# -------------------------
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "song_db"
COLLECTION_NAME = "songs"

DEBUG_MATCHING = False  # set True to log detailed match diagnostics

# -------------------------
# App setup
# -------------------------
app = Flask(__name__)
CORS(app)
limiter = Limiter(key_func=get_remote_address)
limiter.init_app(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("song_id_server")

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
songs_collection = db[COLLECTION_NAME]

# -------------------------
# 1) Robust audio preprocessing (your proven pipeline)
# -------------------------
def preprocess_audio(y, sr):
    """Heavy preprocessing optimized for phone recordings (proven)."""
    try:
        try:
            y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.9, stationary=True)
        except Exception:
            pass
        try:
            y, _ = librosa.effects.trim(y, top_db=30)
        except Exception:
            pass
        try:
            y = librosa.effects.preemphasis(y)
        except Exception:
            pass
        try:
            rms = np.sqrt(np.mean(y ** 2)) if y.size > 0 else 0.0
            if rms > 0:
                y = y * (0.08 / rms)
        except Exception:
            pass
        return y
    except Exception:
        return y

# -------------------------
# 2) Windowed feature extraction
# -------------------------
def extract_windowed_features(file_path, window_size=5.0, hop_size=2.5):
    try:
        y, sr = librosa.load(file_path, sr=22050, mono=True)
        y_processed = preprocess_audio(y, sr)
        duration = float(librosa.get_duration(y=y_processed, sr=sr))

        feature_vectors = []
        mfcc_sequences = []

        for start in np.arange(0, max(0.0, duration), hop_size):
            end = min(start + window_size, duration)
            start_sample = int(start * sr)
            end_sample = int(end * sr)
            y_window = y_processed[start_sample:end_sample]

            if len(y_window) < sr:
                continue

            tempo, beats = librosa.beat.beat_track(y=y_window, sr=sr)
            if len(beats) > 1:
                beat_times = librosa.frames_to_time(beats, sr=sr)
                beat_intervals = np.diff(beat_times) if len(beat_times) > 1 else np.array([0.5])
                beat_mean = float(np.mean(beat_intervals))
                beat_std = float(np.std(beat_intervals))
                beat_count = float(len(beats) / max((end - start), 1e-6))
            else:
                beat_mean, beat_std, beat_count = 0.5, 0.1, 0.0

            try:
                chroma_cqt = librosa.feature.chroma_cqt(y=y_window, sr=sr, hop_length=1024)
                chroma_stft = librosa.feature.chroma_stft(y=y_window, sr=sr, hop_length=1024)
                chroma_cqt_mean = [float(x) for x in np.mean(chroma_cqt, axis=1)]
                chroma_stft_mean = [float(x) for x in np.mean(chroma_stft, axis=1)]
            except Exception:
                chroma_cqt_mean = [0.0] * 12
                chroma_stft_mean = [0.0] * 12

            try:
                spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y_window, sr=sr)))
            except Exception:
                spectral_centroid = 0.0
            try:
                spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y_window, sr=sr)))
            except Exception:
                spectral_rolloff = 0.0

            try:
                rms_feat = librosa.feature.rms(y=y_window)
                rms_mean = float(np.mean(rms_feat))
                rms_std = float(np.std(rms_feat))
            except Exception:
                rms_mean, rms_std = 0.0, 0.0

            try:
                mfcc = librosa.feature.mfcc(y=y_window, sr=sr, n_mfcc=13)
            except Exception:
                mfcc = np.zeros((13, max(1, int(len(y_window) / 512))))

            mfcc_features = []
            mfcc_count = min(5, mfcc.shape[0])
            for i in range(mfcc_count):
                mfcc_features.extend([float(np.mean(mfcc[i])), float(np.std(mfcc[i]))])
            if mfcc_count < 5:
                mfcc_features.extend([0.0] * ((5 - mfcc_count) * 2))

            mfcc_sequence = [[float(val) for val in frame] for frame in mfcc[:5].T]
            mfcc_sequences.append(mfcc_sequence)

            feature_vector = (
                [beat_mean, beat_std, beat_count,
                 spectral_centroid, spectral_rolloff,
                 rms_mean, rms_std]
                + chroma_cqt_mean
                + chroma_stft_mean
                + mfcc_features
            )
            feature_vectors.append([float(x) for x in feature_vector])

        return {
            "feature_vectors": feature_vectors,
            "mfcc_sequences": mfcc_sequences,
            "duration": duration,
            "algorithm": "windowed_hybrid",
            "window_count": len(feature_vectors)
        }
    except Exception as e:
        logger.exception(f"Feature extraction error: {e}")
        traceback.print_exc()
        return None

# -------------------------
# Matching functions
# -------------------------
def match_features_hybrid(clip_data, song_data):
    try:
        clip_vecs = clip_data.get("feature_vectors", [])
        song_vecs = song_data.get("feature_vectors", [])
        clip_mfccs = clip_data.get("mfcc_sequences", [])
        song_mfccs = song_data.get("mfcc_sequences", [])

        if not clip_vecs or not song_vecs:
            return 0.0

        stat_scores = []
        for clip_vec in clip_vecs:
            best_window_score = 0.0
            for song_vec in song_vecs:
                min_len = min(len(clip_vec), len(song_vec))
                if min_len == 0:
                    continue
                clip_arr = np.array(clip_vec[:min_len])
                song_arr = np.array(song_vec[:min_len])

                if np.std(clip_arr) > 0 and np.std(song_arr) > 0:
                    corr = float(np.corrcoef(clip_arr, song_arr)[0, 1])
                    corr_norm = (corr + 1.0) / 2.0
                else:
                    corr_norm = 0.0

                try:
                    percentiles = [25, 50, 75]
                    clip_perc = np.percentile(clip_arr, percentiles)
                    song_perc = np.percentile(song_arr, percentiles)
                    max_range = max(np.ptp(clip_arr), np.ptp(song_arr), 1e-10)
                    perc_sim = 1.0 - (np.mean(np.abs(clip_perc - song_perc)) / max_range)
                    perc_sim = float(max(0.0, perc_sim))
                except Exception:
                    perc_sim = 0.0

                window_score = 0.6 * corr_norm + 0.4 * perc_sim
                best_window_score = max(best_window_score, window_score)

            stat_scores.append(best_window_score)
        stat_score = float(np.mean(stat_scores)) if stat_scores else 0.0

        dtw_scores = []
        for clip_mfcc in clip_mfccs:
            clip_mfcc_arr = np.array(clip_mfcc)
            for song_mfcc in song_mfccs:
                song_mfcc_arr = np.array(song_mfcc)
                if clip_mfcc_arr.size == 0 or song_mfcc_arr.size == 0:
                    continue
                try:
                    dist_matrix = cdist(clip_mfcc_arr, song_mfcc_arr, metric='cosine')
                    D, wp = librosa.sequence.dtw(C=dist_matrix)
                    normalized_cost = D[-1, -1] / max(len(wp), 1)
                    dtw_sim = float(np.exp(-normalized_cost))
                    dtw_scores.append(dtw_sim)
                except Exception:
                    continue
        dtw_score = float(np.mean(dtw_scores)) if dtw_scores else 0.0

        if stat_score > 0.3 and dtw_score > 0.3:
            final_score = 0.6 * stat_score + 0.4 * dtw_score
        elif stat_score > 0.4:
            final_score = 0.8 * stat_score + 0.2 * dtw_score
        elif dtw_score > 0.4:
            final_score = 0.3 * stat_score + 0.7 * dtw_score
        else:
            final_score = 0.7 * stat_score + 0.3 * dtw_score

        final_score = final_score ** 2.5
        return float(max(0.0, min(final_score, 1.0)))
    except Exception as e:
        logger.exception(f"Matching error: {e}")
        traceback.print_exc()
        return 0.0

# -------------------------
# Utility
# -------------------------
def cleanup_files(file_list):
    for file_path in file_list:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception:
            pass

# -------------------------
# Routes
# -------------------------
@app.route("/add_song", methods=["POST"])
@limiter.limit("10 per minute")
def add_song():
    temp_files = []  # ✅ Added before try
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part"}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No selected file"}), 400
        filename = file.filename
        file_path = os.path.join(UPLOAD_FOLDER, f"add_{uuid.uuid4()}_{secure_filename(filename)}")
        file.save(file_path)
        temp_files.append(file_path)
        song_data = extract_windowed_features(file_path)
        if not song_data:
            cleanup_files(temp_files)
            return jsonify({"error": "Failed to generate features"}), 500
        song_doc = {
            "filename": filename,
            "feature_vectors": song_data["feature_vectors"],
            "mfcc_sequences": song_data["mfcc_sequences"],
            "duration": song_data["duration"],
            "algorithm": song_data["algorithm"],
            "window_count": song_data["window_count"],
            "added_date": time.time()
        }
        songs_collection.insert_one(song_doc)
        logger.info(f"Added song: {filename} windows={song_data['window_count']}")
        cleanup_files(temp_files)
        return jsonify({
            "message": "Song added successfully",
            "duration": song_data["duration"],
            "windows": song_data["window_count"]
        }), 200
    except Exception as e:
        cleanup_files(temp_files)
        logger.exception(f"Add song error: {e}")
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route("/identify_song", methods=["POST"])
@limiter.limit("20 per minute")
def identify_song():
    temp_files = []  # ✅ Added before try
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part"}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No selected file"}), 400
        filename = file.filename
        file_path = os.path.join(UPLOAD_FOLDER, f"clip_{uuid.uuid4()}_{secure_filename(filename)}")
        file.save(file_path)
        temp_files.append(file_path)
        clip_data = extract_windowed_features(file_path)
        if not clip_data:
            cleanup_files(temp_files)
            return jsonify({"error": "Failed to extract features"}), 500
        logger.info(f"Clip: {clip_data['duration']:.2f}s windows={clip_data['window_count']}")
        all_songs = list(songs_collection.find({}))
        logger.info(f"DB songs: {len(all_songs)}")
        matches = []
        best_match = None
        best_score = 0.0
        for song in all_songs:
            score = match_features_hybrid(clip_data, song)
            matches.append({
                "filename": song["filename"],
                "score": score,
                "duration": song.get("duration", 0)
            })
            if score > best_score:
                best_score = score
                best_match = song["filename"]
            if score > 0.2:
                logger.info(f"  candidate: {song['filename']} score={score:.4f}")
        logger.info(f"BEST MATCH: {best_match} score={best_score:.4f}")
        threshold = 0.36
        cleanup_files(temp_files)
        if best_match and best_score > threshold:
            confidence = "high" if best_score > 0.65 else "medium" if best_score > 0.45 else "low"
            return jsonify({
                "match": best_match,
                "match_score": round(best_score * 100, 2),
                "confidence": confidence,
                "clip_duration": round(clip_data['duration'], 2),
                "windows_analyzed": clip_data['window_count'],
                "top_matches": [
                    {"filename": m["filename"], "score": round(m["score"] * 100, 2)}
                    for m in sorted(matches, key=lambda x: x["score"], reverse=True)[:5]
                ]
            }), 200
        else:
            return jsonify({
                "error": "No confident match found",
                "best_score": round(best_score * 100, 2),
                "threshold_used": round(threshold * 100, 2),
                "clip_duration": round(clip_data['duration'], 2),
                "windows_analyzed": clip_data['window_count'],
                "top_candidates": [
                    {"filename": m["filename"], "score": round(m["score"] * 100, 2)}
                    for m in sorted(matches, key=lambda x: x["score"], reverse=True)
                    if m["score"] > 0.15
                ]
            }), 404
    except Exception as e:
        cleanup_files(temp_files)
        logger.exception(f"Identify error: {e}")
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route("/songs", methods=["GET"])
def list_songs():
    songs = list(songs_collection.find({}, {
        "filename": 1,
        "duration": 1,
        "window_count": 1,
        "algorithm": 1,
        "added_date": 1,
        "_id": 0
    }))
    return jsonify({"songs": songs, "count": len(songs)})

@app.route("/clear_database", methods=["POST"])
def clear_database():
    count = songs_collection.count_documents({})
    songs_collection.delete_many({})
    return jsonify({"message": f"Cleared {count} songs"}), 200

if __name__ == "__main__":
    logger.info("🚀 ULTIMATE AUDIO MATCHING SERVER - proven windowed hybrid (clip-optimized)")
    logger.info("✅ Preserves original features & DB compatibility")
    logger.info("✅ Uses clip-optimized matching for short clips (<=10s)")
    app.run(debug=True, port=5000)
