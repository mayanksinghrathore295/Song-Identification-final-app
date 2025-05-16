from flask import Flask, request, jsonify
import os
from pymongo import MongoClient
from pydub import AudioSegment
import hashlib

# Initialize Flask app
app = Flask(__name__)

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["song_identifier"]
songs_collection = db["songs"]

# Ensure folders exist
os.makedirs("songs", exist_ok=True)
os.makedirs("uploaded", exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {"mp3", "wav"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_fingerprint(audio_file_path, chunk_duration_ms=30000):
    """
    Generate a fingerprint for chunks of the audio file.
    """
    audio = AudioSegment.from_file(audio_file_path)
    
    fingerprints = []
    # Process the song in chunks
    for start_ms in range(0, len(audio), chunk_duration_ms):
        chunk = audio[start_ms:start_ms + chunk_duration_ms]
        fingerprints.append(hashlib.sha256(chunk.raw_data).hexdigest())
    
    return fingerprints


@app.route("/")
def home():
    return "Welcome to the Song Identifier Backend!"

@app.route("/add_song", methods=["POST"])
def add_song():
    """
    Endpoint to add a song to the database and generate a fingerprint.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Only MP3 and WAV are allowed."}), 400

    try:
        # Save the song to the 'songs' folder
        file_path = os.path.join("songs", file.filename)
        file.save(file_path)

        # Generate a fingerprint
        fingerprint = generate_fingerprint(file_path)

        # Save song metadata and fingerprint to MongoDB
        song_data = {
            "filename": file.filename,
            "filepath": file_path,
            "fingerprint": fingerprint,
        }
        songs_collection.insert_one(song_data)

        return jsonify({"message": f"Song '{file.filename}' added and fingerprinted!"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/identify_song", methods=["POST"])
def identify_song():
    """
    Endpoint to identify a song from an uploaded audio clip.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Only MP3 and WAV are allowed."}), 400

    try:
        # Save the uploaded audio clip to the 'uploaded' folder
        file_path = os.path.join("uploaded", file.filename)
        file.save(file_path)

        # Generate a fingerprint for the uploaded clip
        uploaded_fingerprint = generate_fingerprint(file_path)

        # Find a matching song in the database
        matching_song = songs_collection.find_one({"fingerprint": uploaded_fingerprint})
        if matching_song:
            return jsonify({"song": matching_song["filename"]})
        else:
            return jsonify({"error": "Song not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)