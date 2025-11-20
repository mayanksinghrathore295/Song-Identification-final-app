import React, { useState, useRef } from "react";

const MIN_DURATION_SEC = 30;

const AudioRecorder = () => {
  const [recording, setRecording] = useState(false);
  const [audioChunks, setAudioChunks] = useState([]);
  const [message, setMessage] = useState("");
  const [identifiedSong, setIdentifiedSong] = useState(null);
  const [error, setError] = useState(null);
  const [duration, setDuration] = useState(0);
  const [uploadedFile, setUploadedFile] = useState(null);
  const [playbackURL, setPlaybackURL] = useState(null);
  const [loading, setLoading] = useState(false);
  const [matchDetails, setMatchDetails] = useState(null);

  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const intervalRef = useRef(null);

  const startTimer = () => {
    setDuration(0);
    intervalRef.current = setInterval(() => {
      setDuration((d) => d + 1);
    }, 1000);
  };

  const stopTimer = () => clearInterval(intervalRef.current);

  const startRecording = async () => {
    setMessage("");
    setError(null);
    setAudioChunks([]);
    setIdentifiedSong(null);
    setPlaybackURL(null);
    setMatchDetails(null);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          sampleRate: 44100,
          channelCount: 1
        }
      });
      mediaStreamRef.current = stream;

      const recorder = new MediaRecorder(stream, {
        mimeType: "audio/webm;codecs=opus",
      });

      let localChunks = [];

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          localChunks.push(event.data);
          setAudioChunks([...localChunks]);
        }
      };

      recorder.onstop = () => {
        stopTimer();
        if (localChunks.length > 0) {
          const blob = new Blob(localChunks, { type: "audio/webm" });
          const url = URL.createObjectURL(blob);
          setPlaybackURL(url);
          setMessage(`Recording stopped (${duration}s). You can play it below.`);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start(1000);
      setRecording(true);
      startTimer();
      setMessage("Recording started... Speak/sing clearly for better results!");
    } catch (err) {
      console.error(err);
      setError("Microphone access denied or not available.");
    }
  };

  const stopRecording = () => {
    if (!mediaRecorderRef.current) return;
    mediaRecorderRef.current.stop();
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
    }
    setRecording(false);
  };

  const checkAndSendAudio = (blobOrFile) => {
    const audio = new Audio(URL.createObjectURL(blobOrFile));
    audio.onloadedmetadata = () => {
      if (audio.duration < MIN_DURATION_SEC) {
        setError(
          `Clip must be at least ${MIN_DURATION_SEC} seconds. Current: ${audio.duration.toFixed(1)}s`
        );
      } else {
        uploadAudio(blobOrFile);
      }
    };
    audio.onerror = () => setError("Failed to load audio for duration check.");
  };

  const onFileChange = (e) => {
    setMessage("");
    setError(null);
    setPlaybackURL(null);
    setIdentifiedSong(null);
    setMatchDetails(null);
    const file = e.target.files[0];
    if (!file) return;

    if (!file.type.startsWith("audio/")) {
      setError("Please select an audio file.");
      return;
    }

    const audio = new Audio(URL.createObjectURL(file));
    audio.onloadedmetadata = () => {
      if (audio.duration < MIN_DURATION_SEC) {
        setError(
          `File must be at least ${MIN_DURATION_SEC} seconds. Current: ${audio.duration.toFixed(1)}s`
        );
        setUploadedFile(null);
      } else {
        setUploadedFile(file);
        setMessage(`File ready: ${file.name} (${audio.duration.toFixed(1)}s)`);
        setPlaybackURL(URL.createObjectURL(file));
      }
    };
    audio.onerror = () => {
      setError("Failed to load selected audio file.");
      setUploadedFile(null);
    };
  };

  const getExtension = (type) => {
    if (type.includes("webm")) return "webm";
    if (type.includes("wav")) return "wav";
    if (type.includes("mp3") || type.includes("mpeg")) return "mp3";
    return "webm";
  };

  const uploadAudio = async (blobOrFile) => {
    setLoading(true);
    setMessage("Uploading and analyzing audio...");
    setError(null);
    setIdentifiedSong(null);
    setMatchDetails(null);

    const formData = new FormData();
    let filename = "clip.webm";

    if (blobOrFile instanceof Blob) {
      const ext = getExtension(blobOrFile.type);
      filename = `clip.${ext}`;
    } else if (blobOrFile.name) {
      filename = blobOrFile.name;
    }

    formData.append("file", blobOrFile, filename);

    try {
      const res = await fetch("http://localhost:5000/identify_song", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      if (res.ok) {
        if (data.match) {
          setIdentifiedSong(data.match);
          setMatchDetails(data);
          setMessage(`✅ Song identified successfully!`);
        } else {
          setError("No match found in the database.");
        }
      } else {
        setError(data.error || "Identification failed.");
        if (data.top_candidates && data.top_candidates.length > 0) {
          setMatchDetails(data);
        }
      }
    } catch (err) {
      console.error(err);
      setError("Server error: " + err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleIdentify = () => {
    setError(null);
    setMessage("");
    setIdentifiedSong(null);
    setMatchDetails(null);

    if (recording) {
      stopRecording();
      setTimeout(() => {
        if (audioChunks.length > 0) {
          const audioBlob = new Blob(audioChunks, { type: "audio/webm" });
          checkAndSendAudio(audioBlob);
        } else {
          setError("No audio captured.");
        }
      }, 500);
    } else if (uploadedFile) {
      checkAndSendAudio(uploadedFile);
    } else if (audioChunks.length > 0) {
      const audioBlob = new Blob(audioChunks, { type: "audio/webm" });
      checkAndSendAudio(audioBlob);
    } else {
      setError("Please record or upload an audio file first.");
    }
  };

  const resetAll = () => {
    setRecording(false);
    setAudioChunks([]);
    setMessage("");
    setIdentifiedSong(null);
    setError(null);
    setDuration(0);
    setUploadedFile(null);
    setPlaybackURL(null);
    setMatchDetails(null);
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
    }
    stopTimer();
  };

  return (
    <div style={{ maxWidth: 600, margin: "auto", fontFamily: "Arial, sans-serif", padding: 20 }}>
      <h2>🎤 Song Identification</h2>
      <p style={{ color: "#666", marginBottom: 20 }}>
        Record or upload a 30+ second audio clip to identify songs
      </p>

      {/* Recording Section */}
      <div style={{ marginBottom: 20, padding: 15, border: "1px solid #ddd", borderRadius: 8 }}>
        <h3>🎙️ Record Audio</h3>
        <button
          onClick={recording ? stopRecording : startRecording}
          style={{
            padding: "10px 20px",
            marginBottom: 10,
            backgroundColor: recording ? "#ff4444" : "#4CAF50",
            color: "white",
            border: "none",
            borderRadius: 4,
            cursor: "pointer",
          }}
        >
          {recording ? "⏹️ Stop Recording" : "🎤 Start Recording"}
        </button>
        <p>Duration: {duration}s {recording && "(Recording...)"}</p>
      </div>

      {/* File Upload Section */}
      <div style={{ marginBottom: 20, padding: 15, border: "1px solid #ddd", borderRadius: 8 }}>
        <h3>📁 Upload Audio File</h3>
        <input type="file" accept="audio/*" onChange={onFileChange} style={{ marginBottom: 10 }} />
        {uploadedFile && <p style={{ color: "green" }}>✅ File ready: {uploadedFile.name}</p>}
      </div>

      {/* Playback Section */}
      {playbackURL && (
        <div style={{ marginBottom: 20, padding: 15, border: "1px solid #ddd", borderRadius: 8 }}>
          <h3>🔊 Preview</h3>
          <audio controls src={playbackURL} style={{ width: "100%" }}></audio>
        </div>
      )}

      {/* Action Buttons */}
      <div style={{ marginBottom: 20 }}>
        <button
          onClick={handleIdentify}
          disabled={loading || (!uploadedFile && audioChunks.length === 0)}
          style={{
            padding: "12px 24px",
            backgroundColor: loading ? "#ccc" : "#2196F3",
            color: "white",
            border: "none",
            borderRadius: 4,
            cursor: loading ? "not-allowed" : "pointer",
            marginRight: 10,
          }}
        >
          {loading ? "🔄 Analyzing..." : "🔍 Identify Song"}
        </button>

        <button
          onClick={resetAll}
          style={{
            padding: "12px 24px",
            backgroundColor: "#666",
            color: "white",
            border: "none",
            borderRadius: 4,
            cursor: "pointer",
          }}
        >
          🗑️ Clear All
        </button>
      </div>

      {/* Messages */}
      {message && (
        <div
          style={{
            padding: 15,
            backgroundColor: "#e8f5e8",
            border: "1px solid #4CAF50",
            borderRadius: 4,
            marginBottom: 10,
          }}
        >
          {message}
        </div>
      )}

      {error && (
        <div
          style={{
            padding: 15,
            backgroundColor: "#ffe8e8",
            border: "1px solid #ff4444",
            borderRadius: 4,
            marginBottom: 10,
          }}
        >
          ❌ {error}
        </div>
      )}

      {/* Identified Song */}
      {identifiedSong && (
        <div
          style={{
            padding: 20,
            backgroundColor: "#e3f2fd",
            border: "2px solid #2196F3",
            borderRadius: 8,
            marginBottom: 10,
          }}
        >
          <h3 style={{ color: "#2196F3", margin: 0 }}>🎵 Song Identified!</h3>
          <p style={{ fontSize: "1.2em", fontWeight: "bold", margin: "10px 0" }}>
            {identifiedSong}
          </p>
          {matchDetails && (
            <div style={{ fontSize: "0.9em", color: "#666" }}>
              <p>Confidence: {matchDetails.confidence} ({matchDetails.match_score}%)</p>
            </div>
          )}
        </div>
      )}

      {/* ✅ Top 3 Songs Section */}
      {matchDetails && matchDetails.top_matches && matchDetails.top_matches.length > 0 && (
        <div
          style={{
            padding: 15,
            backgroundColor: "#f1f8e9",
            border: "1px solid #8bc34a",
            borderRadius: 8,
            marginBottom: 15,
          }}
        >
          <h4>🏆 Top 3 Matches:</h4>
          <ol>
            {matchDetails.top_matches.slice(0, 3).map((song, index) => (
              <li key={index}>
                <strong>{song.filename}</strong> 
              </li>
            ))}
          </ol>
        </div>
      )}

      {/* Close Candidates */}
      {matchDetails &&
        matchDetails.top_candidates &&
        matchDetails.top_candidates.length > 0 &&
        !identifiedSong && (
          <div
            style={{
              padding: 15,
              backgroundColor: "#fff3cd",
              border: "1px solid #ffc107",
              borderRadius: 4,
              marginBottom: 10,
            }}
          >
            <h4>🤔 Close Matches:</h4>
            <ul>
              {matchDetails.top_candidates.map((candidate, index) => (
                <li key={index}>
                  {candidate.filename} - {candidate.score}%
                </li>
              ))}
            </ul>
          </div>
        )}

      {/* Tips Section */}
      <div
        style={{
          marginTop: 30,
          padding: 15,
          backgroundColor: "#f5f5f5",
          border: "1px solid #ddd",
          borderRadius: 8,
          fontSize: "0.9em",
        }}
      >
        <h4>💡 Tips for Better Results:</h4>
        <ul>
          <li>Record in a quiet environment</li>
          <li>Sing/play clearly and loudly</li>
          <li>Record at least 30 seconds of audio</li>
          <li>Make sure the song is in your database first</li>
          <li>Use good quality audio files when uploading</li>
        </ul>
      </div>
    </div>
  );
};

export default AudioRecorder;
