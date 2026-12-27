import { useState, useEffect, useRef } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";

function App() {
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const peerConnectionRef = useRef(null);

  const [streaming, setStreaming] = useState(false);
  const [streamError, setStreamError] = useState("");
  const [sessionId, setSessionId] = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [amount, setAmount] = useState(1);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("Reset the world to begin.");
  const [instruction, setInstruction] = useState("");
    useEffect(() => {
    const handleKeyDown = (event) => {
      if (
        event.target.tagName === "TEXTAREA" ||
        event.target.tagName === "INPUT"
      ) {
        return;
      }

      const key = event.key.toLowerCase();

      const keyActions = {
        w: "MOVE_FORWARD",
        arrowup: "MOVE_FORWARD",
        a: "TURN_LEFT",
        arrowleft: "TURN_LEFT",
        d: "TURN_RIGHT",
        arrowright: "TURN_RIGHT",
        e: "PICK_OBJECT",
        q: "DROP_OBJECT",
      };

      const action = keyActions[key];

      if (action) {
        event.preventDefault();
        if (!loading) {
          performAction(action);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [loading, sessionId, amount]);
    useEffect(() => {
    if (!imageUrl || !canvasRef.current) return;

    const canvas = canvasRef.current;
    const context = canvas.getContext("2d");
    const image = new Image();

    image.crossOrigin = "anonymous";

    image.onload = () => {
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;

      context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(image, 0, 0);
    };

    image.onerror = () => {
      console.error("Failed to load world image.");
    };

    image.src = imageUrl;
  }, [imageUrl]);
    const startVideoStream = async () => {
    try {
      setStreamError("Connecting to video stream...");

      const pc = new RTCPeerConnection();
      peerConnectionRef.current = pc;

      pc.addTransceiver("video", {
        direction: "recvonly",
      });

      pc.ontrack = (event) => {
        if (videoRef.current) {
          videoRef.current.srcObject = event.streams[0];
          videoRef.current.play().catch(console.error);
          setStreaming(true);
          setStreamError("");
        }
      };

      pc.onconnectionstatechange = () => {
        if (pc.connectionState === "failed") {
          setStreamError("Video connection failed.");
          setStreaming(false);
        }
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

      await new Promise((resolve) => {
        if (pc.iceGatheringState === "complete") {
          resolve();
          return;
        }

        const checkState = () => {
          if (pc.iceGatheringState === "complete") {
            pc.removeEventListener(
              "icegatheringstatechange",
              checkState
            );
            resolve();
          }
        };

        pc.addEventListener(
          "icegatheringstatechange",
          checkState
        );
      });

      const response = await fetch(`${API}/offer`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          sdp: pc.localDescription.sdp,
          type: pc.localDescription.type,
        }),
      });

      if (!response.ok) {
        throw new Error("WebRTC signaling failed.");
      }

      const answer = await response.json();

      await pc.setRemoteDescription(answer);

    } catch (error) {
      console.error("WebRTC error:", error);
      setStreamError(error.message || "Could not start video stream.");
      setStreaming(false);
    }
  };
  const resetWorld = async () => {
    setLoading(true);

    try {
      const response = await fetch(`${API}/reset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });

      if (!response.ok) throw new Error("Reset failed");

      const data = await response.json();
      setSessionId(data.session_id);
      setImageUrl(`${API}${data.image_url}?t=${Date.now()}`);
      setMessage("World initialized successfully!");
    } catch {
      setMessage("Could not connect to backend.");
    } finally {
      setLoading(false);
    }
  };

  const performAction = async (action) => {
    if (!sessionId) {
      setMessage("Please reset the world first.");
      return;
    }

    setLoading(true);

    try {
      const response = await fetch(`${API}/control`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          action,
          amount: Number(amount),
        }),
      });

      if (!response.ok) throw new Error("Action failed");

      const data = await response.json();

      setImageUrl(`${API}/frame/${sessionId}?t=${Date.now()}`);
      setMessage(data.message || "Action completed!");
    } catch {
      setMessage("Action failed. Check backend.");
    } finally {
      setLoading(false);
    }
  };

  const sendInstruction = async () => {
    if (!sessionId) {
      setMessage("Please reset the world first.");
      return;
    }

    if (!instruction.trim()) return;

    setLoading(true);
    setMessage("Processing your AI instruction...");

    try {
      const response = await fetch(`${API}/action`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          instruction: instruction.trim(),
          session_id: sessionId,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || data.message || "Instruction failed");
      }

      setImageUrl(
        data.image_url
          ? `${API}${data.image_url}?t=${Date.now()}`
          : `${API}/frame/${sessionId}?t=${Date.now()}`
      );

      setMessage(data.message || "AI instruction completed!");
      setInstruction("");
    } catch (error) {
      setMessage(error.message || "AI command failed. Check backend.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="header">
        <h1>WORLD FORGE</h1>
        <p>Action-Conditioned Generative World Model</p>
      </header>

      <main className="main">
        <section className="world-panel">
          <h2>Generated World</h2>

          <div className="world-display">
           {imageUrl ? (
  <canvas
    ref={canvasRef}
    className="world-canvas"
    aria-label="Generated World"
  />
) : (
  <div className="placeholder">
    <span>🌍</span>
    <p>Your generated world will appear here</p>
  </div>
)}
            {loading && <div className="loading">Generating...</div>}
          </div>

          <p className="status">{message}</p>
<div className="webrtc-section">
  <h2>Live World Stream</h2>

  <video
    ref={videoRef}
    autoPlay
    playsInline
    muted
    className="world-video"
  />

  <button
    onClick={startVideoStream}
    disabled={streaming}
  >
    {streaming ? "Video Stream Connected" : "Start Video Stream"}
  </button>

  {streamError && (
    <p className="stream-status">{streamError}</p>
  )}
</div>
        </section>

        <section className="controls-panel">
          <h2>World Controls</h2>

          <div className="movement-controls">
            <button disabled={loading} onClick={() => performAction("MOVE_FORWARD")}>
              ↑ Forward
            </button>

            <div className="side-buttons">
              <button disabled={loading} onClick={() => performAction("TURN_LEFT")}>
                ← Turn Left
              </button>

              <button disabled={loading} onClick={() => performAction("TURN_RIGHT")}>
                Turn Right →
              </button>
            </div>
          </div>

          <div className="action-buttons">
            <button disabled={loading} onClick={() => performAction("PICK_OBJECT")}>
              Pick Object
            </button>

            <button disabled={loading} onClick={() => performAction("DROP_OBJECT")}>
              Drop Object
            </button>
          </div>

          <div className="slider-section">
            <label>Movement Amount: {Number(amount).toFixed(1)}</label>

            <input
              type="range"
              min="0.1"
              max="2"
              step="0.1"
              value={amount}
              onChange={(e) => setAmount(e.target.value)}
            />
          </div>

          <div className="natural-language">
            <h2>AI World Assistant</h2>

            <p>Describe what you want to do in the world.</p>

            <textarea
              value={instruction}
              onChange={(e) => setInstruction(e.target.value)}
              placeholder="Example: Move forward and turn left..."
              rows="3"
            />

            <button
              className="ai-button"
              disabled={loading || !instruction.trim()}
              onClick={sendInstruction}
            >
              ✨ Execute AI Command
            </button>
          </div>

          <button
            className="reset-button"
            disabled={loading}
            onClick={resetWorld}
          >
            ↻ Reset World
          </button>
        </section>
      </main>

      <footer>
        World Forge | Residual V2 Model | Gemini AI Integration
      </footer>
    </div>
  );
}

export default App;