"""Tests for the joined backend (Member C + Surekha's image model).
Gemini and the image model are replaced by fake answers.
Run:  python test_integration.py
"""
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import main

passed = 0
failed = 0


def check(name, condition):
    global passed, failed
    if condition:
        passed += 1
        print("PASS:", name)
    else:
        failed += 1
        print("FAIL:", name)


# ---- Fake image model and a fake picture, so the tests need no torch ----
import shutil
import struct
import tempfile
import zlib

TEMP = Path(tempfile.mkdtemp())
FRAME = TEMP / "frame.png"


def write_png(path, width=8, height=8):
    raw = b"".join(b"\x00" + b"\xc8\x64\x32" * width for _ in range(height))

    def chunk(kind, data):
        body = kind + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xffffffff))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def fake_predict(image_path, action_name, amount, output_path, model_path=None):
    shutil.copy(image_path, output_path)
    return {"prediction_path": str(output_path), "action": action_name}


write_png(FRAME)
main.INITIAL_FRAME = FRAME
main.PREDICTION_DIR = TEMP / "predictions"
main.predict_next_frame = fake_predict
main.ACTION_TO_ID = {"MOVE_FORWARD": 0, "TURN_LEFT": 1, "TURN_RIGHT": 2,
                     "PICK_OBJECT": 3, "DROP_OBJECT": 4}

client = TestClient(main.app)


def fake_ai(action, parameters):
    return lambda *a, **k: {"valid": True, "action": action,
                            "parameters": parameters, "explanation": ""}


def post(text, action, parameters, **extra):
    with patch.object(main, "process_action", fake_ai(action, parameters)), \
         patch.object(main, "generate_simulation_explanation", lambda *a, **k: "ok"), \
         patch.object(main, "predict_environment_changes", lambda *a, **k: "text prediction"):
        return client.post("/action", json={"instruction": text, **extra}).json()


client.post("/reset")
home = client.get("/").json()
check("GET / tells if the image model and WebRTC are ready",
      "image_model" in home and "webrtc" in home)

answer = post("move", "MOVE_FORWARD", {"distance": 2})
check("/action: state is updated", answer["state"]["y"] == -2)
check("/action: text prediction is returned", answer["prediction"]["text"] == "text prediction")
check("/action: image path is returned (the screen needs prediction_path)",
      Path(answer["prediction"]["prediction_path"]).is_file())
check("/action: session_id and image_url are returned",
      "session_id" in answer and answer["image_url"].startswith("/frame/"))

frame = client.get(answer["image_url"])
check("/frame gives the picture", frame.status_code == 200 and frame.headers["content-type"] == "image/png")

# the screen sends its own image_path
initial = str(main.INITIAL_FRAME)
answer = post("turn", "TURN_LEFT", {}, image_path=initial)
check("/action with image_path from the screen works",
      answer["success"] and Path(answer["prediction"]["prediction_path"]).is_file())

# actions the image model does not know
answer = post("back", "MOVE_BACKWARD", {"distance": 1})
check("MOVE_BACKWARD: state works, no image, no crash",
      answer["success"] and "image_error" in answer["prediction"]
      and answer["prediction"]["text"] == "text prediction")
answer = post("stop", "STOP", {})
check("STOP: state works, no image, no crash", answer["success"] and "image_error" in answer["prediction"])

# missing picture file
answer = post("move", "MOVE_FORWARD", {"distance": 1}, image_path="does_not_exist.png")
check("Missing image file: the action is still done",
      answer["success"] and "image_error" in answer["prediction"])

# image model crashes
def broken_model(**kwargs):
    raise RuntimeError("model crashed")


with patch.object(main, "predict_next_frame", broken_model):
    answer = post("move", "MOVE_FORWARD", {"distance": 1})
check("Image model crash: the action is still done",
      answer["success"] and "Image prediction failed" in answer["prediction"]["image_error"])

# image model not installed
with patch.object(main, "predict_next_frame", None):
    answer = post("move", "MOVE_FORWARD", {"distance": 1})
check("No image model: the action is still done",
      answer["success"] and "not installed" in answer["prediction"]["image_error"])

# /control (image only)
answer = client.post("/control", json={"action": "TURN_LEFT", "amount": 0}).json()
check("/control: image prediction works", answer["success"] and "prediction_path" in answer["prediction"])
answer = client.post("/control", json={"action": "FLY", "amount": 1}).json()
check("/control: unknown action gives an error", answer["success"] is False)

# /reset with and without a body
check("/reset without body works", client.post("/reset").json()["success"])
answer = client.post("/reset", json={"session_id": "abc"}).json()
check("/reset with session_id works", answer["session_id"] == "abc")
check("/reset resets the state", client.get("/state").json()["y"] == 0)

# WebRTC when aiortc is missing
answer = client.post("/offer", json={"sdp": "x", "type": "offer"}).json()
check("/offer: gives a clear message if WebRTC is not installed",
      main.WEBRTC_READY or answer["success"] is False)

print()
print(f"Result: {passed} passed, {failed} failed")
