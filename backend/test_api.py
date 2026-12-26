"""API tests for WorldForge backend (Member C).
They test all FastAPI routes. Gemini is replaced by fake answers,
so the tests need no internet and no API key.
Run:  python test_api.py
"""
from unittest.mock import patch
from fastapi.testclient import TestClient
import main

client = TestClient(main.app)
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


def fake_ai(action, parameters, valid=True, message=""):
    return lambda *args, **kwargs: {"valid": valid, "action": action,
                                     "parameters": parameters,
                                     "explanation": message}


def post_action(text, ai):
    with patch.object(main, "process_action", ai), \
         patch.object(main, "generate_simulation_explanation",
                      lambda *a, **k: "fake explanation"), \
         patch.object(main, "predict_environment_changes",
                      lambda *a, **k: "fake prediction"):
        return client.post("/action", json={"instruction": text}).json()


# ---- Home, reset, state, history ----
check("GET / works", client.get("/").json()["message"] == "WorldForge backend is running")
reset_answer = client.post("/reset").json()
check("POST /reset works", reset_answer["success"] and reset_answer["state"]["x"] == 0)
check("GET /state works", client.get("/state").json()["direction"] == "NORTH")
check("GET /history starts empty", client.get("/history").json() == [])

# ---- POST /step ----
answer = client.post("/step", json={"action": "MOVE_FORWARD", "parameters": {"distance": 2}}).json()
check("POST /step moves forward 2 (y = -2)", answer["observation"]["y"] == -2)
check("POST /step gives reward, done and info",
      all(key in answer for key in ["reward", "done", "info", "latency_ms"]))
answer = client.post("/step", json={"action": "turn_left"}).json()
check("POST /step accepts small letters", answer["observation"]["direction"] == "WEST")
answer = client.post("/step", json={"action": "FLY"}).json()
check("POST /step rejects an unknown action", answer["success"] is False)
answer = client.post("/step", json={"action": "MOVE_FORWARD", "parameters": {"distance": "far"}}).json()
check("POST /step rejects a text distance", answer["success"] is False)
answer = client.post("/step", json={"action": "MOVE_FORWARD", "parameters": {"distance": -1}}).json()
check("POST /step rejects a negative distance", answer["success"] is False)
answer = client.post("/step", json={"action": "DROP_OBJECT"}).json()
check("POST /step: drop with empty hands gives an error", answer["success"] is False)
check("GET /history saved the step actions", len(client.get("/history").json()) == 2)

# ---- POST /action (with fake AI) ----
client.post("/reset")
answer = post_action("move forward 3", fake_ai("MOVE_FORWARD", {"distance": 3}))
check("POST /action: success", answer["success"] is True)
check("POST /action: state changed (y = -3)", answer["state"]["y"] == -3)
check("POST /action: explanation is returned", answer["explanation"] == "fake explanation")
check("POST /action: prediction is a dictionary with text", answer["prediction"]["text"] == "fake prediction")
check("POST /action: latency is returned", "latency_ms" in answer)

answer = post_action("pick the box", fake_ai("PICK_OBJECT", {"object_name": "box"}))
check("POST /action: pick works", answer["state"]["holding"] == "box")
answer = post_action("pick the box", fake_ai("PICK_OBJECT", {"object_name": "box"}))
check("POST /action: pick twice gives an error", answer["success"] is False)

answer = post_action("go", fake_ai(None, {}, valid=False, message="Please specify the distance."))
check("POST /action: invalid instruction gives the message",
      answer == {"success": False, "message": "Please specify the distance."})

answer = client.post("/action", json={"instruction": "   "}).json()
check("POST /action: empty instruction gives an error", answer["success"] is False)

# prediction error must not undo the action
def broken_prediction(*args, **kwargs):
    raise RuntimeError("Gemini is busy")

client.post("/reset")
with patch.object(main, "process_action", fake_ai("MOVE_FORWARD", {"distance": 1})), \
     patch.object(main, "generate_simulation_explanation", lambda *a, **k: "ok"), \
     patch.object(main, "predict_environment_changes", broken_prediction):
    answer = client.post("/action", json={"instruction": "move"}).json()
check("Prediction error does not undo the action",
      answer["success"] is True and answer["state"]["y"] == -1)
check("Prediction error is shown as text",
      "Prediction failed" in answer["prediction"]["text"])

# the screen sends image_path: it must not break the API
with patch.object(main, "process_action", fake_ai("STOP", {})), \
     patch.object(main, "generate_simulation_explanation", lambda *a, **k: "ok"), \
     patch.object(main, "predict_environment_changes", lambda *a, **k: "ok"):
    answer = client.post("/action", json={"instruction": "stop", "image_path": "a.png"}).json()
check("POST /action accepts image_path from the screen", answer["success"] is True)

print()
print(f"Result: {passed} passed, {failed} failed")