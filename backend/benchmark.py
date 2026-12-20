"""Latency benchmark for WorldForge backend (Member C).
It measures only the fast parts: the simulation (apply_action)
and POST /step. It does NOT include Gemini, so POST /action is not measured.
Run:  python benchmark.py
"""
import time
from fastapi.testclient import TestClient
import main
from state_manager import apply_action

TARGET_MS = 15
RUNS = 1000


def report(name, times):
    times = sorted(times)
    average = sum(times) / len(times)
    p95 = times[int(len(times) * 0.95) - 1]
    worst = times[-1]
    verdict = "UNDER" if p95 < TARGET_MS else "OVER"
    print(f"{name}: average {average:.3f} ms, p95 {p95:.3f} ms, "
          f"worst {worst:.3f} ms -> {verdict} {TARGET_MS} ms target")


# 1. Simulation only
state = {"x": 0, "y": 0, "direction": "NORTH", "holding": None}
times = []
for _ in range(RUNS):
    begin = time.perf_counter()
    apply_action(state, "MOVE_FORWARD", {"distance": 1})
    times.append((time.perf_counter() - begin) * 1000)
report("apply_action (simulation only)", times)

# 2. Full POST /step call (through the FastAPI app, on this computer)
client = TestClient(main.app)
client.post("/reset")
times = []
for _ in range(RUNS):
    begin = time.perf_counter()
    client.post("/step", json={"action": "TURN_LEFT", "parameters": {}})
    times.append((time.perf_counter() - begin) * 1000)
report("POST /step (full call)", times)

print()
print("Note: POST /action uses Gemini over the internet, so it takes seconds.")
print("This benchmark runs on one computer without a real network.")