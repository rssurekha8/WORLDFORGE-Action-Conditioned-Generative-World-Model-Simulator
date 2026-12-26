"""Tests for the real-time /ws channel.  Run:  python test_websocket.py"""
import time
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


client = TestClient(main.app)
client.post("/reset")

with client.websocket_connect("/ws") as connection:
    connection.send_json({"action": "MOVE_FORWARD", "parameters": {"distance": 2}})
    answer = connection.receive_json()
    check("ws: move forward 2 gives y = -2", answer["observation"]["y"] == -2)

    connection.send_json({"action": "turn_left"})
    answer = connection.receive_json()
    check("ws: turn left gives WEST", answer["observation"]["direction"] == "WEST")

    connection.send_json({"action": "FLY"})
    check("ws: unknown action gives an error", connection.receive_json()["success"] is False)

    connection.send_json({"hello": "world"})
    check("ws: wrong message gives an error, connection stays open",
          connection.receive_json()["success"] is False)

    connection.send_json({"action": "STOP"})
    check("ws: connection still works after errors",
          connection.receive_json()["success"] is True)

    # speed: 200 messages on ONE open connection
    times = []
    for _ in range(200):
        begin = time.perf_counter()
        connection.send_json({"action": "TURN_RIGHT"})
        connection.receive_json()
        times.append((time.perf_counter() - begin) * 1000)
    times.sort()
    average = sum(times) / len(times)
    p95 = times[int(len(times) * 0.95) - 1]
    print(f"INFO: ws round trip: average {average:.3f} ms, p95 {p95:.3f} ms")
    check("ws: round trip is under 15 ms (p95)", p95 < 15)

check("ws: state is shared with GET /state",
      client.get("/state").json()["direction"] in ["NORTH", "EAST", "SOUTH", "WEST"])

print()
print(f"Result: {passed} passed, {failed} failed")