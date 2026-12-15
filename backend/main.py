from fastapi import FastAPI
from pydantic import BaseModel
from genai_module.action_processor import process_action
from genai_module.explanation_processor import generate_simulation_explanation

app = FastAPI()

START_STATE = {"x": 0, "y": 0, "direction": "north", "holding": None}
state = START_STATE.copy()
history = []

DIRECTIONS = ["north", "east", "south", "west"]
MOVES = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}

class ActionRequest(BaseModel):
    instruction: str

# Temporary simulation. Member 1's code will replace it.
def simulate(action, parameters):
    if action in ["MOVE_FORWARD", "MOVE_BACKWARD"]:
        steps = parameters["distance"]
        if action == "MOVE_BACKWARD":
            steps = -steps
        move_x, move_y = MOVES[state["direction"]]
        state["x"] += move_x * steps
        state["y"] += move_y * steps
    elif action in ["TURN_LEFT", "TURN_RIGHT"]:
        turn = -1 if action == "TURN_LEFT" else 1
        position = DIRECTIONS.index(state["direction"])
        state["direction"] = DIRECTIONS[(position + turn) % 4]
    elif action == "PICK_OBJECT":
        state["holding"] = parameters["object_name"]

@app.get("/")
def home():
    return {"message": "WorldForge backend is running"}

@app.post("/action")
def do_action(request: ActionRequest):
    result = process_action(request.instruction, history[-5:])
    if not result["valid"]:
        return {"success": False, "message": result["explanation"]}

    before = state.copy()
    simulate(result["action"], result["parameters"])
    history.append({"instruction": request.instruction,
                    "action": result["action"],
                    "parameters": result["parameters"]})

    explanation = generate_simulation_explanation(
        result["action"], result["parameters"],
        f"State before: {before}. State after: {state}")

    return {"success": True, "action": result["action"],
            "parameters": result["parameters"], "state": state,
            "explanation": explanation}

@app.get("/state")
def get_state():
    return state

@app.get("/history")
def get_history():
    return history

@app.post("/reset")
def reset():
    state.update(START_STATE)
    history.clear()
    return {"success": True, "state": state}