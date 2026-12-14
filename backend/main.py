from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# The data we expect from the user
class ActionRequest(BaseModel):
    instruction: str

@app.get("/")
def home():
    return {"message": "WorldForge backend is running"}

@app.post("/action")
def do_action(request: ActionRequest):
    # If the instruction is empty, send an error message
    if request.instruction.strip() == "":
        return {"success": False, "message": "Please enter an instruction."}

    # Dummy answer (the real AI will come later)
    return {
        "success": True,
        "action": "MOVE_FORWARD",
        "parameters": {"distance": 2},
        "state": {"x": 0, "y": 2, "direction": "north", "holding": None},
        "explanation": "Dummy answer: the robot moved forward by 2 units."
    }