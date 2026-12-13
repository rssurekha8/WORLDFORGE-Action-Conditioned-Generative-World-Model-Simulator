
import re


class WorldSimulator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state = {
            "x": 0,
            "y": 0,
            "direction": "north",
            "holding": None
        }
        self.history = []
        return self.state.copy()

    def generate_simulation_explanation(self, action, parameters):
        if action == "MOVE_FORWARD":
            distance = parameters["distance"]
            return f"The robot moved forward by {distance} units."

        if action == "TURN_LEFT":
            return "The robot turned left."

        if action == "TURN_RIGHT":
            return "The robot turned right."

        if action == "PICK_OBJECT":
            return "The robot picked up an object."

        if action == "DROP_OBJECT":
            return "The robot dropped the object."

        return "The action was completed."

    def process_action(self, instruction, action_history=None):
        if not instruction or not instruction.strip():
            return {
                "success": False,
                "message": "Please enter an instruction."
            }

        text = instruction.lower().strip()
        action = None
        parameters = {}

        # Identify movement
        if any(word in text for word in ["forward", "ahead"]):
            action = "MOVE_FORWARD"

            numbers = re.findall(r"\d+", text)

            if not numbers:
                return {
                    "success": False,
                    "message": "Please specify the distance."
                }

            distance = int(numbers[0])

            if distance <= 0 or distance > 100:
                return {
                    "success": False,
                    "message": "Distance must be between 1 and 100."
                }

            parameters["distance"] = distance

        elif "left" in text and any(
            word in text for word in ["turn", "rotate"]
        ):
            action = "TURN_LEFT"

        elif "right" in text and any(
            word in text for word in ["turn", "rotate"]
        ):
            action = "TURN_RIGHT"

        elif "pick" in text or "grab" in text:
            action = "PICK_OBJECT"

        elif "drop" in text or "release" in text:
            action = "DROP_OBJECT"

        else:
            return {
                "success": False,
                "message": "I could not understand the instruction."
            }

        # Update robot state
        if action == "MOVE_FORWARD":
            distance = parameters["distance"]

            directions = {
                "north": (0, 1),
                "east": (1, 0),
                "south": (0, -1),
                "west": (-1, 0)
            }

            dx, dy = directions[self.state["direction"]]

            self.state["x"] += dx * distance
            self.state["y"] += dy * distance

        elif action == "TURN_LEFT":
            directions = ["north", "west", "south", "east"]
            current = directions.index(self.state["direction"])
            self.state["direction"] = directions[
                (current + 1) % 4
            ]

        elif action == "TURN_RIGHT":
            directions = ["north", "east", "south", "west"]
            current = directions.index(self.state["direction"])
            self.state["direction"] = directions[
                (current + 1) % 4
            ]

        elif action == "PICK_OBJECT":
            if self.state["holding"] is not None:
                return {
                    "success": False,
                    "message": "The robot is already holding an object."
                }

            self.state["holding"] = "object"

        elif action == "DROP_OBJECT":
            if self.state["holding"] is None:
                return {
                    "success": False,
                    "message": "The robot is not holding an object."
                }

            self.state["holding"] = None

        explanation = self.generate_simulation_explanation(
            action, parameters
        )

        result = {
            "success": True,
            "action": action,
            "parameters": parameters,
            "state": self.state.copy(),
            "explanation": explanation
        }

        self.history.append(result.copy())

        return result

    def get_state(self):
        return self.state.copy()

    def get_history(self):
        return self.history.copy()


# Simple default instance for testing and initial integration
simulator = WorldSimulator()


def process_action(instruction, action_history=None):
    return simulator.process_action(instruction, action_history)


def generate_simulation_explanation(action, parameters=None):
    return simulator.generate_simulation_explanation(
        action, parameters or {}
    )


def get_state():
    return simulator.get_state()


def get_history():
    return simulator.get_history()


def reset_simulation():
    return simulator.reset()
