
DIRECTIONS = ["NORTH", "EAST", "SOUTH", "WEST"]


def apply_action(current_state, action, parameters=None):

    if parameters is None:
        parameters = {}

    new_state = current_state.copy()
    action = action.upper()

    x = new_state["x"]
    y = new_state["y"]
    direction = new_state["direction"]
    holding = new_state["holding"]

    direction_index = DIRECTIONS.index(direction)

    if action == "MOVE_FORWARD":
        distance = parameters.get("distance", parameters.get("amount", 1))
        if distance < 0:
            raise ValueError("Distance cannot be negative")

        if direction == "NORTH":
            y -= distance
        elif direction == "EAST":
            x += distance
        elif direction == "SOUTH":
            y += distance
        elif direction == "WEST":
            x -= distance

    elif action == "MOVE_BACKWARD":
        distance = parameters.get("distance", parameters.get("amount", 1))
        if distance < 0:
            raise ValueError("Distance cannot be negative")

        if direction == "NORTH":
            y += distance
        elif direction == "EAST":
            x -= distance
        elif direction == "SOUTH":
            y -= distance
        elif direction == "WEST":
            x += distance

    elif action == "TURN_LEFT":
        direction = DIRECTIONS[(direction_index - 1) % 4]

    elif action == "TURN_RIGHT":
        direction = DIRECTIONS[(direction_index + 1) % 4]

    elif action == "PICK_OBJECT":
        if holding is not None:
            raise ValueError("Robot is already holding an object")
        holding = parameters.get("object_name", "object")

    elif action == "DROP_OBJECT":
        if holding is None:
            raise ValueError("Robot is not holding any object")
        holding = None

    elif action == "STOP":
        pass

    else:
        raise ValueError(f"Unsupported action: {action}")

    new_state["x"] = x
    new_state["y"] = y
    new_state["direction"] = direction
    new_state["holding"] = holding

    return new_state
