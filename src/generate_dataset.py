
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

FRAMES_DIR = ROOT / "data" / "frames"
CSV_PATH = ROOT / "data" / "actions.csv"

IMAGE_SIZE = 64
GRID_SIZE = 8
CELL_SIZE = IMAGE_SIZE // GRID_SIZE

NUM_EPISODES = 100

DIRECTIONS = ["north", "east", "south", "west"]

ACTIONS = [
    ("MOVE_FORWARD", 2),
    ("PICK_OBJECT", 0),
    ("TURN_RIGHT", 0),
    ("MOVE_FORWARD", 1),
    ("TURN_LEFT", 0),
    ("MOVE_FORWARD", 1),
    ("DROP_OBJECT", 0),
]


# ==========================================
# DRAW WAREHOUSE
# ==========================================

def draw_warehouse(robot, direction, obj, holding, frame_path):

    image = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        "#eeeeee"
    )

    draw = ImageDraw.Draw(image)

    # Floor grid
    for i in range(GRID_SIZE + 1):

        position = i * CELL_SIZE

        draw.line(
            (position, 0, position, IMAGE_SIZE),
            fill="#cccccc"
        )

        draw.line(
            (0, position, IMAGE_SIZE, position),
            fill="#cccccc"
        )

    # Shelves
    draw.rectangle(
        (1, 1, 7, 15),
        fill="#98734d"
    )

    draw.rectangle(
        (57, 1, 63, 15),
        fill="#98734d"
    )

    # Draw object when not held
    if obj is not None and not holding:

        ox, oy = obj

        cx = ox * CELL_SIZE + CELL_SIZE // 2
        cy = oy * CELL_SIZE + CELL_SIZE // 2

        draw.rectangle(
            (cx - 3, cy - 3, cx + 3, cy + 3),
            fill="#e6a23c"
        )

    # Draw robot
    rx, ry = robot

    cx = rx * CELL_SIZE + CELL_SIZE // 2
    cy = ry * CELL_SIZE + CELL_SIZE // 2

    draw.ellipse(
        (cx - 3, cy - 3, cx + 3, cy + 3),
        fill="#2471c8"
    )

    # Direction indicator
    offsets = {
        "north": (0, -3),
        "east": (3, 0),
        "south": (0, 3),
        "west": (-3, 0)
    }

    dx, dy = offsets[direction]

    draw.ellipse(
        (
            cx + dx - 1,
            cy + dy - 1,
            cx + dx + 1,
            cy + dy + 1
        ),
        fill="white"
    )

    # Object carried by robot
    if holding:

        draw.rectangle(
            (cx + 2, cy - 5, cx + 5, cy - 2),
            fill="#e6a23c"
        )

    image.save(frame_path)


# ==========================================
# CREATE VALID RANDOM STARTING POSITIONS
# ==========================================

def create_starting_position():

    direction = random.choice(DIRECTIONS)

    if direction == "north":

        x = random.randint(1, 5)
        y = random.randint(3, 5)

        obj = (x, y - 2)

    elif direction == "east":

        x = random.randint(1, 4)
        y = random.randint(1, 6)

        obj = (x + 2, y)

    elif direction == "south":

        x = random.randint(2, 6)
        y = random.randint(1, 4)

        obj = (x, y + 2)

    else:  # west

        x = random.randint(3, 6)
        y = random.randint(1, 6)

        obj = (x - 2, y)

    robot = (x, y)

    return robot, direction, obj


# ==========================================
# EXECUTE ROBOT ACTION
# ==========================================

def execute_action(robot, direction, obj, holding, action, amount):

    movements = {
        "north": (0, -1),
        "east": (1, 0),
        "south": (0, 1),
        "west": (-1, 0)
    }

    if action == "MOVE_FORWARD":

        dx, dy = movements[direction]

        new_x = robot[0] + dx * amount
        new_y = robot[1] + dy * amount

        if not (
            0 <= new_x < GRID_SIZE
            and 0 <= new_y < GRID_SIZE
        ):

            raise ValueError(
                "Robot moved outside warehouse boundaries."
            )

        robot = (new_x, new_y)

    elif action == "TURN_LEFT":

        direction = DIRECTIONS[
            (DIRECTIONS.index(direction) - 1) % 4
        ]

    elif action == "TURN_RIGHT":

        direction = DIRECTIONS[
            (DIRECTIONS.index(direction) + 1) % 4
        ]

    elif action == "PICK_OBJECT":

        if robot == obj and not holding:

            holding = True

        else:

            raise ValueError(
                "Robot cannot pick up object at this position."
            )

    elif action == "DROP_OBJECT":

        if holding:

            obj = robot
            holding = False

        else:

            raise ValueError(
                "Robot is not holding an object."
            )

    return robot, direction, obj, holding


# ==========================================
# GENERATE DATASET
# ==========================================

def create_dataset():

    FRAMES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CSV_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove old generated PNG images
    for old_frame in FRAMES_DIR.glob("*.png"):
        old_frame.unlink()

    rows = []

    random.seed(42)

    for episode in range(NUM_EPISODES):

        robot, direction, obj = create_starting_position()

        holding = False

        for step, (action, amount) in enumerate(ACTIONS):

            current_name = (
                f"episode_{episode:03d}_frame_{step:02d}.png"
            )

            next_name = (
                f"episode_{episode:03d}_frame_{step + 1:02d}.png"
            )

            current_path = FRAMES_DIR / current_name
            next_path = FRAMES_DIR / next_name

            # Save current frame
            draw_warehouse(
                robot,
                direction,
                obj,
                holding,
                current_path
            )

            # Execute action
            robot, direction, obj, holding = execute_action(
                robot,
                direction,
                obj,
                holding,
                action,
                amount
            )

            # Save next frame
            draw_warehouse(
                robot,
                direction,
                obj,
                holding,
                next_path
            )

            # Save training information
            rows.append({
                "episode_id": episode,
                "current_frame": current_name,
                "next_frame": next_name,
                "action": action,
                "amount": amount
            })

        if holding:
            raise ValueError(
                f"Episode {episode} did not drop the object."
            )

    # Save CSV
    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "episode_id",
                "current_frame",
                "next_frame",
                "action",
                "amount"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    # Display results
    image_count = len(
        list(FRAMES_DIR.glob("*.png"))
    )

    print("\n================================")
    print("WORLD FORGE DATASET GENERATED")
    print("================================")

    print("Episodes:", NUM_EPISODES)
    print("Training pairs:", len(rows))
    print("Generated images:", image_count)

    print("\nAction distribution:")

    for action in sorted(
        set(row["action"] for row in rows)
    ):

        count = sum(
            row["action"] == action
            for row in rows
        )

        print(f"{action}: {count}")

    print("\nAction amount examples:")

    for row in rows[:7]:

        print(
            row["action"],
            "->",
            row["amount"]
        )

    print("\nFrames folder:", FRAMES_DIR)
    print("CSV file:", CSV_PATH)

    print("\nDataset generation completed successfully!")


if __name__ == "__main__":
    create_dataset()
