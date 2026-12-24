
import asyncio
from pathlib import Path

from aiortc import (
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from av import VideoFrame
from PIL import Image
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
FRAME_DIR = ROOT / "data" / "frames"

FRAME_PATHS = sorted(
    FRAME_DIR.glob("episode_000_frame_*.png")
)


class WorldVideoTrack(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.frame_index = 0

    async def recv(self):
        pts, time_base = await self.next_timestamp()

        if not FRAME_PATHS:
            raise RuntimeError("No video frames found.")

        frame_path = FRAME_PATHS[
            self.frame_index % len(FRAME_PATHS)
        ]

        image = Image.open(frame_path).convert("RGB")
        image = image.resize((640, 480))

        video_array = np.array(image)

        video_frame = VideoFrame.from_ndarray(
            video_array,
            format="rgb24"
        )

        video_frame.pts = pts
        video_frame.time_base = time_base

        self.frame_index += 1

        return video_frame
