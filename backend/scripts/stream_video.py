"""Stream a video file to the WebSocket inference server, frame by frame, like a webcam client would.

Each frame is JPEG-encoded and sent to /ws/infer at the given frame rate; predictions are printed.

Usage:
    python scripts/stream_video.py <path/to/video.mp4> [--url ws://localhost:8000/ws/infer] [--fps 30]
        [--origin http://localhost:5173]   # send an Origin header (to test the allowlist / frontend proxy)
"""

import argparse
import asyncio
import json

import cv2
import websockets


async def stream_video(video_path, url, target_fps, hold_last_frame=0, origin=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_interval = 1.0 / target_fps

    async with websockets.connect(url, max_size=10 * 1024 * 1024, origin=origin) as ws:
        print(f"Connected to {url}, streaming {video_path}")

        async def receiver():
            try:
                async for message in ws:
                    data = json.loads(message)
                    if data["type"] == "prediction":
                        mark = "✓" if data["is_confident"] else "⚠"
                        print(f"  [PREDICTION] {mark} {data['class_name']}  "
                              f"({data['confidence']:.1%}, confident={data['is_confident']})")
                    elif data["type"] == "error":
                        print(f"  [ERROR] {data['message']}")
                    # "status" arrives for every frame: not printed, it would flood the output
            except websockets.ConnectionClosed as e:
                if e.rcvd is not None and e.rcvd.code != 1000:
                    print(f"  [CLOSED] code={e.rcvd.code} reason={e.rcvd.reason!r}")

        recv_task = asyncio.create_task(receiver())

        def encode(frame):
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return encoded.tobytes() if ok else None

        n_frames = 0
        last_frame = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            last_frame = frame
            payload = encode(frame)
            if payload is None:
                continue
            await ws.send(payload)
            n_frames += 1
            await asyncio.sleep(frame_interval)
        cap.release()

        if hold_last_frame > 0 and last_frame is not None:
            print(f"Repeating the last frame {hold_last_frame} times (simulates holding still after the sign)...")
            payload = encode(last_frame)
            for _ in range(hold_last_frame):
                await ws.send(payload)
                n_frames += 1
                await asyncio.sleep(frame_interval)

        print(f"\nSent {n_frames} frames, waiting 1 s for remaining results...")
        await asyncio.sleep(1.0)
        recv_task.cancel()

    print("Connection closed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video_path")
    parser.add_argument("--url", default="ws://localhost:8000/ws/infer")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--hold-last-frame", type=int, default=20,
                        help="Repeat the last frame N times to simulate the user holding still after the sign. "
                             "Dataset clips end right as the sign ends, unlike real webcam use, so without "
                             "this the server may never see the pause that ends a gesture.")
    parser.add_argument("--origin", default=None,
                        help="Send this Origin header (e.g. http://localhost:5173). Default: none, like a "
                             "non-browser client.")
    args = parser.parse_args()

    asyncio.run(stream_video(args.video_path, args.url, args.fps, args.hold_last_frame, args.origin))


if __name__ == "__main__":
    main()
