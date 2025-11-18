import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def normalize_frames(frames, n=0.5, p=0.3, b=0.5, eps=1e-8):
    arr = np.clip(np.asarray(frames, dtype=np.float32), eps, None)
    tmax = arr.max()
    norm = ((arr**p / (tmax**p)) * (2 * n) - n + b).tolist()
    return norm, float(tmax)


def frame_to_data_uri(frame: np.ndarray) -> str:
    frame = np.asarray(frame)
    if frame.ndim != 2:
        raise ValueError("frame must be 2D")
    vmin, vmax = frame.min(), frame.max()
    if vmax <= vmin:
        frame = np.zeros_like(frame)
    else:
        frame = (frame - vmin) / (vmax - vmin)
    img = Image.fromarray((frame * 255).astype("uint8"), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def num_token(value: float, sig_digits: int = 3) -> str:
    if value == 0:
        base, exp = 0, 0
    else:
        exp = int(math.floor(math.log10(abs(value))))
        base = round(value / (10 ** exp), sig_digits - 1)
    base_str = str(base).replace(".", "")
    return f"<|FP{base_str}/{exp}|>"


def build_sample(matrix, times, data_type, input_len, output_len, start, x, y, x_range, y_range):
    total = input_len + output_len
    frames = [matrix[data_type][start + idx] for idx in range(total)]
    in_frames = np.stack(frames[:input_len])
    out_frames = frames[input_len:]

    def pick_value(idx):
        value = frames[idx][x, y].item()
        if value <= 0:
            value = np.random.uniform(1e-6, 1e-4)
        return value

    hist_values = [pick_value(idx) for idx in range(input_len)]
    fut_values = [pick_value(idx) for idx in range(input_len, total)]
    hist_tokens = [num_token(val) for val in hist_values]
    fut_tokens = [num_token(val) for val in fut_values]
    norm_frames, tmax = normalize_frames(in_frames)

    in_text = (
        f"You need to predict the traffic data of the next {output_len} frames based on the past "
        f"{input_len} frames of traffic data.\n"
        f"The input traffic data is a two-dimensional grid ({matrix[data_type].shape[1]}, "
        f"{matrix[data_type].shape[2]}) that has already been embedded in the above images context.\n"
        f"You are required to predict the traffic data at one specific point, with coordinates ({x}, {y}).\n"
        f"Data type: {data_type}\n"
        f"Input Time range: {times[start]} -> {times[start + input_len - 1]}\n"
        f"Coordinates of the data point to predict: ({x}, {y}).\n"
        f"Normalization parameters of the input traffic data grid: max_num = {tmax}, n = 0.5, p = 0.3, b = 0.5\n"
        "Historical data of the prediction point (in chronological order):\n"
        "[" + "".join(hist_tokens) + "]"
    )

    solution = "[" + "".join(fut_tokens) + "]"
    out_cube = np.stack(out_frames)
    roi = out_cube[:, x_range[0]:x_range[1], y_range[0]:y_range[1]]
    label_mean = float(roi.mean())
    label_ptp = float(np.ptp(roi))
    solution += f"global:<|mean={label_mean}|> <|ptp={label_ptp}|>"

    images = [frame_to_data_uri(frame) for frame in norm_frames]
    image_tokens = "<image>" * len(images)
    sample = {
        "messages": [
            {"role": "user", "content": f"{image_tokens}{in_text}"},
        ],
        "images": images,
        "solution": solution,
    }
    return sample, hist_values + fut_values


def load_pt(path: Path):
    data = torch.load(path, map_location="cpu")
    tensors = {k: (v.numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in data["tensors"].items()}
    times = data["all_times"]
    return tensors, times


def build_jsonl(pt_path, ratio, out_path, data_type, input_len, output_len, x_range, y_range):
    tensors, times = load_pt(pt_path)
    matrix = tensors[data_type]
    total_steps = matrix.shape[0]
    max_steps = max(input_len + output_len, int(total_steps * ratio))
    max_steps = min(max_steps, total_steps)
    step_len = input_len + output_len
    samples = []
    for start in range(0, max_steps - step_len + 1, step_len):
        for x in range(x_range[0], x_range[1]):
            for y in range(y_range[0], y_range[1]):
                sample, values = build_sample(
                    {data_type: matrix},
                    times,
                    data_type,
                    input_len,
                    output_len,
                    start,
                    x,
                    y,
                    x_range,
                    y_range,
                )
                if not values:
                    continue
                samples.append(sample)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Saved {len(samples)} samples to {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Build GRPO JSONL from cached pt file.")
    parser.add_argument("--input_pt", type=Path, required=True, help="Path to data/processed/*.pt")
    parser.add_argument("--ratio", type=float, default=1.0, help="Portion of time steps to use for training (0-1]")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--data_type", default="internet", help="Channel key (default: internet)")
    parser.add_argument("--input_len", type=int, default=12)
    parser.add_argument("--output_len", type=int, default=20)
    parser.add_argument("--x_start", type=int, default=45)
    parser.add_argument("--x_end", type=int, default=55)
    parser.add_argument("--y_start", type=int, default=45)
    parser.add_argument("--y_end", type=int, default=55)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.input_pt.exists():
        raise FileNotFoundError(args.input_pt)
    if not (0 < args.ratio <= 1):
        raise ValueError("ratio must be within (0,1]")
    build_jsonl(
        pt_path=args.input_pt,
        ratio=args.ratio,
        out_path=args.output,
        data_type=args.data_type,
        input_len=args.input_len,
        output_len=args.output_len,
        x_range=(args.x_start, args.x_end),
        y_range=(args.y_start, args.y_end),
    )
