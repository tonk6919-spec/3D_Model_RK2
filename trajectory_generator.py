import json
import math
from pathlib import Path

from scene_renderer import fit_and_place, load_obj, rotate, rotation_matrices, sub


ROOT = Path(__file__).resolve().parent
FRAME_COUNT, DELAY_CS = 72, 5
HEADER = (
    "frame", "t_s", "center_x", "center_y", "center_z",
    "object_x_deg", "object_y_deg", "object_z_deg",
    "light_x", "light_y", "light_z", "camera_x", "camera_y", "camera_z",
    "view_x_deg", "view_y_deg", "view_z_deg",
)


def round_trip_angles(frame):
    poses = ((0, 0, 0), (30, 0, 0), (30, 30, 0), (30, 30, 30),
             (30, 30, 0), (30, 0, 0), (0, 0, 0))
    segment, step = divmod(frame, FRAME_COUNT // 6)
    u = step / (FRAME_COUNT // 6)
    smooth = u * u * (3 - 2 * u)
    return tuple(a + (b - a) * smooth for a, b in zip(poses[segment], poses[segment + 1]))


def generate_trajectory(lamp, base_center):
    samples = []
    for frame in range(FRAME_COUNT):
        t = math.tau * frame / FRAME_COUNT
        angles = round_trip_angles(frame)
        rotations = rotation_matrices(angles)
        lowest = min(rotate(p, rotations)[1] for p in lamp)
        base_x, _, base_z = rotate(base_center, rotations)
        center = (-base_x, 0.48 - lowest, -base_z)
        light = (3.8 * math.cos(t + 0.8), 4.8 + 0.55 * math.sin(t),
                 2.6 + 2.6 * math.sin(t + 0.8))
        camera = (2.1 + 0.75 * math.cos(t), 3.25 + 0.24 * math.sin(t),
                  9.5 + 0.45 * math.sin(t))
        dx, dy, dz = sub((0, 2.45, 0), camera)
        view = (math.degrees(math.atan2(dy, math.hypot(dx, dz))),
                math.degrees(math.atan2(-dx, -dz)), 0)
        values = (frame, frame * DELAY_CS / 100, *center, *angles, *light, *camera, *view)
        samples.append(dict(zip(HEADER, (round(value, 8) for value in values))))
    return samples


def main():
    vertices, _ = load_obj(ROOT / "lamp.obj")
    lamp = fit_and_place(vertices, 4.5)
    lowest_y = min(p[1] for p in lamp)
    foot = [p for p in lamp if p[1] <= lowest_y + 1e-6]
    base_center = tuple(sum(axis) / len(foot) for axis in zip(*foot))
    samples = generate_trajectory(lamp, base_center)
    (ROOT / "trajectory.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    print(f"{len(samples)} samples written to trajectory.json")


if __name__ == "__main__":
    main()
