import json
import math
import struct
from pathlib import Path

from scene_renderer import HEIGHT, PALETTE, WIDTH, fit_and_place, load_obj, render_zbuffer
from trajectory_generator import DELAY_CS, HEADER


def lzw(pixels):
    clear, end = 256, 257
    result = bytearray()
    bits = size = 0

    def emit(code):
        nonlocal bits, size
        bits |= code << size
        size += 9
        while size >= 8:
            result.append(bits & 255)
            bits >>= 8
            size -= 8

    dictionary = {}
    next_code = 258
    prefix = pixels[0]
    emit(clear)
    for symbol in pixels[1:]:
        key = (prefix, symbol)
        if key in dictionary:
            prefix = dictionary[key]
            continue
        emit(prefix)
        if next_code < 511:
            dictionary[key] = next_code
            next_code += 1
        else:
            # Reset while codes still fit in nine bits.
            emit(clear)
            dictionary.clear()
            next_code = 258
        prefix = symbol
    emit(prefix)
    emit(end)
    if size:
        result.append(bits & 255)
    return result


def write_gif(path, width, height, palette, frames, delay):
    temporary = path.with_suffix(".gif.tmp")
    with temporary.open("wb") as file:
        file.write(b"GIF89a" + struct.pack("<HHBBB", width, height, 0xf7, 0, 0) + palette)
        file.write(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")
        for pixels in frames:
            file.write(b"\x21\xf9\x04\x04" + struct.pack("<H", delay) + b"\x00\x00")
            file.write(b"\x2c" + struct.pack("<HHHHBB", 0, 0, width, height, 0, 8))
            data = lzw(pixels)
            for start in range(0, len(data), 255):
                block = data[start:start + 255]
                file.write(bytes([len(block)]) + block)
            file.write(b"\x00")
        file.write(b"\x3b")
    temporary.replace(path)


def main():
    root = Path(__file__).resolve().parent
    vertices, lamp_faces = load_obj(root / "lamp.obj")
    landscape, landscape_faces = load_obj(root / "landscape.obj")
    lamp = fit_and_place(vertices, 4.5)
    data = json.loads((root / "trajectory.json").read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("trajectory.json must contain a nonempty array of frames")
    samples = []
    for frame, record in enumerate(data):
        if not isinstance(record, dict) or set(record) != set(HEADER):
            raise ValueError(f"Unexpected fields in frame {frame}")
        values = tuple(record[key] for key in HEADER)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise ValueError(f"Expected finite numbers in frame {frame}")
        if values[0] != frame or not math.isclose(values[1], frame * DELAY_CS / 100, abs_tol=1e-8):
            raise ValueError(f"Incorrect frame number or time in frame {frame}")
        samples.append(values)
    frames = (render_zbuffer(row, lamp, lamp_faces, landscape, landscape_faces) for row in samples)
    write_gif(root / "lamp_animation.gif", WIDTH, HEIGHT, PALETTE, frames, DELAY_CS)
    print(f"{len(samples)} frames written to lamp_animation.gif")


if __name__ == "__main__":
    main()
