import math


WIDTH, HEIGHT = 480, 340
NEAR, FAR = 0.35, 90.0
F = 1 / math.tan(math.radians(18))
PROJECTION = (
    (F * HEIGHT / WIDTH, 0, 0, 0),
    (0, F, 0, 0),
    (0, 0, -(FAR + NEAR) / (FAR - NEAR), -2 * FAR * NEAR / (FAR - NEAR)),
    (0, 0, -1, 0),
)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def unit(v):
    length = math.hypot(*v) or 1
    return tuple(x / length for x in v)


def multiply(matrix, vector):
    return tuple(dot(row, vector) for row in matrix)


def rotation_matrices(angles):
    x, y, z = map(math.radians, angles)
    cx, cy, cz = map(math.cos, (x, y, z))
    sx, sy, sz = map(math.sin, (x, y, z))
    rx = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
    ry = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
    rz = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))
    return rx, ry, rz


def rotate(point, rotations):
    rx, ry, rz = rotations
    after_x = multiply(rx, point)
    after_y = multiply(ry, after_x)
    return multiply(rz, after_y)


def norm2d(p1, p2):
    return p1[1] - p2[1], p2[0] - p1[0]


def triangulate(face, vertices):
    if len(face) == 3:
        return [face]
    points = [sub(vertices[i], vertices[face[0]]) for i in face]
    edges = [cross(p, points[(i + 1) % len(points)]) for i, p in enumerate(points)]
    axis = max(range(3), key=lambda k: abs(sum(edge[k] for edge in edges)))
    flat = [tuple(x for k, x in enumerate(p) if k != axis) for p in points]

    def edge(a, b, p):
        return dot(norm2d(a, b), sub(p, a))

    area = sum(edge((0, 0), p, flat[(i + 1) % len(flat)]) for i, p in enumerate(flat))
    if abs(area) < 1e-12:
        return []
    sign = math.copysign(1, area)
    ring = list(range(len(face)))
    triangles = []
    while len(ring) > 3:
        for i, b in enumerate(ring):
            a, c = ring[i - 1], ring[(i + 1) % len(ring)]
            p, q, r = flat[a], flat[b], flat[c]
            if sign * edge(p, q, r) <= 1e-12:
                continue
            if any(
                min(sign * edge(p, q, flat[j]), sign * edge(q, r, flat[j]),
                    sign * edge(r, p, flat[j])) > 1e-12
                for j in ring if j not in (a, b, c)
            ):
                continue
            triangles.append((face[a], face[b], face[c]))
            ring.pop(i)
            break
        else:
            raise ValueError(f"Cannot triangulate OBJ face {face}")
    triangles.append(tuple(face[i] for i in ring))
    return triangles


def load_obj(filename):
    vertices, triangles = [], []
    group = "stone"
    with filename.open(encoding="utf-8") as file:
        for line in file:
            parts = line.partition("#")[0].split()
            if not parts:
                continue
            if parts[0] == "v":
                vertices.append(tuple(map(float, parts[1:4])))
            elif parts[0] == "g" and len(parts) > 1:
                group = parts[1]
            elif parts[0] == "f":
                indices = [int(token.split("/")[0]) for token in parts[1:]]
                indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                triangles.extend((tri, group) for tri in triangulate(indices, vertices))
    return vertices, triangles


def fit_and_place(vertices, target_size):
    bounds = [(min(axis), max(axis)) for axis in zip(*vertices)]
    midpoint = tuple((low + high) / 2 for low, high in bounds)
    scale = target_size / max(high - low for low, high in bounds)
    return [tuple(x * scale for x in sub(p, midpoint)) for p in vertices]


PALETTES = {
    "sky": ((13, 23, 36), (37, 62, 82)),
    "paving": ((15, 27, 42), (99, 123, 136)),
    "paving_alt": ((18, 31, 44), (115, 136, 140)),
    "stone": ((19, 33, 49), (108, 138, 150)),
    "trim": ((22, 39, 50), (135, 160, 163)),
    "foliage": ((10, 29, 30), (64, 104, 88)),
    "post": ((34, 25, 26), (233, 177, 106)),
    "globes": ((153, 65, 41), (255, 245, 194)),
}
PALETTE = bytes(round(a + (b - a) * step / 31)
                for lo, hi in PALETTES.values() for step in range(32) for a, b in zip(lo, hi))
RAMP = {name: i * 32 for i, name in enumerate(PALETTES)}
RAMP["arms"] = RAMP["post"]
BACKGROUND = b"".join(bytes([round(5 + 22 * y / HEIGHT)]) * WIDTH for y in range(HEIGHT))


def clip_depth(polygon, limit, sign):
    result = []
    for i, b in enumerate(polygon):
        a = polygon[i - 1]
        da, db = sign * (-a[2] - limit), sign * (-b[2] - limit)
        if (da < 0) != (db < 0):
            t = da / (da - db)
            result.append(tuple(x + t * (y - x) for x, y in zip(a, b)))
        if db >= 0:
            result.append(b)
    return result


def project(point):
    x, y, _, w = multiply(PROJECTION, (*point[:3], 1))
    q = 1 / w
    return (x * q + 1) * WIDTH / 2, (1 - y * q) * HEIGHT / 2, q, point[3] * q


def is_Inner(d1, d2, d3):
    # Dot products of the three edge normals with the pixel offsets, as in DL.py.
    return (d1 >= 0 and d2 >= 0 and d3 >= 0) or (d1 <= 0 and d2 <= 0 and d3 <= 0)


def plane(p1, p2, p3):
    a, b, c = cross(sub(p2, p1), sub(p3, p1))
    if abs(c) < 1e-10:
        return None
    d = -dot((a, b, c), p1)
    return -a / c, -b / c, -d / c


def getZ(coefficients, x, y):
    a, b, d = coefficients
    return a * x + b * y + d


def raster(p1, p2, p3, color, image, z_buffer):
    depth_plane = plane(p1[:3], p2[:3], p3[:3])
    if depth_plane is None:
        return
    min_x = max(0, math.floor(min(p1[0], p2[0], p3[0])))
    max_x = min(WIDTH - 1, math.ceil(max(p1[0], p2[0], p3[0])))
    min_y = max(0, math.floor(min(p1[1], p2[1], p3[1])))
    max_y = min(HEIGHT - 1, math.ceil(max(p1[1], p2[1], p3[1])))
    if min_x > max_x or min_y > max_y:
        return
    n12, n23, n31 = norm2d(p1, p2), norm2d(p2, p3), norm2d(p3, p1)
    shade_plane = plane(*(p[:2] + p[3:] for p in (p1, p2, p3)))
    for y in range(min_y, max_y + 1):
        py = y + 0.5
        row12, row23, row31 = (n12[1] * (py - p1[1]), n23[1] * (py - p2[1]), n31[1] * (py - p3[1]))
        for x in range(min_x, max_x + 1):
            px = x + 0.5
            d1 = n12[0] * (px - p1[0]) + row12
            d2 = n23[0] * (px - p2[0]) + row23
            d3 = n31[0] * (px - p3[0]) + row31
            if is_Inner(d1, d2, d3):
                z = getZ(depth_plane, px, py)
                index = y * WIDTH + x
                if z > z_buffer[index]:
                    z_buffer[index] = z
                    shade = getZ(shade_plane, px, py) / z
                    image[index] = color + round(31 * max(0, min(1, shade)))


def render_zbuffer(sample, lamp, lamp_faces, landscape, landscape_faces):
    center, angles = sample[2:5], sample[5:8]
    light, camera, view_angles = sample[8:11], sample[11:14], sample[14:17]
    rotations = rotation_matrices(angles)
    camera_rotation = rotation_matrices(view_angles)
    # Columns of the camera rotation become rows of its inverse, Rᵀ.
    view = tuple(rotate(axis, camera_rotation) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    lamp_world = [tuple(x + offset for x, offset in zip(rotate(p, rotations), center)) for p in lamp]
    image = bytearray(BACKGROUND)
    z_buffer = [-math.inf] * (WIDTH * HEIGHT)
    for vertices, faces in ((landscape, landscape_faces), (lamp_world, lamp_faces)):
        camera_points = [multiply(view, sub(p, camera)) for p in vertices]
        for (i, j, k), group in faces:
            a, b, c = vertices[i], vertices[j], vertices[k]
            normal = unit(cross(sub(b, a), sub(c, a)))
            if dot(normal, sub(camera, a)) < 0:
                normal = tuple(-n for n in normal)
            fill = 0.16 * max(0, dot(normal, (-0.50, 0.78, -0.36)))
            poly = []
            for index in (i, j, k):
                p = vertices[index]
                delta = sub(light, p)
                distance_squared = dot(delta, delta)
                direction = unit(delta)
                lambert = 1.12 * max(0, dot(normal, direction)) / (1 + 0.058 * distance_squared)
                if group == "globes":
                    shade = 0.68 + 0.29 * max(0, normal[1]) + 0.15 * lambert
                else:
                    specular = 0
                    if group in ("post", "arms"):
                        half = unit(tuple(x + y for x, y in zip(direction, unit(sub(camera, p)))))
                        specular = 0.42 * max(0, dot(normal, half)) ** 19 / (1 + 0.035 * distance_squared)
                    x, y, z = p
                    glow = 0.43 / (1 + 0.22 * (x * x + z * z + (y - 3.4) ** 2))
                    fog = 1 / (1 + 0.072 * max(0, math.hypot(x, z) - 2))
                    shade = 0.14 + (lambert + fill + specular + glow) * fog
                poly.append((*camera_points[index], shade))
            clipped = clip_depth(clip_depth(poly, NEAR, 1), FAR, -1)
            projected = [project(p) for p in clipped]
            for i in range(1, len(projected) - 1):
                raster(projected[0], projected[i], projected[i + 1], RAMP[group], image, z_buffer)
    return image
