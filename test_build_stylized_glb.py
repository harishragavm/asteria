"""
ASTERIA — Prototype Full-Body Stylized Character GLB Generator
Tests building the complete stylized character mesh with head, hair, neck, torso, arms, shorts, legs, and shoes.
"""

import math
import struct
import json
import io
from PIL import Image

def build_fullbody_character_glb(character_name: str, texture_bytes: bytes) -> bytes:
    positions = []
    normals = []
    uvs = []
    colors = []
    indices = []

    target_mouth_open = []
    target_smile = []
    target_blink = []

    def add_ellipsoid(cx, cy, cz, rx, ry, rz, uv_u0, uv_v0, uv_u1, uv_v1,
                      lat_steps=12, lon_steps=16, is_head=False, back_tint=(0.85, 0.85, 0.85)):
        base_idx = len(positions) // 3

        for i in range(lat_steps + 1):
            v_frac = i / lat_steps
            phi = (v_frac - 0.5) * math.pi # -pi/2 to pi/2

            for j in range(lon_steps):
                u_frac = j / lon_steps
                theta = (u_frac - 0.5) * 2.0 * math.pi # -pi to pi

                # Coordinates
                nx = math.cos(phi) * math.sin(theta)
                ny = math.sin(phi)
                nz = math.cos(phi) * math.cos(theta)

                x = cx + rx * nx
                y = cy + ry * ny
                z = cz + rz * nz

                is_front = (nz > 0.05)

                # Facial depth contouring
                if is_head and is_front:
                    # Nose projection
                    if abs(nx) < 0.20 and -0.15 < ny < 0.20:
                        dist = math.sqrt((nx / 0.20) ** 2 + ((ny - 0.02) / 0.18) ** 2)
                        if dist < 1.0:
                            z += (1.0 - dist) * 0.12
                    # Jaw contour
                    if abs(nx) < 0.35 and -0.70 < ny < -0.25:
                        z += 0.05

                # Normals
                normals.extend([nx, ny, nz])

                # Positions
                positions.extend([round(x, 4), round(y, 4), round(z, 4)])

                # UVs: map front hemisphere to the specified UV box
                if is_front:
                    # Map [-1, 1] in nx to [uv_u0, uv_u1]
                    u = uv_u0 + (nx * 0.5 + 0.5) * (uv_u1 - uv_u0)
                    # Map [-1, 1] in ny to [uv_v1, uv_v0] (inverted for image Y)
                    v = uv_v1 - (ny * 0.5 + 0.5) * (uv_v1 - uv_v0)
                    col = (1.0, 1.0, 1.0)
                else:
                    # Back hemisphere: wrap slightly and use back_tint
                    u = uv_u0 + (0.5 + nx * 0.3) * (uv_u1 - uv_u0)
                    v = uv_v1 - (ny * 0.5 + 0.5) * (uv_v1 - uv_v0)
                    col = back_tint

                uvs.extend([round(max(0.0, min(1.0, u)), 4), round(max(0.0, min(1.0, v)), 4)])
                colors.extend(col)

                # Morph targets (speech blendshapes)
                if is_head and is_front and abs(nx) < 0.28 and -0.55 < ny < -0.15:
                    target_mouth_open.extend([0.0, -0.09, -0.03])
                else:
                    target_mouth_open.extend([0.0, 0.0, 0.0])

                if is_head and is_front and abs(nx) < 0.35 and -0.45 < ny < -0.10:
                    sx = 0.03 if nx > 0 else -0.03
                    target_smile.extend([sx, 0.03, 0.01])
                else:
                    target_smile.extend([0.0, 0.0, 0.0])

                if is_head and is_front and 0.08 < abs(nx) < 0.40 and 0.05 < ny < 0.35:
                    target_blink.extend([0.0, -0.035, 0.01])
                else:
                    target_blink.extend([0.0, 0.0, 0.0])

        # Indices
        for i in range(lat_steps):
            for j in range(lon_steps):
                next_j = (j + 1) % lon_steps
                p0 = base_idx + i * lon_steps + j
                p1 = base_idx + i * lon_steps + next_j
                p2 = base_idx + (i + 1) * lon_steps + j
                p3 = base_idx + (i + 1) * lon_steps + next_j
                indices.extend([p0, p2, p1])
                indices.extend([p1, p2, p3])

    def add_cylinder(cx, y0, y1, cz, rx, rz, uv_u0, uv_v0, uv_u1, uv_v1, steps=12, back_tint=(0.8, 0.8, 0.8)):
        base_idx = len(positions) // 3
        levels = 4
        for l in range(levels + 1):
            t = l / levels
            y = y0 + t * (y1 - y0)
            v = uv_v1 - t * (uv_v1 - uv_v0)
            for j in range(steps):
                angle = (j / steps) * 2.0 * math.pi
                nx = math.sin(angle)
                nz = math.cos(angle)
                x = cx + rx * nx
                z = cz + rz * nz

                positions.extend([round(x, 4), round(y, 4), round(z, 4)])
                normals.extend([round(nx, 4), 0.0, round(nz, 4)])

                u = uv_u0 + (nx * 0.5 + 0.5) * (uv_u1 - uv_u0)
                uvs.extend([round(max(0.0, min(1.0, u)), 4), round(max(0.0, min(1.0, v)), 4)])
                colors.extend(back_tint if nz < 0 else (1.0, 1.0, 1.0))

                target_mouth_open.extend([0.0, 0.0, 0.0])
                target_smile.extend([0.0, 0.0, 0.0])
                target_blink.extend([0.0, 0.0, 0.0])

        for l in range(levels):
            for j in range(steps):
                nj = (j + 1) % steps
                p0 = base_idx + l * steps + j
                p1 = base_idx + l * steps + nj
                p2 = base_idx + (l + 1) * steps + j
                p3 = base_idx + (l + 1) * steps + nj
                indices.extend([p0, p2, p1])
                indices.extend([p1, p2, p3])

    # 1. Head (Volumetric stylized head matching caricature proportions)
    # y: 0.22 to 0.82, centered at 0.52
    add_ellipsoid(cx=0.0, cy=0.52, cz=0.04, rx=0.34, ry=0.34, rz=0.30,
                  uv_u0=0.18, uv_v0=0.02, uv_u1=0.82, uv_v1=0.46,
                  lat_steps=14, lon_steps=18, is_head=True, back_tint=(0.35, 0.25, 0.20))

    # 2. Hair crest (Volumetric hair crown)
    add_ellipsoid(cx=0.0, cy=0.80, cz=-0.04, rx=0.30, ry=0.18, rz=0.26,
                  uv_u0=0.25, uv_v0=0.0, uv_u1=0.75, uv_v1=0.25,
                  lat_steps=10, lon_steps=14, is_head=False, back_tint=(0.30, 0.20, 0.15))

    # 3. Neck
    add_cylinder(cx=0.0, y0=0.14, y1=0.24, cz=0.0, rx=0.10, rz=0.10,
                 uv_u0=0.40, uv_v0=0.42, uv_u1=0.60, uv_v1=0.48, steps=10)

    # 4. Torso & Jersey (Chest, back, shoulders)
    # y: -0.25 to 0.16
    add_ellipsoid(cx=0.0, cy=-0.05, cz=0.02, rx=0.28, ry=0.22, rz=0.18,
                  uv_u0=0.22, uv_v0=0.44, uv_u1=0.78, uv_v1=0.70,
                  lat_steps=12, lon_steps=16, is_head=False, back_tint=(0.55, 0.75, 0.88))

    # 5. Left & Right Arms (Stylized crossed-arms pose)
    add_cylinder(cx=-0.26, y0=-0.20, y1=0.08, cz=0.04, rx=0.08, rz=0.08,
                 uv_u0=0.12, uv_v0=0.46, uv_u1=0.32, uv_v1=0.68, steps=8, back_tint=(0.8, 0.8, 0.8))
    add_cylinder(cx=0.26, y0=-0.20, y1=0.08, cz=0.04, rx=0.08, rz=0.08,
                 uv_u0=0.68, uv_v0=0.46, uv_u1=0.88, uv_v1=0.68, steps=8, back_tint=(0.8, 0.8, 0.8))

    # 6. Shorts / Pelvis
    # y: -0.48 to -0.24
    add_ellipsoid(cx=0.0, cy=-0.36, cz=0.0, rx=0.24, ry=0.14, rz=0.17,
                  uv_u0=0.25, uv_v0=0.68, uv_u1=0.75, uv_v1=0.80,
                  lat_steps=10, lon_steps=14, is_head=False, back_tint=(0.15, 0.15, 0.15))

    # 7. Left & Right Legs (Socks & calves)
    # Left leg
    add_cylinder(cx=-0.13, y0=-0.84, y1=-0.48, cz=0.0, rx=0.07, rz=0.07,
                 uv_u0=0.30, uv_v0=0.78, uv_u1=0.48, uv_v1=0.94, steps=8, back_tint=(0.6, 0.8, 0.9))
    # Right leg
    add_cylinder(cx=0.13, y0=-0.84, y1=-0.48, cz=0.0, rx=0.07, rz=0.07,
                 uv_u0=0.52, uv_v0=0.78, uv_u1=0.70, uv_v1=0.94, steps=8, back_tint=(0.6, 0.8, 0.9))

    # 8. Left & Right Shoes / Cleats
    add_ellipsoid(cx=-0.15, cy=-0.92, cz=0.05, rx=0.08, ry=0.06, rz=0.14,
                  uv_u0=0.22, uv_v0=0.90, uv_u1=0.46, uv_v1=1.0,
                  lat_steps=8, lon_steps=10, is_head=False, back_tint=(0.2, 0.2, 0.2))
    add_ellipsoid(cx=0.15, cy=-0.92, cz=0.05, rx=0.08, ry=0.06, rz=0.14,
                  uv_u0=0.54, uv_v0=0.90, uv_u1=0.78, uv_v1=1.0,
                  lat_steps=8, lon_steps=10, is_head=False, back_tint=(0.2, 0.2, 0.2))

    num_vertices = len(positions) // 3
    num_indices = len(indices)

    # Pack binaries
    pos_bytes = struct.pack(f'<{len(positions)}f', *positions)
    norm_bytes = struct.pack(f'<{len(normals)}f', *normals)
    uv_bytes = struct.pack(f'<{len(uvs)}f', *uvs)
    col_bytes = struct.pack(f'<{len(colors)}f', *colors)
    idx_bytes = struct.pack(f'<{num_indices}H', *indices)

    m_open_bytes = struct.pack(f'<{len(target_mouth_open)}f', *target_mouth_open)
    m_smile_bytes = struct.pack(f'<{len(target_smile)}f', *target_smile)
    m_blink_bytes = struct.pack(f'<{len(target_blink)}f', *target_blink)

    bin_buffer = (
        idx_bytes + pos_bytes + norm_bytes + uv_bytes + col_bytes +
        m_open_bytes + m_smile_bytes + m_blink_bytes
    )

    pad = (4 - (len(bin_buffer) % 4)) % 4
    bin_buffer += b'\x00' * pad
    img_offset = len(bin_buffer)
    img_len = len(texture_bytes)
    bin_buffer += texture_bytes

    o_idx = 0
    l_idx = len(idx_bytes)
    o_pos = o_idx + l_idx
    l_pos = len(pos_bytes)
    o_norm = o_pos + l_pos
    l_norm = len(norm_bytes)
    o_uv = o_norm + l_norm
    l_uv = len(uvs) * 4
    o_col = o_uv + l_uv
    l_col = len(colors) * 4
    o_m_open = o_col + l_col
    l_m_open = len(target_mouth_open) * 4
    o_m_smile = o_m_open + l_m_open
    l_m_smile = len(target_smile) * 4
    o_m_blink = o_m_smile + l_m_smile
    l_m_blink = len(target_blink) * 4

    gltf_json = {
        "asset": {"generator": "ASTERIA Stylized 3D Character Engine 4.0", "version": "2.0"},
        "scene": 0,
        "scenes": [{"name": f"{character_name}_Scene", "nodes": [0]}],
        "nodes": [{"name": f"{character_name}_Character", "mesh": 0, "translation": [0, 0, 0]}],
        "meshes": [{
            "name": f"{character_name}_Mesh",
            "primitives": [{
                "attributes": {"POSITION": 1, "NORMAL": 2, "TEXCOORD_0": 3, "COLOR_0": 4},
                "indices": 0,
                "material": 0,
                "targets": [{"POSITION": 5}, {"POSITION": 6}, {"POSITION": 7}]
            }],
            "weights": [0.0, 0.0, 0.0]
        }],
        "materials": [{
            "name": f"{character_name}_Material",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.04,
                "roughnessFactor": 0.55
            },
            "doubleSided": False
        }],
        "textures": [{"sampler": 0, "source": 0}],
        "images": [{"bufferView": 8, "mimeType": "image/jpeg"}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5123, "count": num_indices, "type": "SCALAR"},
            {"bufferView": 1, "byteOffset": 0, "componentType": 5126, "count": num_vertices, "type": "VEC3",
             "min": [-1.0, -1.0, -0.6], "max": [1.0, 1.05, 0.6]},
            {"bufferView": 2, "byteOffset": 0, "componentType": 5126, "count": num_vertices, "type": "VEC3"},
            {"bufferView": 3, "byteOffset": 0, "componentType": 5126, "count": num_vertices, "type": "VEC2"},
            {"bufferView": 4, "byteOffset": 0, "componentType": 5126, "count": num_vertices, "type": "VEC3"},
            {"bufferView": 5, "byteOffset": 0, "componentType": 5126, "count": num_vertices, "type": "VEC3",
             "min": [-0.15, -0.20, -0.1], "max": [0.15, 0.20, 0.1]},
            {"bufferView": 6, "byteOffset": 0, "componentType": 5126, "count": num_vertices, "type": "VEC3",
             "min": [-0.15, -0.20, -0.1], "max": [0.15, 0.20, 0.1]},
            {"bufferView": 7, "byteOffset": 0, "componentType": 5126, "count": num_vertices, "type": "VEC3",
             "min": [-0.15, -0.20, -0.1], "max": [0.15, 0.20, 0.1]}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": o_idx, "byteLength": l_idx, "target": 34963},
            {"buffer": 0, "byteOffset": o_pos, "byteLength": l_pos, "target": 34962},
            {"buffer": 0, "byteOffset": o_norm, "byteLength": l_norm, "target": 34962},
            {"buffer": 0, "byteOffset": o_uv, "byteLength": l_uv, "target": 34962},
            {"buffer": 0, "byteOffset": o_col, "byteLength": l_col, "target": 34962},
            {"buffer": 0, "byteOffset": o_m_open, "byteLength": l_m_open, "target": 34962},
            {"buffer": 0, "byteOffset": o_m_smile, "byteLength": l_m_smile, "target": 34962},
            {"buffer": 0, "byteOffset": o_m_blink, "byteLength": l_m_blink, "target": 34962},
            {"buffer": 0, "byteOffset": img_offset, "byteLength": img_len}
        ],
        "buffers": [{"byteLength": len(bin_buffer)}]
    }

    json_bytes = json.dumps(gltf_json, separators=(',', ':')).encode('utf-8')
    pad_json = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b' ' * pad_json

    pad_bin = (4 - (len(bin_buffer) % 4)) % 4
    bin_buffer += b'\x00' * pad_bin

    magic = 0x46546C67
    version = 2
    total_length = 12 + (8 + len(json_bytes)) + (8 + len(bin_buffer))

    header = struct.pack('<III', magic, version, total_length)
    chunk0_header = struct.pack('<II', len(json_bytes), 0x4E4F534A)
    chunk1_header = struct.pack('<II', len(bin_buffer), 0x004E4942)

    return header + chunk0_header + json_bytes + chunk1_header + bin_buffer

if __name__ == '__main__':
    # Test with Messi caricature
    raw_img = Image.open('backend/storage/uploads/messi assteria.jpg').convert('RGB')
    out_buf = io.BytesIO()
    raw_img.resize((512, 512), Image.Resampling.LANCZOS).save(out_buf, format='JPEG', quality=92)
    tex_bytes = out_buf.getvalue()

    glb = build_fullbody_character_glb('Messi_Stylized', tex_bytes)
    with open('backend/storage/models/test_messi_fullbody.glb', 'wb') as f:
        f.write(glb)
    print(f'Successfully built test_messi_fullbody.glb! Size: {len(glb)} bytes')
