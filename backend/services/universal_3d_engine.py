"""
ASTERIA — Universal 3D Engine Interface & Strict GLB Geometry Validator
Delegates all character generation strictly to the neural subject-specific reconstruction engine.
Contains zero primitive templates, zero ellipsoids/cylinders, and zero dummy base meshes.
"""

import json
import struct
from typing import Dict, Any, List, Optional, Tuple

from services.reconstruction_engine import analyze_subject, generate_character_3d

RECOGNIZED_FACIAL_MORPH_TARGETS = frozenset(
    {
        "jawopen",
        "mouthopen",
        "mouthsmile",
        "eyeblinkleft",
        "eyeblinkright",
        "eyeblink",
        "viseme_a",
        "viseme_e",
        "viseme_i",
        "viseme_o",
        "viseme_u",
        "viseme_aa",
    }
)


def classify_subject(photo_bytes: bytes) -> Dict[str, Any]:
    """Classifies the uploaded photograph/illustration subject (human, cartoon, animal, mascot)."""
    return analyze_subject(photo_bytes)


def generate_universal_3d_character(
    character_name: str,
    photo_bytes: bytes,
    category: Optional[str] = None,
    style: str = "stylized",
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Reconstructs a subject-specific 3D character strictly via the neural image-to-3D engine.
    Raises an explicit error if neural reconstruction cannot complete.
    """
    glb_data, diagnostics = generate_character_3d(
        character_name=character_name,
        photo_bytes=photo_bytes,
        style=style,
        category_override=category,
    )
    diagnostics["glb_size_bytes"] = diagnostics.get("file_size_bytes", len(glb_data))
    return glb_data, diagnostics


def validate_glb_geometry(glb_bytes: bytes) -> bool:
    """
    Validates that a generated GLB model is structurally and geometrically sound:
    - Valid glTF 2.0 binary header
    - Aggregates geometry across all valid meshes and primitives
    - Contains at least 800 vertices and 1,200 triangles total
    - Volumetric depth: global Z-axis span >= 0.15 (proves genuine 3D depth, NOT a flat card)
    - Embedded mesh & texture/material presence
    Raises ValueError with actionable details if geometry is malformed.
    """
    if len(glb_bytes) < 40000:
        raise ValueError(f"GLB asset too small ({len(glb_bytes)} bytes). Minimum valid size is 40KB.")

    magic = struct.unpack("<I", glb_bytes[0:4])[0]
    if magic != 0x46546C67:
        raise ValueError("Invalid glTF binary magic header.")

    version = struct.unpack("<I", glb_bytes[4:8])[0]
    if version != 2:
        raise ValueError(f"Unsupported glTF version: {version}. Expected version 2.")

    gltf, bin_length = _parse_glb_chunks(glb_bytes)

    meshes = gltf.get("meshes")
    if not isinstance(meshes, list) or len(meshes) == 0:
        raise ValueError("GLB contains no 3D meshes.")

    accessors = gltf.get("accessors") if isinstance(gltf.get("accessors"), list) else []
    buffer_views = gltf.get("bufferViews") if isinstance(gltf.get("bufferViews"), list) else []

    vert_count = 0
    tri_count = 0
    has_position_accessor = False
    has_indexed_primitive = False
    z_min: Optional[float] = None
    z_max: Optional[float] = None

    for mesh in meshes:
        if not isinstance(mesh, dict):
            continue
        prims = mesh.get("primitives")
        if not isinstance(prims, list):
            continue
        for prim in prims:
            if not isinstance(prim, dict):
                continue
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict):
                continue
            pos_idx = attrs.get("POSITION")
            if not _is_valid_accessor_index(pos_idx, accessors, buffer_views, bin_length, expected_type="VEC3"):
                continue

            has_position_accessor = True
            pos_accessor = accessors[pos_idx]
            prim_verts = int(pos_accessor["count"])
            vert_count += prim_verts

            idx_ref = prim.get("indices")
            if _is_valid_accessor_index(idx_ref, accessors, buffer_views, bin_length, expected_type="SCALAR"):
                has_indexed_primitive = True
                tri_count += int(accessors[idx_ref]["count"]) // 3
            elif idx_ref is None and prim.get("mode", 4) == 4 and prim_verts >= 3:
                # Non-indexed triangle list (mode=4)
                has_indexed_primitive = True
                tri_count += prim_verts // 3

            p_min = pos_accessor.get("min")
            p_max = pos_accessor.get("max")
            if (
                isinstance(p_min, list)
                and isinstance(p_max, list)
                and len(p_min) >= 3
                and len(p_max) >= 3
            ):
                pz0 = float(p_min[2])
                pz1 = float(p_max[2])
                z_min = pz0 if z_min is None else min(z_min, pz0)
                z_max = pz1 if z_max is None else max(z_max, pz1)

    if not has_position_accessor:
        raise ValueError("GLB meshes contain no valid POSITION geometry accessor.")

    if not has_indexed_primitive:
        raise ValueError("GLB primitive is missing triangle index accessor.")

    if vert_count < 800:
        raise ValueError(f"Insufficient 3D vertex resolution ({vert_count} vertices, minimum 800 required).")

    if tri_count < 1200:
        raise ValueError(f"Insufficient polygonal density ({tri_count} triangles, minimum 1200 required).")

    if z_min is not None and z_max is not None:
        z_span = abs(z_max - z_min)
        if z_span < 0.15:
            raise ValueError(f"Geometry lacks 3D volumetric depth (Z-span is only {z_span:.3f}). Model cannot be flat.")

    if not gltf.get("images") and not gltf.get("materials"):
        raise ValueError("GLB model is missing PBR materials or embedded texture data.")

    return True


def _empty_rig_capabilities(valid_glb: bool = False, error: Optional[str] = None) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "valid_glb": valid_glb,
        "has_skeleton": False,
        "bone_count": 0,
        "bone_names": [],
        "has_skin_weights": False,
        "has_animations": False,
        "animation_clip_names": [],
        "has_morph_targets": False,
        "morph_target_names": [],
        "supports_facial_animation": False,
        "supports_skeletal_animation": False,
    }
    if error is not None:
        res["error"] = error
    return res


def _parse_glb_chunks(glb_bytes: bytes) -> Tuple[Dict[str, Any], int]:
    """
    Validates GLB v2 header and parses the JSON chunk plus optional BIN chunk byte length.
    Raises ValueError if header, chunk framing, or JSON payload is malformed.
    """
    if not isinstance(glb_bytes, (bytes, bytearray)) or len(glb_bytes) < 20:
        raise ValueError("GLB payload is empty or shorter than 20-byte header.")

    magic, version, total_length = struct.unpack("<III", glb_bytes[0:12])
    if magic != 0x46546C67:
        raise ValueError("Invalid glTF binary magic header.")
    if version != 2:
        raise ValueError(f"Unsupported glTF version: {version}. Expected version 2.")
    if total_length > len(glb_bytes) or total_length < 20:
        raise ValueError("GLB declared total length exceeds available bytes or is truncated.")

    json_len, json_type = struct.unpack("<II", glb_bytes[12:20])
    if json_type != 0x4E4F534A:
        raise ValueError("First GLB chunk must be JSON (0x4E4F534A).")
    if json_len == 0 or (20 + json_len) > total_length:
        raise ValueError("GLB JSON chunk is empty or truncated.")

    try:
        gltf = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid GLB JSON chunk: {exc}") from exc

    if not isinstance(gltf, dict):
        raise ValueError("GLB JSON root must be an object.")

    bin_length = 0
    bin_offset = 20 + json_len
    if (bin_offset + 8) <= total_length:
        c_len, c_type = struct.unpack("<II", glb_bytes[bin_offset : bin_offset + 8])
        if c_type == 0x004E4942:
            if (bin_offset + 8 + c_len) > total_length:
                raise ValueError("GLB BIN chunk is truncated.")
            bin_length = c_len

    return gltf, bin_length


def _is_valid_accessor_index(
    idx: Any,
    accessors: List[Any],
    buffer_views: List[Any],
    bin_length: int,
    expected_type: Optional[str] = None,
    expected_count: Optional[int] = None,
) -> bool:
    if not isinstance(idx, int) or idx < 0 or idx >= len(accessors):
        return False
    acc = accessors[idx]
    if not isinstance(acc, dict):
        return False
    count = acc.get("count")
    if not isinstance(count, int) or count <= 0:
        return False
    if expected_count is not None and count != expected_count:
        return False
    if expected_type is not None and acc.get("type") != expected_type:
        return False
    bv_idx = acc.get("bufferView")
    if bv_idx is not None:
        if not isinstance(bv_idx, int) or bv_idx < 0 or bv_idx >= len(buffer_views):
            return False
        bv = buffer_views[bv_idx]
        if not isinstance(bv, dict):
            return False
        bv_off = int(bv.get("byteOffset", 0) or 0)
        bv_len = bv.get("byteLength")
        if not isinstance(bv_len, int) or bv_len <= 0:
            return False
        if bin_length > 0 and (bv_off + bv_len) > bin_length:
            return False
    return True


def inspect_glb_rig_capabilities(glb_bytes: bytes) -> Dict[str, Any]:
    """
    Pure-Python glTF 2.0 binary inspector that detects actual skeletons, bone hierarchy,
    JOINTS_0/WEIGHTS_0 skin weights, animation clips, and morph targets without Blender or AI APIs.
    Never modifies input bytes and never infers capabilities from filenames or generator strings.
    """
    try:
        gltf, bin_length = _parse_glb_chunks(glb_bytes)
    except ValueError as exc:
        return _empty_rig_capabilities(valid_glb=False, error=str(exc))

    nodes = gltf.get("nodes") if isinstance(gltf.get("nodes"), list) else []
    skins = gltf.get("skins") if isinstance(gltf.get("skins"), list) else []
    meshes = gltf.get("meshes") if isinstance(gltf.get("meshes"), list) else []
    accessors = gltf.get("accessors") if isinstance(gltf.get("accessors"), list) else []
    buffer_views = gltf.get("bufferViews") if isinstance(gltf.get("bufferViews"), list) else []
    animations = gltf.get("animations") if isinstance(gltf.get("animations"), list) else []

    # 1. Inspect meshes for valid geometry, JOINTS_0/WEIGHTS_0 skin weights, and morph targets
    skinned_mesh_indices: set[int] = set()
    has_skin_weights = False
    has_morph_targets = False
    morph_names_ordered: List[str] = []
    seen_morph_names: set[str] = set()

    for m_idx, mesh in enumerate(meshes):
        if not isinstance(mesh, dict):
            continue
        prims = mesh.get("primitives")
        if not isinstance(prims, list):
            continue

        mesh_extra_names = (
            mesh.get("extras", {}).get("targetNames")
            if isinstance(mesh.get("extras"), dict)
            else None
        )

        for prim in prims:
            if not isinstance(prim, dict):
                continue
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict):
                continue
            pos_idx = attrs.get("POSITION")
            if not _is_valid_accessor_index(pos_idx, accessors, buffer_views, bin_length):
                continue
            vert_count = accessors[pos_idx]["count"]

            joints_idx = attrs.get("JOINTS_0")
            weights_idx = attrs.get("WEIGHTS_0")
            has_valid_j = _is_valid_accessor_index(
                joints_idx, accessors, buffer_views, bin_length, expected_type="VEC4", expected_count=vert_count
            )
            has_valid_w = _is_valid_accessor_index(
                weights_idx, accessors, buffer_views, bin_length, expected_type="VEC4", expected_count=vert_count
            )
            if has_valid_j and has_valid_w:
                has_skin_weights = True
                skinned_mesh_indices.add(m_idx)

            targets = prim.get("targets")
            if isinstance(targets, list) and len(targets) > 0:
                valid_target_count = 0
                for t_dict in targets:
                    if not isinstance(t_dict, dict):
                        continue
                    t_pos = t_dict.get("POSITION")
                    t_norm = t_dict.get("NORMAL")
                    if (
                        _is_valid_accessor_index(t_pos, accessors, buffer_views, bin_length, expected_count=vert_count)
                        or _is_valid_accessor_index(t_norm, accessors, buffer_views, bin_length, expected_count=vert_count)
                    ):
                        valid_target_count += 1

                if valid_target_count > 0:
                    has_morph_targets = True
                    prim_extra_names = (
                        prim.get("extras", {}).get("targetNames")
                        if isinstance(prim.get("extras"), dict)
                        else None
                    )
                    candidate_names = prim_extra_names if isinstance(prim_extra_names, list) else mesh_extra_names
                    if isinstance(candidate_names, list):
                        for raw_name in candidate_names[:valid_target_count]:
                            clean_name = str(raw_name).strip()
                            if clean_name and not clean_name.isdigit() and clean_name not in seen_morph_names:
                                seen_morph_names.add(clean_name)
                                morph_names_ordered.append(clean_name)

    # 2. Validate skins strictly: joints must reference valid nodes AND skin must bind to a skinned mesh node
    valid_bone_indices: List[int] = []
    seen_bone_indices: set[int] = set()
    usable_skin_found = False

    node_skinned_pairs = [
        (n.get("skin"), n.get("mesh"))
        for n in nodes
        if isinstance(n, dict) and isinstance(n.get("skin"), int) and isinstance(n.get("mesh"), int)
    ]

    for s_idx, skin in enumerate(skins):
        if not isinstance(skin, dict):
            continue
        joints = skin.get("joints")
        if not isinstance(joints, list) or len(joints) == 0:
            continue
        if not all(isinstance(j, int) and 0 <= j < len(nodes) for j in joints):
            continue

        ibm_idx = skin.get("inverseBindMatrices")
        if ibm_idx is not None and not _is_valid_accessor_index(
            ibm_idx, accessors, buffer_views, bin_length, expected_type="MAT4", expected_count=len(joints)
        ):
            continue

        bound_to_skinned_mesh = any(
            sk == s_idx and mk in skinned_mesh_indices for sk, mk in node_skinned_pairs
        )
        if not bound_to_skinned_mesh:
            continue

        usable_skin_found = True
        for j in joints:
            if j not in seen_bone_indices:
                seen_bone_indices.add(j)
                valid_bone_indices.append(j)

    bone_names = [
        str(nodes[j].get("name") or f"bone_{j}") if isinstance(nodes[j], dict) else f"bone_{j}"
        for j in valid_bone_indices
    ]

    # 3. Validate animation clips
    clip_names: List[str] = []
    for a_idx, anim in enumerate(animations):
        if not isinstance(anim, dict):
            continue
        channels = anim.get("channels")
        samplers = anim.get("samplers")
        if not isinstance(channels, list) or not isinstance(samplers, list) or not channels or not samplers:
            continue
        valid_channel = False
        for ch in channels:
            if not isinstance(ch, dict):
                continue
            s_i = ch.get("sampler")
            tgt = ch.get("target")
            if (
                isinstance(s_i, int)
                and 0 <= s_i < len(samplers)
                and isinstance(tgt, dict)
                and isinstance(tgt.get("node"), int)
                and 0 <= tgt["node"] < len(nodes)
            ):
                valid_channel = True
                break
        if valid_channel:
            clip_names.append(str(anim.get("name") or f"clip_{a_idx}"))

    has_skeleton = bool(usable_skin_found and len(valid_bone_indices) > 0)
    has_animations = len(clip_names) > 0
    supports_facial = any(name.lower() in RECOGNIZED_FACIAL_MORPH_TARGETS for name in morph_names_ordered)
    supports_skeletal = bool(has_skeleton and has_skin_weights and has_animations)

    return {
        "valid_glb": True,
        "has_skeleton": has_skeleton,
        "bone_count": len(valid_bone_indices),
        "bone_names": bone_names,
        "has_skin_weights": has_skin_weights,
        "has_animations": has_animations,
        "animation_clip_names": clip_names,
        "has_morph_targets": has_morph_targets,
        "morph_target_names": morph_names_ordered,
        "supports_facial_animation": supports_facial,
        "supports_skeletal_animation": supports_skeletal,
    }
