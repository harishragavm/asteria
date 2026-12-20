"""
Pure-Python glTF 2.0 binary (GLB) capability and complexity inspector for the
standalone remote rigging worker. Keeps zero dependencies on OpenCV/NumPy/Trimesh.
"""

import json
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple


MAX_GLB_JSON_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MB safety bound on JSON metadata chunk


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
    if json_len == 0 or json_len > MAX_GLB_JSON_CHUNK_BYTES or (20 + json_len) > total_length:
        raise ValueError("GLB JSON chunk is empty, oversized, or truncated.")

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


def _parse_glb_header_from_file(glb_path: Path) -> Tuple[Dict[str, Any], int]:
    """Reads only the GLB header and JSON chunk from disk to avoid loading 50MB binary buffers."""
    file_size = glb_path.stat().st_size
    if file_size < 20:
        raise ValueError("GLB file is empty or shorter than 20-byte header.")

    with glb_path.open("rb") as fh:
        hdr = fh.read(20)
        magic, version, total_length = struct.unpack("<III", hdr[0:12])
        if magic != 0x46546C67:
            raise ValueError("Invalid glTF binary magic header.")
        if version != 2:
            raise ValueError(f"Unsupported glTF version: {version}. Expected version 2.")
        if total_length > file_size or total_length < 20:
            raise ValueError("GLB declared total length exceeds file size or is truncated.")

        json_len, json_type = struct.unpack("<II", hdr[12:20])
        if json_type != 0x4E4F534A:
            raise ValueError("First GLB chunk must be JSON (0x4E4F534A).")
        if json_len == 0 or json_len > MAX_GLB_JSON_CHUNK_BYTES or (20 + json_len) > total_length:
            raise ValueError("GLB JSON chunk is empty, oversized, or truncated.")

        json_raw = fh.read(json_len)
        if len(json_raw) != json_len:
            raise ValueError("GLB JSON chunk ended unexpectedly.")

        try:
            gltf = json.loads(json_raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid GLB JSON chunk: {exc}") from exc
        if not isinstance(gltf, dict):
            raise ValueError("GLB JSON root must be an object.")

        bin_length = 0
        if (20 + json_len + 8) <= total_length:
            bin_hdr = fh.read(8)
            if len(bin_hdr) == 8:
                c_len, c_type = struct.unpack("<II", bin_hdr)
                if c_type == 0x004E4942:
                    if (20 + json_len + 8 + c_len) > total_length:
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


def inspect_glb_file_complexity(
    glb_path: Path,
    max_triangles: int = 300000,
    max_vertices: int = 350000,
) -> Dict[str, Any]:
    """
    Validates GLB structure and checks mesh vertex/triangle complexity from header+JSON
    before invoking Blender. Raises ValueError for invalid GLB or LookupError/OverflowError
    via structured return dict? Returns {"ok": bool, "error_kind": ..., "error": ..., ...}.
    """
    try:
        gltf, bin_length = _parse_glb_header_from_file(glb_path)
    except ValueError as exc:
        return {"ok": False, "error_kind": "INVALID_GLB", "error": str(exc)}

    meshes = gltf.get("meshes") if isinstance(gltf.get("meshes"), list) else []
    accessors = gltf.get("accessors") if isinstance(gltf.get("accessors"), list) else []
    buffer_views = gltf.get("bufferViews") if isinstance(gltf.get("bufferViews"), list) else []

    if not meshes:
        return {"ok": False, "error_kind": "INVALID_GLB", "error": "GLB contains no meshes."}

    total_vertices = 0
    total_triangles = 0
    has_valid_prim = False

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
            has_valid_prim = True
            v_cnt = int(accessors[pos_idx]["count"])
            total_vertices += v_cnt

            idx_acc = prim.get("indices")
            if idx_acc is not None and _is_valid_accessor_index(idx_acc, accessors, buffer_views, bin_length, expected_type="SCALAR"):
                total_triangles += int(accessors[idx_acc]["count"]) // 3
            else:
                total_triangles += v_cnt // 3

    if not has_valid_prim or total_vertices < 200:
        return {
            "ok": False,
            "error_kind": "UNSUPPORTED_TOPOLOGY",
            "error": f"GLB lacks valid 3D mesh geometry (vertices={total_vertices}).",
        }

    if total_vertices > max_vertices or total_triangles > max_triangles:
        return {
            "ok": False,
            "error_kind": "MESH_TOO_COMPLEX",
            "error": (
                f"Mesh complexity ({total_vertices} vertices, {total_triangles} triangles) "
                f"exceeds worker limits ({max_vertices} vertices, {max_triangles} triangles)."
            ),
        }

    return {
        "ok": True,
        "vertex_count": total_vertices,
        "triangle_count": total_triangles,
    }


def inspect_glb_rig_capabilities(glb_bytes: bytes) -> Dict[str, Any]:
    """
    Pure-Python glTF 2.0 binary inspector verifying skins, valid bone joints,
    JOINTS_0/WEIGHTS_0 skin weights, animation clips, and morph targets.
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
        "supports_facial_animation": False,
        "supports_skeletal_animation": supports_skeletal,
    }
