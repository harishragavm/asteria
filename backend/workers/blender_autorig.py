"""
ASTERIA — Phase D.3.3: Headless Blender Humanoid Auto-Rigging Worker

Executes strictly in Blender background mode:
  blender --background --factory-startup --python blender_autorig.py -- \
    --input <input.glb> --output <output.glb> --status-json <status.json>

Scope:
- Humanoid A-pose meshes ONLY (rejects animals, flat cards, fused limbs, invalid geometry).
- Conservative seam-welding & optional face decimation while preserving UV textures.
- Geometry-driven 16-bone canonical humanoid armature placement:
    Root, Hips, Spine, Chest, Neck, Head,
    LeftUpperArm, LeftForearm, RightUpperArm, RightForearm,
    LeftThigh, LeftShin, LeftFoot, RightThigh, RightShin, RightFoot
- Automatic Bone Heat weighting (`ARMATURE_AUTO`) + strict skin weight & modifier validation.
- Never modifies or overwrites the input GLB file.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CANONICAL_HUMANOID_BONES = [
    "Root",
    "Hips",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "LeftUpperArm",
    "LeftForearm",
    "RightUpperArm",
    "RightForearm",
    "LeftThigh",
    "LeftShin",
    "LeftFoot",
    "RightThigh",
    "RightShin",
    "RightFoot",
]


def _write_status(status_path: Optional[Path], payload: Dict[str, Any]) -> None:
    if status_path:
        try:
            status_path.parent.mkdir(parents=True, exist_ok=True)
            status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass
    print("ASTERIA_RIG_RESULT:" + json.dumps(payload), flush=True)


def _parse_blender_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]

    parser = argparse.ArgumentParser(description="ASTERIA Headless Blender Auto-Rigging Worker")
    parser.add_argument("--input", required=True, help="Path to static input GLB file")
    parser.add_argument("--output", required=True, help="Path to rigged output GLB file")
    parser.add_argument("--status-json", required=False, default="", help="Optional status JSON output path")
    parser.add_argument("--category", required=False, default="human", help="Subject category")
    parser.add_argument("--max-faces", type=int, default=15000, help="Target max triangle budget before skinning")
    return parser.parse_args(argv)


def _slice_centroid_x(coords: List[Tuple[float, float, float]], z_min: float, z_max: float, side: Optional[str], mid_x: float, half_gap: float) -> Optional[Tuple[float, float, float]]:
    pts = [p for p in coords if z_min <= p[2] <= z_max]
    if side == "left":
        pts = [p for p in pts if p[0] > (mid_x + half_gap)]
    elif side == "right":
        pts = [p for p in pts if p[0] < (mid_x - half_gap)]
    if len(pts) < 3:
        return None
    n = float(len(pts))
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n,
        sum(p[2] for p in pts) / n,
    )


def _evaluate_humanoid_apose(coords: List[Tuple[float, float, float]]) -> Tuple[bool, str, Dict[str, float]]:
    if len(coords) < 200:
        return False, "UNSUITABLE_GEOMETRY: Mesh has too few vertices for humanoid rigging.", {}

    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    zs = [p[2] for p in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    width = max_x - min_x
    depth = max_y - min_y
    height = max_z - min_z

    if height < 0.2 or width < 0.1 or depth < 0.05:
        return False, "UNSUITABLE_GEOMETRY: Mesh bounding dimensions are flat or degenerate.", {}

    aspect = height / max(1e-5, width)
    if aspect < 0.9 or aspect > 4.5:
        return False, f"UNSUITABLE_POSE: Humanoid height-to-width ratio ({aspect:.2f}) is outside A-pose bounds.", {}

    mid_x = 0.5 * (min_x + max_x)
    mid_y = 0.5 * (min_y + max_y)
    mean_x = sum(xs) / len(xs)
    if abs(mean_x - mid_x) > width * 0.22:
        return False, "UNSUITABLE_POSE: Mesh horizontal mass is strongly asymmetric or multi-subject.", {}

    # Arm separation check (Blender Z is vertical height)
    arm_band = [p for p in coords if (min_z + 0.52 * height) <= p[2] <= (min_z + 0.74 * height)]
    waist_band = [p for p in coords if (min_z + 0.42 * height) <= p[2] <= (min_z + 0.50 * height)]
    if len(arm_band) < 20 or len(waist_band) < 10:
        return False, "UNSUITABLE_GEOMETRY: Missing torso or shoulder cross-sections.", {}

    arm_span = max(p[0] for p in arm_band) - min(p[0] for p in arm_band)
    waist_span = max(p[0] for p in waist_band) - min(p[0] for p in waist_band)
    if arm_span < waist_span * 1.15:
        return False, "UNSUITABLE_POSE: Arms are not sufficiently separated from torso for automatic skinning.", {}

    # Leg separation check
    leg_band = [p for p in coords if (min_z + 0.12 * height) <= p[2] <= (min_z + 0.38 * height)]
    if len(leg_band) < 15:
        return False, "UNSUITABLE_GEOMETRY: Lower leg region is missing or cropped.", {}

    center_leg_pts = [p for p in leg_band if abs(p[0] - mid_x) < width * 0.035]
    if len(center_leg_pts) / float(len(leg_band)) > 0.55:
        return False, "UNSUITABLE_POSE: Legs appear fused together; cannot safely separate thigh/shin weights.", {}

    metrics = {
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
        "min_z": min_z,
        "max_z": max_z,
        "mid_x": mid_x,
        "mid_y": mid_y,
        "width": width,
        "depth": depth,
        "height": height,
    }
    return True, "OK", metrics


def _compute_bone_positions(coords: List[Tuple[float, float, float]], m: Dict[str, float]) -> Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    min_z = m["min_z"]
    h = m["height"]
    w = m["width"]
    mid_x = m["mid_x"]
    mid_y = m["mid_y"]

    def z_at(frac: float) -> float:
        return min_z + frac * h

    hips_z = z_at(0.47)
    spine_z = z_at(0.55)
    chest_z = z_at(0.65)
    neck_z = z_at(0.77)
    head_z = z_at(0.84)
    crown_z = z_at(0.97)

    #Refine torso depth Y from actual spine vertices
    torso_c = _slice_centroid_x(coords, z_at(0.50), z_at(0.72), None, mid_x, 0.0)
    torso_y = torso_c[1] if torso_c else mid_y
    head_c = _slice_centroid_x(coords, z_at(0.83), z_at(0.95), None, mid_x, 0.0)
    head_x = head_c[0] if head_c else mid_x
    head_y = head_c[1] if head_c else torso_y

    # Arm branch geometry: points outside torso core width (~0.16 * width from center)
    arm_gap = max(0.08 * w, 0.14 * w)
    l_sh_c = _slice_centroid_x(coords, z_at(0.70), z_at(0.76), "left", mid_x, arm_gap)
    r_sh_c = _slice_centroid_x(coords, z_at(0.70), z_at(0.76), "right", mid_x, arm_gap)
    l_hand_c = _slice_centroid_x(coords, z_at(0.48), z_at(0.64), "left", mid_x, max(arm_gap, 0.28 * w))
    r_hand_c = _slice_centroid_x(coords, z_at(0.48), z_at(0.64), "right", mid_x, max(arm_gap, 0.28 * w))

    l_sh = l_sh_c if l_sh_c else (mid_x + 0.16 * w, torso_y, z_at(0.73))
    r_sh = r_sh_c if r_sh_c else (mid_x - 0.16 * w, torso_y, z_at(0.73))
    l_wrist = l_hand_c if l_hand_c else (mid_x + 0.42 * w, torso_y, z_at(0.55))
    r_wrist = r_hand_c if r_hand_c else (mid_x - 0.42 * w, torso_y, z_at(0.55))

    l_elbow = (0.5 * (l_sh[0] + l_wrist[0]), 0.5 * (l_sh[1] + l_wrist[1]), 0.5 * (l_sh[2] + l_wrist[2]))
    r_elbow = (0.5 * (r_sh[0] + r_wrist[0]), 0.5 * (r_sh[1] + r_wrist[1]), 0.5 * (r_sh[2] + r_wrist[2]))

    # Leg branch geometry
    leg_gap = 0.03 * w
    l_hip_c = _slice_centroid_x(coords, z_at(0.38), z_at(0.48), "left", mid_x, leg_gap)
    r_hip_c = _slice_centroid_x(coords, z_at(0.38), z_at(0.48), "right", mid_x, leg_gap)
    l_knee_c = _slice_centroid_x(coords, z_at(0.22), z_at(0.30), "left", mid_x, leg_gap)
    r_knee_c = _slice_centroid_x(coords, z_at(0.22), z_at(0.30), "right", mid_x, leg_gap)
    l_ankle_c = _slice_centroid_x(coords, z_at(0.04), z_at(0.11), "left", mid_x, leg_gap)
    r_ankle_c = _slice_centroid_x(coords, z_at(0.04), z_at(0.11), "right", mid_x, leg_gap)

    l_hip = l_hip_c if l_hip_c else (mid_x + 0.09 * w, torso_y, hips_z)
    r_hip = r_hip_c if r_hip_c else (mid_x - 0.09 * w, torso_y, hips_z)
    l_knee = l_knee_c if l_knee_c else (l_hip[0], torso_y, z_at(0.26))
    r_knee = r_knee_c if r_knee_c else (r_hip[0], torso_y, z_at(0.26))
    l_ankle = l_ankle_c if l_ankle_c else (l_knee[0], torso_y, z_at(0.06))
    r_ankle = r_ankle_c if r_ankle_c else (r_knee[0], torso_y, z_at(0.06))

    foot_fwd = -0.10 * h  # Character faces -Y in Blender Z-up before export_yup conversion
    l_toe = (l_ankle[0], l_ankle[1] + foot_fwd, min_z + 0.01 * h)
    r_toe = (r_ankle[0], r_ankle[1] + foot_fwd, min_z + 0.01 * h)

    return {
        "Root": ((mid_x, torso_y, min_z), (mid_x, torso_y, min_z + 0.12 * h)),
        "Hips": ((mid_x, torso_y, hips_z), (mid_x, torso_y, spine_z)),
        "Spine": ((mid_x, torso_y, spine_z), (mid_x, torso_y, chest_z)),
        "Chest": ((mid_x, torso_y, chest_z), (mid_x, torso_y, neck_z)),
        "Neck": ((mid_x, torso_y, neck_z), (head_x, head_y, head_z)),
        "Head": ((head_x, head_y, head_z), (head_x, head_y, crown_z)),
        "LeftUpperArm": (l_sh, l_elbow),
        "LeftForearm": (l_elbow, l_wrist),
        "RightUpperArm": (r_sh, r_elbow),
        "RightForearm": (r_elbow, r_wrist),
        "LeftThigh": (l_hip, l_knee),
        "LeftShin": (l_knee, l_ankle),
        "LeftFoot": (l_ankle, l_toe),
        "RightThigh": (r_hip, r_knee),
        "RightShin": (r_knee, r_ankle),
        "RightFoot": (r_ankle, r_toe),
    }


def run_autorig(args: argparse.Namespace) -> Dict[str, Any]:
    import bmesh
    import bpy

    in_path = Path(args.input).resolve()
    out_path = Path(args.output).resolve()

    if not in_path.is_file():
        return {"success": False, "reason_code": "INPUT_MISSING", "error": "Input GLB file does not exist."}
    if in_path == out_path:
        return {"success": False, "reason_code": "INVALID_PATHS", "error": "Output path must never overwrite input GLB."}

    if (args.category or "human").strip().lower() not in ("human", "cartoon"):
        return {
            "success": False,
            "reason_code": "UNSUPPORTED_TOPOLOGY",
            "error": f"Humanoid Blender auto-rigging does not support category '{args.category}'.",
        }

    # Start clean scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(in_path))

    mesh_objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objs:
        return {"success": False, "reason_code": "NO_MESH", "error": "Imported GLB contained no mesh objects."}

    # Apply existing object transforms cleanly
    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    mesh_obj = bpy.context.view_layer.objects.active
    mesh_obj.name = "AsteriaCharacterMesh"

    poly_count = len(mesh_obj.data.polygons)
    if poly_count > 300000:
        return {
            "success": False,
            "reason_code": "MESH_TOO_DENSE",
            "error": f"Mesh polygon count ({poly_count}) exceeds safe worker limit (300,000).",
        }

    # Weld split vertices gently (Blender preserves UV loops cleanly) & fix normals
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_obj.data)
    bm.free()
    mesh_obj.data.update()

    # Decimate if exceeding budget while preserving UV seams
    max_faces = max(2000, min(50000, int(args.max_faces)))
    cur_faces = len(mesh_obj.data.polygons)
    if cur_faces > max_faces:
        dec = mesh_obj.modifiers.new(name="AsteriaDecimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = float(max_faces) / float(cur_faces)
        dec.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = mesh_obj
        bpy.ops.object.modifier_apply(modifier=dec.name)

    coords = [(v.co.x, v.co.y, v.co.z) for v in mesh_obj.data.vertices]
    pose_ok, pose_reason, metrics = _evaluate_humanoid_apose(coords)
    if not pose_ok:
        return {"success": False, "reason_code": "UNSUPPORTED_TOPOLOGY", "error": pose_reason}

    # Build canonical humanoid armature
    arm_data = bpy.data.armatures.new("AsteriaHumanoidRig")
    arm_obj = bpy.data.objects.new("AsteriaRig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bones_spec = _compute_bone_positions(coords, metrics)
    parent_map = {
        "Root": None,
        "Hips": "Root",
        "Spine": "Hips",
        "Chest": "Spine",
        "Neck": "Chest",
        "Head": "Neck",
        "LeftUpperArm": "Chest",
        "LeftForearm": "LeftUpperArm",
        "RightUpperArm": "Chest",
        "RightForearm": "RightUpperArm",
        "LeftThigh": "Hips",
        "LeftShin": "LeftThigh",
        "LeftFoot": "LeftShin",
        "RightThigh": "Hips",
        "RightShin": "RightThigh",
        "RightFoot": "RightShin",
    }
    connected_bones = {"Spine", "Chest", "Neck", "Head", "LeftForearm", "RightForearm", "LeftShin", "LeftFoot", "RightShin", "RightFoot"}

    edit_bones = arm_data.edit_bones
    created_bones: Dict[str, Any] = {}
    for b_name in CANONICAL_HUMANOID_BONES:
        head_co, tail_co = bones_spec[b_name]
        eb = edit_bones.new(b_name)
        eb.head = head_co
        eb.tail = tail_co
        if math.dist(head_co, tail_co) < 1e-4:
            eb.tail = (head_co[0], head_co[1], head_co[2] + 0.05)
        p_name = parent_map[b_name]
        if p_name and p_name in created_bones:
            eb.parent = created_bones[p_name]
            eb.use_connect = b_name in connected_bones
        created_bones[b_name] = eb

    bpy.ops.object.mode_set(mode="OBJECT")

    # Attempt automatic Bone Heat weighting
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    # Verify Armature modifier and actual vertex skin weights
    arm_mods = [mod for mod in mesh_obj.modifiers if mod.type == "ARMATURE" and mod.object == arm_obj]
    if not arm_mods:
        return {"success": False, "reason_code": "RIG_FAILED", "error": "Mesh was not bound with an Armature modifier."}

    vg_names = {vg.name for vg in mesh_obj.vertex_groups}
    bound_bones = [b for b in CANONICAL_HUMANOID_BONES if b in vg_names]
    if len(bound_bones) < 10:
        return {
            "success": False,
            "reason_code": "SKIN_WEIGHTING_FAILED",
            "error": f"Insufficient bound bone vertex groups ({len(bound_bones)}).",
        }

    total_verts = len(mesh_obj.data.vertices)
    weighted_verts = sum(
        1 for v in mesh_obj.data.vertices if any(g.weight > 0.01 for g in v.groups)
    )
    bound_ratio = weighted_verts / max(1, total_verts)
    if bound_ratio < 0.80:
        return {
            "success": False,
            "reason_code": "SKIN_WEIGHTING_FAILED",
            "error": f"Bone Heat left too many unweighted vertices (bound ratio {bound_ratio:.2f} < 0.80).",
        }

    # Export cleanly to temporary output GLB path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_skins=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )

    if not out_path.is_file() or out_path.stat().st_size < 1024:
        return {"success": False, "reason_code": "EXPORT_FAILED", "error": "Blender glTF export produced an empty output file."}

    return {
        "success": True,
        "reason_code": "RIGGED",
        "bone_count": len(CANONICAL_HUMANOID_BONES),
        "bound_vertex_ratio": round(bound_ratio, 4),
        "output_faces": len(mesh_obj.data.polygons),
        "output_bytes": out_path.stat().st_size,
    }


def main() -> int:
    args = _parse_blender_args()
    status_path = Path(args.status_json).resolve() if args.status_json else None
    try:
        result = run_autorig(args)
    except Exception as exc:
        result = {"success": False, "reason_code": "BLENDER_EXCEPTION", "error": f"{type(exc).__name__}: {exc}"}

    _write_status(status_path, result)
    return 0 if result.get("success") else 2


if __name__ == "__main__":
    raise SystemExit(main())
