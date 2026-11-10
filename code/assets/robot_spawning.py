"""在复制机器人之前设置球拍接触材质。"""

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files.from_files import spawn_from_urdf
from isaaclab.sim.utils import bind_physics_material
from isaacsim.core.utils.stage import get_current_stage


def spawn_urdf_with_racket_material(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = spawn_from_urdf(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    material_name = prim.GetPath().pathString.rsplit("/", 1)[-1].lower()
    material_path = f"/World/PhysicsMaterials/{material_name}_racket"
    material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=0.2,
        dynamic_friction=0.15,
        restitution=0.75,
        friction_combine_mode="average",
        restitution_combine_mode="max",
    )
    material_cfg.func(material_path, material_cfg)
    racket_prim = get_current_stage().GetPrimAtPath(f"{prim.GetPath().pathString}/racket_link")
    pending = [racket_prim]
    while pending:
        child = pending.pop()
        if child.IsInstance():
            child.SetInstanceable(False)
        pending.extend(child.GetChildren())
    bind_physics_material(f"{prim.GetPath().pathString}/racket_link", material_path, stage=get_current_stage())
    return prim
