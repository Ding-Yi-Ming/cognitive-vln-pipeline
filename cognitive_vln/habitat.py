from math import radians

import numpy as np

from .scene_assets import resolve_scene_assets


MOVES = {"move_forward": 0.25, "turn_left": 15.0, "turn_right": 15.0}
CAMERA_HEIGHT = 1.25


def heading_vector(degrees):
    yaw = np.radians(degrees)
    return np.array([-np.sin(yaw), 0, -np.cos(yaw)])


def camera_points(u, v, depth, camera):
    local = np.column_stack(((u - camera["cx"]) * depth / camera["fx"],
                             (camera["cy"] - v) * depth / camera["fy"], -depth))
    x, y, z, w = camera["rotation_xyzw"]
    axis = np.array([x, y, z])
    rotated = local + 2 * np.cross(axis, np.cross(axis, local) + w * local)
    return rotated + camera["position"]


def signed_turn(incoming, outgoing):
    a, b = np.asarray(incoming), np.asarray(outgoing)
    return float(np.degrees(np.arctan2(a[2] * b[0] - a[0] * b[2], np.dot(a[[0, 2]], b[[0, 2]]))))


def direction(angle):
    if abs(angle) > 150:
        return "back"
    if abs(angle) < 25:
        return "straight"
    return "left" if angle > 0 else "right"


class Habitat:
    def __init__(self, scene, seed, gpu=0, *, sensors=None):
        import habitat_sim as hs
        import magnum as mn
        from habitat_sim.utils.common import quat_from_coeffs, quat_to_coeffs, quat_rotate_vector

        self.assets = resolve_scene_assets(scene)
        self.hs = hs
        self.to_coeffs, self.from_coeffs, self.rotate = quat_to_coeffs, quat_from_coeffs, quat_rotate_vector
        sim = hs.SimulatorConfiguration()
        sim.scene_id = str(self.assets.path)
        sim.gpu_device_id = gpu
        sim.enable_physics = False
        sim.allow_sliding = (sensors or {}).get("allow_sliding", False)
        sim.load_semantic_mesh = False
        if self.assets.dataset:
            sim.scene_dataset_config_file = str(self.assets.dataset)
        if self.assets.articulated:
            if not hs.built_with_bullet:
                raise RuntimeError("ReplicaCAD scene instances require the Habitat-Sim headless Bullet build")
            sim.enable_physics = True
        settings = sensors or {}
        hfov = settings.get("hfov_deg", 90.)
        height = settings.get("height_m", CAMERA_HEIGHT)
        self.radius = settings.get("radius_m", .1)
        self.views = {"front": 0.}
        if settings.get("panoramic", False):
            self.views.update(left=90., back=180., right=-90.)
        dimensions = {}
        for name, default in (("rgb", 224), ("depth", 256)):
            res = settings.get(f"{name}_resolution", default)
            dimensions[name] = (res, res) if isinstance(res, int) else tuple(res)
        self.depth_width, self.depth_height = dimensions["depth"]
        self.depth_focal = self.depth_width / (2 * np.tan(np.radians(hfov) / 2))
        self.depth_min = settings.get("depth_min_m", 0.)
        self.depth_max = settings.get("depth_max_m", float("inf"))
        sensor_specs = []
        for view, yaw in self.views.items():
            for name, (width, rows) in dimensions.items():
                spec = hs.CameraSensorSpec()
                spec.uuid = self.sensor_name(name, view)
                spec.sensor_type = hs.SensorType.COLOR if name == "rgb" else hs.SensorType.DEPTH
                spec.sensor_subtype = hs.SensorSubType.PINHOLE
                spec.hfov = mn.Deg(hfov)
                spec.resolution = mn.Vector2i(rows, width)
                spec.position = mn.Vector3(0, height, 0)
                spec.orientation = mn.Vector3(0, radians(yaw), 0)
                sensor_specs.append(spec)
        # Mapping-only range sensors. These are rendered metric depth sectors,
        # not a hardware/IMU/non-repetitive MID-360 scan simulator.
        self.range_specs = {}
        ranges = settings.get("mapping_range", {})
        if ranges.get("enabled", False):
            for name,yaw,pitch,alt,width,rows,source,hf in [
                    *(("range_"+str(i),yaw,22.5,ranges.get("lidar_height_m",.50),96,64,"lidar",90.)
                      for i,yaw in enumerate((0.,90.,180.,270.))),
                    *(("ground_depth" if i==0 else "ground_depth_"+str(i),
                       yaw,-55.,ranges.get("ground_camera_height_m",.60),128,128,"ground_depth",90.)
                      for i,yaw in enumerate((0.,90.,180.,270.) if ranges.get("ground_surround",False) else (0.,)))]:
                spec=hs.CameraSensorSpec()
                spec.uuid=name
                spec.sensor_type=hs.SensorType.DEPTH
                spec.sensor_subtype=hs.SensorSubType.PINHOLE
                spec.hfov=mn.Deg(hf)
                spec.resolution=mn.Vector2i(rows,width)
                spec.position=mn.Vector3(0,alt,0)
                spec.orientation=mn.Vector3(radians(pitch),radians(yaw),0)
                sensor_specs.append(spec)
                self.range_specs[name]=(width,rows,hf,source)
        agent = hs.agent.AgentConfiguration()
        agent.height = settings.get("agent_height_m", 1.5)
        agent.radius = self.radius
        self.pose_only = settings.get("pose_only", False)
        if self.pose_only:
            sim.create_renderer = False
            sensor_specs = []
        agent.sensor_specifications = sensor_specs
        agent.action_space = {
            name: hs.agent.ActionSpec(name, hs.agent.ActuationSpec(amount))
            for name, amount in MOVES.items()
        }
        self.sim = hs.Simulator(hs.Configuration(sim, [agent]))
        self.pathfinder = self.sim.pathfinder
        if settings.get("load_official_navmesh",False) or self.assets.articulated:
            if not self.pathfinder.load_nav_mesh(str(self.assets.navmesh)):
                self.close()
                raise RuntimeError(f"Habitat could not load {self.assets.navmesh}")
        if self.assets.articulated:
            # Navigation uses the authored initial configuration of the furnished apartment.
            for manager in (self.sim.get_rigid_object_manager(), self.sim.get_articulated_object_manager()):
                for obj in manager.get_objects_by_handle_substring("").values():
                    obj.motion_type = hs.physics.MotionType.STATIC
        if not self.pathfinder.is_loaded:
            self.close()
            raise RuntimeError("Habitat did not load a navmesh")
        self.sim.seed(seed)
        self.pathfinder.seed(seed)
        self.agent = self.sim.get_agent(0)
        self.steps = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.sim.close()

    def reset(self, position, rotation_xyzw):
        position = np.asarray(position, dtype=np.float32)
        snap = self.pathfinder.snap_point(position)
        if not np.isfinite(snap).all() or np.linalg.norm(snap - position) > 0.15:
            raise ValueError("initial pose is outside the navmesh")
        state = self.hs.AgentState()
        state.position = position
        state.rotation = self.from_coeffs(np.array(rotation_xyzw))
        self.agent.set_state(state, is_initial=True)
        self.steps = [self.pose()]
        return self.steps[0] if self.pose_only else self.observe()

    def pose(self):
        state = self.agent.get_state()
        return {"position": state.position.tolist(), "rotation_xyzw": self.to_coeffs(state.rotation).tolist()}

    def forward(self):
        return self.rotate(self.agent.get_state().rotation, np.array([0., 0., -1.]))

    @staticmethod
    def sensor_name(name, view):
        return name if view == "front" else f"{name}_{view}"

    def camera(self, view="front"):
        state = self.agent.get_state().sensor_states[self.sensor_name("depth", view)]
        width, height = self.depth_width, self.depth_height
        # Live evidence must use the same native scalars as a reloaded frame.
        focal = float(self.depth_focal)
        return {"position": state.position.tolist(), "rotation_xyzw": self.to_coeffs(state.rotation).tolist(),
                "fx": focal, "fy": focal, "cx": (width - 1) / 2, "cy": (height - 1) / 2,
                "width": width, "height": height,
                "coordinate_system": "habitat_x_right_y_up_z_back", "depth_units": "m"}

    def unpack(self, raw):
        def metric_depth(value):
            return np.clip(value, self.depth_min, self.depth_max).copy()
        front = {"rgb": raw["rgb"][..., :3].copy(), "depth": metric_depth(raw["depth"])}
        if len(self.views) > 1:
            front["views"] = {"front": dict(front)}
            for view in self.views:
                if view != "front":
                    front["views"][view] = {"rgb": raw[self.sensor_name("rgb", view)][..., :3].copy(),
                                            "depth": metric_depth(raw[self.sensor_name("depth", view)])}
        if self.range_specs:
            clouds=[]
            state=self.agent.get_state().sensor_states
            for name,(width,rows,hf,source) in self.range_specs.items():
                depth=np.asarray(raw[name]).reshape(rows,width)
                v,u=np.nonzero(np.isfinite(depth)&(depth>.04)&(depth<self.depth_max))
                sensor=state[name]
                origin=np.asarray(sensor.position,dtype=float)
                focal=width/(2*np.tan(np.radians(hf)/2))
                camera={"position":origin,"rotation_xyzw":self.to_coeffs(sensor.rotation),
                        "fx":focal,"fy":focal,"cx":(width-1)/2,"cy":(rows-1)/2}
                pts=camera_points(u,v,depth[v,u],camera)
                rel=pts-origin
                keep=np.linalg.norm(rel,axis=1)<self.depth_max
                if source=="lidar":
                    elevation=np.degrees(np.arctan2(rel[:,1],np.linalg.norm(rel[:,[0,2]],axis=1)))
                    keep &= (elevation>=-7.)&(elevation<=52.)
                cloud={"source":source,"origin":origin.tolist(),
                       "points":pts[keep].astype(np.float32)}
                if source=="ground_depth":
                    # Endpoint-only point clouds lose the missing rays that
                    # directly probe the expected floor. Retain calibrated depth.
                    cloud["depth"]=metric_depth(depth)
                    cloud["depth_camera"]={**camera,"position":origin.tolist(),
                                             "rotation_xyzw":np.asarray(camera["rotation_xyzw"]).tolist()}
                clouds.append(cloud)
            front["mapping_clouds"]=clouds
        return front

    def observe(self):
        return self.unpack(self.sim.get_sensor_observations())

    def step(self, action, *, unpack=True):
        raw = self.sim.step(action)
        pose = self.pose()
        collided = bool(raw.get("collided", False))
        self.steps.append(dict(pose, action=action, collided=collided))
        # Preserve native simulator stepping/pose/metrics. Intermediate turns
        # do not need to copy every image or construct all 8 range clouds.
        return self.unpack(raw) if unpack else None

    def step_without_observation(self, action):
        if action not in {"turn_left","turn_right"}:
            raise ValueError("only intermediate in-place turns may omit unpacking")
        self.step(action,unpack=False)

    def path(self, start, end):
        path = self.hs.ShortestPath()
        path.requested_start = np.asarray(start, dtype=np.float32)
        path.requested_end = np.asarray(end, dtype=np.float32)
        if not self.pathfinder.find_path(path):
            return float("inf"), []
        return float(path.geodesic_distance), [np.asarray(p).tolist() for p in path.points]
