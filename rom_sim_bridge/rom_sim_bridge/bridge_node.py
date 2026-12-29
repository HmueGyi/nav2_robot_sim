#!/usr/bin/env python3
"""ROM robot simulation bridge.

This node emulates the robot-side ROM services/topics consumed by the Qt GUI
and translates them to a headless TurtleBot3 Gazebo simulation.

It owns the GUI-facing contract:
  topics: map, map_bfp_publisher, which_nav, odom, diff_controller/odom,
          scan, tf, cmd_vel, cmd_vel_qt_to_twist, /joy, /<name>/relocate
  services: /which_name, /which_maps, /construct_yaml_and_bt,
            /add_line_obstacles, /which_tasks, /which_voice_command,
            /edu_robot/stop_robot

A lightweight goal controller drives the robot through /cmd_vel.  The bridge
also merges teleoperation from the Qt GUI (cmd_vel_qt_to_twist), a physical
joystick (/joy) and external /cmd_vel publishers.  If Gazebo telemetry is
unavailable the node falls back to integrating cmd_vel and ray-casting the
static map so the GUI still receives valid telemetry.

Live mapping implements a compact occupancy-grid SLAM loop: every incoming
/scan is integrated into a log-odds grid using the current robot pose, and the
resulting nav_msgs/OccupancyGrid is published on /map while /which_nav reports
"mapping" / "remapping".
"""

import math
import os
import threading
import time
from collections import deque

import numpy as np
import yaml
from PIL import Image

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)

from ament_index_python.packages import get_package_share_directory

from geometry_msgs.msg import (
    Pose,
    Pose2D,
    PoseStamped,
    PoseWithCovarianceStamped,
    TransformStamped,
    Twist,
)
from nav_msgs.msg import MapMetaData, OccupancyGrid, Odometry
from nav_msgs.srv import SetMap
from nav2_msgs.srv import LoadMap
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_msgs.msg import TFMessage

from rom_interfaces.srv import (
    AddObstacles,
    ConstructYaml,
    UpdateMap,
    WhichMaps,
    WhichTasks,
    WhichVoiceCommand,
)

HANDSHAKE_TOKEN = "*#5447972162718281828459#"
MAX_LINEAR_SPEED = 0.20
MAX_ANGULAR_SPEED = 0.90


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def quat_to_yaw(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def yaw_to_quat(yaw):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def compose_2d(a, b):
    """Compose two planar transforms (x, y, yaw)."""
    c = math.cos(a[2])
    s = math.sin(a[2])
    return (
        a[0] + c * b[0] - s * b[1],
        a[1] + s * b[0] + c * b[1],
        wrap_angle(a[2] + b[2]),
    )


class RomSimBridge(Node):
    def __init__(self):
        super().__init__("rom_sim_bridge")

        self.declare_parameter("robot_name", "yoyo_robot")
        self.declare_parameter("robot_diameter", 0.63)
        self.declare_parameter("map_name", "restaurant_map_v2")
        self.declare_parameter("map_file", "")
        self.declare_parameter("data_dir", "")
        self.declare_parameter("max_linear_speed", MAX_LINEAR_SPEED)
        self.declare_parameter("max_angular_speed", MAX_ANGULAR_SPEED)
        self.declare_parameter("goal_tolerance", 0.05)
        self.declare_parameter("map_directory", "")
        self.declare_parameter("scan_frame_id", "laser")
        self.declare_parameter("joy_linear_axis", 1)
        self.declare_parameter("joy_angular_axis", 0)
        self.declare_parameter("joy_deadzone", 0.05)

        self.robot_name = self.get_parameter("robot_name").value
        self.robot_diameter = float(self.get_parameter("robot_diameter").value)
        self.map_name = self.get_parameter("map_name").value
        self.max_lin = float(self.get_parameter("max_linear_speed").value)
        self.max_ang = float(self.get_parameter("max_angular_speed").value)
        self.goal_tol = float(self.get_parameter("goal_tolerance").value)
        self.scan_frame_id = str(self.get_parameter("scan_frame_id").value)
        self.joy_linear_axis = int(self.get_parameter("joy_linear_axis").value)
        self.joy_angular_axis = int(self.get_parameter("joy_angular_axis").value)
        self.joy_deadzone = float(self.get_parameter("joy_deadzone").value)

        data_dir = self.get_parameter("data_dir").value
        if not data_dir:
            data_dir = os.path.join(
                get_package_share_directory("rom_sim_bridge"), "data"
            )
        self.data_dir = data_dir
        map_directory = self.get_parameter("map_directory").value
        if not map_directory:
            map_directory = os.path.join(self.data_dir, "maps")
        self.map_directory = map_directory

        self.lock = threading.RLock()
        self.cb_group = ReentrantCallbackGroup()

        # ------------------------------------------------------------------
        # Static map
        # ------------------------------------------------------------------
        map_file = self.get_parameter("map_file").value
        if not map_file:
            map_file = os.path.join(
                self.data_dir, "maps", self.map_name + ".yaml"
            )
        self.map_meta, self.occ_grid, self.map_msg = self._load_map(map_file)
        self.map_height = self.map_meta["height"]
        self.map_width = self.map_meta["width"]
        self.map_res = self.map_meta["resolution"]
        self.map_origin_x = self.map_meta["origin_x"]
        self.map_origin_y = self.map_meta["origin_y"]
        self.current_map_name = self.map_name + ".yaml"

        # ------------------------------------------------------------------
        # Robot state
        # ------------------------------------------------------------------
        self.odom_pose = [0.0, 0.0, 0.0]  # x, y, yaw in odom frame
        self.odom_twist = [0.0, 0.0]
        self.map_to_odom = [0.0, 0.0, 0.0]  # map -> odom transform
        self.last_gazebo_odom = 0.0
        self.last_gazebo_scan = 0.0
        self.last_lidar_scan = 0.0
        self.last_control_tick = time.monotonic()
        self.last_map_publish = 0.0

        self.manual_lin = 0.0
        self.manual_ang = 0.0
        self.manual_time = 0.0
        self.manual_source = "none"  # gui | joy | external | none
        # Keep publishing a zero twist briefly after teleop ends so the Gazebo
        # diff-drive plugin stops, then release /cmd_vel for external teleop.
        self.zero_publish_until = 0.0
        # The bridge publishes autonomous commands to /cmd_vel and also
        # subscribes to /cmd_vel for external teleop.  DDS delivers our own
        # messages back to us; keep a short history (timestamp, lin, ang) so
        # delayed echoes are ignored even though the velocity changes every
        # 50 ms control tick.
        self.self_cmd_history = deque(maxlen=200)

        self.nav_queue = []
        self.nav_index = 0
        self.nav_active = False
        self.nav_loop = False
        self.nav_kind = ""

        self.obstacles = []
        self.extra_map_names = []
        self.saved_maps = {}

        # ------------------------------------------------------------------
        # Mapping state (occupancy-grid SLAM)
        # ------------------------------------------------------------------
        self.mode = "navigation"  # navigation | mapping | remapping
        self.live_log_odds = None
        self.live_dirty = False
        self.live_map_meta = dict(self.map_meta)
        self.live_map_msg = None

        # ------------------------------------------------------------------
        # Seeded lists (waypoints / service / patrol / path)
        # ------------------------------------------------------------------
        self.lists = {
            "waypoints": [],
            "service": [],
            "patrol": [],
            "path": [],
        }
        self._load_seed_lists()
        self._load_seed_obstacles()

        # ------------------------------------------------------------------
        # QoS profiles
        # ------------------------------------------------------------------
        latched_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        reliable_qos = QoSProfile(
            depth=10,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.latched_qos = latched_qos
        self.reliable_qos = reliable_qos
        self.scan_qos = qos_profile_sensor_data

        # ------------------------------------------------------------------
        # Publishers
        # ------------------------------------------------------------------
        # /map and /which_nav are latched (TRANSIENT_LOCAL + RELIABLE) so a
        # late-joining GUI receives the latest map/mode immediately.
        self.pub_map = self.create_publisher(OccupancyGrid, "map", latched_qos)
        # Standard map metadata topic (same latched profile) for compatibility
        # with map_server/map-editor tooling.
        self.pub_map_metadata = self.create_publisher(
            MapMetaData, "map_metadata", latched_qos
        )
        self.pub_map_bfp = self.create_publisher(Pose2D, "map_bfp_publisher", reliable_qos)
        self.pub_which_nav = self.create_publisher(String, "which_nav", latched_qos)
        self.pub_odom = self.create_publisher(Odometry, "odom", reliable_qos)
        self.pub_ctrl_odom = self.create_publisher(
            Odometry, "diff_controller/odom", reliable_qos
        )
        # Laser scans use standard sensor-data QoS (BEST_EFFORT, VOLATILE).
        self.pub_scan = self.create_publisher(LaserScan, "scan", self.scan_qos)
        self.pub_tf = self.create_publisher(TFMessage, "tf", reliable_qos)
        self.pub_cmd_vel = self.create_publisher(Twist, "cmd_vel", reliable_qos)
        self.pub_ctrl_cmd = self.create_publisher(
            Twist, "diff_controller/cmd_vel_unstamped", reliable_qos
        )

        # ------------------------------------------------------------------
        # Subscribers
        # ------------------------------------------------------------------
        self.create_subscription(
            Odometry,
            "gazebo_odom",
            self._gazebo_odom_cb,
            reliable_qos,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            LaserScan,
            "gazebo_scan",
            self._gazebo_scan_cb,
            qos_profile_sensor_data,
            callback_group=self.cb_group,
        )
        # Physical LD14/LD14P scans are remapped to /ldlidar/scan by the
        # tmuxinator session; forward them to /scan when present.
        self.create_subscription(
            LaserScan,
            "/ldlidar/scan",
            self._lidar_scan_cb,
            qos_profile_sensor_data,
            callback_group=self.cb_group,
        )
        # Mapping consumes the GUI-facing /scan topic, so both bridge-produced
        # and externally injected LaserScan messages update the live grid.
        self.create_subscription(
            LaserScan,
            "scan",
            self._scan_mapping_cb,
            qos_profile_sensor_data,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            Twist,
            "cmd_vel_qt_to_twist",
            self._gui_cmd_vel_cb,
            reliable_qos,
            callback_group=self.cb_group,
        )
        # External /cmd_vel publishers (teleop_twist_joy, tests, other nodes)
        # are accepted and forwarded to Gazebo. Own publications are filtered.
        self.create_subscription(
            Twist,
            "cmd_vel",
            self._external_cmd_vel_cb,
            reliable_qos,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            Joy,
            "joy",
            self._joy_cb,
            reliable_qos,
            callback_group=self.cb_group,
        )
        relocate_topics = {
            "/relocate",
            "/" + self.robot_name.strip("/") + "/relocate",
            "/yoyo_robot/relocate",
        }
        for topic in relocate_topics:
            self.create_subscription(
                PoseWithCovarianceStamped,
                topic,
                self._relocate_cb,
                10,
                callback_group=self.cb_group,
            )

        # ------------------------------------------------------------------
        # Services
        # ------------------------------------------------------------------
        self.create_service(
            WhichMaps,
            "which_name",
            self._which_name_srv,
            callback_group=self.cb_group,
        )
        self.create_service(
            WhichMaps,
            "which_maps",
            self._which_maps_srv,
            callback_group=self.cb_group,
        )
        self.create_service(
            ConstructYaml,
            "construct_yaml_and_bt",
            self._construct_yaml_srv,
            callback_group=self.cb_group,
        )
        self.create_service(
            AddObstacles,
            "add_line_obstacles",
            self._add_obstacles_srv,
            callback_group=self.cb_group,
        )
        self.create_service(
            WhichTasks,
            "which_tasks",
            self._which_tasks_srv,
            callback_group=self.cb_group,
        )
        self.create_service(
            WhichVoiceCommand,
            "which_voice_command",
            self._which_voice_command_srv,
            callback_group=self.cb_group,
        )
        self.create_service(
            SetBool,
            "/edu_robot/stop_robot",
            self._stop_robot_srv,
            callback_group=self.cb_group,
        )
        # Map Editor: push edited/erased OccupancyGrid from the GUI, save it
        # as .pgm/.yaml, update the active map and republish /map immediately.
        self.create_service(
            UpdateMap,
            "update_map",
            self._update_map_srv,
            callback_group=self.cb_group,
        )
        # Compatibility with standard map_server services.
        self.create_service(
            SetMap,
            "map_server/set_map",
            self._set_map_srv,
            callback_group=self.cb_group,
        )
        self.create_service(
            LoadMap,
            "map_server/load_map",
            self._load_map_srv,
            callback_group=self.cb_group,
        )

        # ------------------------------------------------------------------
        # Timers
        # ------------------------------------------------------------------
        self.create_timer(
            0.05, self._control_tick, callback_group=self.cb_group
        )
        self.create_timer(
            0.25, self._map_and_mode_tick, callback_group=self.cb_group
        )
        self.create_timer(
            0.2, self._scan_fallback_tick, callback_group=self.cb_group
        )

        self._publish_map()
        self._publish_which_nav()
        self.get_logger().info(
            "rom_sim_bridge ready: robot_name=%s map=%s (%dx%d @ %.3f m)"
            % (
                self.robot_name,
                self.map_name,
                self.map_width,
                self.map_height,
                self.map_res,
            )
        )

    # ======================================================================
    # Map loading / seed data
    # ======================================================================
    def _load_map(self, yaml_path):
        with open(yaml_path, "r") as f:
            meta = yaml.safe_load(f)
        image_name = meta.get("image", self.map_name + ".pgm")
        if not os.path.isabs(image_name):
            image_path = os.path.join(os.path.dirname(yaml_path), image_name)
        else:
            image_path = image_name
        res = float(meta.get("resolution", 0.05))
        origin = meta.get("origin", [0.0, 0.0, 0.0])
        negate = int(meta.get("negate", 0))
        occ_th = float(meta.get("occupied_thresh", 0.65))
        free_th = float(meta.get("free_thresh", 0.196))

        img = np.array(Image.open(image_path).convert("L"))
        h, w = img.shape
        if negate:
            img = 255 - img
        occ = (255.0 - img.astype(np.float32)) / 255.0
        data_top = np.full(img.shape, -1, dtype=np.int8)
        data_top[occ > occ_th] = 100
        data_top[occ < free_th] = 0
        # OccupancyGrid rows start at bottom-left (y = origin_y)
        data_bottom = np.flipud(data_top)

        info = {
            "width": int(w),
            "height": int(h),
            "resolution": res,
            "origin_x": float(origin[0]),
            "origin_y": float(origin[1]),
            "origin_yaw": float(origin[2]) if len(origin) > 2 else 0.0,
        }

        grid = OccupancyGrid()
        grid.header.frame_id = "map"
        grid.info.map_load_time = self.get_clock().now().to_msg()
        grid.info.resolution = res
        grid.info.width = int(w)
        grid.info.height = int(h)
        grid.info.origin.position.x = info["origin_x"]
        grid.info.origin.position.y = info["origin_y"]
        grid.info.origin.position.z = 0.0
        grid.info.origin.orientation.w = 1.0
        grid.data = data_bottom.astype(np.int8).flatten().tolist()
        return info, data_bottom, grid

    def _world_to_scene(self, wx, wy):
        """Map-frame meters -> QGraphicsScene pixel coordinates used by GUI."""
        ox = self.map_origin_x
        oy = self.map_origin_y
        res = self.map_res
        w = self.map_width
        h = self.map_height
        px_from_left = (wx - ox) / res
        py_from_top = (h - 1.0) - (wy - oy) / res
        return (px_from_left - w / 2.0, py_from_top - h / 2.0)

    LIST_FILES = {
        "waypoints": "waypoints_mode.yaml",
        "service": "service_mode.yaml",
        "patrol": "patrol_mode.yaml",
        "path": "path_mode.yaml",
    }
    LIST_FALLBACK_FILES = {
        "waypoints": "turtle_waypoints_mode.yaml",
        "service": "turtle_service_mode.yaml",
        "patrol": "turtle_patrol_mode.yaml",
        "path": None,
    }

    def _load_seed_lists(self):
        # Prefer maps saved by the Map Editor (canonical names), then fall back
        # to the packaged turtle_* seed files on first launch.
        for key in ("waypoints", "service", "patrol", "path"):
            candidates = [self.LIST_FILES[key]]
            if self.LIST_FALLBACK_FILES.get(key):
                candidates.append(self.LIST_FALLBACK_FILES[key])
            path = None
            for filename in candidates:
                candidate = os.path.join(self.data_dir, "waypoints", filename)
                if os.path.isfile(candidate):
                    path = candidate
                    break
            if path is None:
                self.get_logger().warning(
                    "Seed file missing: %s" % os.path.join(
                        self.data_dir, "waypoints", candidates[0]
                    )
                )
                continue
            try:
                with open(path, "r") as f:
                    doc = yaml.safe_load(f) or {}
                for entry in doc.get("waypoints", []) or []:
                    pose = entry.get("pose", {})
                    pos = pose.get("position", {})
                    ori = pose.get("orientation", {})
                    x = float(pos.get("x", 0.0))
                    y = float(pos.get("y", 0.0))
                    q = type("Q", (), {})()
                    q.x = float(ori.get("x", 0.0))
                    q.y = float(ori.get("y", 0.0))
                    q.z = float(ori.get("z", 0.0))
                    q.w = float(ori.get("w", 1.0))
                    yaw = quat_to_yaw(q)
                    scene = entry.get("scene_poses")
                    if isinstance(scene, dict) and "x" in scene and "y" in scene:
                        sx = float(scene.get("x", 0.0))
                        sy = float(scene.get("y", 0.0))
                        phi_raw = scene.get("phi")
                        if phi_raw is None:
                            stheta_deg = math.degrees(yaw)
                        else:
                            # Saved scene phi is radians (e.g. 1.57), but accept
                            # already-converted degrees as well.
                            phi = float(phi_raw)
                            if abs(phi) <= (2.0 * math.pi + 1e-6):
                                stheta_deg = math.degrees(phi)
                            else:
                                stheta_deg = phi
                    else:
                        sx, sy = self._world_to_scene(x, y)
                        stheta_deg = math.degrees(yaw)
                    self.lists[key].append(
                        {
                            "name": str(entry.get("name", "%s_%d" % (key, len(self.lists[key]) + 1))),
                            "x": x,
                            "y": y,
                            "yaw": yaw,
                            "sx": sx,
                            "sy": sy,
                            "stheta_deg": stheta_deg,
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(
                    "Failed loading seed list %s: %s" % (path, exc)
                )

    # ======================================================================
    # Map Editor persistence helpers (waypoints / obstacles)
    # ======================================================================
    def _save_waypoint_list(self, kind, items):
        """Persist a Map Editor point list as robot-side YAML."""
        filename = self.LIST_FILES.get(kind)
        if not filename:
            return
        docs = {"waypoints": []}
        for it in items:
            yaw = float(it.get("yaw", 0.0))
            docs["waypoints"].append(
                {
                    "name": str(it.get("name", "")),
                    "frame_id": "map",
                    "pose": {
                        "position": {
                            "x": float(it.get("x", 0.0)),
                            "y": float(it.get("y", 0.0)),
                            "z": 0.0,
                        },
                        "orientation": {
                            "x": 0.0,
                            "y": 0.0,
                            "z": math.sin(yaw / 2.0),
                            "w": math.cos(yaw / 2.0),
                        },
                    },
                    "scene_poses": {
                        "x": float(it.get("sx", 0.0)),
                        "y": float(it.get("sy", 0.0)),
                        "phi": math.radians(float(it.get("stheta_deg", 0.0))),
                    },
                }
            )
        try:
            waypoint_dir = os.path.join(self.data_dir, "waypoints")
            os.makedirs(waypoint_dir, exist_ok=True)
            path = os.path.join(waypoint_dir, filename)
            with open(path, "w") as f:
                yaml.safe_dump(docs, f, sort_keys=False)
            self.get_logger().info(
                "Saved %d %s item(s) to %s" % (len(items), kind, path)
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(
                "Could not persist %s list: %s" % (kind, exc)
            )

    def _load_seed_obstacles(self):
        path = os.path.join(self.data_dir, "obstacles", "line_obstacles.yaml")
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r") as f:
                doc = yaml.safe_load(f) or {}
            for idx, entry in enumerate(doc.get("lines", []) or []):
                if not isinstance(entry, dict) or not entry:
                    continue
                line = next(iter(entry.values()))
                sp = line.get("start_point", {})
                ep = line.get("end_point", {})
                ssp = line.get("scene_start_point", {})
                sep = line.get("scene_end_point", {})
                self.obstacles.append(
                    {
                        "start": [float(sp.get("x", 0.0)), float(sp.get("y", 0.0))],
                        "end": [float(ep.get("x", 0.0)), float(ep.get("y", 0.0))],
                        "scene_start": [float(ssp.get("x", 0.0)), float(ssp.get("y", 0.0))],
                        "scene_end": [float(sep.get("x", 0.0)), float(sep.get("y", 0.0))],
                    }
                )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning("Failed loading obstacles YAML: %s" % exc)

    def _save_obstacles(self):
        docs = {"frame_id": "map", "lines": []}
        for idx, obstacle in enumerate(self.obstacles):
            sp = obstacle["start"]
            ep = obstacle["end"]
            ssp = obstacle["scene_start"]
            sep = obstacle["scene_end"]
            docs["lines"].append(
                {
                    "line_%d" % idx: {
                        "start_point": {"x": sp[0], "y": sp[1], "z": 0.0},
                        "end_point": {"x": ep[0], "y": ep[1], "z": 0.0},
                        "scene_start_point": {"x": ssp[0], "y": ssp[1], "z": 0.0},
                        "scene_end_point": {"x": sep[0], "y": sep[1], "z": 0.0},
                    }
                }
            )
        try:
            obstacle_dir = os.path.join(self.data_dir, "obstacles")
            os.makedirs(obstacle_dir, exist_ok=True)
            path = os.path.join(obstacle_dir, "line_obstacles.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(docs, f, sort_keys=False)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning("Could not persist obstacles: %s" % exc)

    # ======================================================================
    # Telemetry callbacks
    # ======================================================================
    def _gazebo_odom_cb(self, msg):
        pose = msg.pose.pose
        x = pose.position.x
        y = pose.position.y
        yaw = quat_to_yaw(pose.orientation)
        lin = msg.twist.twist.linear.x
        ang = msg.twist.twist.angular.z
        with self.lock:
            self.odom_pose = [x, y, yaw]
            self.odom_twist = [lin, ang]
            self.last_gazebo_odom = time.monotonic()

    def _sanitize_scan(self, msg):
        rmin = float(msg.range_min) if math.isfinite(msg.range_min) and msg.range_min > 0 else 0.12
        rmax = float(msg.range_max) if math.isfinite(msg.range_max) and msg.range_max > rmin else 3.5
        clean = []
        for r in msg.ranges:
            try:
                rf = float(r)
            except Exception:  # noqa: BLE001
                rf = rmax
            if not math.isfinite(rf) or rf <= 0.0 or rf > rmax:
                rf = rmax
            if rf < rmin:
                rf = rmin
            clean.append(rf)
        out = LaserScan()
        out.header.stamp = self.get_clock().now().to_msg()
        # Use the common frame id shared with the URDF/static TF (base_link -> laser)
        out.header.frame_id = self.scan_frame_id
        out.angle_min = msg.angle_min if math.isfinite(msg.angle_min) else 0.0
        out.angle_max = msg.angle_max if math.isfinite(msg.angle_max) else 2.0 * math.pi
        out.angle_increment = (
            msg.angle_increment
            if math.isfinite(msg.angle_increment) and msg.angle_increment > 0
            else (out.angle_max - out.angle_min) / max(1, len(clean))
        )
        out.time_increment = 0.0
        out.scan_time = float(msg.scan_time) if math.isfinite(msg.scan_time) else 0.0
        out.range_min = rmin
        out.range_max = rmax
        out.ranges = clean
        out.intensities = []
        return out

    def _gazebo_scan_cb(self, msg):
        now = time.monotonic()
        with self.lock:
            self.last_gazebo_scan = now
            # Prefer the physical LiDAR when it is actively publishing.
            if (now - self.last_lidar_scan) < 1.0:
                return
        self.pub_scan.publish(self._sanitize_scan(msg))

    def _lidar_scan_cb(self, msg):
        now = time.monotonic()
        with self.lock:
            self.last_lidar_scan = now
        self.pub_scan.publish(self._sanitize_scan(msg))

    def _apply_manual_cmd_locked(self, lin, ang, reason="manual cmd_vel", source="gui"):
        self.manual_lin = float(lin)
        self.manual_ang = float(ang)
        self.manual_time = time.monotonic()
        self.manual_source = source
        if abs(self.manual_lin) > 1e-6 or abs(self.manual_ang) > 1e-6:
            self._stop_navigation_locked(reason)

    def _gui_cmd_vel_cb(self, msg):
        with self.lock:
            self._apply_manual_cmd_locked(
                msg.linear.x, msg.angular.z, "manual cmd_vel (GUI)", source="gui"
            )

    def _external_cmd_vel_cb(self, msg):
        now = time.monotonic()
        lin = float(msg.linear.x)
        ang = float(msg.angular.z)
        with self.lock:
            # Ignore echoes of bridge-originated /cmd_vel publications.  Match
            # against the recent command history (not just the latest sample)
            # because the controller updates velocity each 50 ms tick and a
            # delayed echo may arrive after a newer command was published.
            cutoff = now - 2.0
            while self.self_cmd_history and self.self_cmd_history[0][0] < cutoff:
                self.self_cmd_history.popleft()
            for _, self_lin, self_ang in self.self_cmd_history:
                if abs(lin - self_lin) < 1e-4 and abs(ang - self_ang) < 1e-4:
                    return
            self._apply_manual_cmd_locked(
                lin, ang, "manual cmd_vel", source="external"
            )

    def _joy_cb(self, msg):
        axes = list(msg.axes)
        lin_in = axes[self.joy_linear_axis] if self.joy_linear_axis < len(axes) else 0.0
        ang_in = axes[self.joy_angular_axis] if self.joy_angular_axis < len(axes) else 0.0
        if abs(lin_in) < self.joy_deadzone:
            lin_in = 0.0
        if abs(ang_in) < self.joy_deadzone:
            ang_in = 0.0
        # Normalise joystick axes and scale to the robot's safe speed limits.
        lin = max(-1.0, min(1.0, float(lin_in))) * self.max_lin
        ang = max(-1.0, min(1.0, float(ang_in))) * self.max_ang
        with self.lock:
            self._apply_manual_cmd_locked(lin, ang, "joy teleop", source="joy")

    def _scan_mapping_cb(self, msg):
        with self.lock:
            if self.mode not in ("mapping", "remapping"):
                return
            if self.live_log_odds is None:
                self._reset_live_grid(unknown=True)
            self._integrate_scan_locked(msg)

    def _relocate_cb(self, msg):
        pose = msg.pose.pose
        x = float(pose.position.x)
        y = float(pose.position.y)
        yaw = quat_to_yaw(pose.orientation)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
            return
        with self.lock:
            oyaw = self.odom_pose[2]
            dyaw = wrap_angle(yaw - oyaw)
            c = math.cos(dyaw)
            s = math.sin(dyaw)
            ox, oy = self.odom_pose[0], self.odom_pose[1]
            tx = x - (c * ox - s * oy)
            ty = y - (s * ox + c * oy)
            self.map_to_odom = [tx, ty, dyaw]
            self._stop_navigation_locked("relocation")
        self.get_logger().info(
            "Relocated map pose to (%.2f, %.2f, %.1f deg)"
            % (x, y, math.degrees(yaw))
        )

    # ======================================================================
    # Navigation controller
    # ======================================================================
    def _current_map_pose_locked(self):
        return compose_2d(self.map_to_odom, self.odom_pose)

    def _stop_navigation_locked(self, reason=""):
        if self.nav_active and reason:
            self.get_logger().info("Navigation stopped: %s" % reason)
        self.nav_active = False
        self.nav_queue = []
        self.nav_index = 0
        self.nav_kind = ""

    def _start_navigation_items_locked(self, kind, items, loop=False):
        """Start navigation for an explicit goal list (or the stored list)."""
        if not items:
            return False
        self.nav_queue = [dict(item) for item in items]
        self.nav_index = 0
        self.nav_active = True
        self.nav_loop = bool(loop)
        self.nav_kind = kind
        # Manual command must not override a fresh navigation request.
        self.manual_time = 0.0
        self.manual_lin = 0.0
        self.manual_ang = 0.0
        self.get_logger().info(
            "Starting %s navigation (%d goals): %s"
            % (
                kind,
                len(self.nav_queue),
                ", ".join(str(item.get("name", "?")) for item in self.nav_queue),
            )
        )
        return True

    def _start_navigation_locked(self, kind, loop=False):
        return self._start_navigation_items_locked(
            kind, self.lists.get(kind, []), loop=loop
        )

    def _nav_velocity_locked(self):
        """Compute (linear, angular) velocity toward current goal."""
        if not self.nav_active or not self.nav_queue:
            return 0.0, 0.0
        mx, my, myaw = self._current_map_pose_locked()

        # Advance through reached goals (support tiny waypoint spacing).
        for _ in range(len(self.nav_queue) + 1):
            goal = self.nav_queue[self.nav_index]
            dx = goal["x"] - mx
            dy = goal["y"] - my
            dist = math.hypot(dx, dy)
            if dist > self.goal_tol:
                break
            self.nav_index += 1
            if self.nav_index >= len(self.nav_queue):
                if self.nav_loop:
                    self.nav_index = 0
                else:
                    self._stop_navigation_locked("completed")
                    return 0.0, 0.0
        if not self.nav_active:
            return 0.0, 0.0

        goal = self.nav_queue[self.nav_index]
        dx = goal["x"] - mx
        dy = goal["y"] - my
        dist = math.hypot(dx, dy)
        yaw_err = wrap_angle(math.atan2(dy, dx) - myaw)

        if abs(yaw_err) > 0.55:
            lin = 0.0
            ang = max(-self.max_ang, min(self.max_ang, 1.8 * yaw_err))
        else:
            lin = max(0.0, min(self.max_lin, 0.9 * dist + 0.04))
            ang = max(-self.max_ang, min(self.max_ang, 1.6 * yaw_err))
        return lin, ang

    # ======================================================================
    # Periodic callbacks
    # ======================================================================
    def _control_tick(self):
        now = time.monotonic()
        with self.lock:
            dt = max(0.0, min(0.2, now - self.last_control_tick))
            self.last_control_tick = now

            manual_active = (now - self.manual_time) < 0.5
            if manual_active and (
                abs(self.manual_lin) > 1e-6 or abs(self.manual_ang) > 1e-6
            ):
                lin = max(-0.35, min(0.35, self.manual_lin))
                ang = max(-1.2, min(1.2, self.manual_ang))
            elif self.nav_active:
                lin, ang = self._nav_velocity_locked()
            else:
                lin, ang = 0.0, 0.0
            if not manual_active:
                self.manual_lin = 0.0
                self.manual_ang = 0.0

            command_active = (
                (manual_active and (abs(lin) > 1e-6 or abs(ang) > 1e-6))
                or self.nav_active
            )
            if command_active:
                # Keep publishing zero for 0.30 s after motion ends so Gazebo
                # receives a stop command, then become silent on /cmd_vel.
                self.zero_publish_until = now + 0.30

            should_publish_cmd = command_active or (now < self.zero_publish_until)
            external_active = (
                manual_active
                and self.manual_source == "external"
                and (abs(self.manual_lin) > 1e-6 or abs(self.manual_ang) > 1e-6)
            )

            # If Gazebo is not providing odometry, integrate locally so the
            # controller and GUI remain functional.
            gazebo_fresh = (now - self.last_gazebo_odom) < 1.0
            if not gazebo_fresh:
                x, y, yaw = self.odom_pose
                yaw = wrap_angle(yaw + ang * dt)
                x += lin * math.cos(yaw) * dt
                y += lin * math.sin(yaw) * dt
                self.odom_pose = [x, y, yaw]
                self.odom_twist = [lin, ang]

            if should_publish_cmd:
                twist = Twist()
                twist.linear.x = float(lin)
                twist.angular.z = float(ang)
                if not external_active:
                    # External /cmd_vel is already on the wire and directly
                    # drives Gazebo; republishing it would create a loop.
                    self.self_cmd_history.append(
                        (now, float(lin), float(ang))
                    )
                    self.pub_cmd_vel.publish(twist)
                self.pub_ctrl_cmd.publish(twist)

            self._publish_telemetry_locked(now, lin, ang)

    def _publish_telemetry_locked(self, now, lin, ang):
        stamp = self.get_clock().now().to_msg()
        ox, oy, oyaw = self.odom_pose
        mx, my, myaw = self._current_map_pose_locked()
        mtx, mty, mtyaw = self.map_to_odom

        # Odometry messages in odom frame
        od = Odometry()
        od.header.stamp = stamp
        od.header.frame_id = "odom"
        od.child_frame_id = "base_footprint"
        od.pose.pose.position.x = ox
        od.pose.pose.position.y = oy
        od.pose.pose.position.z = 0.0
        q = yaw_to_quat(oyaw)
        od.pose.pose.orientation.x = q[0]
        od.pose.pose.orientation.y = q[1]
        od.pose.pose.orientation.z = q[2]
        od.pose.pose.orientation.w = q[3]
        od.pose.covariance[0] = 0.01
        od.pose.covariance[7] = 0.01
        od.pose.covariance[35] = 0.02
        od.twist.twist.linear.x = float(lin)
        od.twist.twist.angular.z = float(ang)
        od.twist.covariance[0] = 0.01
        od.twist.covariance[35] = 0.02
        self.pub_odom.publish(od)
        self.pub_ctrl_odom.publish(od)

        # map -> base_footprint pose for the GUI (theta in degrees)
        bfp = Pose2D()
        bfp.x = float(mx)
        bfp.y = float(my)
        bfp.theta = math.degrees(wrap_angle(myaw))
        self.pub_map_bfp.publish(bfp)

        # TF: map->odom and odom->base_footprint
        tf_msg = TFMessage()
        t1 = TransformStamped()
        t1.header.stamp = stamp
        t1.header.frame_id = "map"
        t1.child_frame_id = "odom"
        t1.transform.translation.x = float(mtx)
        t1.transform.translation.y = float(mty)
        t1.transform.translation.z = 0.0
        q1 = yaw_to_quat(mtyaw)
        t1.transform.rotation.x = q1[0]
        t1.transform.rotation.y = q1[1]
        t1.transform.rotation.z = q1[2]
        t1.transform.rotation.w = q1[3]

        t2 = TransformStamped()
        t2.header.stamp = stamp
        t2.header.frame_id = "odom"
        t2.child_frame_id = "base_footprint"
        t2.transform.translation.x = float(ox)
        t2.transform.translation.y = float(oy)
        t2.transform.translation.z = 0.0
        q2 = yaw_to_quat(oyaw)
        t2.transform.rotation.x = q2[0]
        t2.transform.rotation.y = q2[1]
        t2.transform.rotation.z = q2[2]
        t2.transform.rotation.w = q2[3]
        tf_msg.transforms = [t1, t2]
        self.pub_tf.publish(tf_msg)

    # ======================================================================
    # Live mapping (occupancy-grid SLAM)
    # ======================================================================
    def _reset_live_grid(self, unknown=True):
        """Initialise the live mapping grid (bottom-up rows, map frame)."""
        meta = dict(self.map_meta)
        h = int(meta["height"])
        w = int(meta["width"])
        self.live_map_meta = meta
        if unknown:
            self.live_log_odds = np.zeros((h, w), dtype=np.float32)
        else:
            # Seed from the currently selected occupancy grid.
            grid = np.zeros((h, w), dtype=np.float32)
            occ = self.occ_grid
            if occ is not None and occ.shape == (h, w):
                grid[occ == 0] = -1.0
                grid[occ == 100] = 1.5
            self.live_log_odds = grid
        self.live_map_msg = None
        self.live_dirty = True

    def _integrate_scan_locked(self, scan):
        """Integrate one LaserScan into the live log-odds occupancy grid."""
        lo = self.live_log_odds
        if lo is None:
            return
        meta = self.live_map_meta
        h = int(meta["height"])
        w = int(meta["width"])
        res = float(meta["resolution"])
        ox = float(meta["origin_x"])
        oy = float(meta["origin_y"])
        if lo.shape != (h, w) or res <= 0.0:
            return

        inc = float(scan.angle_increment)
        if not math.isfinite(inc) or abs(inc) < 1e-9:
            return
        ranges = list(scan.ranges)
        if not ranges:
            return
        # Keep the SLAM loop fast for very dense scans.
        stride = max(1, len(ranges) // 360)
        rmin = float(scan.range_min) if math.isfinite(scan.range_min) and scan.range_min > 0 else 0.12
        rmax = float(scan.range_max) if math.isfinite(scan.range_max) and scan.range_max > rmin else 3.5
        mx, my, myaw = self._current_map_pose_locked()
        angle = float(scan.angle_min)
        updated = 0

        for idx in range(0, len(ranges), stride):
            r_raw = ranges[idx]
            a = angle + idx * inc
            try:
                r = float(r_raw)
            except Exception:  # noqa: BLE001
                continue
            if not math.isfinite(r) or r <= 0.0:
                continue
            clipped = r >= (rmax - 1e-3)
            r = max(rmin, min(rmax, r))
            theta = myaw + a
            ca = math.cos(theta)
            sa = math.sin(theta)

            if not clipped:
                ix = int((mx + ca * r - ox) / res)
                iy = int((my + sa * r - oy) / res)
                if 0 <= ix < w and 0 <= iy < h:
                    lo[iy, ix] = min(5.0, lo[iy, ix] + 0.85)
                    updated += 1

            # Mark traversed cells free up to (but not including) the hit.
            r_free = rmin
            free_end = r if clipped else max(rmin, r - res * 0.5)
            while r_free < free_end:
                ix = int((mx + ca * r_free - ox) / res)
                iy = int((my + sa * r_free - oy) / res)
                if 0 <= ix < w and 0 <= iy < h:
                    lo[iy, ix] = max(-5.0, lo[iy, ix] - 0.28)
                r_free += res

        if updated > 0:
            self.live_dirty = True

    def _live_map_msg_locked(self):
        meta = self.live_map_meta
        lo = self.live_log_odds
        if lo is None:
            return self.map_msg
        data = np.full(lo.shape, -1, dtype=np.int8)
        data[lo > 0.40] = 100
        data[lo < -0.40] = 0
        msg = OccupancyGrid()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.map_load_time = msg.header.stamp
        msg.info.resolution = float(meta["resolution"])
        msg.info.width = int(meta["width"])
        msg.info.height = int(meta["height"])
        msg.info.origin.position.x = float(meta["origin_x"])
        msg.info.origin.position.y = float(meta["origin_y"])
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = data.flatten().tolist()
        self.live_map_msg = msg
        self.live_dirty = False
        return msg

    def _map_and_mode_tick(self):
        now = time.monotonic()
        with self.lock:
            live = self.mode in ("mapping", "remapping") and self.live_log_odds is not None
            dirty = self.live_dirty
            last = self.last_map_publish
        if live:
            if dirty or (now - last) >= 0.5:
                self._publish_map()
        else:
            if (now - last) >= 1.0:
                self._publish_map()

    def _publish_map(self, force=False):
        with self.lock:
            if self.mode in ("mapping", "remapping") and self.live_log_odds is not None:
                if force or self.live_dirty or self.live_map_msg is None:
                    msg = self._live_map_msg_locked()
                else:
                    msg = self.live_map_msg
            else:
                msg = self.map_msg
            msg.header.stamp = self.get_clock().now().to_msg()
            self.last_map_publish = time.monotonic()
        self.pub_map.publish(msg)
        meta = MapMetaData()
        meta.map_load_time = msg.info.map_load_time
        meta.resolution = msg.info.resolution
        meta.width = msg.info.width
        meta.height = msg.info.height
        meta.origin = msg.info.origin
        self.pub_map_metadata.publish(meta)

    def _publish_which_nav(self):
        msg = String()
        msg.data = self.mode
        self.pub_which_nav.publish(msg)

    def _scan_fallback_tick(self):
        now = time.monotonic()
        with self.lock:
            if (now - self.last_gazebo_scan) < 2.0 or (now - self.last_lidar_scan) < 2.0:
                return
            mx, my, myaw = self._current_map_pose_locked()
            grid = self.occ_grid
            w = self.map_width
            h = self.map_height
            res = self.map_res
            ox = self.map_origin_x
            oy = self.map_origin_y

            n_rays = 360
            ranges = []
            rmin = 0.12
            rmax = 3.5
            step = 0.04
            for i in range(n_rays):
                angle = myaw + (2.0 * math.pi * i / n_rays)
                ca = math.cos(angle)
                sa = math.sin(angle)
                r = rmin
                hit = rmax
                while r <= rmax:
                    wx = mx + ca * r
                    wy = my + sa * r
                    ix = int((wx - ox) / res)
                    iy = int((wy - oy) / res)
                    if ix < 0 or iy < 0 or ix >= w or iy >= h:
                        hit = r
                        break
                    if grid[iy, ix] == 100:
                        hit = r
                        break
                    r += step
                ranges.append(float(max(rmin, min(rmax, hit))))

        scan = LaserScan()
        scan.header.stamp = self.get_clock().now().to_msg()
        scan.header.frame_id = self.scan_frame_id
        scan.angle_min = 0.0
        scan.angle_max = 2.0 * math.pi
        scan.angle_increment = 2.0 * math.pi / n_rays
        scan.time_increment = 0.0
        scan.scan_time = 0.2
        scan.range_min = rmin
        scan.range_max = rmax
        scan.ranges = ranges
        scan.intensities = []
        self.pub_scan.publish(scan)

    # ======================================================================
    # Service handlers
    # ======================================================================
    def _fill_handshake(self, response):
        response.status = 14
        response.robot_namespace = self.robot_name
        response.robot_diameter = float(self.robot_diameter)
        response.total_maps = 0
        response.map_names = []
        return response

    def _which_name_srv(self, request, response):
        # Only a proper handshake request with the expected token may succeed.
        if (
            request.request_string == "handshake"
            and request.login_access_token == HANDSHAKE_TOKEN
        ):
            return self._fill_handshake(response)
        response.status = 15
        response.robot_namespace = ""
        response.robot_diameter = float(self.robot_diameter)
        response.total_maps = 0
        response.map_names = []
        return response

    def _all_map_names(self):
        names = [self.map_name + ".yaml"]
        try:
            if os.path.isdir(self.map_directory):
                for fn in sorted(os.listdir(self.map_directory)):
                    if fn.endswith(".yaml") and fn != "active_map.yaml" and fn not in names:
                        names.append(fn)
        except OSError:
            pass
        for name in list(self.saved_maps.keys()) + self.extra_map_names:
            if name not in names:
                names.append(name)
        return names

    def _grid_to_map_msg(self, meta, occ_bottom):
        msg = OccupancyGrid()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.map_load_time = msg.header.stamp
        msg.info.resolution = float(meta["resolution"])
        msg.info.width = int(meta["width"])
        msg.info.height = int(meta["height"])
        msg.info.origin.position.x = float(meta["origin_x"])
        msg.info.origin.position.y = float(meta["origin_y"])
        msg.info.origin.position.z = 0.0
        q = yaw_to_quat(float(meta.get("origin_yaw", 0.0)))
        msg.info.origin.orientation.x = q[0]
        msg.info.origin.orientation.y = q[1]
        msg.info.origin.orientation.z = q[2]
        msg.info.origin.orientation.w = q[3]
        msg.data = np.asarray(occ_bottom, dtype=np.int8).flatten().tolist()
        return msg

    def _write_map_files(self, name, meta, occ_bottom):
        """Write clean <name>.pgm and <name>.yaml preserving map metadata."""
        if not name.endswith(".yaml"):
            name += ".yaml"
        if "/" in name or "\\" in name or name in (".yaml", "..yaml"):
            return False, "invalid map name"
        try:
            os.makedirs(self.map_directory, exist_ok=True)
            base = name[:-5]
            top_down = np.flipud(np.asarray(occ_bottom, dtype=np.int8))
            img = np.full(top_down.shape, 205, dtype=np.uint8)  # unknown
            img[top_down == 0] = 254                            # free (white)
            img[top_down == 100] = 0                            # occupied (black)
            other = (top_down > 0) & (top_down < 100)
            if np.any(other):
                vals = top_down[other].astype(np.float32)
                img[other] = np.clip(255.0 - vals * 2.55, 0, 255).astype(np.uint8)
            pgm_path = os.path.join(self.map_directory, base + ".pgm")
            yaml_path = os.path.join(self.map_directory, base + ".yaml")
            Image.fromarray(img, mode="L").save(pgm_path)
            with open(yaml_path, "w") as f:
                yaml.safe_dump(
                    {
                        "image": base + ".pgm",
                        "resolution": float(meta["resolution"]),
                        "origin": [
                            float(meta["origin_x"]),
                            float(meta["origin_y"]),
                            float(meta.get("origin_yaw", 0.0)),
                        ],
                        "negate": 0,
                        "occupied_thresh": 0.65,
                        "free_thresh": 0.196,
                    },
                    f,
                    sort_keys=False,
                )
            return True, yaml_path
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    def _parse_occupancy_grid(self, grid):
        """Validate a GUI/SetMap OccupancyGrid and return (meta, ndarray)."""
        if grid is None:
            raise ValueError("missing OccupancyGrid")
        info = grid.info
        w = int(info.width)
        h = int(info.height)
        res = float(info.resolution)
        if w <= 0 or h <= 0:
            raise ValueError("map width/height must be positive")
        if not math.isfinite(res) or res <= 0.0:
            raise ValueError("map resolution must be positive")
        ox = float(info.origin.position.x)
        oy = float(info.origin.position.y)
        if not (math.isfinite(ox) and math.isfinite(oy)):
            raise ValueError("map origin must be finite")
        origin_yaw = quat_to_yaw(info.origin.orientation)
        if not math.isfinite(origin_yaw):
            origin_yaw = 0.0
        values = list(grid.data)
        if len(values) != w * h:
            raise ValueError(
                "map data length %d != width*height %d" % (len(values), w * h)
            )
        arr = np.asarray(values, dtype=np.int16)
        if np.any(arr < -1) or np.any(arr > 100):
            raise ValueError("map data values must be -1 or 0..100")
        meta = {
            "width": w,
            "height": h,
            "resolution": res,
            "origin_x": ox,
            "origin_y": oy,
            "origin_yaw": origin_yaw,
        }
        return meta, arr.astype(np.int8).reshape((h, w))

    def _apply_map_locked(self, meta, occ_bottom, save_name=None):
        """Install a new active map, optionally persist it and publish /map."""
        h = int(meta["height"])
        w = int(meta["width"])
        occ = np.asarray(occ_bottom, dtype=np.int8).reshape((h, w)).copy()
        self.map_meta = dict(meta)
        self.occ_grid = occ
        self.map_msg = self._grid_to_map_msg(self.map_meta, occ)
        self.map_height = h
        self.map_width = w
        self.map_res = float(meta["resolution"])
        self.map_origin_x = float(meta["origin_x"])
        self.map_origin_y = float(meta["origin_y"])
        self.mode = "navigation"
        self._reset_live_grid(unknown=True)
        if save_name:
            if not save_name.endswith(".yaml"):
                save_name += ".yaml"
            ok, detail = self._write_map_files(save_name, self.map_meta, occ)
            if not ok:
                return False, "failed to save %s: %s" % (save_name, detail)
            self.current_map_name = save_name
            self.saved_maps[save_name] = {
                "meta": dict(self.map_meta),
                "grid": occ.copy(),
            }
            if (
                save_name != self.map_name + ".yaml"
                and save_name not in self.extra_map_names
            ):
                self.extra_map_names.append(save_name)
        self._publish_map(force=True)
        self._publish_which_nav()
        if save_name:
            return True, "Map updated and saved as %s" % save_name
        return True, "Map updated"

    def _save_current_map(self, name):
        """Persist the active map as <name>.yaml/<name>.pgm and cache it."""
        if not name.endswith(".yaml"):
            name += ".yaml"
        with self.lock:
            if self.mode in ("mapping", "remapping") and self.live_log_odds is not None:
                lo = self.live_log_odds
                data = np.full(lo.shape, -1, dtype=np.int8)
                data[lo > 0.40] = 100
                data[lo < -0.40] = 0
                meta = dict(self.live_map_meta)
            else:
                data = np.asarray(self.occ_grid, dtype=np.int8).copy()
                meta = dict(self.map_meta)
            ok, detail = self._write_map_files(name, meta, data)
            if ok:
                self.saved_maps[name] = {"meta": meta, "grid": data.copy()}
                self.current_map_name = name
                if name != self.map_name + ".yaml" and name not in self.extra_map_names:
                    self.extra_map_names.append(name)
                # If the map was saved while mapping, make the saved live grid
                # the active map so switching back to navigation does not
                # revert to the stale pre-mapping map.
                if self.mode in ("mapping", "remapping"):
                    self.map_meta = dict(meta)
                    self.occ_grid = np.asarray(data, dtype=np.int8).copy()
                    self.map_msg = self._grid_to_map_msg(self.map_meta, self.occ_grid)
                    self.map_height = int(meta["height"])
                    self.map_width = int(meta["width"])
                    self.map_res = float(meta["resolution"])
                    self.map_origin_x = float(meta["origin_x"])
                    self.map_origin_y = float(meta["origin_y"])
                self.get_logger().info(
                    "Saved map %s -> %s (active map updated)" % (name, detail)
                )
            else:
                self.get_logger().warning(
                    "Could not persist map %s: %s" % (name, detail)
                )
            return ok, detail

    def _update_map_srv(self, request, response):
        response.status = -1
        response.message = ""
        response.map_name = ""
        try:
            meta, occ = self._parse_occupancy_grid(request.map)
        except Exception as exc:  # noqa: BLE001
            response.message = "Invalid map: %s" % exc
            return response

        name = (request.map_name or "").strip()
        with self.lock:
            if not name:
                name = self.current_map_name
            if not name.endswith(".yaml"):
                name += ".yaml"
            ok, msg = self._apply_map_locked(meta, occ, save_name=name)
        response.status = 1 if ok else -1
        response.message = msg
        response.map_name = name
        if ok:
            self.get_logger().info(
                "update_map: %dx%d res=%.3f origin=(%.3f,%.3f) -> %s"
                % (
                    meta["width"],
                    meta["height"],
                    meta["resolution"],
                    meta["origin_x"],
                    meta["origin_y"],
                    msg,
                )
            )
        else:
            self.get_logger().warning("update_map failed: %s" % msg)
        return response

    def _set_map_srv(self, request, response):
        """nav_msgs/srv/SetMap compatibility (/map_server/set_map)."""
        try:
            meta, occ = self._parse_occupancy_grid(request.map)
            with self.lock:
                ok, msg = self._apply_map_locked(meta, occ, save_name=None)
            response.success = bool(ok)
            if ok:
                self.get_logger().info("map_server/set_map: %s" % msg)
            else:
                self.get_logger().warning("map_server/set_map failed: %s" % msg)
        except Exception as exc:  # noqa: BLE001
            response.success = False
            self.get_logger().warning("map_server/set_map invalid map: %s" % exc)
        return response

    def _load_map_srv(self, request, response):
        """nav2_msgs/srv/LoadMap compatibility (/map_server/load_map)."""
        response.result = 255
        url = (request.map_url or "").strip()
        if not url:
            return response
        if url.startswith("file://"):
            url = url[len("file://"):]
        elif url.startswith("package://"):
            # package://rom_sim_bridge/data/maps/foo.yaml
            parts = url[len("package://"):].split("/", 1)
            tail = parts[1] if len(parts) > 1 else ""
            if tail.startswith("data/"):
                tail = tail[len("data/"):]
            url = os.path.join(self.data_dir, tail)
        candidates = [url, os.path.join(self.map_directory, os.path.basename(url))]
        path = next((c for c in candidates if c and os.path.isfile(c)), None)
        if path is None:
            response.result = 1  # RESULT_MAP_DOES_NOT_EXIST
            return response
        try:
            meta, data, msg = self._load_map(path)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning("load_map failed for %s: %s" % (path, exc))
            response.result = 2  # RESULT_INVALID_MAP_DATA
            return response
        with self.lock:
            self._apply_map_locked(meta, data, save_name=None)
            self.current_map_name = os.path.basename(path)
            response.map = self.map_msg
        response.result = 0  # RESULT_SUCCESS
        self.get_logger().info("map_server/load_map: loaded %s" % path)
        return response

    def _which_maps_srv(self, request, response):
        req = request.request_string
        response.robot_namespace = self.robot_name
        response.robot_diameter = float(self.robot_diameter)
        response.total_maps = 0
        response.map_names = []

        if req == "handshake":
            if request.login_access_token != HANDSHAKE_TOKEN:
                response.status = 15
                response.robot_namespace = ""
                return response
            return self._fill_handshake(response)

        if req == "which_maps_do_you_have":
            names = self._all_map_names()
            response.map_names = names
            response.total_maps = len(names)
            response.status = 2 if names else 3
            return response

        if req == "save_map":
            name = (request.map_name_to_save or "").strip()
            if not name or "/" in name or "\\" in name or name in (".", ".."):
                response.status = 5
                return response
            if not name.endswith(".yaml"):
                name += ".yaml"
            with self.lock:
                if name not in self.extra_map_names and name != self.map_name + ".yaml":
                    self.extra_map_names.append(name)
                ok, _detail = self._save_current_map(name)
            response.status = 4 if ok else 5
            return response

        if req == "select_map":
            selected = (request.map_name_to_select or "").strip()
            if not selected:
                response.status = 7
                return response
            if not selected.endswith(".yaml"):
                selected += ".yaml"
            loaded = False
            with self.lock:
                if selected in self.saved_maps:
                    rec = self.saved_maps[selected]
                    meta = dict(rec["meta"])
                    data = np.array(rec["grid"], dtype=np.int8, copy=True)
                    msg = self._grid_to_map_msg(meta, data)
                    loaded = True
                elif selected == self.map_name + ".yaml":
                    # Reload the packaged static map so switching back works.
                    map_file = os.path.join(self.data_dir, "maps", selected)
                    if os.path.isfile(map_file):
                        meta, data, msg = self._load_map(map_file)
                        loaded = True
                if not loaded:
                    map_file = os.path.join(self.map_directory, selected)
                    if os.path.isfile(map_file):
                        meta, data, msg = self._load_map(map_file)
                        loaded = True
                if loaded:
                    self.map_meta = meta
                    self.occ_grid = data
                    self.map_msg = msg
                    self.map_height = int(meta["height"])
                    self.map_width = int(meta["width"])
                    self.map_res = float(meta["resolution"])
                    self.map_origin_x = float(meta["origin_x"])
                    self.map_origin_y = float(meta["origin_y"])
                    self.mode = "navigation"
                    self.current_map_name = selected
                    self._reset_live_grid(unknown=True)
                    self._publish_map(force=True)
                    self._publish_which_nav()
                    response.status = 6
                    self.get_logger().info("Selected map %s" % selected)
                else:
                    response.status = 7
            return response

        if req == "mapping":
            with self.lock:
                self.mode = "mapping"
                self._reset_live_grid(unknown=True)
                self._publish_map(force=True)
                self._publish_which_nav()
            response.status = 8
            self.get_logger().info("Mapping mode enabled (live SLAM active)")
            return response

        if req == "remapping":
            with self.lock:
                self.mode = "remapping"
                self._reset_live_grid(unknown=False)
                self._publish_map(force=True)
                self._publish_which_nav()
            response.status = 12
            self.get_logger().info("Remapping mode enabled (live SLAM active)")
            return response

        if req == "navi":
            with self.lock:
                self.mode = "navigation"
                self._publish_map(force=True)
                self._publish_which_nav()
            response.status = 10
            return response

        response.status = -1
        return response

    def _parse_request_items(self, request):
        items = []
        names = list(request.pose_names)
        poses = list(request.poses)
        scenes = list(request.scene_poses)
        n = min(len(names), len(poses))
        is_path = request.mode == "path_mode"
        for i in range(n):
            pose = poses[i].pose
            x = float(pose.position.x)
            y = float(pose.position.y)
            req_yaw = quat_to_yaw(pose.orientation)
            # GUI adds +pi/2 for waypoint/service/patrol submissions.
            yaw = req_yaw if is_path else wrap_angle(req_yaw - math.pi / 2.0)
            if i < len(scenes):
                sx = float(scenes[i].position.x)
                sy = float(scenes[i].position.y)
                stheta_deg = float(scenes[i].orientation.w)
            else:
                sx, sy = self._world_to_scene(x, y)
                stheta_deg = math.degrees(yaw)
            items.append(
                {
                    "name": str(names[i]),
                    "x": x,
                    "y": y,
                    "yaw": yaw,
                    "sx": sx,
                    "sy": sy,
                    "stheta_deg": stheta_deg,
                }
            )
        if not is_path:
            items.reverse()
        return items

    def _fill_construct_response(self, response, items, status):
        response.pose_names = []
        response.poses = []
        response.scene_poses = []
        stamp = self.get_clock().now().to_msg()
        for it in items:
            response.pose_names.append(it["name"])
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = "map"
            ps.pose.position.x = float(it["x"])
            ps.pose.position.y = float(it["y"])
            ps.pose.position.z = 0.0
            q = yaw_to_quat(it["yaw"])
            ps.pose.orientation.x = q[0]
            ps.pose.orientation.y = q[1]
            ps.pose.orientation.z = q[2]
            ps.pose.orientation.w = q[3]
            response.poses.append(ps)

            sp = Pose()
            sp.position.x = float(it["sx"])
            sp.position.y = float(it["sy"])
            sp.position.z = 0.0
            sp.orientation.w = float(it["stheta_deg"])
            response.scene_poses.append(sp)
        response.status = int(status)
        return response

    def _construct_yaml_srv(self, request, response):
        mode = request.mode
        with self.lock:
            if mode in ("waypoints_mode", "service_mode", "patrol_mode", "path_mode"):
                kind = mode.replace("_mode", "")
                self.lists[kind] = self._parse_request_items(request)
                self.get_logger().info(
                    "Stored %d %s item(s)" % (len(self.lists[kind]), kind)
                )
                self._save_waypoint_list(kind, self.lists[kind])
                return self._fill_construct_response(
                    response, self.lists[kind], 1
                )

            if mode in ("get_wp_list", "get_srv_list", "get_patrol_list", "get_path_list"):
                kind = {
                    "get_wp_list": "waypoints",
                    "get_srv_list": "service",
                    "get_patrol_list": "patrol",
                    "get_path_list": "path",
                }[mode]
                return self._fill_construct_response(
                    response, self.lists.get(kind, []), 1
                )

            if mode == "goal_mode":
                cmd = (request.command or "").lower()
                if "waypoint" in cmd:
                    kind = "waypoints"
                elif "service" in cmd:
                    kind = "service"
                elif "patrol" in cmd:
                    kind = "patrol"
                elif "path" in cmd:
                    kind = "path"
                else:
                    kind = "waypoints"
                # Clients may include explicit goal poses with goal_mode (e.g.
                # the GUI selected one table/service point or a filtered route).
                # When present use them for this run without overwriting the
                # stored list; otherwise fall back to the stored list.
                run_items = None
                if request.pose_names and request.poses:
                    run_items = self._parse_request_items(request)
                if run_items:
                    ok = self._start_navigation_items_locked(
                        kind, run_items, loop=bool(request.loop)
                    )
                    response_items = run_items
                else:
                    ok = self._start_navigation_locked(
                        kind, loop=bool(request.loop)
                    )
                    response_items = self.lists.get(kind, [])
                status = 1 if ok else -1
                return self._fill_construct_response(
                    response, response_items, status
                )

            if mode == "eraser_mode":
                # Clear all Map Editor point lists and persist the empty files.
                for kind in ("waypoints", "service", "patrol", "path"):
                    self.lists[kind] = []
                    self._save_waypoint_list(kind, [])
                return self._fill_construct_response(response, [], 1)

            # Unknown mode: echo request and report not ok.
            items = self._parse_request_items(request) if request.pose_names else []
            return self._fill_construct_response(response, items, -1)

    def _add_obstacles_srv(self, request, response):
        with self.lock:
            mode = request.mode
            if mode == "clear_obs_lines":
                self.obstacles = []
                self._save_obstacles()
                response.status = 1
                return response
            if mode == "get_obs_lines":
                response.status = 1
                return response
            if mode == "add_obs_lines":
                starts = list(request.start_points)
                ends = list(request.end_points)
                if (
                    not starts
                    or len(starts) != len(ends)
                    or len(request.scene_start_points) != len(starts)
                    or len(request.scene_end_points) != len(ends)
                ):
                    response.status = -1
                    return response
                new_obstacles = []
                for i in range(len(starts)):
                    s = starts[i]
                    e = ends[i]
                    ss = request.scene_start_points[i]
                    se = request.scene_end_points[i]
                    new_obstacles.append(
                        {
                            "start": [float(s.x), float(s.y)],
                            "end": [float(e.x), float(e.y)],
                            "scene_start": [float(ss.x), float(ss.y)],
                            "scene_end": [float(se.x), float(se.y)],
                        }
                    )
                self.obstacles = new_obstacles
                self._save_obstacles()
                response.status = 1
                return response
            response.status = -1
            return response

    def _which_tasks_srv(self, request, response):
        task = request.request_string
        response.str_reserve_vector = []
        response.response_settings = ""
        if task == "setting":
            response.status = 1
            response.response_settings = (
                "robot_name: %s\nlinear_speed: %.2f\nangular_speed: %.2f\n"
                % (self.robot_name, self.max_lin, self.max_ang)
            )
            return response
        if task == "save_setting":
            response.status = 2
            response.response_settings = "OK"
            return response
        if task == "reboot":
            response.status = 3
            response.response_settings = "OK"
            return response
        if task == "poweroff":
            response.status = 4
            response.response_settings = "OK"
            return response
        if task in ("video", "sound", "call_from_table"):
            response.status = 1
            response.response_settings = "OK"
            return response
        if task == "voice_command":
            cmd = (request.request_settings or "").strip()
            if cmd and self._handle_text_task(cmd):
                response.status = 5
                response.response_settings = "OK"
            else:
                response.status = -5
                response.response_settings = "Unknown or empty command."
            return response
        if task == "save_ai_api_key":
            response.status = 6
            response.response_settings = "OK"
            return response
        if task == "get_ai_api_key":
            response.status = 7
            response.response_settings = ""
            return response
        response.status = -1
        return response

    def _handle_text_task(self, cmd):
        low = " ".join(cmd.lower().split())
        if not low:
            return False
        with self.lock:
            if any(word in low for word in ("stop", "cancel", "halt")):
                self._stop_navigation_locked("voice command")
                self.manual_lin = 0.0
                self.manual_ang = 0.0
                self.manual_time = 0.0
                return True
            # Task aliases used by the GUI buttons / voice commands.
            if any(word in low for word in ("waypoint", "table")):
                return self._start_navigation_locked("waypoints", loop=False)
            if "service" in low:
                return self._start_navigation_locked("service", loop=False)
            if "patrol" in low:
                return self._start_navigation_locked("patrol", loop=False)
            if any(word in low for word in ("path", "route")):
                return self._start_navigation_locked("path", loop=False)
            for kind in ("waypoints", "service", "patrol"):
                for item in self.lists.get(kind, []):
                    if item["name"].lower() in low:
                        self.nav_queue = [dict(item)]
                        self.nav_index = 0
                        self.nav_active = True
                        self.nav_loop = False
                        self.nav_kind = kind
                        self.manual_time = 0.0
                        return True
        return False

    def _which_voice_command_srv(self, request, response):
        response.success = True
        response.transcription = "simulated voice command"
        response.response_text = "Voice command received by simulation bridge."
        response.action_type = "chat"
        response.action_params = ""
        response.error_msg = ""
        return response

    def _stop_robot_srv(self, request, response):
        with self.lock:
            self._stop_navigation_locked("stop_robot service")
            self.manual_lin = 0.0
            self.manual_ang = 0.0
            self.manual_time = 0.0
            now = time.monotonic()
            self.zero_publish_until = now + 0.30
            self.self_cmd_history.append((now, 0.0, 0.0))
            zero = Twist()
            self.pub_cmd_vel.publish(zero)
            self.pub_ctrl_cmd.publish(zero)
        response.success = bool(request.data)
        response.message = (
            "Navigation stopped by simulation bridge."
            if request.data
            else "Stop request received (false)."
        )
        return response


def main(args=None):
    rclpy.init(args=args)
    node = RomSimBridge()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
