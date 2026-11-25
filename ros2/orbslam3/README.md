# orbslam3: ROS 2 nodes around the library

The ROS 2 face of the ORB-SLAM3 library in this repository. It began as
[zang09/ORB_SLAM3_ROS2](https://github.com/zang09/ORB_SLAM3_ROS2) (MIT, Haebeom Jung); its history is kept in
this repository's log. The package holds no SLAM code: it links the library (`orbslam3_core`, the repository
root) through `find_package(ORB_SLAM3)` and turns topics into calls and results into topics.

Building is described in the top-level `README.md` ("Building"). In short: link this folder and
`../orbslam3_msgs` into the workspace's `src/`, then `colcon build --packages-up-to orbslam3`.

## Nodes

| Executable | Sensor | State |
|---|---|---|
| `stereo` | rectified stereo pair | The maintained node: publishers, TF, dense map, services |
| `mono`, `rgbd`, `stereo-inertial` | as named | As upstream; they only feed images to the library |

## The stereo node

```bash
ros2 run orbslam3 stereo <vocabulary.txt> <settings.yaml> <do_rectify: true|false> \
  --ros-args -r camera/left:=<left image topic> -r camera/right:=<right image topic> \
  -p use_sim_time:=true
```

Settings files are in `config/` (installed to `share/orbslam3/config`); the simulator's are
`config/stereo-inertial/orbslam3_stereo_far.yaml` and `orbslam3_stereo_near.yaml`. What the keys mean is in the
top-level `README.md`.

### Subscribes to

| Topic | When | What |
|---|---|---|
| `camera/left`, `camera/right` | always | The pair that is tracked |
| `camera/depth` | dense mapping on, sensor 1 `depthSource: "image"` | Depth of the left image, same stamp |
| `camera/depth<n>` | sensor n `depthSource: "image"` | Depth of a further camera |
| `camera/left<n>`, `camera/right<n>` | sensor n `depthSource: "stereo"` | A further camera's pair, matched in the library |

With sensor 1's `depthSource: "stereo"` no depth topic is needed: the library takes the tracked pair itself.

### Publishes

| Topic | Type | What |
|---|---|---|
| `orb_slam3/pose` | `geometry_msgs/PoseStamped` | Camera pose in the map frame, each tracked frame |
| `orb_slam3/map_points` | `sensor_msgs/PointCloud2` | Sparse map points (with `publish_map_data`) |
| `orb_slam3/keyframes` | `geometry_msgs/PoseArray` | Keyframe poses (with `publish_map_data`) |
| `orb_slam3/dense_cloud` | `sensor_msgs/PointCloud2` | The dense map (dense mapping on) |
| `orb_slam3/occupied_voxels`, `orb_slam3/free_voxels` | `sensor_msgs/PointCloud2` | Occupancy grid voxel centres (occupancy on) |
| TF | | `map -> base_link`, and a static `base_link -> camera_link` |

The dense topics carry the whole map and are for looking at. Code that needs the map (a planner) should link
the library and call `GetDenseMapper()->QueryOccupancy()` instead of subscribing.

Services (types from `orbslam3_msgs`): `orb_slam3/get_pose` and `orb_slam3/get_map`.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `map_frame_id` | `map` | Frame the pose and maps are published in |
| `base_frame_id` | `base_link` | Robot body frame |
| `camera_frame_id` | `camera_link` | Camera frame |
| `publish_tf` | `true` | Publish the TF tree |
| `publish_static_base_to_camera` | `true` | Publish the static `base_link -> camera_link` |
| `publish_map_data` | `false` | Publish the sparse map points and keyframes |
| `map_publish_rate_hz` | 2.0 | Rate of those two topics |
| `dense_publish_rate_hz` | 1.0 | Highest rate of the dense topics (published only when the map changed) |
| `dense_publish_max_duty` | 0.25 | Largest share of wall time spent publishing them; the interval grows with the map |
| `dense_publish_max_points` | 1000000 | Each dense topic is thinned to this many points (0 = no limit) |
