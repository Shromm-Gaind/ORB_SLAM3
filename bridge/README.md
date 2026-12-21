# orbslam3_bridge: ORB-SLAM3 on a stereo stream, without ROS

One program that links the library. It connects to a stream of rectified stereo pairs (the rover-uplift
simulator's `[stereo_stream]`), tracks one pair with `System::TrackStereo` (with `--inertial`, with that pair's
IMU samples too), hands every other pair to the dense
mapper with `DenseMapping::PushStereo`, and sends `base_link`'s pose in the map as a UDP datagram for each
tracked frame. It holds no SLAM code and needs no ROS, DDS or Docker.

It is built with the library (`-DORB_SLAM3_BUILD_BRIDGE=OFF` leaves it out), into `<build>/bin/orbslam3_bridge`.

```bash
orbslam3_bridge Vocabulary/ORBvoc.txt ros2/orbslam3/config/stereo-inertial/orbslam3_stereo_far.yaml
```

| Option | Default | Meaning |
|---|---|---|
| `--stream host:port` | `127.0.0.1:47810` | The stereo stream. The bridge connects, and connects again when it closes |
| `--out host:port` | `127.0.0.1:47820` | Where the pose datagrams go |
| `--track name` | `stereo_far` | The pair that is tracked. The other pairs become dense sensors 2, 3, ... in the order of their ids, where the settings file gives that sensor `depthSource: "stereo"` |
| `--log-dir dir` | none | Write `vslam.tum` there: time, `base_link` in the map, and the map frame's `epoch`, for each tracked frame |
| `--every-frame` | off | Track every frame, however late. Default: when tracking falls behind, skip to the newest frame |
| `--exit-on-end` | off | End when the stream closes |
| `--viewer` | off | Open the Pangolin viewer |
| `--map-hz rate` | 2 | How often the map round the vehicle goes out with the poses (below); 0 never |
| `--map-after-m d` | 2 | ... and only once the vehicle is this far from where the current map's IMU initialised: standing still, every keyframe repeats the first one's depth errors, and ORB-SLAM3 begins an inertial map again every few seconds until the vehicle has moved |
| `--map-settle-s s` | 3 | ... and not for this long after each of the two corrections that finish the IMU's initialisation, each of which begins the map frame again: they move every keyframe at once, and until the dense map has put its depth back the ground round the vehicle reads as obstacles |
| `--map-min-hits n` | 3 | A voxel counts as occupied in that map once this many keyframes have hit it |
| `--map-reach-m m` | 0.8 | The ground at a column is a plane through the ground this far about it: what the vehicle's footprint spans |
| `--map-overhead-m m` | 1.0 | What stands in a column is looked for no higher than this above the ground: the vehicle's height |
| `--map-disparity-sd px` | 0.5 | The stereo matcher's disparity error, one standard deviation |
| `--slam-keep-m m` | 0 | Keyframes farther than this from the newest, and sharing no map point with it, are frozen: they leave SLAM's working map and its place-recognition database and stay in its pose graph, and what they held is freed, so memory follows this reach and not the distance driven. Without `--slam-stow` a loop is not closed against a frozen keyframe. 0 keeps every keyframe, as stock ORB-SLAM3 does |
| `--slam-stow file` | none | The keypoints of a frozen keyframe that had map points are written to this file as it is frozen, each with its descriptor and its point as the keyframe saw it, and one frozen keyframe every 2 m keeps its words in memory as a place. When three keyframes running match places next to each other, no farther off than 10 m and a twentieth of the distance driven since, the frozen keyframes about that place are read back into the map, and the loop closer finds and checks them as it does any other: a loop still closes where the vehicle comes back to ground it left long ago |
| `--keep-culled` | off | Keep the map points and keyframes that have left the map, as stock ORB-SLAM3 does. Without it a point out of the map is deleted once the tracker and every keyframe have let go of it, and a culled keyframe's features are freed: at 4 m/s five in six of the points made leave the map within a few keyframes |
| `--memory-log` | off | Print every 130 frames the process's memory, the heap in use and free, and how many keyframes and map points were made, are in the map, were frozen, released and deleted |
| `--map-keep-m m` | 60 | Keyframes farther than this from the newest leave the dense map's grids and keep their depth, so the grids' memory and the time to read a window from them follow this reach and not the distance driven; one the vehicle comes back within reach of goes in again at the pose it has by then, a loop closure's included. 0 keeps every keyframe in |
| `--map-stow file` | none | The depth of the keyframes out of the grids is kept in this file and not in memory (75 kB a keyframe at 250 by 150 depths): for drives of hours, on a fast disk |
| `--map-coarse-m m` | 0.2 | The size of that map's columns: 120 of them a side, 24 m at 0.2 m. Larger for a map that reaches farther, for a vehicle driven fast on depth that reaches as far |
| `--map-fine-m m` | 0.1 | After each window, a second of 120 columns this size about the vehicle (12 m at 0.1 m), for a planner that searches finer than the map's 0.2 m columns; no finer than the occupancy grid's voxels, and 0 for none |
| `--counts-log` | off | With `--log-dir`, write `counts.bin`: for each finer window, a 36-byte header (time in ns as u64; epoch, voxels a side and levels as u32; the corner's x, y, z and the voxel size as f32) and then, for every voxel with z innermost, how many keyframes hit it and how many saw through it, a byte each, at most 255 |
| `--preview-hz` | 0 | How often the tracked eye's picture goes out with its keypoints, for a view of what is tracked ("Out: the preview"); 0 never |
| `--movers-hz` | 0 | How often the tracked pair's newest frame is matched for the watch on what moves and its depth sent to where the poses go (below); 0 never. With the depth goes the optical flow since the picture before (DIS, on the older image first drawn as the newer eye would see a still world of this depth, by the tracked poses), as where each pixel was in it |
| `--movers-reach-m` | 20 | How far that depth reaches, beyond the map's own |
| `--points-log` | off | With `--log-dir`, write `points.bin`: for each tracked frame its time (`u64` ns), the camera's pose in the map (12 `f32`, the rows of `[R\|t]` of `T_camera_map`), a count (`u32`) and, for each map point the frame tracked, 7 `f32`: its place in the map, the pixel it was seen at, its number of observations and its pyramid level. For measuring a depth picture against the sparse map |
| `--scan-log` | off | With `--log-dir` and `--counts-log`, write `scans.bin`: every depth scan as the map takes it or gives it back (`DenseMap::log_scans`), with each counted window's time between them. `occupancy_replay scans.bin counts.bin out.bin [min-hits] [name=value ...]` builds the occupancy grid again from it and writes each of those windows' voxels as `counts.bin` does, each voxel's state before its counts: what a change to the grid makes of a drive already driven. `surface_replay scans.bin counts.bin out.bin [name=value ...]` builds the whole dense map again and writes the ground surface fitted at each of those windows |
| `--ahead-log` | off | With `--log-dir`, write `ahead.bin` and `ahead_cloud.bin`: what the occupancy grid and the dense cloud know round the vehicle (below) |
| `--inertial` | off | Stereo-inertial (`System::IMU_STEREO`): each frame is tracked with the tracked pair's IMU samples since the frame before |
| `--level-start` | off | Without `--inertial`: `base_link` at each map's first frame is taken as upright, the dense map is built in that frame and the map round the vehicle is sent as it is once an IMU has initialised. For pictures that come with no IMU, begun on level ground: the map tilts by however much the vehicle did at that frame |

The settings file is an ordinary ORB-SLAM3 one. Its `Camera*` and `Stereo.T_c1_c2` must describe the tracked
pair; the bridge does not check them against the stream. The camera's place on the vehicle comes from the
stream, not from `IMU.T_b_c1`. Files the settings name by a relative path (`DenseMapping.savePath`) are written
to the working directory.

## Frames

ORB-SLAM3's world is the tracked camera's optical frame at the map's first frame. With `E` the left eye's
optical frame in `base_link` (from the stream's header) and `Tcw` what `TrackStereo` returns, the pose sent is

    base_link in the map = E · Tcw⁻¹ · E⁻¹

so the map frame is `base_link` (x forward, y left, z up) at the map's first frame. When tracking is lost for
good ORB-SLAM3 begins a new map, or begins the current one again, and its frame starts from where the vehicle is
then: `epoch` counts up, and whoever anchors the pose to the world has to anchor it again. (`map_id` alone does
not say so: a map that is begun again keeps its id.)

## Stereo-inertial

With `--inertial` the settings file's `IMU.*` block is used, and has to describe the tracked pair's IMU:
`orbslam3_stereo_far_imu.yaml` is `orbslam3_stereo_far.yaml` with the IMU at the left eye (x along its view, y
left, z up, so `IMU.T_b_c1` is a rotation alone) and a ZED X's noise at 400 Hz.

Each map begins as in stereo, in `base_link` at its first frame. ORB-SLAM3 turns its world to gravity when the
IMU initialises, a few seconds into the map, and from then on the pose sent is in ORB-SLAM3's own world:

    base_link in the map = Tcw⁻¹ · E⁻¹

with z up along gravity and a heading that is arbitrary. `epoch` counts up when the IMU initialises, as it does
for a new map, and flag 4 says the current map's IMU is initialised. ORB-SLAM3 refines the gravity direction
twice more, 5 s and 15 s later (flag 2), and the pose can step by metres between two frames when it does: a
consumer has to take such a step as a change of frame, not as motion. Until then a vehicle that stands still
makes it begin the map again.

## In: the stereo stream

One message a frame over TCP, little-endian: a 128-byte header (`VSTR`, version 1), then the left and the right
picture, 8-bit grey. Between the frames, each pair's IMU samples: a 16-byte header (`VSTI`, version 1, the pair's
id, the count), then 32 bytes a sample (time, angular rate, specific force). The layouts are in `StereoStream.h`
and in the simulator's `docs/stereo-stream.md`.

## Out: the pose

One UDP datagram of 112 bytes for each tracked frame, little-endian, whether or not it has a pose:

| Offset | Type | Field |
|---|---|---|
| 0 | `[u8; 4]` | magic `VSLP` |
| 4 | `u16` | version, 1 |
| 6 | `i16` | tracking state (`Tracking::eTrackingState`: 2 OK, 3 recently lost, 4 lost) |
| 8 | `u64` | the frame's `tick` |
| 16 | `u64` | the frame's `sim_time_ns` |
| 24 | `u32` | the frame's `seq` |
| 28 | `u32` | `map_id` of the current map |
| 32 | `u32` | flags: 1 the pose is valid, 2 the map changed since the last datagram (a loop closure or a global adjustment), 4 the map's IMU is initialised |
| 36 | `u32` | keyframes in the current map |
| 40 | `3 × f64` | `base_link`'s position in the map, m |
| 64 | `4 × f64` | its orientation, quaternion x, y, z, w |
| 96 | `f32` | how long `TrackStereo` took, ms |
| 100 | `u32` | frames of the tracked pair skipped so far |
| 104 | `u32` | `epoch`: how many times the map frame has begun again since the start |
| 108 | | zero to 112 |

## Out: the map round the vehicle

For a planner: `--map-hz` times a second, once the map's IMU is initialised (the map frame is upright then), a
window of the map 24 m square round the vehicle, in columns 0.2 m square along the map frame's x and y. Each
column has

- the ground's height from the dense cloud: the lower quartile of the heights of the cloud's points in the
  column, in 5 cm steps, so neither a stray point below the ground nor what stands on it is taken for it;
- which of 30 levels (the occupancy grid's voxel height each, from 1.2 m below `base_link`) the grid has seen,
  and which it holds occupied. A voxel is occupied here only once `--map-min-hits` keyframes have hit it: a
  stereo depth 10 m off strews single hits along its ray, and a planner should stop for what several looks
  agree on.

A window goes to `--out` as several UDP datagrams, whole rows of columns each, little-endian:

| Offset | Type | Field |
|---|---|---|
| 0 | `[u8; 4]` | magic `VMAP` |
| 4 | `u16` | version, 1 |
| 6 | `2 × u16` | this datagram's number among the window's, and how many there are |
| 10 | `u16` | levels |
| 12 | `u32` | the window's number |
| 16 | `u32` | `epoch` of the map frame the window is in |
| 24 | `u64` | `sim_time_ns` of the pose it was taken round |
| 32 | `3 × f32` | the corner of column (0, 0) and the bottom of level 0, in the map frame, m |
| 44 | `2 × f32` | column size, level height, m |
| 52 | `2 × u16` | columns along x, along y |
| 56 | `2 × u16` | the first row of columns (along x) in this datagram, and how many |
| 20 | `f32` | the ground's roughness about the surface, one standard deviation, m |
| 60 | `f32` | the share of the cloud's points in the window that are not ground |

then 20 bytes a column, the columns along y within each row:

| Offset | Type | Field |
|---|---|---|
| 0 | `i16` | the ground, mm above the origin's z; -32768 where the cloud has no point |
| 2 | `u16` | the cloud's points in the column |
| 4 | `u32` | bit k: the grid has seen level k |
| 8 | `u32` | bit k: and holds it occupied |
| 12 | `i16` | the surface, mm above the origin's z; -32768 where there is none |
| 14 | `u16` | its standard deviation, 0.1 mm; 65535 where there is none |
| 16 | `i16` | what stands in the column, mm above the surface; -32768 for nothing |
| 18 | `u16` | that height's standard deviation, the surface's included, 0.1 mm |

A stereo matcher gives no depth nearer than its largest disparity is for. With a camera a hand above the
ground, the vehicle nose down in a gully, the ground along the lowest pixels' rays is nearer than that, and the
matcher gives a wrong, longer depth: 96% of such pixels landed more than 0.3 m under the ground, enough keyframes
of them to pass for matter, and the ground the vehicle stood on then stood on that. A pixel whose ray meets a
voxel `DenseMapping.occTooNearHits` scans have hit, nearer than `minDepth` and a voxel more, is dropped before
its scan goes into the map.

The surface (`GroundSurface`) is the ground as a continuous height with a variance at every column. Each
point of the cloud in a voxel the occupancy grid holds occupied (one scan placed wrongly lays a sheet of
points through the map, under the ground as often as over it) is taken to be either ground, off the surface by its own height error (from the stereo
geometry of the looks that made it) and the ground's roughness, or something else anywhere in the window's
height; the roughness and the share of points that are something else are learnt from the window, not set. The
surface at a column is a plane through the ground within `--map-reach-m` of it, each column weighted by how
well its points fix their height, so a column with no point of its own has the surface its neighbours give it
and a larger variance, and one with nothing in reach has none. What stands in a column is the highest of its
points no more than `--map-overhead-m` above the surface. From
the two heights, their deviations, the roughness and the share a planner works out the chance that something
in the column stands higher than its vehicle clears.

`IMU.fastInit: 1` in the settings file lets ORB-SLAM3 begin its map while the vehicle stands still; without it a
stereo-inertial map waits for the IMU to feel an acceleration, and a vehicle that waits for a pose before it
moves never gets one.

`--window-log` writes each window sent to `windows.bin` in `--log-dir`, to measure when a thing enters the map:
`u64` `sim_time_ns`, `u32` `epoch`, `5 × f32` (the origin, the column size, the level height), then two `u32` a
column: its occupied levels as sent, and as they are with every voxel a single keyframe has hit.

## Out: the depth for the watch on what moves

The map takes depth at keyframes alone, and no farther than a trunk's hits stay together (8 m for the
far pair): a vehicle standing still makes no keyframes, and a truck at 4 m/s is 2 s from 8 m. With
`--movers-hz` a thread of its own matches the tracked pair's newest frame that often, whatever the
tracker makes of it, to `--movers-reach-m`, and sends the depth decimated as the map's is
(`DenseMapping.decimation`) to where the poses go, as `VDEP` datagrams (`DepthHeader` in
`StereoStream.h`): an 88-byte header with the picture's size, stride and offset, its time, the
focal length, principal point and focal length times baseline, and the left eye's optical frame in
`base_link`; then whole rows of 16-bit millimetres along the optical axis, 0 where there is none.
A picture goes as several datagrams of at most 60 kB. The receiver puts the picture in the map by
the pose of its time; `slam-node run --movers` follows what moves in it.

## In: a pair's own depth

A source that makes depth itself (a camera's SDK) sends it before the pair it is of: the pair's
128-byte header under `VSTD`, with 1 at 36 and at 38, and at 116 the bytes of one picture of
16-bit millimetres, 0 where there is none. The bridge gives it to the dense map in place of
matching that pair, and to the watch on what moves in place of its own matcher; a pair without
one is matched as before, so a source may turn it on and off as it runs.

## Out: the preview

With `--preview-hz` the tracked eye's picture goes to where the poses go at half size, its keypoints
drawn on it (green where the map holds the point, grey where not), as one `VPRV` datagram: the magic,
the version (u16), the kind (u16, 1), the frame's time in nanoseconds (u64), the picture's width and
height (u16 each), the JPEG's bytes (u32), then the JPEG. A picture that does not fit a datagram at a
quality of 30 is not sent.

## The ahead log

`--ahead-log` writes `ahead.bin` to measure how much of the way ahead the occupancy grid knows when a planner
would ask. Twice a second it takes a window in `base_link`'s axes, 2 m behind to 12 m ahead and 6 m to each side
in 0.2 m columns, each column 30 levels of the grid's voxel size from 1.2 m below `base_link`, and writes one
record, little-endian:

| Type | Field |
|---|---|
| `f64` | the frame's time, s |
| `7 × f32` | `base_link` in ORB-SLAM3's world: position, quaternion x, y, z, w |
| `5 × f32` | column size, metres behind, metres to each side, metres below, level height |
| `3 × i32` | columns forward, columns across, levels |
| `3 × u8` a column | whether any of its voxels is known; its lowest occupied level; its highest (255: none), columns across within columns forward, from the right |

Every fourth time (each 2 s) it writes the dense cloud over the same columns to `ahead_cloud.bin`: the same
header, then a `u16` a column, the cloud's points in it between the lowest and the highest level, then an `f32` a
column, the lowest of them in metres from `base_link` (NaN: none).
