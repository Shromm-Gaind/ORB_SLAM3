# ORB-SLAM3 with a Hybrid KLT–Descriptor Frontend for Turbid Water

A fork of [ORB_SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), via
[ORB-SLAM3-STEREO-FIXED](https://github.com/zang09/ORB-SLAM3-STEREO-FIXED),
that replaces the stock FAST–ORB frontend with a hybrid frontend built for
low-contrast, self-similar underwater imagery. It was developed for a stereo
inspection ROV with CPU-only compute and evaluated in a Godot/ROS 2 simulator
with a turbidity model.

Everything behind the frontend, including local mapping, bundle adjustment,
the Atlas and loop closing, is stock ORB-SLAM3. Every modification is behind a
configuration key and defaults to off, so an unmodified stock YAML file still
runs stock ORB-SLAM3.

## Link to dataset

https://drive.google.com/file/d/1I3L1O4M5zX-BSWuV8do-dNWiqUMOxStK/view?usp=sharing

Uncompress using 

```bash
tar -xf Dataset_Thesis.tar.gz
```

Datasets are saved as ros bags, use foxglove or

```bash
ros2 run rqt_image_view rqt_image_view
```

## What is modified

**Detector.** Multi-octave Shi–Tomasi detection with rank selection replaces
FAST inside `ORBextractor`. Each pyramid level returns its quota of strongest
corners by the minimum eigenvalue of the structure tensor, with no absolute
threshold, so the detector keeps delivering features as contrast falls.
Orientation, steered-BRIEF description and everything downstream are unchanged.

**Hybrid frontend** (`HybridFrontend`, an OpenCV-only library). Features are
tracked frame to frame by pyramidal Lucas–Kanade optical flow with
forward–backward and RANSAC verification, and carry a persistent identity.
Dead tracks are replaced by targeted detection; tracks that die before being
triangulated are held in a dormant buffer and re-identified by descriptor match
against new detections, with a Hamming ceiling that widens with the gap.

**Tracking integration.** A frame constructor that adopts the frontend's
keypoints, descriptors and track IDs; frame-to-frame association by identity
with a fallback to the stock projection search when fewer than 20 matches are
found; a spatial local-map matcher (Step 5b) for long-lived tracks; and a
lifecycle sync so that a track holding a map point is discarded on death
rather than buffered, which prevents re-triangulation of existing landmarks.

**Loop closing.** Restores the upstream statement that selects the covisible
keyframe with the most BoW matches (commented out in the release because it
does not compile); exposes the Sim(3) inlier threshold; adds an optional
brute-force matcher that bypasses vocabulary-node restriction; adds per-candidate
diagnostics (`[LC]` log lines); and can dump keyframe descriptors for offline
vocabulary training.

**Build.** C++14 → C++17. Tested on Ubuntu 24.04, ROS 2 Jazzy, OpenCV 4.x.

## Repository layout

```
include/HybridFrontend.h            Steps 1–5 engine (KLT, detection, re-ID)
include/SpatialDescriptorMatcher.h  shared matching primitive (Steps 5 and 5b)
include/DormantTrackBuffer.h        dormant-track buffer
src/HybridFrontend.cc
src/SpatialDescriptorMatcher.cc
src/DormantTrackBuffer.cc
src/FrameHybrid.cc                  Frame constructor taking frontend output
src/TrackingHybrid.cc               identity association, Step 5b, lifecycle sync
src/ORBextractor.cc                 Shi–Tomasi path beside stock FAST
src/ORBmatcherBruteForce.cc         brute-force loop-closing matcher
src/LoopClosing.cc                  upstream fix, Sim3 threshold, diagnostics
include/DenseMap.h, src/DenseMap.cc           keyframe-anchored voxel map (Eigen only)
include/OccupancyGrid.h, src/OccupancyGrid.cc ray-cast occupancy grid (Eigen only)
include/DenseMapping.h, src/DenseMapping.cc   dense mapping thread (Atlas polling, depth pairing)
include/PoseBuffer.h                          tracked-pose history for motion compensation
include/StereoDepth.h, src/StereoDepth.cc           depth from a rectified stereo pair (SGM + TV-L1)
src/StereoDepthSycl.cc                              ... its GPU backend (SYCL, built with AdaptiveCpp; optional)
Vocabulary/train_vocab.cc           offline DBoW2 vocabulary training
Tests/                              unit tests (GoogleTest) and Python parity dump
ros2/orbslam3/                      ROS 2 nodes around the library (package orbslam3)
ros2/orbslam3_msgs/                 their service definitions
cmake/ORB_SLAM3Config.cmake.in      what find_package(ORB_SLAM3) loads
package.xml, colcon.pkg             the library as a colcon package (orbslam3_core)
```

## Building

The repository holds three packages:

| Package | Where | What |
|---|---|---|
| `orbslam3_core` | repository root | The library. Plain CMake, no ROS. Installs and exports itself as `ORB_SLAM3` |
| `orbslam3_msgs` | `ros2/orbslam3_msgs` | Service definitions for the node |
| `orbslam3` | `ros2/orbslam3` | The ROS 2 nodes. Links the library; holds no SLAM code |

Install the dependencies of upstream ORB-SLAM3 first (Eigen3, Pangolin, OpenCV, Boost serialization, OpenSSL).
DBoW2, g2o and Sophus are bundled and built with the library.

### In a ROS 2 workspace (colcon)

colcon treats the repository root as one package and does not look inside it, so link the two ROS packages into
the workspace's `src/` beside the repository:

```bash
cd <workspace>/src
ln -s <path to>/ORB_SLAM3/ros2/orbslam3 orbslam3
ln -s <path to>/ORB_SLAM3/ros2/orbslam3_msgs orbslam3_msgs
cd .. && colcon build --packages-up-to orbslam3
```

colcon builds the library first, then the messages, then the node, and the node always links the library that
was just built. The example programs are left out of this build (`colcon.pkg`). The repository itself may sit
anywhere colcon finds it (in `src/`, or elsewhere in the workspace as long as no `COLCON_IGNORE` hides it).

### On its own (plain CMake)

```bash
git clone <this repository> ORB_SLAM3
cd ORB_SLAM3
chmod +x build.sh
./build.sh
```

This builds `lib/libORB_SLAM3.so` and the executables in `Examples/` (`-DORB_SLAM3_BUILD_EXAMPLES=OFF` skips
them). To install it for other projects, `cmake --install build --prefix <prefix>`.

### Memory while compiling

The library's sources take several gigabytes each to compile, and a build tool that starts one compile per core
(colcon does) can run a machine out of memory. The build therefore runs the compiler through
`cmake/limit_jobs.sh`, which lets at most `ORB_SLAM3_COMPILE_JOBS` compiles run at once: by default one per 4 GB
of RAM. Pass `-DORB_SLAM3_COMPILE_JOBS=<n>` to change it, or `0` for no limit.

### Using the library from another project

Any CMake project, ROS or not, links it the same way:

```cmake
find_package(ORB_SLAM3 REQUIRED)
target_link_libraries(my_planner ORB_SLAM3::ORB_SLAM3)
```

The target carries the include directories (ORB-SLAM3's own and the bundled DBoW2, g2o and Sophus), C++17, and
Pangolin, OpenCV and Eigen. In a colcon workspace add `<depend>orbslam3_core</depend>` to the project's
`package.xml` so it is built after the library; outside one, point `CMAKE_PREFIX_PATH` at the install prefix.
`ORB_SLAM3::System::GetDenseMapper()` is then the way to the dense map and `QueryOccupancy`.

### Tests

Unit tests build as a separate project that compiles the frontend sources
directly, without linking ORB-SLAM3:

```bash
cd Tests && mkdir build && cd build
cmake .. && make
./test_HybridFrontend && ./test_DormantTrackBuffer && ./test_SpatialDescriptorMatcher
```

## Running

Stereo, from a ROS 2 bag of the simulator's left/right topics:

```bash
ros2 run orbslam3 stereo <vocabulary.txt> <config.yaml> false \
  --ros-args -r camera/left:=<left image topic> -r camera/right:=<right image topic>
ros2 bag play <sequence> --rate 1.0
```

The node's topics, parameters and settings files are described in `ros2/orbslam3/README.md`.

At rate 1.0 the recorded 28.6 Hz exceeds what either frontend processes, so
frames are dropped and the fraction processed is reported at shutdown. A rate
of about 0.35 processes every frame with the hybrid frontend.

At shutdown the node writes `CameraTrajectory.txt` and `KeyFrameTrajectory.txt`
(TUM format) and prints a timing table (front-end, keyframe creation, mapping
thread, local BA; mean, median, std, call count; processing and wall-clock
FPS). The console log carries one `[Hybrid]` line per frame from the frontend
and one `[HybridTrack]` line from the tracking thread; see *Diagnostics*.

## Configuration

All keys live in the run's YAML file next to the stock camera and ORBextractor
keys. Absent keys take the defaults shown. The start-up settings dump prints
every value in use; check it, since a mistyped key is silently ignored.

### Detector

| Key | Default | Meaning |
|---|---|---|
| `ORBextractor.useShiTomasi` | 1 | 1 = Shi–Tomasi rank selection, 0 = stock FAST. `iniThFAST`/`minThFAST` are ignored when 1. |
| `Hybrid.multiscale` | 1 | Detect on every pyramid level with per-level quotas (rank rule); 0 = level 0 only. |

### Frontend mode

| Key | Default | Meaning |
|---|---|---|
| `Hybrid.shadowMode` | 0 | Run the frontend beside stock tracking and log it; nothing reaches the pose. |
| `Hybrid.takeover` | 0 | Frontend supplies the frame's left features and frame-to-frame association. |
| `Hybrid.enableReid` | 1 | Re-identify dormant tracks (Step 5). 0 = dead tracks are discarded. |

The target track count and descriptor pyramid are taken from
`ORBextractor.nFeatures`, `ORBextractor.scaleFactor` and `ORBextractor.nLevels`
so the frontend and extractor cannot disagree.

### Optical flow (Steps 1–3)

| Key | Default | Meaning |
|---|---|---|
| `Hybrid.kltWindow` | 21 | Lucas–Kanade window side, px |
| `Hybrid.kltLevels` | 3 | Lucas–Kanade pyramid levels |
| `Hybrid.kltMinEig` | 1.0e-4 | `minEigThreshold` passed to `calcOpticalFlowPyrLK`. OpenCV's default binds hard on noise-free low-contrast imagery; 1.0e-5 recovered most tracks on the turbid test sequence. Must be written as a real number. |
| `Hybrid.fbThreshold` | 1.0 | Forward–backward error threshold, px |
| `Hybrid.ransacPx` | 3.0 | Fundamental-matrix RANSAC threshold, px |

### Detection and lifecycle (Steps 4–5)

| Key | Default | Meaning |
|---|---|---|
| `Hybrid.maskRadius` | 10 | Occupancy suppression radius around live tracks, px |
| `Hybrid.localQualityScale` | | Response floor multiplier for targeted detection around dormant tracks |
| `Hybrid.minTrackAge` | 3 | Frames a track must survive before it can be buffered |
| `Hybrid.dormantHorizon` | 10 | Frames a dormant track is kept |
| `Hybrid.reidRadius` | 10 | Re-ID search half-width around predicted position, px |
| `Hybrid.thetaBase`, `Hybrid.thetaSlope`, `Hybrid.thetaCap` | 63, 1.2, 86 | Gap-scaled Hamming ceiling θ(g) = min(cap, base + slope·g) |
| `Hybrid.secondBestMargin` | 0 | Distinctiveness margin δ in bits; 0 = off |
| `Hybrid.useRepresentative` | 1 | Accumulate a representative (medoid) descriptor per track |
| `Hybrid.dormantStoreRepresentative` | 0 | Buffer stores the death-time descriptor (0) or the medoid (1) |

### Local-map association (Step 5b)

| Key | Default | Meaning |
|---|---|---|
| `Hybrid.tlmRadius` | 3.0 | Search radius at octave 0, px; scaled by 1.2^ℓ |
| `Hybrid.tlmHamming` | 50 | Hamming ceiling (integer) |
| `Hybrid.tlmMargin` | 0 | Margin δ for Step 5b; 0 = off |
| `Hybrid.tlmOctaveGate` | 1 | Require keypoint octave within 1 of the predicted level, as stock |

### Loop closing

| Key | Default | Meaning |
|---|---|---|
| `loopClosing` | 1 | 0 disables loop detection and map merging (stock key) |
| `LoopClosing.sim3MinInliers` | 15 | Sim(3) RANSAC inlier count required, strictly greater than |
| `LoopClosing.bruteForce` | 0 | Replace the node-restricted BoW matcher with brute-force matching |
| `Vocabulary.dumpDir` | | If set, each keyframe's descriptors are written here as `.desc` files for `train_vocab` |

A reference configuration for the simulator rig is in
`Examples/Stereo/godot_auv_sim.yaml`. `<!-- TODO: path -->`

## Dense mapping

Optional, off by default, and independent of the hybrid frontend: it reads the
Atlas and never touches tracking, local mapping or loop closing.

Each keyframe keeps its own decimated depth image. The dense map is a sparse
voxel grid holding every keyframe's depth back-projected through that
keyframe's *current* pose. When a pose changes (local BA, loop closure, map
merge) the keyframe's points are taken out of the grid and put back at the new
pose; a culled keyframe is removed; keyframes of a non-current Atlas map keep
their depth but are left out of the grid. The output is one point per occupied
voxel (the centroid of the points in it).

The caller supplies depth with `System::GetDenseMapper()->PushDepth(depth, t)`,
where `depth` is registered to the left image given to `TrackStereo` with the
same timestamp `t` (`CV_32FC1` metres with NaN invalid, or `CV_16UC1`
millimetres with 0 invalid). `GetDenseMapper()` returns `nullptr` when the
feature is off. `GetCloud()` returns the points in the ORB-SLAM3 world frame.

| Key | Default | Meaning |
|---|---|---|
| `DenseMapping.enabled` | 0 | Master switch. 0 or absent: no thread is started and nothing changes. |
| `DenseMapping.decimation` | 4 | Keep one depth pixel per N×N block |
| `DenseMapping.minDepth` / `maxDepth` | 0.2 / 8.0 | Accepted depth range, m |
| `DenseMapping.voxelSize` | 0.05 | Voxel edge, m |
| `DenseMapping.minVoxelPoints` | 1 | Points a voxel needs before it is output |
| `DenseMapping.reintegrateTrans` | 0.02 | Re-integrate a keyframe whose pose moved more than this, m |
| `DenseMapping.reintegrateRotDeg` | 0.25 | ... or rotated more than this, degrees |
| `DenseMapping.depthBufferFrames` | 32 | Recent depth frames held while waiting for their keyframe |
| `DenseMapping.syncTolerance` | 0.005 | Largest depth-to-keyframe timestamp difference, s |
| `DenseMapping.pollPeriodMs` | 50 | Atlas polling period |
| `DenseMapping.maxReintegrationsPerCycle` | 20 | Bounds the work per cycle after a loop closure |
| `DenseMapping.reintegrateBudgetMs` | 100 | Re-integration also stops for the cycle after this long, so new keyframes are not kept waiting |
| `DenseMapping.savePath` | "" | If set, a binary PLY of the dense cloud is written at shutdown |

With `System.Verbose: 1` a `[Dense]` line is printed every few seconds while
the map is changing. `no_depth` counts keyframes for which no depth image with
a matching timestamp arrived.

### Occupancy grid

With `DenseMapping.occupancy: 1` the same thread also keeps a 3-D occupancy
grid. Each depth pixel is a ray from the camera centre: the voxel at its end
is observed occupied, the voxels it crosses are observed free, and a voxel no
ray has touched is unknown. One keyframe votes at most once per voxel, and
occupied wins over free within a keyframe.

Each voxel stores two integer counts (keyframes that saw it occupied, and
free) rather than one clamped log-odds value; the log-odds is computed and
clamped when the grid is read. Counts subtract exactly, so the grid follows
the keyframes through the same lifecycle as the cloud: a pose correction from
local BA, a loop closure or a map merge takes the keyframe's rays out at the
old pose and casts them again at the new one.

| Key | Default | Meaning |
|---|---|---|
| `DenseMapping.occupancy` | 0 | Build the occupancy grid (requires `DenseMapping.enabled: 1`) |
| `DenseMapping.occVoxelSize` | 0.10 | Voxel edge, m |
| `DenseMapping.occRayStride` | 2 | Free-space rays are cast for 1 in every N×N decimated pixels; surface hits use every pixel |
| `DenseMapping.occProbHit` / `occProbMiss` | 0.70 / 0.40 | Sensor model, as probabilities |
| `DenseMapping.occProbMin` / `occProbMax` | 0.12 / 0.97 | Clamping bounds |
| `DenseMapping.occThreshold` | 0.50 | A voxel is occupied when its probability exceeds this |
| `DenseMapping.occSavePath` | "" | If set, a PLY of the occupied voxel centres is written at shutdown |

From C++: `GetDenseMapper()->QueryOccupancy(p)` returns `Unknown`, `Free` or
`Occupied` for a point in the ORB-SLAM3 world frame, and `GetOccupancy()`
returns the voxel centres of either state. The ROS 2 node publishes them as
`orb_slam3/occupied_voxels` and `orb_slam3/free_voxels`.

These topics carry the whole map, so each publish costs time proportional to
its size, and the dense mapper waits while the map is being read. The node
therefore spends at most a fraction `dense_publish_max_duty` (default 0.25)
of wall time publishing: the interval between publishes grows with the map.
Each topic is also thinned to at most `dense_publish_max_points` points
(default 1000000, 0 = no limit), always keeping the same voxels, so RViz's
load stays bounded. The map and the saved PLY files are never thinned. The
node builds optimised by default; an unoptimised build took 1.8 s per
million points to fill a message. They are for looking at;
a planner should call `QueryOccupancy` instead. `free_voxels` is by far the
largest (millions of points); leave it unsubscribed unless you need it.

Pixels with no valid depth, or beyond `maxDepth`, cast no ray at all, so they
neither mark nor clear anything.

### Fusing several depth cameras

More than one depth camera can feed the same cloud and occupancy grid. Sensor 1
is always the camera SLAM tracks; each further sensor is a depth camera rigidly
mounted to it. Keyframes still come from sensor 1 only: a further sensor's
image is attached to the keyframe nearest to it in time.

- **Placement.** `sensorN.T_c1_s` is the pose of sensor N's left rectified
  optical frame in sensor 1's. If sensor N's image was not taken at the
  keyframe's instant, the camera's tracked motion over that interval is
  composed in (`motionCompensation`), interpolating between the two tracked
  frames around the image's timestamp. The result is stored with the keyframe,
  so later pose corrections move both sensors' depth together.
- **Range.** Each sensor has its own `minDepth` / `maxDepth`.
- **Weighting.** Stereo depth error grows as z² / (f·b). With
  `rangeWeighting` each point is weighted by (f·b / z²)² in its voxel's
  centroid, so the closer observation and the longer baseline dominate where
  both see a surface. The occupancy grid is not weighted: every depth image
  casts one vote per voxel, whichever sensor took it.

| Key | Default | Meaning |
|---|---|---|
| `DenseMapping.numSensors` | 1 | Number of depth sensors (up to 4). 1 = single camera. |
| `DenseMapping.rangeWeighting` | 1 | Inverse-variance weighting of cloud points; needs a baseline, otherwise all weights are 1 |
| `DenseMapping.motionCompensation` | 1 | Correct for the time offset between a further sensor's image and the keyframe |
| `DenseMapping.sensor1.minDepth` / `maxDepth` | global values | Depth range of the SLAM camera |
| `DenseMapping.sensor1.baseline` | from `Stereo.T_c1_c2` | Baseline of the SLAM camera, m |
| `DenseMapping.sensorN.T_c1_s` | required | 4×4 pose of sensor N's left optical frame in sensor 1's |
| `DenseMapping.sensorN.fx` / `fy` / `cx` / `cy` | sensor 1's | Intrinsics of sensor N's rectified left image |
| `DenseMapping.sensorN.minDepth` / `maxDepth` | global values | Depth range of sensor N |
| `DenseMapping.sensorN.baseline` | 0 | Baseline of sensor N, m; 0 = unit weights for its points |
| `DenseMapping.sensorN.syncTolerance` | 0.035 | Largest time difference to the keyframe, s |

Depth for sensor N is passed with `PushDepth(depth, t, N-1)`; the ROS 2 node
subscribes to `camera/depthN` for it. With more than one sensor the
`[Dense]` status shows per-sensor counts and how many images were placed with
and without motion compensation.

### Computing depth from the stereo pair

Each sensor's depth can come from one of two places, chosen per sensor:

| Key | Default | Meaning |
|---|---|---|
| `DenseMapping.sensorN.depthSource` | `"image"` | `"image"`: depth images handed in with `PushDepth` (a depth camera's SDK, another node). `"stereo"`: matched inside the library from that sensor's rectified pair |
| `DenseMapping.stereo.paths` | 5 | 5 or 8 cost-aggregation paths. 8 is better on weak texture and keeps the whole cost volume in memory |
| `DenseMapping.stereo.censusSlack` | 0 | Grey levels a neighbour must be darker by to count in the census. 0 for a real camera, 3 for rendered (dithered) images |
| `DenseMapping.stereo.refine` | 1 | Refine below a pixel with TV-L1 flow along the row, both ways, kept where the two agree |
| `DenseMapping.stereo.backend` | `"cpu"` | `"cpu"` or `"sycl"` (GPU; see below). Falls back to the CPU if the build has no SYCL backend or no GPU is found |
| `DenseMapping.stereo.backlog` | 64 | Keyframe pairs that may wait for the matcher; beyond this the oldest are skipped (counted as `no_depth`) |

With `"stereo"`, sensor 1 needs no topic at all: `System::TrackStereo` hands the rectified pair it tracks on to
the mapper. A further sensor's pair is given with `DenseMapping::PushStereo` (the ROS 2 node subscribes to
`camera/left<n>` and `camera/right<n>` for it). The sensor needs a baseline (`Stereo.T_c1_c2` / `Camera.bf` for
sensor 1, `DenseMapping.sensorN.baseline` otherwise), and the number of disparities searched follows from
`minDepth`: `fx * baseline / minDepth`, so a larger `minDepth` is proportionally cheaper.

Pairs are only copied on arrival. Matching happens on the dense mapping thread, and only for the pairs that end
up belonging to a keyframe, so tracking never waits for it and most frames are never matched.

The matcher (`include/StereoDepth.h`) is a port of the author's Rust/CUDA matcher: census, semi-global matching,
uniqueness and left-right checks, speck removal, optional TV-L1 refinement. Its two heavy stages sit behind a
`StereoBackend` interface with two implementations, chosen by `DenseMapping.stereo.backend`:

| Backend | Where it runs | 960x600 pair, 8 paths, refined |
|---|---|---|
| `"cpu"` | one core, standard library only | about 2.4 s (0.3 s with 5 paths and no refinement) |
| `"sycl"` | a GPU, through SYCL (`src/StereoDepthSycl.cc`) | about 30 ms on an RTX 4090, half of it the host-side steps |

The CPU backend is the reference, not a real-time path: at keyframe rate it falls behind and the mapper skips
keyframes. Both give bit-identical disparities to the CUDA kernels they were ported from (the TV-L1 flow agrees
to about a thousandth of a pixel), and with `paths: 8`, `censusSlack: 3`, `refine: 1` reproduce the depth
recorded in the simulator's bags.

#### Building the SYCL backend

The SYCL backend needs [AdaptiveCpp](https://github.com/AdaptiveCpp/AdaptiveCpp) built with its CUDA backend
(developed against AdaptiveCpp 25.10, LLVM/clang 18 and CUDA 12.9). It is built whenever CMake finds AdaptiveCpp
(in `CMAKE_PREFIX_PATH`, `AdaptiveCpp_DIR`, or `/opt/adaptivecpp`) and left out otherwise; the configure log says
which. To force it either way:

```
cmake .. -DORB_SLAM3_STEREO_SYCL=ON -DAdaptiveCpp_DIR=<acpp prefix>/lib/cmake/AdaptiveCpp
cmake .. -DORB_SLAM3_STEREO_SYCL=OFF
```

Only `src/StereoDepthSycl.cc` is compiled by AdaptiveCpp, into `lib/libORB_SLAM3_stereo_sycl.so`, which
`libORB_SLAM3.so` then links; the rest of the library keeps its usual compiler. With AdaptiveCpp's default
`generic` target the kernels are compiled for the GPU the first time they run (about a second, cached under
`~/.acpp` afterwards), so the first keyframe of the first run is slow. If the library was built without the
backend, or no GPU is found at run time, `backend: "sycl"` says so once and matches on the CPU.

`Tests/` has the same option; with it, `test_StereoDepthSycl` checks the GPU backend against the CPU one.

## Reproducing the thesis configurations

| Configuration | Keys |
|---|---|
| Stock | `useShiTomasi: 0`, `takeover: 0` |
| Stock + CLAHE | as stock, with equalisation applied in the node `<!-- TODO: how it is switched on -->` |
| Detector only | `useShiTomasi: 1`, `takeover: 0` |
| Detector + tracking | `useShiTomasi: 1`, `takeover: 1`, `enableReid: 0` |
| Full hybrid | `useShiTomasi: 1`, `takeover: 1`, `enableReid: 1` |

All thesis tables use `loopClosing: 0` unless stated. The eigenvalue study
varied `Hybrid.kltMinEig` only.

## Diagnostics

Each processed frame prints

```
[Hybrid] f=<n> in=<tracks in> klt=<after KLT> fb=<after FB> ransac=<after RANSAC>
         new=<detected> reid=<succeeded>/<attempted> out=<tracks out> dorm=<buffer size>
         adults=<adult tracks discarded> flow=(dx,dy) ms=<total>(t<track>/d<detect>/r<reid>)
         oct=<per-octave counts> mineig=<F>+<B> left=<n> eigdec=<a>/<b>/<c>
[HybridTrack] f=<n> idmatch=<identity matches> tlmH=<Step 5b matches> tlm=<total local-map matches> N=<features> state=<tracking state>
```

`adults` is non-zero only when the lifecycle sync is live; a zero count over
a long run means the tracking thread is not reporting map points to the
frontend. `mineig`/`left`/`eigdec` classify KLT failures by cause (eigenvalue
test on the forward/backward pass, left the image, and how far below the
threshold). With loop closing on, each candidate prints an `[LC]` line with the
correspondence count, best Sim(3) inliers, samples used and the gate it
failed at.

## Offline vocabulary training

```bash
Vocabulary/train_vocab --dumps <Vocabulary.dumpDir> out.txt 10 5 1 0
```

builds a DBoW2 vocabulary (`k=10`, `L=5`) from dumped keyframe descriptors;
`--images <dir>` trains from images instead. Exclude the evaluation sequence
from the training set.

## Status and known limitations

* Place recognition does not fire for the hybrid frontend on self-similar
  seabed texture: candidates pass retrieval and BoW matching and fail Sim(3)
  verification. The cause and a proposed fix (two-tier feature set) are
  discussed in the thesis.
* `Hybrid.kltMinEig` was tuned on one sequence after the main evaluation; the
  default remains OpenCV's `1.0e-4`.
* The hybrid frontend takes about twice the stock front-end time per frame,
  most of it in the dense corner response, and inserts keyframes at a higher
  rate.
* Monocular and inertial modes are untested with the hybrid frontend; it is
  wired into the stereo path only.

## Acknowledgements

Based on ORB_SLAM3 by Campos, Elvira, Rodríguez, Montiel and Tardós
(UZ-SLAMLab) and the ORB-SLAM3-STEREO-FIXED fork by zang09, which fixed the
stereo rectified-camera start-up error and raised the standard to C++14.
Licensed under GPLv3 as upstream.