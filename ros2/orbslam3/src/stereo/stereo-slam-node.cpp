#include "stereo-slam-node.hpp"

#include <chrono>
#include <functional>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <sstream>
#include <vector>

using std::placeholders::_1;
using std::placeholders::_2;

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------
StereoSlamNode::StereoSlamNode(ORB_SLAM3::System* pSLAM, const std::string& strSettingsFile,
                               const std::string& strDoRectify)
    : Node("orbslam3_stereo"), m_SLAM(pSLAM)
{
    // ---- Parse rectify flag ----
    {
        std::stringstream ss(strDoRectify);
        ss >> std::boolalpha >> doRectify;
    }

    // ---- Declare parameters ----
    map_frame_id_ = this->declare_parameter<std::string>("map_frame_id", "map");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");
    camera_frame_id_ = this->declare_parameter<std::string>("camera_frame_id", "camera_link");
    publish_tf_ = this->declare_parameter<bool>("publish_tf", true);
    publish_map_data_ = this->declare_parameter<bool>("publish_map_data", false);
    map_publish_rate_hz_ = this->declare_parameter<double>("map_publish_rate_hz", 2.0);
    publish_static_base_to_camera_ = this->declare_parameter<bool>("publish_static_base_to_camera", true);

    if (map_publish_rate_hz_ <= 0.0)
    {
        map_publish_rate_hz_ = 2.0;
    }

    // ---- Build R_ros_orb_ ----
    R_ros_orb_ << 0, 0, 1, -1, 0, 0, 0, -1, 0;

    // ---- Stereo rectification (unchanged from upstream zang09) ----
    if (doRectify)
    {
        cv::FileStorage fsSettings(strSettingsFile, cv::FileStorage::READ);
        if (!fsSettings.isOpened())
        {
            RCLCPP_FATAL(this->get_logger(), "ERROR: Wrong path to settings");
            assert(0);
        }

        cv::Mat K_l, K_r, P_l, P_r, R_l, R_r, D_l, D_r;
        fsSettings["LEFT.K"] >> K_l;
        fsSettings["RIGHT.K"] >> K_r;
        fsSettings["LEFT.P"] >> P_l;
        fsSettings["RIGHT.P"] >> P_r;
        fsSettings["LEFT.R"] >> R_l;
        fsSettings["RIGHT.R"] >> R_r;
        fsSettings["LEFT.D"] >> D_l;
        fsSettings["RIGHT.D"] >> D_r;

        int rows_l = fsSettings["LEFT.height"];
        int cols_l = fsSettings["LEFT.width"];
        int rows_r = fsSettings["RIGHT.height"];
        int cols_r = fsSettings["RIGHT.width"];

        if (K_l.empty() || K_r.empty() || P_l.empty() || P_r.empty() || R_l.empty() || R_r.empty() || D_l.empty()
            || D_r.empty() || rows_l == 0 || rows_r == 0 || cols_l == 0 || cols_r == 0)
        {
            RCLCPP_FATAL(this->get_logger(), "ERROR: Calibration parameters to rectify stereo are missing!");
            assert(0);
        }

        cv::initUndistortRectifyMap(K_l, D_l, R_l, P_l.rowRange(0, 3).colRange(0, 3), cv::Size(cols_l, rows_l), CV_32F,
                                    M1l, M2l);
        cv::initUndistortRectifyMap(K_r, D_r, R_r, P_r.rowRange(0, 3).colRange(0, 3), cv::Size(cols_r, rows_r), CV_32F,
                                    M1r, M2r);
    }

    // ---- Image subscribers (synchronized) ----
    left_sub = std::make_shared<message_filters::Subscriber<ImageMsg>>(this, "camera/left");
    right_sub = std::make_shared<message_filters::Subscriber<ImageMsg>>(this, "camera/right");

    syncApproximate = std::make_shared<message_filters::Synchronizer<approximate_sync_policy>>(
        approximate_sync_policy(10), *left_sub, *right_sub);
    syncApproximate->registerCallback(&StereoSlamNode::GrabStereo, this);

    // ---- Publishers ----
    pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("orb_slam3/pose", 10);

    if (publish_map_data_)
    {
        map_points_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("orb_slam3/map_points", 1);
        keyframes_pub_ = this->create_publisher<geometry_msgs::msg::PoseArray>("orb_slam3/keyframes", 1);
    }

    // ---- Dense mapping ----
    // The switch is DenseMapping.enabled in the ORB-SLAM3 settings file. When it
    // is 0 or absent GetDenseMapper() returns nullptr and nothing below exists:
    // no depth subscription, no publisher, no timer.
    dense_publish_rate_hz_ = this->declare_parameter<double>("dense_publish_rate_hz", 1.0);
    if (dense_publish_rate_hz_ <= 0.0)
    {
        dense_publish_rate_hz_ = 1.0;
    }
    dense_publish_max_duty_ = this->declare_parameter<double>("dense_publish_max_duty", 0.25);
    if (dense_publish_max_duty_ <= 0.0 || dense_publish_max_duty_ > 1.0)
    {
        dense_publish_max_duty_ = 0.25;
    }
    dense_publish_max_points_ = this->declare_parameter<int64_t>("dense_publish_max_points", 1000000);
    dense_mapper_ = m_SLAM->GetDenseMapper();
    if (dense_mapper_)
    {
        if (doRectify)
        {
            RCLCPP_WARN(this->get_logger(),
                        "Dense mapping expects depth registered to the image given to SLAM. do_rectify is on, "
                        "so camera/depth must already match the RECTIFIED left image.");
        }

        // Own callback group: depth intake is never queued behind tracking.
        depth_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions depth_opts;
        depth_opts.callback_group = depth_cb_group_;
        if (dense_mapper_->UsesStereo(0))
        {
            // The library takes the pair straight from TrackStereo: nothing to subscribe to.
            RCLCPP_INFO(this->get_logger(), "Dense mapping: sensor 1 depth is matched in-process from the SLAM pair");
        }
        else
        {
            depth_sub_ = this->create_subscription<ImageMsg>(
                "camera/depth", rclcpp::QoS(10),
                [this](const ImageMsg::ConstSharedPtr msg) { GrabDepth(msg, 0); }, depth_opts);
        }

        // Additional depth cameras (DenseMapping.numSensors > 1 in the settings file).
        // Sensor n publishes on camera/depth<n>; remap it to the real topic.
        for (int sensor = 1; sensor < dense_mapper_->GetNumSensors(); ++sensor)
        {
            if (dense_mapper_->UsesStereo(sensor))
            {
                // Sensor n's rectified pair on camera/left<n> and camera/right<n>; remap them to the real topics.
                const std::string n = std::to_string(sensor + 1);
                rclcpp::SubscriptionOptions pair_opts;
                pair_opts.callback_group = depth_cb_group_;
                auto left = std::make_shared<message_filters::Subscriber<ImageMsg>>(
                    this, "camera/left" + n, rmw_qos_profile_default, pair_opts);
                auto right = std::make_shared<message_filters::Subscriber<ImageMsg>>(
                    this, "camera/right" + n, rmw_qos_profile_default, pair_opts);
                auto sync = std::make_shared<message_filters::Synchronizer<approximate_sync_policy>>(
                    approximate_sync_policy(10), *left, *right);
                sync->registerCallback(std::bind(&StereoSlamNode::GrabPair, this, std::placeholders::_1,
                                                 std::placeholders::_2, sensor));
                pair_subs_.push_back(left);
                pair_subs_.push_back(right);
                pair_syncs_.push_back(sync);
                RCLCPP_INFO(this->get_logger(), "Dense mapping: sensor %d depth is matched in-process from camera/left%s + camera/right%s",
                            sensor + 1, n.c_str(), n.c_str());
                continue;
            }
            const std::string topic = "camera/depth" + std::to_string(sensor + 1);
            extra_depth_subs_.push_back(this->create_subscription<ImageMsg>(
                topic, rclcpp::QoS(10), [this, sensor](const ImageMsg::ConstSharedPtr msg) { GrabDepth(msg, sensor); },
                depth_opts));
            RCLCPP_INFO(this->get_logger(), "Dense mapping: depth sensor %d on %s", sensor + 1, topic.c_str());
        }

        dense_cloud_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("orb_slam3/dense_cloud", 1);

        if (dense_mapper_->HasOccupancy())
        {
            // Voxel centres of the ray-cast occupancy grid. Unknown space is whatever is in neither cloud.
            occupied_voxels_pub_ =
                this->create_publisher<sensor_msgs::msg::PointCloud2>("orb_slam3/occupied_voxels", 1);
            free_voxels_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("orb_slam3/free_voxels", 1);
            RCLCPP_INFO(this->get_logger(),
                        "Occupancy grid ON (%.2f m voxels): orb_slam3/occupied_voxels, orb_slam3/free_voxels",
                        dense_mapper_->GetOccupancyVoxelSize());
        }

        dense_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        const auto dense_period = std::chrono::duration<double>(1.0 / dense_publish_rate_hz_);
        dense_timer_ = this->create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(dense_period),
                                               std::bind(&StereoSlamNode::DenseCloudTimerCallback, this),
                                               dense_cb_group_);
        RCLCPP_INFO(this->get_logger(), "Dense mapping ON: depth from camera/depth, cloud on orb_slam3/dense_cloud "
                                        "at %.1f Hz", dense_publish_rate_hz_);
    }

    // ---- TF ----
    if (publish_tf_)
    {
        tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(this);
    }

    if (publish_static_base_to_camera_)
    {
        static_tf_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp = this->get_clock()->now();
        t.header.frame_id = base_frame_id_;
        t.child_frame_id = camera_frame_id_;
        t.transform.rotation.w = 1.0;
        static_tf_broadcaster_->sendTransform(t);
    }

    // ---- Map-data timer on its own callback group ----
    if (publish_map_data_)
    {
        map_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        const auto period = std::chrono::duration<double>(1.0 / map_publish_rate_hz_);
        map_timer_ = this->create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(period),
                                             std::bind(&StereoSlamNode::MapDataTimerCallback, this), map_cb_group_);
    }

    // ---- Services on their own callback group ----
    // This means service calls don't block image tracking and vice versa
    // when using MultiThreadedExecutor.
    service_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    get_pose_srv_ = this->create_service<orbslam3_msgs::srv::GetPose>(
        "orb_slam3/get_pose", std::bind(&StereoSlamNode::handleGetPose, this, _1, _2), rmw_qos_profile_services_default,
        service_cb_group_);

    get_map_srv_ = this->create_service<orbslam3_msgs::srv::GetMap>(
        "orb_slam3/get_map", std::bind(&StereoSlamNode::handleGetMap, this, _1, _2), rmw_qos_profile_services_default,
        service_cb_group_);

    RCLCPP_INFO(this->get_logger(),
                "orbslam3_stereo started. doRectify=%d publish_tf=%d publish_map_data=%d rate=%.1f Hz", (int)doRectify,
                (int)publish_tf_, (int)publish_map_data_, map_publish_rate_hz_);
    RCLCPP_INFO(this->get_logger(), "Services: orb_slam3/get_pose, orb_slam3/get_map");
}

// ---------------------------------------------------------------------------
// Destructor
// ---------------------------------------------------------------------------
StereoSlamNode::~StereoSlamNode()
{ RCLCPP_INFO(this->get_logger(), "StereoSlamNode destroyed."); }

// ---------------------------------------------------------------------------
// Image callback
// ---------------------------------------------------------------------------
void StereoSlamNode::GrabStereo(const ImageMsg::SharedPtr msgLeft, const ImageMsg::SharedPtr msgRight)
{
    try
    {
        cv_ptrLeft = cv_bridge::toCvShare(msgLeft);
    }
    catch (cv_bridge::Exception& e)
    {
        RCLCPP_ERROR(this->get_logger(), "cv_bridge L exception: %s", e.what());
        return;
    }
    try
    {
        cv_ptrRight = cv_bridge::toCvShare(msgRight);
    }
    catch (cv_bridge::Exception& e)
    {
        RCLCPP_ERROR(this->get_logger(), "cv_bridge R exception: %s", e.what());
        return;
    }

    Sophus::SE3f Tcw;
    const double t = Utility::StampToSec(msgLeft->header.stamp);

    if (doRectify)
    {
        cv::Mat imLeft, imRight;
        cv::remap(cv_ptrLeft->image, imLeft, M1l, M2l, cv::INTER_LINEAR);
        cv::remap(cv_ptrRight->image, imRight, M1r, M2r, cv::INTER_LINEAR);
        Tcw = m_SLAM->TrackStereo(imLeft, imRight, t);
    }
    else
    {
        Tcw = m_SLAM->TrackStereo(cv_ptrLeft->image, cv_ptrRight->image, t);
    }

    const int state = m_SLAM->GetTrackingState();

    if (state == 2)
    {
        publishPoseAndTF(Tcw, msgLeft->header.stamp);
    }

    // Always update tracking state for GetPose service (so caller knows if lost)
    {
        std::lock_guard<std::mutex> lk(pose_mutex_);
        last_tracking_state_ = state;
    }
}

// ---------------------------------------------------------------------------
// Dense mapping: depth intake and cloud publishing
// ---------------------------------------------------------------------------
void StereoSlamNode::GrabPair(const ImageMsg::ConstSharedPtr& msgLeft, const ImageMsg::ConstSharedPtr& msgRight,
                              int sensor)
{
    if (!dense_mapper_)
    {
        return;
    }
    cv_bridge::CvImageConstPtr left, right;
    try
    {
        // Grey, whatever the colour order on the wire. The pair must already be rectified.
        left = cv_bridge::toCvShare(msgLeft, "mono8");
        right = cv_bridge::toCvShare(msgRight, "mono8");
    }
    catch (cv_bridge::Exception& e)
    {
        RCLCPP_ERROR(this->get_logger(), "cv_bridge pair exception: %s", e.what());
        return;
    }
    dense_mapper_->PushStereo(left->image, right->image, Utility::StampToSec(msgLeft->header.stamp), sensor);
}

void StereoSlamNode::GrabDepth(const ImageMsg::ConstSharedPtr msgDepth, int sensor)
{
    if (!dense_mapper_)
    {
        return;
    }
    cv_bridge::CvImageConstPtr cv_ptrDepth;
    try
    {
        // No conversion: 32FC1 (metres) and 16UC1 (millimetres) are both accepted as they are.
        cv_ptrDepth = cv_bridge::toCvShare(msgDepth);
    }
    catch (cv_bridge::Exception& e)
    {
        RCLCPP_ERROR(this->get_logger(), "cv_bridge depth exception: %s", e.what());
        return;
    }
    // The mapper pairs this image with a keyframe by timestamp. For sensor 0 the
    // stamp must be the one TrackStereo is given for the matching left image; a
    // further sensor is matched to the nearest keyframe within its tolerance.
    dense_mapper_->PushDepth(cv_ptrDepth->image, Utility::StampToSec(msgDepth->header.stamp), sensor);
}

void StereoSlamNode::DenseCloudTimerCallback()
{
    if (!dense_mapper_)
    {
        return;
    }
    // Still paying off the previous publish (see dense_publish_max_duty_).
    // The revision is left unread, so nothing is missed: the next tick that
    // gets through publishes the map as it is then.
    const auto tick_start = std::chrono::steady_clock::now();
    if (tick_start < dense_next_publish_)
    {
        return;
    }
    bool published = false;
    size_t points_sent = 0;
    double fetch_ms = 0.0;
    const auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    // One revision check per tick covers all dense topics: each is republished
    // when the map changed, or when it has just gained a subscriber.
    const uint64_t revision = dense_mapper_->GetRevision();
    const bool changed = revision != dense_last_revision_;
    dense_last_revision_ = revision;
    const auto stamp = this->get_clock()->now();

    auto publish = [&](const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr& pub, size_t& last_subs,
                       uint32_t& keep_one_in, const std::function<size_t(std::vector<float>&, uint32_t)>& fetch)
    {
        if (!pub)
        {
            return;
        }
        const size_t subs = pub->get_subscription_count();
        const bool new_subscriber = subs > last_subs;
        last_subs = subs;
        if (subs == 0 || (!changed && !new_subscriber))
        {
            return;
        }
        const auto fetch_start = std::chrono::steady_clock::now();
        size_t n = fetch(dense_xyz_, keep_one_in);
        if (dense_publish_max_points_ > 0)
        {
            // The map holds about n * keep_one_in voxels; thin to the budget.
            const size_t budget = static_cast<size_t>(dense_publish_max_points_);
            const size_t want = std::max<size_t>(1, (n * keep_one_in + budget - 1) / budget);
            if (want != keep_one_in)
            {
                const bool over = n > budget;
                keep_one_in = static_cast<uint32_t>(want);
                if (over)
                {
                    n = fetch(dense_xyz_, keep_one_in);
                }
            }
        }
        fetch_ms += ms_since(fetch_start);
        points_sent += n;
        std::vector<uint8_t> data(n * 3 * sizeof(float));
        float* dst = reinterpret_cast<float*>(data.data());
        // Same rotation as orbPointToRos(), written out on plain floats: this
        // runs for up to a million points per topic, and going through Eigen
        // per point is very slow in an unoptimised build.
        const Eigen::Matrix3f& R = R_ros_orb_;
        const float r00 = R(0, 0), r01 = R(0, 1), r02 = R(0, 2);
        const float r10 = R(1, 0), r11 = R(1, 1), r12 = R(1, 2);
        const float r20 = R(2, 0), r21 = R(2, 1), r22 = R(2, 2);
        const float* src = dense_xyz_.data();
        for (size_t i = 0; i < n; ++i)
        {
            const float x = src[3 * i], y = src[3 * i + 1], z = src[3 * i + 2];
            dst[3 * i + 0] = r00 * x + r01 * y + r02 * z;
            dst[3 * i + 1] = r10 * x + r11 * y + r12 * z;
            dst[3 * i + 2] = r20 * x + r21 * y + r22 * z;
        }
        pub->publish(makeCloud(std::move(data), n, map_frame_id_, stamp));
        published = true;
    };

    publish(dense_cloud_pub_, dense_last_sub_count_, dense_keep_one_in_[0],
            [this](std::vector<float>& xyz, uint32_t keep) { return dense_mapper_->GetCloud(xyz, nullptr, keep); });
    publish(occupied_voxels_pub_, occupied_last_sub_count_, dense_keep_one_in_[1],
            [this](std::vector<float>& xyz, uint32_t keep) {
                return dense_mapper_->GetOccupancy(dense_mapping::Occupancy::Occupied, xyz, nullptr, keep);
            });
    publish(free_voxels_pub_, free_last_sub_count_, dense_keep_one_in_[2],
            [this](std::vector<float>& xyz, uint32_t keep) {
                return dense_mapper_->GetOccupancy(dense_mapping::Occupancy::Free, xyz, nullptr, keep);
            });

    if (published)
    {
        const auto spent = std::chrono::steady_clock::now() - tick_start;
        // Where the time goes, every 10 s: reading the map (which includes
        // waiting for the mapper) versus building and sending the messages.
        static rclcpp::Clock steady_clock(RCL_STEADY_TIME);
        RCLCPP_INFO_THROTTLE(this->get_logger(), steady_clock, 10000,
                             "Dense publish: %zu points, %.0f ms reading the map, %.0f ms in total", points_sent,
                             fetch_ms, ms_since(tick_start));
        dense_next_publish_ = tick_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                               spent / dense_publish_max_duty_);
    }
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------
Sophus::SE3f StereoSlamNode::orbToRos(const Sophus::SE3f& Twc_orb) const
{
    const Eigen::Matrix3f& R = R_ros_orb_;
    const Eigen::Matrix3f Rt = R.transpose();
    return Sophus::SE3f(R * Twc_orb.rotationMatrix() * Rt, R * Twc_orb.translation());
}

Eigen::Vector3f StereoSlamNode::orbPointToRos(const Eigen::Vector3f& p_orb) const
{ return R_ros_orb_ * p_orb; }

// ---------------------------------------------------------------------------
// Light publishers — pose + TF (called from image callback)
// ---------------------------------------------------------------------------
void StereoSlamNode::publishPoseAndTF(const Sophus::SE3f& Tcw, const rclcpp::Time& stamp)
{
    const Sophus::SE3f Twc_orb = Tcw.inverse();
    const Sophus::SE3f Twc_ros = orbToRos(Twc_orb);

    const Eigen::Quaternionf q(Twc_ros.rotationMatrix());
    const Eigen::Vector3f tr = Twc_ros.translation();

    // Build pose message (reused for both topic and cache)
    geometry_msgs::msg::PoseStamped pose_msg;
    pose_msg.header.stamp = stamp;
    pose_msg.header.frame_id = map_frame_id_;
    pose_msg.pose.position.x = tr.x();
    pose_msg.pose.position.y = tr.y();
    pose_msg.pose.position.z = tr.z();
    pose_msg.pose.orientation.x = q.x();
    pose_msg.pose.orientation.y = q.y();
    pose_msg.pose.orientation.z = q.z();
    pose_msg.pose.orientation.w = q.w();

    // Cache for GetPose service
    {
        std::lock_guard<std::mutex> lk(pose_mutex_);
        last_pose_ = pose_msg;
        has_pose_ = true;
    }

    // Publish pose topic
    if (pose_pub_->get_subscription_count() > 0)
    {
        pose_pub_->publish(pose_msg);
    }

    // Publish TF: map -> base_link
    if (publish_tf_ && tf_broadcaster_)
    {
        geometry_msgs::msg::TransformStamped tf_msg;
        tf_msg.header.stamp = stamp;
        tf_msg.header.frame_id = map_frame_id_;
        tf_msg.child_frame_id = base_frame_id_;
        tf_msg.transform.translation.x = tr.x();
        tf_msg.transform.translation.y = tr.y();
        tf_msg.transform.translation.z = tr.z();
        tf_msg.transform.rotation.x = q.x();
        tf_msg.transform.rotation.y = q.y();
        tf_msg.transform.rotation.z = q.z();
        tf_msg.transform.rotation.w = q.w();
        tf_broadcaster_->sendTransform(tf_msg);
    }
}

// ---------------------------------------------------------------------------
// Shared map-reading logic
// ---------------------------------------------------------------------------
StereoSlamNode::MapSnapshot StereoSlamNode::snapshotCurrentMap(bool include_points, bool include_keyframes)
{
    MapSnapshot snap;

    ORB_SLAM3::Atlas* atlas = m_SLAM->GetAtlas();
    if (!atlas)
    {
        return snap;
    }

    ORB_SLAM3::Map* current = atlas->GetCurrentMap();
    if (!current)
    {
        return snap;
    }

    snap.map_id = current->GetId();

    // Hold the map mutex only while copying out raw data.
    std::unique_lock<std::mutex> lock(current->mMutexMapUpdate);

    if (include_points)
    {
        const auto all = current->GetAllMapPoints();
        constexpr size_t kBytesPerPoint = 3 * sizeof(float); // 12
        snap.point_data.resize(all.size() * kBytesPerPoint);
        float* dst = reinterpret_cast<float*>(snap.point_data.data());
        size_t n = 0;
        for (auto* mp: all)
        {
            if (!mp || mp->isBad())
            {
                continue;
            }
            const Eigen::Vector3f p = orbPointToRos(mp->GetWorldPos());
            dst[3 * n + 0] = p.x();
            dst[3 * n + 1] = p.y();
            dst[3 * n + 2] = p.z();
            ++n;
        }
        snap.point_data.resize(n * kBytesPerPoint);
        snap.num_points = n;
    }

    if (include_keyframes)
    {
        const auto kfs = current->GetAllKeyFrames();
        snap.kf_poses.reserve(kfs.size());
        for (auto* kf: kfs)
        {
            if (!kf || kf->isBad())
            {
                continue;
            }
            const Sophus::SE3f Twc_ros = orbToRos(kf->GetPoseInverse());
            snap.kf_poses.emplace_back(Twc_ros.translation(), Eigen::Quaternionf(Twc_ros.rotationMatrix()));
        }
    }

    return snap; // lock released here via RAII
}

// ---------------------------------------------------------------------------
// PointCloud2 / PoseArray builders
// ---------------------------------------------------------------------------
sensor_msgs::msg::PointCloud2 StereoSlamNode::makeCloud(std::vector<uint8_t>&& data, size_t num_points,
                                                        const std::string& frame_id, const rclcpp::Time& stamp)
{
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header.stamp = stamp;
    cloud.header.frame_id = frame_id;
    cloud.height = 1;
    cloud.width = static_cast<uint32_t>(num_points);
    cloud.is_bigendian = false;
    cloud.is_dense = true;
    cloud.point_step = 12;
    cloud.row_step = cloud.point_step * cloud.width;

    cloud.fields.resize(3);
    const char* names[3] = {"x", "y", "z"};
    for (int i = 0; i < 3; ++i)
    {
        cloud.fields[i].name = names[i];
        cloud.fields[i].offset = i * 4;
        cloud.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
        cloud.fields[i].count = 1;
    }
    cloud.data = std::move(data); // zero-copy
    return cloud;
}

geometry_msgs::msg::PoseArray
StereoSlamNode::makePoseArray(const std::vector<std::pair<Eigen::Vector3f, Eigen::Quaternionf>>& kf_poses,
                              const std::string& frame_id, const rclcpp::Time& stamp)
{
    geometry_msgs::msg::PoseArray pa;
    pa.header.stamp = stamp;
    pa.header.frame_id = frame_id;
    pa.poses.reserve(kf_poses.size());
    for (const auto& [t, q]: kf_poses)
    {
        geometry_msgs::msg::Pose p;
        p.position.x = t.x();
        p.position.y = t.y();
        p.position.z = t.z();
        p.orientation.x = q.x();
        p.orientation.y = q.y();
        p.orientation.z = q.z();
        p.orientation.w = q.w();
        pa.poses.push_back(p);
    }
    return pa;
}

// ---------------------------------------------------------------------------
// Map-data timer callback (periodic topic publishing)
// ---------------------------------------------------------------------------
void StereoSlamNode::MapDataTimerCallback()
{
    if (!publish_map_data_)
    {
        return;
    }

    const bool want_points = map_points_pub_ && map_points_pub_->get_subscription_count() > 0;
    const bool want_kfs = keyframes_pub_ && keyframes_pub_->get_subscription_count() > 0;
    if (!want_points && !want_kfs)
    {
        return; // nobody listening
    }

    MapSnapshot snap = snapshotCurrentMap(want_points, want_kfs);
    const auto stamp = this->get_clock()->now();

    if (want_points && snap.num_points > 0)
    {
        map_points_pub_->publish(makeCloud(std::move(snap.point_data), snap.num_points, map_frame_id_, stamp));
    }

    if (want_kfs && !snap.kf_poses.empty())
    {
        keyframes_pub_->publish(makePoseArray(snap.kf_poses, map_frame_id_, stamp));
    }
}

// ---------------------------------------------------------------------------
// Service: GetPose
// ---------------------------------------------------------------------------
void StereoSlamNode::handleGetPose(const std::shared_ptr<orbslam3_msgs::srv::GetPose::Request> /*request*/,
                                   std::shared_ptr<orbslam3_msgs::srv::GetPose::Response> response)
{
    std::lock_guard<std::mutex> lk(pose_mutex_);

    response->tracking_state = last_tracking_state_;

    if (has_pose_ && last_tracking_state_ == 2)
    {
        response->success = true;
        response->pose = last_pose_;
    }
    else
    {
        response->success = false;
        // pose field left default-initialised
    }
}

// ---------------------------------------------------------------------------
// Service: GetMap
// ---------------------------------------------------------------------------
void StereoSlamNode::handleGetMap(const std::shared_ptr<orbslam3_msgs::srv::GetMap::Request> request,
                                  std::shared_ptr<orbslam3_msgs::srv::GetMap::Response> response)
{
    MapSnapshot snap = snapshotCurrentMap(request->include_map_points, request->include_keyframes);

    if (snap.num_points == 0 && snap.kf_poses.empty())
    {
        response->success = false;
        return;
    }

    const auto stamp = this->get_clock()->now();

    response->success = true;
    response->map_id = snap.map_id;
    response->num_map_points = static_cast<uint32_t>(snap.num_points);
    response->num_keyframes = static_cast<uint32_t>(snap.kf_poses.size());

    if (request->include_map_points && snap.num_points > 0)
    {
        response->map_points = makeCloud(std::move(snap.point_data), snap.num_points, map_frame_id_, stamp);
    }

    if (request->include_keyframes && !snap.kf_poses.empty())
    {
        response->keyframes = makePoseArray(snap.kf_poses, map_frame_id_, stamp);
    }
}