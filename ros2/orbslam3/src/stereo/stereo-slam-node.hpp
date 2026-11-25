#ifndef __STEREO_SLAM_NODE_HPP__
#define __STEREO_SLAM_NODE_HPP__

#include <chrono>
#include <Eigen/Geometry>
#include <atomic>
#include <cv_bridge/cv_bridge.hpp>
#include <memory>
#include <mutex>
#include <sophus/se3.hpp>
#include <string>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include "Atlas.h"
#include "DenseMapping.h"
#include "Frame.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"
#include "System.h"
#include "Tracking.h"
#include "geometry_msgs/msg/pose_array.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "message_filters/subscriber.h"
#include "message_filters/sync_policies/approximate_time.h"
#include "message_filters/synchronizer.h"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "utility.hpp"

// Service definitions from orbslam3_msgs
#include "orbslam3_msgs/srv/get_map.hpp"
#include "orbslam3_msgs/srv/get_pose.hpp"

class StereoSlamNode : public rclcpp::Node {
public:
    StereoSlamNode(ORB_SLAM3::System* pSLAM, const std::string& strSettingsFile, const std::string& strDoRectify);

    ~StereoSlamNode();
private:
    using ImageMsg = sensor_msgs::msg::Image;
    using approximate_sync_policy = message_filters::sync_policies::ApproximateTime<ImageMsg, ImageMsg>;

    // ---- Image callback (runs on default callback group / tracking thread) ----
    void GrabStereo(const ImageMsg::SharedPtr msgLeft, const ImageMsg::SharedPtr msgRight);

    // ---- Map-data timer (runs on its own callback group) ----
    void MapDataTimerCallback();

    // ---- Dense mapping (only wired up when DenseMapping.enabled is 1 in the settings file) ----
    void GrabDepth(const ImageMsg::ConstSharedPtr msgDepth, int sensor);
    // A further camera's rectified pair, for a sensor whose depth the mapper matches itself.
    void GrabPair(const ImageMsg::ConstSharedPtr& msgLeft, const ImageMsg::ConstSharedPtr& msgRight, int sensor);
    void DenseCloudTimerCallback();

    // ---- Service callbacks ----
    void handleGetPose(const std::shared_ptr<orbslam3_msgs::srv::GetPose::Request> request,
                       std::shared_ptr<orbslam3_msgs::srv::GetPose::Response> response);

    void handleGetMap(const std::shared_ptr<orbslam3_msgs::srv::GetMap::Request> request,
                      std::shared_ptr<orbslam3_msgs::srv::GetMap::Response> response);

    // ---- Light publish helpers (called from image callback) ----
    void publishPoseAndTF(const Sophus::SE3f& Tcw, const rclcpp::Time& stamp);

    // ---- Shared map-reading logic (used by both timer and GetMap service) ----
    struct MapSnapshot {
        std::vector<uint8_t> point_data; // raw XYZ float32 bytes
        size_t num_points = 0;
        std::vector<std::pair<Eigen::Vector3f, Eigen::Quaternionf>> kf_poses;
        uint64_t map_id = 0;
    };
    MapSnapshot snapshotCurrentMap(bool include_points, bool include_keyframes);

    // ---- Build PointCloud2 from raw byte buffer ----
    sensor_msgs::msg::PointCloud2 makeCloud(std::vector<uint8_t>&& data, size_t num_points, const std::string& frame_id,
                                            const rclcpp::Time& stamp);

    // ---- Build PoseArray from kf_poses vector ----
    geometry_msgs::msg::PoseArray
    makePoseArray(const std::vector<std::pair<Eigen::Vector3f, Eigen::Quaternionf>>& kf_poses,
                  const std::string& frame_id, const rclcpp::Time& stamp);

    // ---- Math helpers ----
    Sophus::SE3f orbToRos(const Sophus::SE3f& Twc_orb) const;
    Eigen::Vector3f orbPointToRos(const Eigen::Vector3f& p_orb) const;

    // ---- ORB-SLAM3 ----
    ORB_SLAM3::System* m_SLAM;

    // ---- Rectification (unchanged from upstream zang09) ----
    bool doRectify;
    cv::Mat M1l, M2l, M1r, M2r;
    cv_bridge::CvImageConstPtr cv_ptrLeft;
    cv_bridge::CvImageConstPtr cv_ptrRight;

    // ---- Subscribers ----
    std::shared_ptr<message_filters::Subscriber<ImageMsg>> left_sub;
    std::shared_ptr<message_filters::Subscriber<ImageMsg>> right_sub;
    std::shared_ptr<message_filters::Synchronizer<approximate_sync_policy>> syncApproximate;

    // ---- Publishers ----
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_points_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr keyframes_pub_;

    // ---- Services ----
    rclcpp::Service<orbslam3_msgs::srv::GetPose>::SharedPtr get_pose_srv_;
    rclcpp::Service<orbslam3_msgs::srv::GetMap>::SharedPtr get_map_srv_;
    rclcpp::CallbackGroup::SharedPtr service_cb_group_;

    // ---- Timer (only created when publish_map_data_ is true) ----
    rclcpp::CallbackGroup::SharedPtr map_cb_group_;
    rclcpp::TimerBase::SharedPtr map_timer_;

    // ---- TF ----
    std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;

    // ---- Parameters ----
    std::string map_frame_id_;
    std::string base_frame_id_;
    std::string camera_frame_id_;
    bool publish_tf_;
    bool publish_map_data_;
    double map_publish_rate_hz_;
    bool publish_static_base_to_camera_;

    // ---- Cached last-known-good pose (written by GrabStereo, read by GetPose service) ----
    std::mutex pose_mutex_;
    geometry_msgs::msg::PoseStamped last_pose_;
    int last_tracking_state_ = 0;
    bool has_pose_ = false;

    // ---- Dense mapping. dense_mapper_ is nullptr when it is switched off, and
    //      then none of the members below are created. ----
    ORB_SLAM3::DenseMapping* dense_mapper_ = nullptr;
    rclcpp::Subscription<ImageMsg>::SharedPtr depth_sub_;
    // Further depth cameras fused into the same map: camera/depth2, camera/depth3, ...
    std::vector<rclcpp::Subscription<ImageMsg>::SharedPtr> extra_depth_subs_;
    // Sensors with DenseMapping.sensorN.depthSource "stereo": camera/left<n> + camera/right<n>.
    std::vector<std::shared_ptr<message_filters::Subscriber<ImageMsg>>> pair_subs_;
    std::vector<std::shared_ptr<message_filters::Synchronizer<approximate_sync_policy>>> pair_syncs_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr dense_cloud_pub_;
    rclcpp::CallbackGroup::SharedPtr depth_cb_group_;
    rclcpp::CallbackGroup::SharedPtr dense_cb_group_;
    rclcpp::TimerBase::SharedPtr dense_timer_;
    double dense_publish_rate_hz_ = 1.0;
    uint64_t dense_last_revision_ = 0;
    // Building and sending the whole map costs time proportional to its
    // size, and the dense mapper waits while the map is being read. So the
    // gap between publishes grows with the map: publishing takes at most this
    // fraction of wall time (dense_publish_max_duty parameter).
    double dense_publish_max_duty_ = 0.25;
    std::chrono::steady_clock::time_point dense_next_publish_{};
    // Each dense topic is thinned to at most this many points (0 = no limit),
    // so what RViz has to receive and draw stays bounded however large the
    // map gets. The map itself, and the PLY saved at shutdown, are untouched.
    int64_t dense_publish_max_points_ = 1000000;
    // Current thinning per topic (cloud, occupied, free): 1 voxel in this many.
    uint32_t dense_keep_one_in_[3] = {1, 1, 1};
    size_t dense_last_sub_count_ = 0;
    // Occupancy grid topics (only created when DenseMapping.occupancy is 1)
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr occupied_voxels_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr free_voxels_pub_;
    size_t occupied_last_sub_count_ = 0;
    size_t free_last_sub_count_ = 0;
    std::vector<float> dense_xyz_;

    // ---- Reusable buffer for map point bytes (timer path only) ----
    std::vector<uint8_t> mp_buffer_;

    // Fixed rotation: ORB optical -> ROS body
    Eigen::Matrix3f R_ros_orb_;
};

#endif