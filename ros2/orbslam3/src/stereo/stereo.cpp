#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>

#include <opencv2/core/core.hpp>

#include "System.h"
#include "rclcpp/rclcpp.hpp"
#include "stereo-slam-node.hpp"

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        std::cerr << "\nUsage: ros2 run orbslam stereo path_to_vocabulary path_to_settings do_rectify" << std::endl;
        return 1;
    }

    rclcpp::init(argc, argv);

    // Viewer on/off comes from the settings file, so it can be changed without rebuilding:
    //   System.Viewer: 0   no viewer window and no viewer thread (use this for timing runs)
    //   System.Viewer: 1   viewer on (also the default when the key is missing)
    // If the file cannot be opened here, the System constructor below reports it and exits.
    bool visualization = true;
    {
        cv::FileStorage fsSettings(argv[2], cv::FileStorage::READ);
        if (fsSettings.isOpened())
        {
            cv::FileNode node = fsSettings["System.Viewer"];
            if (!node.empty() && node.isInt())
                visualization = node.operator int() != 0;
        }
    }

    // malloc error using new.. try shared ptr
    // Create SLAM system. It initializes all system threads and gets ready to process frames.
    ORB_SLAM3::System pSLAM(argv[1], argv[2], ORB_SLAM3::System::STEREO, visualization);

    auto node = std::make_shared<StereoSlamNode>(&pSLAM, argv[2], argv[3]);
    std::cout << "============================ " << std::endl;

    rclcpp::executors::MultiThreadedExecutor exec;
    exec.add_node(node);
    exec.spin();   // returns on Ctrl-C; no image callback is running after this point

    // Stop SLAM and save the outputs, the same way the viewer's Stop button does.
    // Without this, a run with the viewer off would end without trajectories,
    // the timing table or run.log. Skipped if Stop was already pressed.
    if (!pSLAM.isShutDown())
    {
        pSLAM.Shutdown();

        // The save functions assume at least one keyframe exists and crash otherwise,
        // e.g. when the run is stopped before SLAM has initialised.
        bool hasKeyFrames = false;
        for (ORB_SLAM3::Map* pMap : pSLAM.GetAtlas()->GetAllMaps())
        {
            if (pMap && !pMap->GetAllKeyFrames().empty())
            {
                hasKeyFrames = true;
                break;
            }
        }

        if (hasKeyFrames)
        {
            pSLAM.SaveTrajectoryEuRoC("CameraTrajectory.txt");
            pSLAM.SaveKeyFrameTrajectoryEuRoC("KeyFrameTrajectory.txt");
        }
        else
        {
            std::cerr << "No keyframes in the map: trajectories not saved." << std::endl;
        }
    }

    rclcpp::shutdown();

    return 0;
}
