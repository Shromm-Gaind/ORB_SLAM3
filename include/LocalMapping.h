/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/


#ifndef LOCALMAPPING_H
#define LOCALMAPPING_H

#include "KeyFrame.h"
#include "Atlas.h"
#include "LoopClosing.h"
#include "Tracking.h"
#include "KeyFrameDatabase.h"
#include "Settings.h"

#include <fstream>
#include <atomic>
#include <list>
#include <map>
#include <mutex>


namespace ORB_SLAM3
{

class System;
class Tracking;
class LoopClosing;
class Atlas;

class LocalMapping
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    LocalMapping(System* pSys, Atlas* pAtlas, const float bMonocular, bool bInertial, const string &_strSeqName=std::string());

    void SetLoopCloser(LoopClosing* pLoopCloser);

    // Keyframes farther than this from the newest, and sharing no map point with it, are frozen
    // (KeyFrame::Freeze): the working map, and so memory, follow the reach and not the distance
    // driven. With a path, what a later loop closure needs of them is written there. 0 keeps all.
    //
    // With a path and a vocabulary a loop can still close against frozen keyframes. One frozen
    // keyframe every kPlaceEveryM keeps its words, in an index of a few kilobytes a place; when
    // kPlaceHits keyframes running match places next to each other better than the newest
    // matches its own neighbours, and the place is where the vehicle can be, the frozen
    // keyframes about it are brought back from the file (KeyFrame::Thaw) for the loop closer to
    // find and check as it does any other. That waits for a moment the mapper has no keyframe
    // queued and the tracker holds its points well.
    void KeepWithin(float metres, const std::string &stowPath, ORBVocabulary* pVocabulary = NULL);
    long unsigned int KeyFramesFrozen() { return mnFrozen.load(); }
    long unsigned int KeyFramesThawed() { return mnThawed.load(); }
    long unsigned int Places() { return mnPlaces.load(); }
    long unsigned int PlaceHits() { return mnPlaceHits.load(); }

    void SetTracker(Tracking* pTracker);

    // Main function
    void Run();

    void InsertKeyFrame(KeyFrame* pKF);
    void EmptyQueue();

    // Thread Synch
    void RequestStop();
    void RequestReset();
    void RequestResetActiveMap(Map* pMap);
    bool Stop();
    void Release();
    bool isStopped();
    bool stopRequested();
    bool AcceptKeyFrames();
    void SetAcceptKeyFrames(bool flag);
    bool SetNotStop(bool flag);

    void InterruptBA();

    void RequestFinish();
    bool isFinished();

    int KeyframesInQueue(){
        unique_lock<std::mutex> lock(mMutexNewKFs);
        return mlNewKeyFrames.size();
    }

    bool IsInitializing();
    double GetCurrKFTime();
    KeyFrame* GetCurrKF();

    std::mutex mMutexImuInit;

    Eigen::MatrixXd mcovInertial;
    Eigen::Matrix3d mRwg;
    Eigen::Vector3d mbg;
    Eigen::Vector3d mba;
    double mScale;
    double mInitTime;
    double mCostTime;

    unsigned int mInitSect;
    unsigned int mIdxInit;
    unsigned int mnKFs;
    double mFirstTs;
    int mnMatchesInliers;

    // For debugging (erase in normal mode)
    int mInitFr;
    int mIdxIteration;
    string strSequence;

    bool mbNotBA1;
    bool mbNotBA2;
    bool mbBadImu;

    bool mbWriteStats;

    // not consider far points (clouds)
    bool mbFarPoints;
    float mThFarPoints;

#ifdef REGISTER_TIMES
    vector<double> vdKFInsert_ms;
    vector<double> vdMPCulling_ms;
    vector<double> vdMPCreation_ms;
    vector<double> vdLBA_ms;
    vector<double> vdKFCulling_ms;
    vector<double> vdLMTotal_ms;


    vector<double> vdLBASync_ms;
    vector<double> vdKFCullingSync_ms;
    vector<int> vnLBA_edges;
    vector<int> vnLBA_KFopt;
    vector<int> vnLBA_KFfixed;
    vector<int> vnLBA_MPs;
    int nLBA_exec;
    int nLBA_abort;
#endif
protected:

    bool CheckNewKeyFrames();
    void ProcessNewKeyFrame();
    void CreateNewMapPoints();

    void MapPointCulling();
    void SearchInNeighbors();
    void KeyFrameCulling();
    void FreezeFarKeyFrames();
    void ThawWhereSeen();
    void ThawAbout(KeyFrame* pKF);

    System *mpSystem;

    bool mbMonocular;
    bool mbInertial;

    void ResetIfRequested();
    bool mbResetRequested;
    bool mbResetRequestedActiveMap;
    Map* mpMapToReset;
    std::mutex mMutexReset;

    bool CheckFinish();
    void SetFinish();
    bool mbFinishRequested;
    bool mbFinished;
    std::mutex mMutexFinish;

    Atlas* mpAtlas;

    LoopClosing* mpLoopCloser;
    Tracking* mpTracker;

    std::list<KeyFrame*> mlNewKeyFrames;

    float mFreezeBeyondM = 0.0f;
    std::ofstream mStow;
    // ProcessNewKeyFrame also runs on the loop closer's thread (EmptyQueue), so it only hands the
    // keyframe over here; the lists below are the mapper thread's own.
    std::mutex mMutexProcessed;
    std::vector<KeyFrame*> mvpProcessed;
    std::list<KeyFrame*> mlpUnfrozen;
    std::list<KeyFrame*>::iterator mitFreeze = mlpUnfrozen.end();
    std::atomic<long unsigned int> mnFrozen{0};

    struct Place {
        KeyFrame* pKF;
        std::vector<std::pair<unsigned int, float> > words;
        bool frozen;
        float travelled;
    };
    // A match is a place the vehicle can be at: no farther from the newest keyframe than
    // kPlaceWithinM and kPlaceDrift of the distance driven since. Forest looks like forest, and
    // most places that match by their words alone are somewhere else.
    static constexpr float kPlaceWithinM = 10.0f;
    static constexpr float kPlaceDrift = 0.05f;
    float mTravelledM = 0.0f;
    Eigen::Vector3f mLastKeyFrameAt = Eigen::Vector3f::Zero();
    bool mbHasLastKeyFrameAt = false;
    static constexpr float kPlaceEveryM = 2.0f;
    static constexpr int kPlaceHits = 3;
    ORBVocabulary* mpPlaceVocabulary = NULL;
    std::ifstream mStowRead;
    std::vector<Place> mvPlaces;
    std::vector<std::vector<unsigned int> > mvPlacesOfWord;
    std::map<long unsigned int, KeyFrame*> mFrozen;
    Eigen::Vector3f mLastPlaceAt = Eigen::Vector3f::Constant(1e9f);
    int mnLastPlaceHit = -1;
    int mnPlaceHitsRunning = 0;
    long unsigned int mnLastThawAtKF = 0;
    std::atomic<long unsigned int> mnThawed{0}, mnPlaces{0}, mnPlaceHits{0};

    KeyFrame* mpCurrentKeyFrame;

    std::list<MapPoint*> mlpRecentAddedMapPoints;

    std::mutex mMutexNewKFs;

    bool mbAbortBA;

    bool mbStopped;
    bool mbStopRequested;
    bool mbNotStop;
    std::mutex mMutexStop;

    bool mbAcceptKeyFrames;
    std::mutex mMutexAccept;

    void InitializeIMU(float priorG = 1e2, float priorA = 1e6, bool bFirst = false);
    void ScaleRefinement();

    bool bInitializing;

    Eigen::MatrixXd infoInertial;
    int mNumLM;
    int mNumKFCulling;

    float mTinit;

    Map* mpTurnMap = nullptr;
    Eigen::Matrix3f mTurnFrom = Eigen::Matrix3f::Identity();

    int countRefinement;

    //DEBUG
    ofstream f_lm;

    };

} //namespace ORB_SLAM

#endif // LOCALMAPPING_H
