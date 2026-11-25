echo "Configuring and building Thirdparty/DBoW2 ..."

cd Thirdparty/DBoW2
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j

cd ../../g2o

echo "Configuring and building Thirdparty/g2o ..."

mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j

cd ../../Sophus

echo "Configuring and building Thirdparty/Sophus ..."

mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF
make -j

cd ../../../

echo "Uncompress vocabulary ..."

cd Vocabulary
tar -xf ORBvoc.txt.tar.gz
cd ..

echo "Configuring and building ORB_SLAM3 ..."

mkdir build
cd build
# ORB_SLAM3_CMAKE_ARGS: extra options for this configure, e.g.
#   ORB_SLAM3_CMAKE_ARGS="-DORB_SLAM3_STEREO_SYCL=ON -DAdaptiveCpp_DIR=/opt/adaptivecpp/lib/cmake/AdaptiveCpp" ./build.sh
cmake .. -DCMAKE_BUILD_TYPE=Release ${ORB_SLAM3_CMAKE_ARGS}
make -j4
