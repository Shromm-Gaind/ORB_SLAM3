#!/bin/sh
# limit_jobs.sh <slots> <command...>
#
# Runs the command once one of <slots> locks is free, so at most that many
# run at once however many jobs the build tool starts. ORB-SLAM3's sources
# take gigabytes each to compile; one compile per core (colcon's default)
# runs a 32 GB machine out of memory. Used as the compiler launcher by the
# top-level CMakeLists.txt (ORB_SLAM3_COMPILE_JOBS).
slots=$1
shift
dir="${TMPDIR:-/tmp}/orbslam3-compile-slots-$(id -u)"
mkdir -p "$dir" 2>/dev/null
if ! command -v flock >/dev/null 2>&1 || [ ! -d "$dir" ]; then
    exec "$@"
fi
while :; do
    i=0
    while [ "$i" -lt "$slots" ]; do
        exec 9>"$dir/$i"
        if flock -n 9; then
            "$@"
            exit $?
        fi
        i=$((i + 1))
    done
    sleep 0.2
done
