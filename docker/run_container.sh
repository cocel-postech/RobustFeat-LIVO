#!/usr/bin/env bash
# Create (or reuse) the container and open a shell in it.
# Usage: docker/run_container.sh [catkin workspace] [dataset folder]
#   IMAGE / NAME can be overridden through the environment.
IMAGE=${IMAGE:-eunseon02/robustfeat-livo:1.0}
NAME=${NAME:-robustfeat_livo}
WS=${1:-$HOME/catkin_ws}
DATA=${2:-}

xhost +local:root > /dev/null 2>&1 || true

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  docker run -itd --name "$NAME" --gpus all --ipc host \
    -e DISPLAY -e QT_X11_NO_MITSHM=1 -e NVIDIA_DRIVER_CAPABILITIES=all \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$WS":/root/catkin_ws \
    ${DATA:+-v "$DATA":/data:ro} \
    "$IMAGE"
fi
docker start "$NAME" > /dev/null
if [ -t 0 ]; then docker exec -it "$NAME" bash; fi
