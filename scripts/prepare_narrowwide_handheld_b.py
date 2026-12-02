#!/usr/bin/env python3
"""Prepare a NarrowWide Handheld B ROS 1 bag for FAST-LIVO2.
- decode /camera/image_color/compressed (1280x1024 JPEG), resize by 0.5 to 640x512 (the dataset calibration
  gives scale 0.5), publish as sensor_msgs/Image bgr8 on /camera/image_color
- copy /livox/lidar (livox_ros_driver/CustomMsg) and /livox/imu unchanged
usage: scripts/prepare_narrowwide_handheld_b.py <in.bag> <out.bag> [keep every n-th image]"""
import sys, numpy as np, rosbag, cv2
from sensor_msgs.msg import Image
src, dst = sys.argv[1], sys.argv[2]; n = 0; k = 0
EVERY = int(sys.argv[3]) if len(sys.argv) > 3 else 1   # keep every EVERY-th image (2: 30 Hz -> 15 Hz)
with rosbag.Bag(src) as bi, rosbag.Bag(dst, 'w') as bo:
    for topic, m, t in bi.read_messages():
        if topic == '/camera/image_color/compressed':
            k += 1
            if (k - 1) % EVERY: continue
            im = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
            im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
            o = Image(); o.header = m.header; o.height, o.width = im.shape[:2]
            o.encoding = 'bgr8'; o.is_bigendian = 0; o.step = im.shape[1] * 3; o.data = im.tobytes()
            bo.write('/camera/image_color', o, t); n += 1
        elif topic != '/camera/camera_info':
            bo.write(topic, m, t)
print('images', n)
