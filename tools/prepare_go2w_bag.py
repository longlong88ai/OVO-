"""Convert three Go2W ROS2 bag exports to a Replica-style RGB-D sequence.

A calibrated camera-to-base transform is preferred. Provisional transforms are
explicitly selected and recorded for software-only validation.
"""
import bisect
import argparse
import json
import sqlite3
import struct
from pathlib import Path

import cv2
import numpy as np
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

PROJECT = Path(__file__).resolve().parents[1]
FORWARD_OPTICAL = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)


def open_bag(root, stem, suffix):
    directory = root / (stem + suffix)
    db = next(directory.glob('*.db3'))
    connection = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    topics = dict(connection.execute('SELECT name,id FROM topics'))
    return connection, topics


def indexed_messages(connection, topic_id):
    # Fetch only the CDR header, leaving image payloads on the USB drive until selected.
    rows = connection.execute(
        'SELECT id,substr(data,1,12) FROM messages WHERE topic_id=? ORDER BY timestamp',
        (topic_id,),
    )
    result = []
    for mid, header in rows:
        sec, nsec = struct.unpack_from('<iI', header, 4)
        result.append((sec * 1_000_000_000 + nsec, mid))
    return sorted(result)


def nearest(items, timestamp):
    stamps = [v[0] for v in items]
    i = bisect.bisect_left(stamps, timestamp)
    return min((items[j] for j in (i - 1, i) if 0 <= j < len(items)),
               key=lambda x: abs(x[0] - timestamp))


def message(connection, message_id, cls):
    blob = connection.execute('SELECT data FROM messages WHERE id=?', (message_id,)).fetchone()[0]
    return deserialize_message(blob, cls)


def pose_matrix(odom):
    p = odom.pose.pose.position
    q = odom.pose.pose.orientation
    x, y, z, w = q.x, q.y, q.z, q.w
    norm = np.linalg.norm([x, y, z, w])
    x, y, z, w = np.array([x, y, z, w]) / norm
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]
    matrix[:3, 3] = [p.x, p.y, p.z]
    return matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bag-root', required=True, type=Path)
    parser.add_argument('--stem', required=True, help='Base bag directory name; _cam and _depth companions required')
    parser.add_argument('--scene', default='go2w_bag_smoke20')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--depth-scale', required=True, type=float, help='Raw depth units per meter')
    parser.add_argument('--max-depth-m', type=float, help='Optionally discard depth beyond this range')
    transform = parser.add_mutually_exclusive_group(required=True)
    transform.add_argument('--camera-to-base', type=Path, help='Calibrated 4x4 text matrix')
    transform.add_argument('--assume-forward-optical', action='store_true', help='Provisional standard axis conversion, zero translation')
    transform.add_argument('--assume-identity', action='store_true', help='Provisional identity; software test only')
    parser.add_argument('--offset-seconds', type=float, default=5.0)
    parser.add_argument('--frames', type=int, default=20,
                        help='Number of synchronized frames; 0 selects the full shared recording')
    args = parser.parse_args()
    if args.depth_scale <= 0 or (args.max_depth_m is not None and args.max_depth_m <= 0):
        parser.error('Depth scale and maximum depth must be positive')
    if args.camera_to_base is not None:
        extrinsic = np.loadtxt(args.camera_to_base).reshape(4, 4)
        provenance = 'user-supplied camera-to-base calibration; RGB-D/time alignment must be independently checked'
    elif args.assume_forward_optical:
        extrinsic = FORWARD_OPTICAL
        provenance = 'provisional forward optical axes; zero translation'
    else:
        extrinsic = np.eye(4, dtype=np.float32)
        provenance = 'provisional identity transform'
    if not np.isfinite(extrinsic).all() or not np.allclose(extrinsic[3], [0, 0, 0, 1]) or not np.allclose(extrinsic[:3,:3].T @ extrinsic[:3,:3], np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(extrinsic[:3,:3]),1,atol=1e-4):
        raise ValueError('Invalid rigid camera-to-base matrix')
    out = args.output or PROJECT / 'external/OVO/data/input/Datasets/Replica' / args.scene
    cam_db, cam_topics = open_bag(args.bag_root, args.stem, '_cam')
    depth_db, depth_topics = open_bag(args.bag_root, args.stem, '_depth')
    odom_db, odom_topics = open_bag(args.bag_root, args.stem, '')
    rgb = indexed_messages(cam_db, cam_topics['/camera/color/image_raw'])
    depth = indexed_messages(depth_db, depth_topics['/camera/depth/image_raw'])
    odom = indexed_messages(odom_db, odom_topics['/go2w/odom'])
    start = max(rgb[0][0], depth[0][0], odom[0][0]) + int(args.offset_seconds * 1_000_000_000)
    candidates = [(t, mid) for t, mid in rgb if t >= start]
    selected = []
    for t, mid in candidates:
        dt, did = nearest(depth, t)
        ot, oid = nearest(odom, t)
        if abs(dt-t) <= 30_000_000 and abs(ot-t) <= 50_000_000:
            selected.append((t, mid, dt, did, ot, oid))
        if args.frames and len(selected) == args.frames:
            break
    if not selected or (args.frames and len(selected) != args.frames):
        raise RuntimeError(f'Only {len(selected)} synchronized frames found')
    result = out / 'results'
    result.mkdir(parents=True, exist_ok=False)
    poses, frames = [], []
    for i, (t, mid, dt, did, ot, oid) in enumerate(selected):
        color = message(cam_db, mid, Image)
        dep = message(depth_db, did, Image)
        state = message(odom_db, oid, Odometry)
        assert color.encoding == 'rgb8' and dep.encoding == '16UC1'
        assert (color.width, color.height) == (dep.width, dep.height)
        rgb_array = np.ndarray((color.height, color.width, 3), dtype=np.uint8,
                               buffer=color.data, strides=(color.step, 3, 1))
        depth_array = np.ndarray((dep.height, dep.width), dtype='<u2',
                                 buffer=dep.data, strides=(dep.step, 2))
        cv2.imwrite(str(result / f'frame{i:06d}.jpg'), cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        if args.max_depth_m is not None:
            depth_array = depth_array.copy()
            depth_array[depth_array > args.max_depth_m * args.depth_scale] = 0
        cv2.imwrite(str(result / f'depth{i:06d}.png'), depth_array)
        poses.append(pose_matrix(state) @ extrinsic)
        frames.append({'index': i, 'rgb_ns': t, 'depth_ns': dt, 'odom_ns': ot,
                       'rgb_depth_gap_ms': (dt-t)/1e6, 'rgb_odom_gap_ms': (ot-t)/1e6})
    (out / 'traj.txt').write_text(''.join(' '.join(map(str, pose.reshape(-1)))+'\n' for pose in poses))
    (out / 'assumptions.json').write_text(json.dumps({
        'purpose': 'OVO pipeline smoke test only',
        'offset_seconds_from_shared_start': args.offset_seconds,
        'depth_scale_assumed': args.depth_scale,
        'max_depth_m': args.max_depth_m,
        'rgb_depth_alignment_assumed': True,
        'camera_to_base_provenance': provenance,
        'camera_to_base_matrix': extrinsic.tolist(),
        'odom_topic': '/go2w/odom', 'frames': frames,
    }, indent=2))
    print('Extracted', len(frames), 'frames to', out)
    print('RGB-depth gap max ms', max(abs(f['rgb_depth_gap_ms']) for f in frames))
    print('RGB-odom gap max ms', max(abs(f['rgb_odom_gap_ms']) for f in frames))


if __name__ == '__main__':
    main()
