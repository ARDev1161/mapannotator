"""Exercise the actual ROS subscriptions with and without diagnostics.
The large connected fixture enters the packed rank path; the small
disconnected one exercises the observed-wall versus unknown-rim path.
"""
import array
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import rclpy
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import Image
from std_msgs.msg import String
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy


def fixture(large, unknown_rim=False):
    w, h = (1152, 1024) if large else (128, 96)
    msg = OccupancyGrid()
    msg.header.frame_id = 'map'
    msg.info.width, msg.info.height = w, h
    msg.info.resolution = 0.05
    msg.info.origin.orientation.w = 1.0
    cells = array.array('b', [100]) * (w*h)
    def fill(x, y, width, height, value):
        row = array.array('b', [value]) * width
        for j in range(y, y+height):
            cells[j*w+x:j*w+x+width] = row
    if large:
        fill(12, 12, w-24, h-24, 0)
        fill(w//2, 12, 4, h-24, 100)
        fill(w//2, h//2-12, 4, 24, 0)
        fill(0, 0, 8, h, -1)
    else:
        fill(12, 12, 38, 37, 0)
        fill(75, 14, 35, 35, 0)
        if unknown_rim:
            fill(75, 13, 3, 1, -1)
    msg.data = cells
    return msg


def run(node, binary, msg, mode, tag, tracking=False, min_width=0.0):
    prefix = '/memtest_' + tag
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
    incoming = node.create_publisher(OccupancyGrid, prefix+'/map', latched)
    values = {}
    subs = [
        node.create_subscription(String, prefix+'/pddl', lambda x: values.update(pddl=x.data), latched),
        node.create_subscription(String, prefix+'/zones', lambda x: values.update(zones=x.data), latched),
        node.create_subscription(Image, prefix+'/image', lambda x: values.update(image=x), 1),
    ]
    env = dict(os.environ, MAPANNOTATOR_HEADLESS='1', OPENCV_FOR_THREADS_NUM='1')
    with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryFile() as log:
        args = [str(binary), '--ros-args', '-r', '__node:=annotator_'+tag,
                '-p', 'map_topic:='+prefix+'/map', '-p', 'pddl_topic:='+prefix+'/pddl',
                '-p', 'rc_agent_topic:='+prefix+'/zones',
                '-p', 'segmentation_topic:='+prefix+'/image',
                '-p', 'min_period_s:=0.0', '-p', 'diagnostics.overlay:='+str(mode).lower()]
        if min_width:
            args += ['-p', 'graph.min_passage_width_m:='+str(min_width)]
        if tracking:
            args += ['-p', 'tracking.enabled:=true', '-p', 'tracking.map_id:=parity',
                     '-p', 'tracking.path:=zones.json']
        proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+60
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError('ROS node exited before output')
                rclpy.spin_once(node, timeout_sec=.1)
                if incoming.get_subscription_count() and node.count_publishers(prefix+'/pddl') and (not mode or node.count_publishers(prefix+'/image')):
                    incoming.publish(msg)
                    break
            else:
                raise RuntimeError('ROS node discovery timed out')
            while time.monotonic()<deadline:
                rclpy.spin_once(node, timeout_sec=.1)
                if proc.poll() is not None:
                    raise RuntimeError('ROS node exited before output')
                if 'pddl' in values and 'zones' in values and (not mode or 'image' in values):
                    break
            assert 'pddl' in values and 'zones' in values, 'output timed out'
            assert json.loads(values['zones'])['zones'], 'no detected zones'
            if mode:
                assert values['image'].encoding=='rgb8' and values['image'].header.frame_id=='map'
            else:
                assert node.count_publishers(prefix+'/image')==0, 'unexpected diagnostic image publisher'
            image = values.get('image')
            image_bytes = None if image is None else (image.width, image.height, image.step, bytes(image.data))
            return values['pddl'], values['zones'], image_bytes
        except BaseException:
            log.seek(0)
            print(log.read().decode(errors='replace'), file=sys.stderr)
            raise
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            for sub in subs:
                node.destroy_subscription(sub)
            node.destroy_publisher(incoming)


def main():
    binary = Path(sys.argv[1]).resolve()
    baseline = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
    os.environ['MAPANNOTATOR_RULES_PATH'] = str(Path(__file__).resolve().parent.parent/'config/rules.yaml')
    rclpy.init()
    node = rclpy.create_node('mapannotator_memory_test')
    try:
        cases = [(fixture(False), False), (fixture(False, True), False), (fixture(True), False)]
        if baseline:
            # Exercise explicit nonzero metadata and the tracking-only path.
            moved = fixture(False)
            moved.info.origin.position.x = 1.25
            moved.info.origin.position.y = -3.5
            moved.info.origin.orientation.z = 0.2
            moved.info.origin.orientation.w = (1.0 - 0.2**2)**0.5
            cases.append((moved, True))
        for i, (msg, tracking) in enumerate(cases):
            on = run(node, binary, msg, True, f'case{i}_on', tracking)
            off = run(node, binary, msg, False, f'case{i}_off', tracking)
            assert on[:2] == off[:2], f'case {i}: PDDL or semantic JSON changed'
            zones = json.loads(on[1])['zones']
            ids = {z['id'] for z in zones}
            for z in zones:
                assert z['area_m2'] > 0 and z['perimeter_m'] > 0
                assert z['contours'] and any(not c['is_hole'] for c in z['contours'])
                for passage in z['passages']:
                    assert passage['to_id'] in ids and passage['to_id'] != z['id']
                    assert passage['width_m'] > 0 and len(passage['chain_code']) >= 2
            if i == 2:
                assert any(z['passages'] for z in zones), 'expected an observed opening in large fixture'
                # The middle wall has a 24-cell (1.20 m) opening. Test
                # the graph-only diameter parameter through the real ROS API.
                _, narrow_json, _ = run(node, binary, msg, False, 'width_gate', min_width=1.30)
                narrow_zones = json.loads(narrow_json)['zones']
                assert {z['id'] for z in narrow_zones} == ids
                assert not any(z['passages'] for z in narrow_zones), 'narrow portal was retained'


            if baseline:
                base_on = run(node, baseline, msg, True, f'case{i}_base_on', tracking)
                base_off = run(node, baseline, msg, False, f'case{i}_base_off', tracking)
                assert on == base_on and off == base_off, f'case {i}: refactor changed ROS output'
            print(f'case {i}: PDDL and semantic zones identical, overlay optional', flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
