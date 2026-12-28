"""Measure identity stability independently of segmentation quality on the 110 fixtures."""
import argparse
import collections
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import cv2
import numpy as np


def instrument(source):
    # Only the disposable build copy is changed. Record local -> persistent
    # labels by zone order and invert the actual CLI rotation and crop.
    code = source.read_text()
    before = '    if (snapshot)\n        tracking::relabel('
    after = '    ZoneGraph graph;'
    assert code.count(before) == code.count(after) == 1
    code = code.replace(before, '''
    std::vector<int> local;
    for (const auto &z : zones) local.push_back(z.label);
''' + before)
    source.write_text(code.replace(after, r'''
    std::ofstream ids("ids.txt");
    for (size_t i=0; i<zones.size(); ++i)
        ids << zones[i].label << " " << local[i] << "\n";
    ids.close();
    cv::Mat1w full = cv::Mat1w::zeros(aligned.size());
    cv::Mat1w roi = full(cv::Rect(cropInfo.left,cropInfo.top,rank.cols,rank.rows));
    for (const auto &z : zones) {
        CV_Assert(z.label > 0 && z.label < 65536);
        z.paint(roi, static_cast<uint16_t>(z.label));
    }
    cv::Mat restored;
    auto matrix = cv::getRotationMatrix2D(cv::Point2f(raw.cols/2.f,raw.rows/2.f),alignmentAngle,1.);
    cv::warpAffine(full, restored, matrix, raw.size(), cv::INTER_NEAREST|cv::WARP_INVERSE_MAP);
    CV_Assert(cv::imwrite("zones.png",restored));
''' + after))


def matches(a, b):
    # IoU > 0.5 gives at most one match in either direction for disjoint masks.
    stride = int(b.max()) + 1
    size = (int(a.max()) + 1) * stride
    cross = np.bincount((a.astype(np.int64)*stride+b).ravel(), minlength=size).reshape(-1, stride)
    union = cross.sum(1)[:, None] + cross.sum(0) - cross
    return {int(i): int(j) for i, j in zip(*np.where(2*cross > union)) if i and j}


def obstacles(raw, resolution):
    result = raw.copy()
    free = (raw >= 250).astype('uint8')
    dist = cv2.distanceTransform(np.pad(free, 1), cv2.DIST_L2, 5)[1:-1, 1:-1].copy()
    r = max(1, round(0.30/resolution))
    for _ in range(3):
        _, clearance, _, (x, y) = cv2.minMaxLoc(dist)
        if clearance < r*2: break
        cv2.rectangle(result, (x-r,y-r), (x+r,y+r), 0, -1)
        cv2.circle(dist, (x,y), max(6*r,round(clearance)), 0, -1)
    if np.array_equal(raw, result):
        raise ValueError("no place for obstacle")
    return result


def evaluate(case, cli):
    raw = cv2.imread(str(case/'input.pgm'), 0)
    truth = cv2.imread(str(case/'truth.png'), -1)
    res = json.loads((case/'meta.json').read_text())['resolution']
    name = case.parent.name + '/' + case.name
    row = dict(case=name, seconds={})
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work/'cfg.yaml').write_text('tracking: {enabled: true, map_id: test, path: zones.json}\n')
        for frame in ['base','pad','obstacle','return']:
            try:
                pad = 24 if frame == 'pad' else 0
                img = obstacles(raw,res) if frame == 'obstacle' else np.pad(raw, pad)
                assert cv2.imwrite(str(work/'map.pgm'), img)
                (work/'map.yaml').write_text(
                    f'resolution: {res}\norigin: [{-pad*res}, {-pad*res}, 0]\n')
                start = time.monotonic()
                proc = subprocess.run([str(cli),'map.pgm','cfg.yaml'],cwd=work,timeout=360,
                                      stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
                row["seconds"][frame] = round(time.monotonic() - start, 3)
                if proc.returncode:
                    raise RuntimeError((proc.returncode,proc.stderr.decode(errors='replace')[-240:]))
                mask = cv2.imread(str(work/'zones.png'), -1)
                if pad: mask = mask[pad:-pad,pad:-pad]
                local = dict(zip(*[iter(list(map(int,(work/'ids.txt').read_text().split())))]*2))
                data = json.loads((work/'zones.json').read_text())
                types = {z['id']:z['type'] for z in data['zones'] if z['state']=='active'}
                assert set(types) == set(local) and mask.shape == raw.shape
                rooms = matches(truth,mask)
                if frame == 'base':
                    base, labels, original, initial = mask, local, rooms, types
                    row[frame] = dict(zones=len(labels), rooms=len(original),
                                      references=int(np.count_nonzero(np.unique(truth))))
                    continue
                pairs = matches(base,mask)
                common = original.keys() & rooms.keys()
                row[frame] = dict(zones=len(local), base=len(labels), comparable=len(pairs),
                    stable=sum(i==j for i,j in pairs.items()),
                    local=sum(labels[i]==local[j] for i,j in pairs.items()),
                    type_same=sum(initial[i]==types[j] for i,j in pairs.items()),
                    rooms=len(common), room_stable=sum(original[i]==rooms[i] for i in common),
                    room_local=sum(labels[original[i]]==local[rooms[i]] for i in common),
                    changed_count=int(len(local)!=len(labels)),
                    perfect=int(len(labels)==len(local)==len(pairs) and all(i==j for i,j in pairs.items())))
            except Exception as exc:
                row['error'] = frame + ': ' + repr(exc)
                break
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instrument', type=Path)
    parser.add_argument('--cli', type=Path)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--parts', type=int, default=1)
    args = parser.parse_args()
    if args.instrument:
        instrument(args.instrument)
        return
    cv2.setNumThreads(1)
    os.environ.update(MAPANNOTATOR_HEADLESS='1', OPENCV_FOR_THREADS_NUM='1',
                      MAPANNOTATOR_RULES_PATH=str(Path('config/rules.yaml').resolve()))
    # The highest labels need not intersect. Keep the trailing zero bins.
    a = np.array([[0, 2, 0]], np.uint16)
    assert matches(a, a[:, ::-1]) == {2: 2}
    assert matches(a, np.array([[3, 0, 0]], np.uint16)) == {}
    cases = sorted(p.parent for p in Path('dataset').glob('*/*/input.pgm'))
    assert collections.Counter(p.parent.name for p in cases) == {'ipa':78,'synthetic':32}
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        rows = pool.map(lambda case: evaluate(case,args.cli.resolve()), cases[args.shard::args.parts])
        failures = []
        with open('metrics.jsonl','w') as out:
            for row in rows:
                if 'error' in row or not row['return']['perfect']:
                    failures.append(row['case'])
                line = json.dumps(row, separators=(',',':'))
                print('MEASURE',line,flush=True)
                print(line,file=out,flush=True)


        if failures:
            raise SystemExit(f"Incomplete sequences or changed identities on return: {failures}")


if __name__ == '__main__':
    main()
