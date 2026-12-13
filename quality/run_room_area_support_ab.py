from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, hashlib, json, os, re, subprocess, time
import cv2
from evaluate import score
from denoise_area_ab import array_digest

ROOT = Path(__file__).resolve().parent.parent

def load_baseline(directory):
    archive = {}
    for group, shards, count in [('ipa', 4, 78), ('synthetic', 1, 32)]:
        rows = {}
        for i in range(shards):
            folder = directory / f'area-ab-{group}-{i}'
            assert (folder/'commit.txt').read_text().strip()=='bcb4715224bf919aff9aeb2bd2fc5740509876db'
            manifest=dict(l.split() for l in (folder/'SHA256SUMS').read_text().splitlines())
            assert len(manifest) == 2 and set(manifest.values())=={'area.json','commit.txt'}
            assert all(digest(folder/file)==sha for sha,file in manifest.items())
            block = json.loads((folder/'area.json').read_text())
            assert not rows.keys() & block.keys()
            rows.update(block)
        assert len(rows)==count
        archive[group]=rows
    return archive

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(case, prior, binary, output):
    group, name = case.parent.name, case.name
    names = {'input_sha256':'input.pgm','truth_sha256':'truth.png','baseline_yaml_sha256':'input.yaml'}
    assert all(digest(case/b)==prior[a] for a,b in names.items()),case
    meta = json.loads((case/'meta.json').read_text())
    assert meta['resolution']==prior['resolution_m']
    env={**os.environ,'MAPANNOTATOR_HEADLESS':'1','QT_QPA_PLATFORM':'offscreen',
         'MAPANNOTATOR_RULES_PATH':str(ROOT/'config/rules.yaml')}
    env.pop('MAP_AREA_GEOMETRY_R0',None)
    env.pop('MAP_AREA_OVERRIDE_RANK',None)
    def launch(folder, enabled):
        folder.mkdir()
        p=subprocess.run([str(binary),str(case/'input.pgm'),str(case/'input.yaml')],
                         cwd=folder,env=env|({'MAP_AREA_GEOMETRY_R0':'1'} if enabled else {}),
                         capture_output=True,text=True,timeout=240,check=True)
        rank=cv2.imread(str(folder/'preprocessed.png'),-1)
        labels=cv2.imread(str(folder/'prediction.png'),-1)
        assert rank is not None and labels is not None,case
        overlap=(folder/'quality_graph.tsv').read_text().splitlines()[0].split('\t')
        assert overlap[0]=='overlap'
        lines=re.findall(r'MAP_AREA_R0 (\d+) (\d+)',p.stderr)
        assert len(lines)==int(enabled),(case,p.stderr)
        signature=dict(label_sha256=array_digest(labels),rank_sha256=array_digest(rank),
                       overlap_pixels=int(overlap[1]))
        return signature,lines,rank,labels
    t=time.monotonic()
    with TemporaryDirectory(dir='/tmp',prefix='geom-r0-') as d:
        d=Path(d)
        old,_,rank0,_=launch(d/'default',False)
        assert all(prior['default'][k]==v for k,v in old.items()),(case,old)
        sig,lines,rank1,labels=launch(d/'r0',True)
        rep,lines2,_,_=launch(d/'repeat',True)
        assert sig==rep and lines==lines2,(case,sig,rep)
        assert rank0.shape==rank1.shape
        unchanged=sig==old
        if unchanged:
            metrics=dict(prior['default'])
        else:
            raw=cv2.imread(str(case/'input.pgm'),0)
            truth=cv2.imread(str(case/'truth.png'),-1)
            metrics,_=score(raw,truth,labels,meta.get('source','').startswith('http'),
                            max(1,round(.1/meta['resolution'])))
            metrics.update(sig,exact_label_and_rank_repeat=True)
        keep_components,keep_pixels=map(int,lines[0])
        row=dict(group=group,case=name,default=prior['default'],candidate=metrics,
                 components=keep_components,pixels=keep_pixels,unchanged=unchanged,
                 rank_closed=int(((rank0!=0)&(rank1==0)).sum()),
                 rank_opened=int(((rank0==0)&(rank1!=0)).sum()))
        output.parent.mkdir(parents=True,exist_ok=True)
        temp=output.with_suffix('.tmp')
        temp.write_text(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
        temp.rename(output)
        print(group,name,keep_components,keep_pixels,round(prior['default']['miou'],4),
              round(metrics['miou'],4),round(time.monotonic()-t,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description="Compare an opt-in detector with the sealed area-first baseline.")
    p.add_argument('binary',type=Path)
    p.add_argument('dataset',type=Path)
    p.add_argument('baseline_dir',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--case',action='append',default=[])
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    if a.workers<1:
        p.error("expected a positive worker count")
    cv2.setNumThreads(1)
    archive=load_baseline(a.baseline_dir)
    cases=[(a.dataset.resolve()/g/name,prior,a.binary.resolve(),a.out/g/f'{name}.json')
           for g,m in archive.items() for name,prior in sorted(m.items())
           if not a.case or name in a.case]
    if not cases or (a.case and {c[0].name for c in cases}!=set(a.case)):
        p.error("unknown case name")
    if any(c[3].exists() for c in cases):
        p.error("use a fresh output folder to avoid mixing candidates")
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(lambda x: run(*x),cases))
