from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,hashlib,json,os,re,subprocess,time
import cv2
from evaluate import score
from denoise_area_ab import array_digest
from run_room_area_support_ab import load_baseline

ROOT = Path(__file__).resolve().parent.parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def run(x):
    g,n=x
    case=dataset/g/n
    out=output/g/f'{n}.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    prior=archive[g][n]
    for k,f in [('input_sha256','input.pgm'),('truth_sha256','truth.png'),('baseline_yaml_sha256','input.yaml')]:
        assert prior[k]==digest(case/f),(case,k)
    meta=json.loads((case/'meta.json').read_text())
    assert meta['resolution']==prior['resolution_m']
    r3=json.loads((reference/g/f'{n}.json').read_text())['candidate']
    env=dict(os.environ)
    for k in ['MAP_AREA_OVERRIDE_RANK','MAP_ROOM_LOCAL_GAP','MAP_AREA_GEOMETRY_R0']:
        env.pop(k,None)
    env.update(MAP_AREA_GEOMETRY_R0='1',MAPANNOTATOR_HEADLESS='1',QT_QPA_PLATFORM='offscreen',
          MAPANNOTATOR_RULES_PATH=str(ROOT/'config/rules.yaml'),
          MAP_ROOM_LOCAL_GAP_RESOLUTION=str(prior['resolution_m']))
    keys=('label_sha256','rank_sha256','overlap_pixels')
    start=time.monotonic()
    def exe(tmp,flag):
        p=subprocess.run([str(binary),str(case/'input.pgm'),str(case/'input.yaml')],
                        cwd=tmp,env=env|({'MAP_ROOM_LOCAL_GAP':'1'} if flag else {}),
                        check=True,capture_output=True,text=True,timeout=295)
        rank,lab=(cv2.imread(str(Path(tmp)/f),-1) for f in ('preprocessed.png','prediction.png'))
        assert rank is not None and lab is not None
        overlap=(Path(tmp)/'quality_graph.tsv').read_text().splitlines()[0].split('\t')
        assert overlap[0]=='overlap'
        sig=dict(zip(keys,(array_digest(lab),array_digest(rank),int(overlap[1]))))
        return sig,lab,re.findall(r'^LOCALGAP (.*)$',p.stderr,re.M)
    with TemporaryDirectory(dir='/tmp',prefix='local-gap-') as d:
        base,_,nothing=exe(d,False)
        assert base=={k:r3[k] for k in keys} and not nothing,(n,base)
        candidate,lab,local=exe(d,True)
        assert candidate['rank_sha256']==base['rank_sha256']
        rep,_,local2=exe(d,True)
        assert candidate==rep and local==local2,(n,candidate,rep)
        unchanged=base==candidate
        if unchanged:
            m=dict(r3)
        else:
            truth=cv2.imread(str(case/'truth.png'),-1)
            raw=cv2.imread(str(case/'input.pgm'),0)
            m,_=score(raw,truth,lab,g=='ipa',max(1,round(.1/prior['resolution_m'])))
            m.update(candidate)
        row=dict(group=g,case=n,candidate=m,r3=r3,unchanged=unchanged,proposals=local,
                 exact_repeat=True,wall_s=round(time.monotonic()-start,3))
        tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(row,sort_keys=True,allow_nan=False)+'\n');tmp.rename(out)
        print(n,len(local),round(r3['miou'],5),round(m['miou'],5),m['overlap_pixels'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description="Run a benchmark-only local wall-gap observer.")
    for name in ('binary','dataset','baseline','reference','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--case',action='append',default=[])
    a=p.parse_args()
    binary,dataset,reference,output=(value.resolve() for value in (a.binary,a.dataset,a.reference,a.output))
    archive=load_baseline(a.baseline.resolve())
    cases=[(g,n) for g,m in archive.items() for n in m if not a.case or n in a.case]
    if a.workers<1 or not cases or (a.case and {n for _,n in cases}!=set(a.case)):
        p.error("unknown case or invalid worker count")
    if any((output/g/f'{n}.json').exists() for g,n in cases):
        p.error("use a fresh output folder")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=a.workers) as e:
        list(e.map(run,cases))
