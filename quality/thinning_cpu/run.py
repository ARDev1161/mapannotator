import concurrent.futures,hashlib,json,os,pathlib,re,subprocess,tempfile,time
p=pathlib.Path(__file__).resolve().parent
root=p.parent.parent
dataset=pathlib.Path(os.environ['MAP_THIN_DATASET']).resolve()
binary=pathlib.Path(os.environ['MAP_THIN_BINARY']).resolve()
outputs=pathlib.Path(os.environ.get('MAP_THIN_OUTPUTS','.')).resolve()
expected=None
names=[('ipa',n) for n in ('lab_d_scan_furnitures','office_g_furnitures','lab_f_scan_furnitures','Freiburg79_scan','NLB','office_e')] + [('synthetic',n) for n in ('apartment_rot17','office_corridor_rot-32')]
def run(case,flag):
    f=dataset/case[0]/case[1]/'input.pgm'
    with tempfile.TemporaryDirectory(prefix='mts-') as td:
        env=os.environ|dict(MAP_THIN_BACKEND=flag,QT_QPA_PLATFORM='offscreen',MAPANNOTATOR_HEADLESS='1',MAP_AREA_GEOMETRY_R0='1',
                              MAPANNOTATOR_RULES_PATH=str(root/'config/rules.yaml'))
        t=time.monotonic()
        result=subprocess.run(['bash','-c','TIMEFORMAT="CPU %U %S"; time "$@"','_',str(binary),str(f),str(f.with_suffix('.yaml'))],cwd=td,env=env,text=True,capture_output=True,timeout=240)
        assert result.returncode==0,(case,result.stderr[-3000:])
        hashes={n:hashlib.sha256((pathlib.Path(td)/n).read_bytes()).hexdigest() for n in ('prediction.png','preprocessed.png','quality_graph.tsv')}
        timings=[list(map(int,m)) for m in re.findall(r'^THIN (\d+) (\d+) (\d+) (\d+)$',result.stderr,re.M)]
        cpu=re.search(r'^CPU (\S+) (\S+)$',result.stderr,re.M)
        return dict(hashes=hashes,stage=timings,wall_s=time.monotonic()-t,cpu_s=sum(map(float,cpu.groups())))
def compare(case):
    base=run(case,'stock')
    opt=run(case,'compare')
    assert base['hashes']==opt['hashes'],case
    assert base['stage']==[] and (opt["stage"] or case[1] != "lab_d_scan_furnitures"),(case,'NO_REAL_WALLMASK_COMPARISON')
    if expected is not None:
        ref=expected['/'.join(case)]
        f=dataset/case[0]/case[1]/'input.pgm'
        assert all(hashlib.sha256(x.read_bytes()).hexdigest()==ref[k] for x,k in
                   ((f,'input'),(f.with_suffix('.yaml'),'yaml'))), (case,'unexpected fixture')
        assert base['hashes']==ref['outputs'],(case,'not exact archived output')
        assert [t[:2] for t in opt['stage']]==ref['wall_masks'],(case,'unexpected wall stage')
    print(json.dumps(dict(case=case,base=base,opt=opt)),flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--all',action='store_true')
    ap.add_argument('--verify',action='store_true',help='Require exact archived PNG/TSV bytes on the pinned build')
    ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args()
    if args.verify:
        expected=json.loads((p/'outputs.json').read_text())
    if args.all:
        names=[(g,d.name) for g in ('ipa','synthetic') for d in sorted((dataset/g).iterdir())
               if (d/'input.pgm').is_file()]
        assert len(names)==110,(dataset,len(names))
    elif args.smoke:
        names=names[:1]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(compare,names))
