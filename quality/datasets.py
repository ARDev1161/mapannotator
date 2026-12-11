"""Create original-coordinate, editable ground-truth maps independently of MapAnnotator."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent

def save(root, name, raw, labels, meta):
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    for file, data in [("input.pgm", raw), ("truth.png", labels.astype(np.uint16))]:
        if not cv2.imwrite(str(out / file), data):
            raise IOError(file)
    (out / "input.yaml").write_text(f"resolution: {meta['resolution']}\norigin: [0, 0, 0]\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

def draw(spec):
    w,h = spec["size"]
    lab = np.zeros((h,w), np.uint16)
    for i,(x0,y0,x1,y1) in enumerate(spec["zones"],1):
        lab[y0:y1,x0:x1] = i
    for x0,y0,x1,y1,a,b in spec["doors"]:
        # Doorway is split in the middle of the wall thickness.
        ax0,ay0,ax1,ay1 = spec['zones'][a-1]
        bx0,by0,bx1,by1 = spec['zones'][b-1]
        if ax1 <= bx0 or bx1 <= ax0:
            mid = (x0+x1)//2
            lab[y0:y1,x0:mid] = a
            lab[y0:y1,mid:x1] = b
        else:
            mid = (y0+y1)//2
            lab[y0:mid,x0:x1] = a
            lab[mid:y1,x0:x1] = b
    for a,b in spec.get("join",[]):
        lab[lab == b] = a
    for x0,y0,x1,y1 in spec.get("obstacles",[]):
        lab[y0:y1,x0:x1] = 0
    raw = np.where(lab > 0,255,0).astype(np.uint8)
    return raw,lab

def synthetic(root):
    for spec in json.loads((HERE/"layouts.json").read_text()):
        raw,lab = draw(spec)
        meta = {"resolution":0.05,"source":"authored layout", "review":"draft",
                "types":{str(i):spec["types"][i-1] for i in np.unique(lab).tolist() if i}}
        save(root, "synthetic/"+spec["id"], raw,lab,meta)
        if spec["id"] not in {"office_corridor","apartment","furnished_office","l_shaped_room"}:
            continue
        for angle in [17,-32]:
            # Pad to avoid cutting corners; rotate both input and independent truth.
            r=np.pad(raw,100); l=np.pad(lab,100)
            affine=cv2.getRotationMatrix2D((r.shape[1]/2,r.shape[0]/2),angle,1)
            r=cv2.warpAffine(r,affine,r.shape[::-1],flags=cv2.INTER_NEAREST)
            l=cv2.warpAffine(l,affine,l.shape[::-1],flags=cv2.INTER_NEAREST)
            save(root,f"synthetic/{spec['id']}_rot{angle}",r,l,meta)
        for scale in [0.5,2.0]:
            r=cv2.resize(raw,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
            l=cv2.resize(lab,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
            save(root,f"synthetic/{spec['id']}_scale{scale}",r,l,{**meta,"resolution":0.05/scale})
        rng=np.random.default_rng(42)
        r=raw.copy()
        idx=rng.choice(np.flatnonzero(lab),size=max(1,int(np.count_nonzero(lab)*0.003)),replace=False)
        r.flat[idx]=0
        # Unknown is distinct from occupied; reference retains intended room geometry.
        unknown=(lab==0)&(ndimage.distance_transform_edt(lab==0)>12)
        r[unknown]=205
        save(root,f"synthetic/{spec['id']}_noise_unknown",r,lab,meta)

def ipa(root, source, revision):
    maps=source/"ipa_room_segmentation/common/files/test_maps"
    found=0
    quarantined=[]
    for gt in sorted(set(maps.rglob("*_gt.png")) | set(maps.rglob("*_gt_segmentation.png"))):
        stem=gt.stem.removesuffix("_segmentation").removesuffix("_gt")
        images=[gt.with_name(stem+suffix+'.png') for suffix in ('','_furnitures','_trashbins','_furnitures_trashbins','_trashbins_furnitures')]
        images=[im for im in images if im.is_file() and not im.stem.endswith('_gt')]
        if not images:
            print('No exact image pair:',gt)
            continue
        for image in images:
            specifics=[image.with_name(image.stem+suffix) for suffix in ("_gt.png","_gt_segmentation.png")]
            if any(x.exists() and x!=gt for x in specifics): continue
            raw=cv2.imread(str(image),0); mask=cv2.imread(str(gt),0)
            if raw is None or mask is None:
                raise ValueError(f"Invalid pair (unreadable): {image} {gt}")
            if raw.shape != mask.shape:
                # A reference named for this exact raster is a broken input, not a
                # skippable variant. Never resize a borrowed reference.
                if image.stem == stem:
                    raise ValueError(f"Invalid pair (shape mismatch): {image} {gt}")
                entry = {
                    "reason": "borrowed_reference_shape_mismatch",
                    "image": image.relative_to(source).as_posix(),
                    "reference": gt.relative_to(source).as_posix(),
                    "image_size_px": list(raw.shape[::-1]),
                    "reference_size_px": list(mask.shape[::-1]),
                }
                quarantined.append(entry)
                print(f"Quarantined IPA variant: {entry['image']} "
                      f"{entry['image_size_px']} vs {entry['reference_size_px']}")
                continue
            # Published reference consists of black separator lines in white free space.
            # Keep separator pixels unlabeled; do not invent a semantic room type.
            lab,n=ndimage.label(mask>=250, structure=ndimage.generate_binary_structure(2,1))
            if n<1 or n>=65535: raise ValueError(f"Invalid truth component count: {gt}: {n}")
            lab[raw<250]=0
            save(root,"ipa/"+str(image.relative_to(maps).with_suffix("")).replace("/","__"),
                 raw,lab,{"resolution":0.05,"resolution_note":"assumed; verify per map",
                 "source":"https://github.com/ipa320/ipa_coverage_planning",
                 "revision":revision,"reference":str(gt.relative_to(source)),
                 "review":"external reference; separator pixels excluded"})
            found+=1
    root.mkdir(parents=True, exist_ok=True)
    (root / "ipa_import_report.json").write_text(json.dumps({
        "revision": revision,
        "imported_pairs": found,
        "quarantined": quarantined,
    }, indent=2) + "\n")
    if not found: raise RuntimeError("No paired IPA ground-truth maps found; inspect source tree")
    print("IPA pairs:",found)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--ipa",type=Path)
    p.add_argument("--revision",default="unspecified")
    a=p.parse_args()
    synthetic(a.out)
    if a.ipa: ipa(a.out,a.ipa,a.revision)
