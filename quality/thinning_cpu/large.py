import pathlib
from run import outputs,dataset
import cv2,numpy as np,json
src=cv2.imread(str(dataset/'synthetic/apartment_rot17/input.pgm'),0)
assert src is not None
h,w=src.shape
# Independent repeated wings: unchanged resolution, 20-cell no-data separation.
for cols,rows in ((1,1),(5,2),(5,4)):
    width,height=(w+20)*cols-20,(h+20)*rows-20
    name=f'apartment-{cols*rows}x'
    target=outputs/'large'/name
    target.mkdir(parents=True,exist_ok=True)
    image=np.full((height,width),205,np.uint8)
    for y in range(rows):
        for x in range(cols):
            a,b=y*(h+20),x*(w+20)
            image[a:a+h,b:b+w]=src
    assert cv2.imwrite(str(target/'input.pgm'),image)
    (target/'input.yaml').write_text('resolution: 0.05\norigin: [0, 0, 0]\n')
