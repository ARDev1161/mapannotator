"""The native entry point must reject bad map metadata, before segmentation."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

binary=Path(sys.argv[1]).resolve()
for yaml in (
    'resolution: 0.0\norigin: [0, 0, 0]\n',
    'resolution: .nan\norigin: [0, 0, 0]\n',
    'resolution: -0.1\norigin: [0, 0, 0]\n',
    'resolution: .inf\norigin: [0, 0, 0]\n',
    'resolution: [0.1]\norigin: [0, 0, 0]\n',
    'resolution: 0.1\norigin: [0, 0]\n',
    'resolution: 0.1\norigin: [0, .nan, 0]\n',
):
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        (d/'map.pgm').write_bytes(b'P5\n12 12\n255\n'+bytes([255]*144))
        (d/'map.yaml').write_text(yaml)
        (d/'config.yaml').write_text('{}')
        r=subprocess.run([str(binary),str(d/'map.pgm'),str(d/'config.yaml')],cwd=d,
                         env={**os.environ,'MAPANNOTATOR_HEADLESS':'1','QT_QPA_PLATFORM':'offscreen','MAPANNOTATOR_RULES_PATH':str(Path(__file__).resolve().parents[1]/'config/rules.yaml')},
                         text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=15)
        assert r.returncode==1 and 'Invalid map metadata' in r.stdout and not (d/'segmentation_overlay.png').exists(), (yaml,r.returncode,r.stdout)
print('OK 7 invalid metadata cases')
