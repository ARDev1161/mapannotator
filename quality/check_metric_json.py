"""Verify the JSON contract used by rc_agent and AmurCore, plus new metrics."""
import json
import math
import subprocess
import sys

zones=json.loads(subprocess.check_output([sys.argv[1]],text=True))["zones"]
assert [z["id"] for z in zones]==[2,5]
a,b=zones
assert math.isclose(a["area_m2"],1.44)
assert math.isclose(a["perimeter_m"],6.0)
assert len(a["contours"])==2
assert {r["is_hole"] for r in a["contours"]}=={True,False}
assert all(r["chain_code"][0]==r["chain_code"][-1] for r in a["contours"])
for z,other in [(a,b),(b,a)]:
    assert len(z["chain_code"])>=3
    assert len(z["passages"])==2
    for p in z["passages"]:
        assert p["to_id"]==other["id"]
        assert math.isclose(p["width_m"],0.4)
        q,r=p["chain_code"]
        assert math.isclose(math.hypot(q["x"]-r["x"],q["y"]-r["y"]),0.4,abs_tol=.002)
assert a["passages"][0]["chain_code"]!=a["passages"][1]["chain_code"]
