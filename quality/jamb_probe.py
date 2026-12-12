"""Opt-in original-grid evidence for one long shoulder and one short return."""
from opening_fixture_probe import observe
from wall_trace_probe import LENGTH_M, observed_wall_reach

MIN_ALONG_M = .10


def observe_jamb(raw,resolution,bearing,*,offset_xy_m=(0.,0.)):
    traces = []
    straight_threshold = LENGTH_M - resolution/2

    def support(data, scale, seed, c, s, sign):
        along = observed_wall_reach(data,scale,seed,c,s,sign)
        normal = 0.
        if MIN_ALONG_M - scale/2 <= along < straight_threshold:
            # Rotating the trace axis by 90 degrees tests a connected return
            # from the same observed shoulder, including a T-junction.
            normal = max(observed_wall_reach(data,scale,seed,s,-c,side)
                         for side in (-1,1))
        traces.append((along,normal))
        return max(along,normal)

    row = observe(raw,resolution,bearing,offset_xy_m=offset_xy_m,
                  trace_reach=support,trace_length_m=LENGTH_M)
    if not traces:
        return row
    original = [round(x[0],6) for x in traces]
    if all(x[0]>=straight_threshold for x in traces):
        return {**row,"observed_trace_m":original}
    extension = (sum(x[0]>=straight_threshold for x in traces)==1 and
                 row["wall_backed"] and row["cut"]=="disconnects")
    out = {**row,"observed_trace_m":original,
           "return_trace_m":[round(x[1],6) for x in traces],
           "short_return_admitted":extension}
    if not extension:
        out.update(wall_backed=False,cut="untested")
    return out
