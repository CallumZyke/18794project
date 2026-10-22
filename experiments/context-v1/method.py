"""Frozen context-v1: geometry and selector; no model or label dependencies."""
import math
import re

def expand(first, width, height):
    l,t,r,b=first
    w=min(width, (r-l)*1.5); h=min(height,(b-t)*1.5)
    x=max(0,min((l+r)/2-w/2,width-w))
    y=max(0,min((t+b)/2-h/2,height-h))
    return [int(x),int(y),int(x+w),int(y+h)]

def parseable(text):
    # Detect failure of the ORIGINAL parser, including its failure on decimals.
    # Do not change returned coordinates, scaling, floor division or fallback.
    try:
        matches=re.findall(r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)",text)
        parsed=[tuple(map(int,m)) for m in matches][0]
        return all(math.isfinite(v) for v in parsed)
    except (ValueError,IndexError,TypeError,OverflowError):
        return False

def close(a,b):
    return abs(a[0]-b[0])<=14 and abs(a[1]-b[1])<=14

def select(baseline, point, output):
    original=baseline['final_prediction']['point']
    if not parseable(output) or not all(math.isfinite(v) for v in point):
        return original,'invalid_context'
    if any(close(point,p['point']) for p in (baseline['largest_group'] or [])):
        return original,'agrees_winning_group'
    candidates=[]
    for i,p in enumerate(baseline['all_predictions']):
        if close(point,p['point']):
            coverage=p.get('coverage',0)
            coverage=0 if isinstance(coverage,str) else coverage
            candidates.append((sum((a-b)**2 for a,b in zip(point,p['point'])),-coverage,i,p))
    if not candidates:
        return original,'no_old_support'
    return min(candidates,key=lambda x:x[:3])[3]['point'],'supported_old_candidate'

def sanitize(value):
    if isinstance(value,dict):
        return {k:sanitize(v) for k,v in value.items() if k not in {'target_bbox','bbox','in_bbox','any_correct','group_correct'}}
    if isinstance(value,(tuple,list)):
        return [sanitize(v) for v in value]
    return value
