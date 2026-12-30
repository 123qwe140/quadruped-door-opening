from pathlib import Path
s=Path('monoC/extended.py').read_text()
# For one fixed sensor use the full vertical view for near-contact inspection.
# The projection and focal length inside the central crop are unchanged.
s=s.replace('from hall import *','''from hall import *
import hall
wide=capture
def center(renderer,d):
    return wide(renderer,d)[:,120:1080].copy()
hall.capture=center''')
s=s.replace('pic=upright(raw)\n    gold,teal','pic=upright(raw)\n    gold,teal').replace('gold[640:]','gold[760:]').replace('width=960,max_geom','width=1200,max_geom')
s=s.replace('if visible<2 or not (r.p.grasped and r.p.unlocked):raise ValueError(\'handle visibility lost during press\')',"""log.update(visible=visible,unlock_ms=r.unlock_time,grasp=bool(r.p.grasped))
        if visible<2:raise ValueError('handle visibility lost during press')
        if not (r.dual_max>=150 and r.p.unlocked and r.worst_gap<=100):raise ValueError('insufficient sustained grip or latch still closed')""")
s=s.replace('(0,1000,1001,2000,2001)','(0,2007,2009,2062,2067,3000,3001)')
Path('monoC/wide.py').write_text(s)
