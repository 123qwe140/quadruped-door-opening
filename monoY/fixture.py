"""Evaluation fixture only. The world translation never enters the perception code."""
from hall import *
class Shifted(Hall):
    def place(self,w,dog,key):
        super().place(w,dog,key)
        for g in w:
            if g.tag not in ('geom','body') or g.get('name') in ('base_link','ground') or not g.get('pos'):continue
            a=np.fromstring(g.get('pos'),sep=' ')
            a[:2]+=self.o.shift
            g.set('pos',vec(a))
def scene(o):
    rng=np.random.default_rng(55400+o.seed)
    o.shift=rng.uniform([-.32,-.39],[.32,.39]).tolist()
    r=CameraDoor.__new__(CameraDoor)
    r.m,r.d=mobile(Shifted(o))
    r.index=0
    r.filter=None
    r.reset()
    place(r.m,*o.grip)
    spawn(r,o.x+o.shift[0]*.8,LANE+o.slot*PITCH+o.lateral+o.shift[1]*.8,o.yaw)
    return r
