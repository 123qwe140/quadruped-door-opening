"""Controlled fixtures for synthetic images. This module never estimates a pose."""
import numpy as np,math
from door_run import Bench, mobile, ref, vec, element, reset_state, mj
class Fixture(Bench):
    def __init__(self,kind='lever'):
        self.kind=kind
    def place(self,w,dog,key):
        super().place(w,dog,key)
        lever=w.find(".//body[@name='lever']")
        g=lever.find("geom[@name='grip']")
        if self.kind=='knob':
            del g.attrib['fromto']
            g.attrib.update(type='sphere',pos='-0.016 0 0',size='0.037')
        elif self.kind=='bar':
            g.attrib.update(fromto='0 0 0 0 .54 0',size='.022')
            element(lever,'geom',type='box',pos=[.016,.54,0],size=[.021,.027,.034],material='brass',mass=.05)
        elif self.kind=='none':
            g.set('group','5')
            for geom in lever.findall('geom'):geom.set('group','5')
            for geom in w.find(".//body[@name='door']").findall('geom'):
                if geom.get('material')=='brass':geom.set('group','5')
        for k,g0 in enumerate(w.find(".//body[@name='door']").findall("geom")):
            if abs(float(g0.get('pos').split()[2])-1.02)<.0001:g0.set('name','mount_'+str(k))

def place(m,y,z,depth=.06):
    y-=ref.HY
    m.body('lever').pos[:]=[-depth,y-.1,z]
    for i in range(m.ngeom):
        g=m.geom(i)
        if g.name.startswith('mount_'):g.pos[1:]=[y-.1,z]
    m.geom('spindle').pos[0]=depth-.044

def options():
    opt=mj.MjvOption()
    opt.geomgroup[3]=opt.geomgroup[5]=0
    opt.geomgroup[4]=1
    return opt

def capture(renderer,d):
    renderer.update_scene(d,camera='wrist',scene_option=options())
    return renderer.render()

