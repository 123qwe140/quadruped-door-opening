from pathlib import Path
p=Path('monoY/display.py')
s=p.read_text()
s=s.replace('        self.source=None','''        pos=self.m.geom_pos
        static=self.m.geom_bodyid==0
        # Cut away only the near side wall for observers; also the back wall on exit.
        edge=np.where(static & np.isclose(pos[:,1],self.o.shift[1]-3.4) & (self.m.geom_size[:,0]>2.9))[0]
        back=np.where(static & np.isclose(pos[:,0],self.o.shift[0]+3.65))[0]
        self.interior=np.union1d(self.viewonly,edge)
        self.exit_view=np.union1d(self.interior,back)
        self.inset_left=self.startpos[1]<self.o.shift[1]+.25
        self.source=None''')
s=s.replace('k*(y+.06),1.01','k*(y+.06),.62+.09*k').replace('6.25-2.35*k','6.55-2.50*k').replace('y+.06,.91','y+.06,.71+.16*smooth(t/3.4)').replace('3.9-.52','4.05-.60').replace('3.7,112,-21','4.10,128,-19').replace('max(ax+.25,x+.03)','max(ax+.48,.62*x+.38*ax)')
s=s.replace('        restore=groups[self.viewonly].copy()',"""        hidden=self.exit_view if idx==1 else self.interior
        restore=groups[hidden].copy()""").replace('groups[self.viewonly]','groups[hidden]')
s=s.replace('        x0=w-W-int(w*.022)','''        theta=math.radians(cam.azimuth)
        a,b,z=cam.lookat
        side=(self.d.qpos[0]-a)*math.sin(theta)-(self.d.qpos[1]-b)*math.cos(theta)
        if abs(side)>.17:self.inset_left=side>0
        x0=int(w*.022) if self.inset_left else w-W-int(w*.022)''')
s=s.replace('w*.327','w*.30').replace('h*.32','h*.297')
p.write_text(s)
