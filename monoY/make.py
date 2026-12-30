from pathlib import Path
def src(f):return Path('monoY/'+f).read_text()
def write(f,s):Path('monoY/'+f).write_text(s)
s=src('eyes.py')
s=s[:s.index('    def scan')]+src('find.part')+s[s.index('    def near'):]
s=s.replace('self.slot*PITCH','self.frame0.offset[1]').replace('from wide import Frame','''from wide import Frame as Base
class Frame(Base):
    def local(self,x,y,yaw):
        return x-self.offset[0],y-self.offset[1],yaw''')
write('free_eye.py',s)
s=src('chase.py').replace('offset=r.tracking(ms)','forward,offset=r.tracking(ms)').replace('dx=START-x','dx=START+forward-x')
write('free_chase.py',s)
s=src('eval_run.py').replace('from eyes','from free_eye').replace('from chase','from free_chase')
s=s.replace('slot=eye.scan()','eye.scan()').replace('selected=slot,','').replace('LANE+slot*PITCH','LANE')
s=s.replace('        p.layout=eye.frame0','''        p.layout=eye.frame0
        log['offset']=p.layout.offset.tolist()
        # Diagnostic only. Not fed back to the controller.
        slot=round(p.layout.offset[1]/PITCH)
        log['selected']=slot''')
write('free_run.py',s)
