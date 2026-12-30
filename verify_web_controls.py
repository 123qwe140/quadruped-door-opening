from spark_viewer import Lab,MIXED
from web_controls import Controls
c=Controls(Lab(profile=MIXED))
l=c.l
def do(cmd,n):
    if cmd:c.handle(cmd)
    c.advance(n)
    print(cmd,l.mode,c.data(),flush=True)
do('w',300)
do('brake',800)
do('a',300)
do('brake',800)
do('set:0:9',550)
do('dock',29000)
do('practice',16500)
do('pre',3400)
do('insert',1800)
do('set:6:8',1250)
ok1=c.data()['held']
do('restore',400)
do('pre',3400)
for i in range(12):
    c.handle('jog:0:10')
    c.advance(280)
do('set:6:8',1200)
assert c.data()['held'] and ok1
do('home',400)
do('restart',21000)
assert l.mode=='hold'
