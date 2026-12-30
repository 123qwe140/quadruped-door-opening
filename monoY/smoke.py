from display import *
import sys
seed=int(sys.argv[1])
l=Live(seed)
cam=mj.MjvCamera()
opt=mj.MjvOption()
with mj.Renderer(l.m,height=540,width=960,max_geom=2500) as renderer,mj.Renderer(l.m,height=720,width=1200,max_geom=2500) as source:
    l.source=source
    prior=-1
    for i in range(350):
        l.advance(200)
        row=l.data()
        json.dumps(row)
        if row['seq']!=prior or i%15==0:
            prior=row['seq']
            print(row['t'],prior,row['note'],row.get('slot'),row.get('depth'),row.get('servo'),flush=True)
            for choice in ['3','5','auto']:
                idx=l.camera(choice,cam,opt)
                pic=l.render(renderer,cam,opt,idx,960,540)
                assert pic.shape==(540,960,3)
        if l.p.done:break
    print(row['mode'],row['note'],row['t'],row['peak'],row['down'],row['locked'])
    assert l.p.success and row['through'] and row['locked']
