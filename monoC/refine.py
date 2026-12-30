p='monoC/trial.py'
from pathlib import Path
s=Path(p).read_text()
s=s.replace('    r.next_shot+=125','''    # An ambiguous early vote requires independent, later RGB evidence.
    if r.p.count==1000:
        r.early=r.vision.state
        r.confirmations=[]
    if 1125<=r.p.count<=2125 and r.early=='unknown':
        from wrist_vision import infer
        r.confirmations.append(infer(raw)[2])
        if r.p.count==2125 and min(r.vision.doors)>.5 and min(r.confirmations)>.90:
            r.vision.state='closed'
    r.next_shot+=125''')
s=s.replace('if t in (6300,8100) and (g<400 or ratio<.18):','''if t==8100:
        visible=sum(a>=400 and b>=.18 for a,b in (log['rgb'][k] for k in ('7700','7900','8100')))
        if visible<2:raise ValueError('handle visibility lost during press')
    if t==6300 and (g<400 or ratio<.18):''')
s=s.replace('6300,8100,14500','6300,7700,7900,8100,14500').replace('log.update(kind=v.kind','log.update(early=getattr(r,"early",None),extra=getattr(r,"confirmations",[]),kind=v.kind')
Path('monoC/extended.py').write_text(s)
