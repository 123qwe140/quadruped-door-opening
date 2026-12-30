from navigate import *
r=CameraDoor()
for x in [-4.55,-4.15]:
    for y in [-1.32,1.15,.91,-.8,.42,.18]:
        r.reset()
        spawn(r,x,LANE+y,.08)
        print(x,y,route_to(r,LANE,False))
