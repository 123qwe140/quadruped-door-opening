from pathlib import Path
s=Path("results/pre-web-yolo/spark_viewer.py").read_text()
s=s.replace('from vision_door import CameraDoor',"""from vision_door import CameraDoor
sys.path[:0]=[str(ROOT/'monoY'),str(ROOT/'monoC')]
from display import Live
SCENES={f'/door/{path}?seed={seed}':seed for path in ('images','live') for seed in range(12000,12100)}""")
s=s.replace("    if req.path=='/door':","""    if req.path=='/door/classic':
        return respond(200,(ROOT/'results/pre-web-yolo/door.html').read_bytes(),'text/html; charset=utf-8')
    if req.path=='/door':""").replace("if req.path not in ('/live'", "if req.path not in SCENES and req.path not in ('/live'")
s=s.replace("    l=CameraDoor(","    seed=SCENES.get(ws.request.path)\n    l=Live(seed) if seed else CameraDoor(")
s=s.replace("height=720,width=960","height=720,width=1200 if seed else 960")
s=s.replace('            frame=0','            freeze=0\n            frame=0')
s=s.replace('                while True:\n                    try: received',"""                if seed and (l.p.done or l.paused):
                    if commands.empty() and freeze>2*fps and time.monotonic()-ctrl.last_msg<900:
                        done.wait(.08)
                        deadline=time.monotonic()
                        continue
                    freeze+=1
                else:freeze=0
                while True:
                    freeze=0 if not commands.empty() else freeze
                    try: received""")
s=s.replace("idx=l.camera('3' if camera=='5' else camera,cam,opt)","idx=l.camera('3' if not seed and camera=='5' else camera,cam,opt)")
s=s.replace("""                renderer.update_scene(l.d,camera=cam,scene_option=opt)
                pixels=renderer.render()
                if door:pixels=l.decorate(pixels,idx)""","""                if seed:pixels=l.render(renderer,cam,opt,idx,w,h)
                else:
                    renderer.update_scene(l.d,camera=cam,scene_option=opt)
                    pixels=renderer.render()
                    if door:pixels=l.decorate(pixels,idx)""")
assert 'l.render(renderer' in s
Path('next_spark.py').write_text(s)
