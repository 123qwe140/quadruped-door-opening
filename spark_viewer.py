import os, sys, time, threading, subprocess, json, io, traceback
from pathlib import Path
from types import SimpleNamespace
from http import HTTPStatus
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'IADC-MuJoCo-1.0'/'IADC'))
os.environ['MUJOCO_GL']='egl'
os.environ['OPENBLAS_NUM_THREADS']='1'
import mujoco as mj
from PIL import Image
from simulation import Lab
from channel import MIXED
from app import Visual
from queue import Queue,Empty,Full
from web_controls import Controls
from contextlib import nullcontext
from vision_door import CameraDoor
sys.path[:0]=[str(ROOT/'monoY'),str(ROOT/'monoC')]
from display import Live
SCENES={f'/door/{path}?seed={seed}':seed for path in ('images','live') for seed in range(12000,12100)}
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response
from websockets.datastructures import Headers

HOST="100.125.161.63:16888"
HOSTS=[HOST,"spark-remote:16888"]
ORIGINS=["http://"+h for h in HOSTS]
slots=threading.BoundedSemaphore(4)
def respond(code,body,typ="text/plain; charset=utf-8"):
    return Response(code,HTTPStatus(code).phrase,Headers([('Content-Type',typ),('Content-Length',str(len(body))),('Cache-Control','no-store'),('Connection','close'),('X-Frame-Options','DENY'),('Referrer-Policy','no-referrer'),('X-Content-Type-Options','nosniff'),('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src blob:; img-src blob: data:; connect-src ws://spark-remote:16888 ws://"+HOST)]),body)
def check(ws,req):
    if req.headers.get('Host') not in HOSTS: return respond(403,b'Forbidden')
    ip,port=ws.remote_address
    r=subprocess.run(['tailscale','--socket=/run/user/1003/tailscale-user.sock','whois',f'{ip}:{port}'],capture_output=True,text=True,timeout=4)
    if r.returncode or '100.97.156.100/32' not in r.stdout or 'nB2DRovaGG11CNTRL' not in r.stdout:
        return respond(403,b'Private Spark viewer')
    if req.path=='/':
        return respond(200,(ROOT/'viewer.html').read_bytes(),'text/html; charset=utf-8')
    if req.path=='/door/classic':
        return respond(200,(ROOT/'results/pre-web-yolo/door.html').read_bytes(),'text/html; charset=utf-8')
    if req.path=='/door':
        return respond(200,(ROOT/'door.html').read_bytes(),'text/html; charset=utf-8')
    if req.path not in SCENES and req.path not in ('/live','/images','/door/live','/door/images') and req.path not in {f'/door/{end}?kind={key}' for end in ('images','live') for key in ('lever','bar','knob','none')}: return respond(404,b'Not found')
    if req.headers.get('Origin')!='http://'+req.headers['Host']: return respond(403,b'Forbidden')

def run(ws):
    if not slots.acquire(False):
        ws.close(1013,'busy')
        return
    try:
        stream(ws)
    except (BrokenPipeError,ConnectionClosed,ConnectionError):
        pass
    except Exception:
        traceback.print_exc()
    finally:
        slots.release()

def stream(ws):
    camera='auto'
    commands=Queue(maxsize=80)
    done=threading.Event()
    def control():
        try:
            for msg in ws:
                if isinstance(msg,str): commands.put_nowait((time.monotonic(),msg))
        except (ConnectionClosed,Full): pass
        finally: done.set()
    threading.Thread(target=control,daemon=True).start()
    door=ws.request.path.startswith('/door/')
    seed=SCENES.get(ws.request.path)
    l=Live(seed) if seed else CameraDoor(ws.request.path.partition('?kind=')[2] or 'lever') if door else Lab(profile=MIXED)
    ctrl=l if door else Controls(l)
    cam=mj.MjvCamera()
    opt=mj.MjvOption()
    opt.geomgroup[3]=0
    imgmode=ws.request.path.partition('?')[0].endswith('/images')
    fps=5 if imgmode else 16
    w,h=(640,360) if imgmode else (960,540)
    def forward():
        try:
            while buf:=enc.stdout.read1(65536): ws.send(buf)
        except (ConnectionClosed,OSError): done.set()
    enc=None
    try:
        if not imgmode:
            args=f'ffmpeg -nostdin -loglevel error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r {fps} -i pipe:0 -an -c:v libx264 -threads 3 -pix_fmt yuv420p -preset veryfast -tune zerolatency -profile:v baseline -level 3.1 -crf 26 -maxrate 320k -bufsize 360k -g 32 -bf 0 -movflags empty_moov+default_base_moof+frag_keyframe -frag_duration 125000 -flush_packets 1 -f mp4 pipe:1'
            enc=subprocess.Popen(args.split(),stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            sender=threading.Thread(target=forward,daemon=True)
            sender.start()
        with mj.Renderer(l.m,height=h,width=w,max_geom=2500) as renderer, (mj.Renderer(l.m,height=720,width=1200 if seed else 960,max_geom=2500) if door else nullcontext()) as source:
            if door:l.source=source
            freeze=0
            frame=0
            begin=time.monotonic()
            deadline=begin
            while not done.is_set():
                if seed and (l.p.done or l.paused):
                    if commands.empty() and freeze>2*fps and time.monotonic()-ctrl.last_msg<900:
                        done.wait(.08)
                        deadline=time.monotonic()
                        continue
                    freeze+=1
                else:freeze=0
                while True:
                    freeze=0 if not commands.empty() else freeze
                    try: received,msg=commands.get_nowait()
                    except Empty: break
                    if msg in ('0','1','2','3','4','auto') or (door and msg=='5'):
                        camera=msg
                        ctrl.last_msg=time.monotonic()
                    elif msg not in ('w','s','a','d') or time.monotonic()-received<.35:
                        ctrl.handle(msg)
                ctrl.advance(round(1000*(frame+1)/fps)-round(1000*frame/fps))
                if door:
                    idx=l.camera('3' if not seed and camera=='5' else camera,cam,opt)
                    if camera=='5':idx=5
                else:
                    idx=camera
                    if idx=='auto':
                        idx=0
                        if l.mode=='slide': idx=4
                        elif l.mode=='settle': idx=3
                        elif l.mode=='parked' and (ctrl.pre or l.touches):idx=2 if ctrl.at_goal() or ctrl.travel else 0
                        elif l.mode=='hold' or (l.mode=='reach' and l.elapsed>1.85): idx=2
                    idx=int(idx)
                    Visual.set_camera(SimpleNamespace(lab=l),cam,idx)
                    if idx==0:
                        cam.distance=3.6
                        cam.elevation=-16
                if seed:pixels=l.render(renderer,cam,opt,idx,w,h)
                else:
                    renderer.update_scene(l.d,camera=cam,scene_option=opt)
                    pixels=renderer.render()
                    if door:pixels=l.decorate(pixels,idx)
                if frame%max(1,fps//6)==0 or imgmode:
                    if door:
                        info=dict(at=frame/fps,cam=idx,**ctrl.data())
                    else:
                        info=dict(at=frame/fps,t=round(l.d.time,3),mode=l.mode,cam=idx,both=l.both,touch=len(l.touches),**ctrl.data())
                    ws.send(json.dumps(info,ensure_ascii=False))
                if imgmode:
                    f=io.BytesIO()
                    Image.fromarray(pixels).save(f,'WEBP',quality=64,method=1)
                    ws.send(f.getvalue())
                else:
                    enc.stdin.write(pixels.tobytes())
                frame+=1
                if time.monotonic()-ctrl.last_msg>900:
                    ws.send('idle')
                    break
                deadline=max(deadline+1/fps,time.monotonic()-0.05)
                done.wait(max(0,deadline-time.monotonic()))
    finally:
        if enc:
            try: enc.stdin.close()
            except BrokenPipeError: pass
            try: enc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                enc.kill()
                enc.wait()
            sender.join(timeout=1)
        print('session finished',round(l.d.time,3),l.data() if door else (l.mode,l.both),flush=True)

if __name__=='__main__':
    with serve(run,'127.0.0.1',16888,process_request=check,origins=ORIGINS,compression=None,max_size=64,close_timeout=2,open_timeout=15,server_header=None) as server:
        print("Spark viewer listening",flush=True)
        server.serve_forever()

