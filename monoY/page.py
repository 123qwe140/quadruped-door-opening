from pathlib import Path
s=Path('results/pre-web-yolo/door.html').read_text()
def cut(a,b,t):
    global s
    i=s.index(a);j=s.index(b,i)
    s=s[:i]+t+s[j:]
s=s.replace('视觉识别与自主开门','单目寻门与自主通行').replace('IADC　/　MUJOCO　 3.2 – 3.4','IADC　/　YOLOv8n　·　DGX SPARK')
s=s.replace('等待仿真','等待仿真').replace('0.00 / 28 s','0.0 s').replace('入口全景','走廊全景').replace('识别特写','检测特写')
cut('<select id="shape"','<button id="pause"', '<button id="vary" disabled>换场景</button>')
cut('<button id="speed"', '<button id="again"', '<select id="speed" aria-label="仿真速度"><option value="slow">0.5× 慢放</option><option value="normal" selected>1× 正常</option><option value="fast">2× 加速</option></select>')
cut('<div class="flow">','<div class="grid">','<div class="flow">'+''.join('<span>'+v+'</span>' for v in ['扫描','靠近','定位','对准','下压','推门','通过','回锁'])+'</div>')
s=s.replace('repeat(6,1fr)','repeat(8,1fr)')
cut('<footer>', '</footer>', '<footer><span>单目 RGB · YOLOv8n · 目标深度 · 视觉伺服</span><a href="/door/classic">原单门演示 ↗</a>')
s=s.replace('</style>',"""#angle.low{top:auto;bottom:12px}#note{font-size:15px}footer a{font-size:12px}
#result{white-space:nowrap}#bar{transition:width .35s}.time{font-variant-numeric:tabular-nums} #speed{cursor:pointer}#wait{z-index:2}
@media(max-width:810px){.flow span{padding:5px 1px}.sense{font-size:12px}.row{min-height:45px}.sense small{font-size:11px}.controls button{padding:6px 10px}}
@media(max-width:560px){.sense{font-size:11px;gap:3px 5px}.controls button{padding:6px 5px}.flow span{font-size:11px}#angle,#full{top:6px;font-size:11px;padding:4px 8px}#angle.low{top:auto;bottom:4px}}
</style>""")
s=s.replace("let sock,view=","let seed=12031,rotation=0;const demos=[12031,12002,12049,12000,12085,12016];let sock,view=")
cut(' const type=', ' if(live)status', """ const step=m.seq;
 const target=m.slot==null?'扫描 '+m.scans+' / 5':['右侧门','中间门','左侧门'][m.slot+1];
 $('#result').textContent=target+(m.depth?' · 下压式':'');
 $('#xyz').textContent=m.lockedTarget?'握点 XYZ  '+m.xyz.map(n=>Math.round(n)).join(' / ')+' mm':m.depth?'单目测距 '+m.depth.toFixed(2)+' m':'正在搜索下压式把手';
 $('#quality').textContent=step>=3?'伺服 '+m.servo+' 次'+(m.err!=null?' · 末次偏差 '+m.err.toFixed(1)+' px':''):step===2?'定位 '+m.frames+' 帧':m.depth?'YOLO '+m.confidence.toFixed(1)+'%':'腕部 RGB';
 $('#quality').title='YOLO 检测置信度、握点世界坐标和末次视觉伺服的像素偏差';
 $('#vary').disabled=!live;
 $('#angle').classList.toggle('low',m.cam===5);
 $('#angle').textContent=names[m.cam]+(m.cam===5&&m.age>1.6?' · 保留帧':'')+' · '+m.seed;
 $('#note').textContent=m.note;
 $('#time').textContent=m.t.toFixed(1)+' s';
 const pct=step===0?m.t/6.65*13:step===1?13+17*(1-Math.exp(-(m.t-6.65)/7)):30+70*m.local/28;
 $('#bar').style.width=Math.min(100,pct)+'%';
""")
cut(" $('#speed').textContent", " $('#lever').textContent","")
s=s.replace("$('#rear').textContent=(m.rear", "$('#rear').textContent=m.rear==null?'—':(m.rear")
cut(' let step=success?', " document.querySelectorAll('.flow", '')
cut(" $('#hint').textContent", '\n}',""" const hints=['腕部相机扫过五个角度，寻找下压式把手。','根据单目测距和门板边缘调整行驶方向。','从多个视角估计握点，白色十字标出目标。','根据握点的图像偏差纠正夹爪位置。','夹住把手并下压，达到 25° 后解锁。','夹爪由把手转向门板，配合底盘推门。','机械臂撑住门板，等待车尾离开门框。','驶离门扇回扫区，收回机械臂。','整机已通过，机械臂收回，门已回锁。'];
 $('#hint').textContent=fault?'本次仿真停止，可以重新通行或换场景。':hints[step];""")
s=s.replace("+'?kind='+$('#shape').value","+'?seed='+seed").replace("send(view);wait.textContent","send(view);send($('#speed').value);wait.textContent")
cut("$('#speed').onclick=", "window.addEventListener('pageshow'", """$('#speed').onchange=()=>send($('#speed').value);
function restart(){view='auto';document.querySelectorAll('[data-view]').forEach(x=>x.classList.toggle('active',x.dataset.view==='auto'));$('#vary').disabled=true;connect(still)}
$('#vary').onclick=()=>{rotation=(rotation+1)%demos.length;seed=demos[rotation];restart()};
$('#again').onclick=restart;
""")
assert '#shape' not in s
Path('next_door.html').write_text(s)
