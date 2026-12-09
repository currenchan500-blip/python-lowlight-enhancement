"""交互界面：上传照片 → 自动判断走模型还是兜底 → 对比 → 下载。

设计沿用"接触印样"的路子：米白纸、衬线标题、细线框，图像占绝对主体。
"""

from __future__ import annotations

import base64
import io as _io
import json
import threading
import urllib.parse
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import config, diagnose, gallery, io, methods, verify
from .batch_page import BATCH_PAGE
from .verify_page import VERIFY_PAGE

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

# 预览与下载必须用同一个工作分辨率，否则同一张图会出现两种结果：
# 极暗图要放大几十倍，被裁到 1.0 的像素会把整体亮度抬起来——
# 结果就是"预览好看、一点下载却是另一张更亮更糊的图"。
PREVIEW_EDGE = 1100
STORE_EDGE = 1100
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOADS = 24


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = _io.BytesIO()
    Image.fromarray(io.to_uint8(arr)).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _jpeg_bytes(arr: np.ndarray, quality: int = 88) -> bytes:
    buf = _io.BytesIO()
    Image.fromarray(io.to_uint8(arr)).save(
        buf, format="JPEG", quality=quality, subsampling=0, optimize=False
    )
    return buf.getvalue()


def _decode_upload(raw: bytes) -> np.ndarray:
    with Image.open(_io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > STORE_EDGE:
            s = STORE_EDGE / float(max(w, h))
            im = im.resize((int(w * s), int(h * s)), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


CSS = """
:root{
  --paper:#fdf1dc; --card:#fffdf7;
  --ink:#111111; --ash:#6b6357;
  --pink:#ff9fb8; --pink-deep:#ff5c8a;
  --yellow:#ffd93d; --mint:#8ce0c0; --blue:#7cc4ff;
  --shadow:6px 6px 0 var(--ink);
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0; background:var(--paper); color:var(--ink);
  font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;
  display:flex; flex-direction:column; min-height:100vh; position:relative; overflow-x:hidden}

/* ---------- 背景装饰：大色块 + 圆点阵 + 斜纹 ---------- */
.bg{position:fixed; inset:0; pointer-events:none; z-index:0; overflow:hidden}
.bg i{position:absolute; display:block}
.bg .circle{width:520px; height:520px; border-radius:50%; background:var(--yellow);
  top:-190px; right:-140px; opacity:.75}
.bg .ring{width:340px; height:340px; border-radius:50%; border:18px solid var(--pink);
  bottom:-140px; left:-120px; opacity:.55}
.bg .dots{width:240px; height:130px; left:40px; bottom:70px; top:auto; opacity:.45;
  background-image:radial-gradient(var(--ink) 1.6px, transparent 1.7px);
  background-size:14px 14px}
.bg .stripes{width:220px; height:220px; right:120px; bottom:-40px; opacity:.35;
  background-image:repeating-linear-gradient(-45deg,var(--ink) 0 2px,transparent 2px 12px)}
.bg .squig{width:180px; height:60px; right:340px; top:150px; opacity:.35;
  border-bottom:6px dotted var(--ink)}

header,main,footer{position:relative; z-index:1}

header{display:flex; align-items:center; gap:16px; padding:16px 26px 14px;
  border-bottom:4px solid var(--ink); background:var(--paper)}
.avatar{width:52px; height:52px; border-radius:50%; border:3px solid var(--ink);
  object-fit:cover; object-position:50% 30%; box-shadow:3px 3px 0 var(--ink); flex:none}
.brand{font-family:"Franklin Gothic Heavy","Arial Black","Microsoft YaHei",sans-serif;
  font-size:26px; letter-spacing:-.5px; line-height:1}
.brand em{font-style:normal; color:var(--pink-deep)}
.sub{font:10px/1.4 Consolas,monospace; color:var(--ash); letter-spacing:2px;
  text-transform:uppercase; margin-top:5px}
header .spacer{flex:1}
.samples{display:flex; align-items:center; gap:7px}
.samples .cap{font:9.5px/1 Consolas,monospace; color:var(--ash); letter-spacing:1.6px;
  text-transform:uppercase}
.thumb{width:52px; height:38px; object-fit:cover; border:2px solid var(--ink);
  cursor:pointer; opacity:.7; background:#fff; transition:transform .12s,opacity .12s}
.thumb:hover{opacity:1; transform:translate(-2px,-2px); box-shadow:2px 2px 0 var(--ink)}
.thumb.on{opacity:1; box-shadow:3px 3px 0 var(--pink-deep)}
.thumb-btn{padding:0;border:0;background:none;cursor:pointer}

.btn{font:11px/1 Consolas,monospace; letter-spacing:1.4px; text-transform:uppercase;
  padding:11px 16px; border:3px solid var(--ink); background:var(--card); color:var(--ink);
  cursor:pointer; box-shadow:4px 4px 0 var(--ink); text-decoration:none; display:inline-block;
  transition:transform .1s, box-shadow .1s, background .15s}
.btn:hover{background:var(--yellow)}
.btn:active{transform:translate(4px,4px); box-shadow:0 0 0 var(--ink)}
.btn.solid{background:var(--pink)}
.btn.solid:hover{background:var(--pink-deep); color:#fff}
.btn:disabled{opacity:.42; cursor:default; box-shadow:4px 4px 0 #b9b0a2; border-color:#b9b0a2}
.btn:disabled:hover{background:var(--card); transform:none}
.btn.solid:disabled:hover{background:var(--pink); color:var(--ink)}

main{flex:1; display:flex; flex-direction:column; padding:0 26px}
.workbench{display:flex; gap:22px; align-items:flex-start; justify-content:center;
  padding:20px 0 10px}
.side{flex:0 0 208px; width:208px; display:flex; flex-direction:column; gap:12px}
.side .btn{width:100%; text-align:center}
.stage-wrap{display:flex; flex-direction:column; gap:10px; flex:1 1 520px; min-width:0}
.stage{position:relative; height:60vh; min-height:340px; width:100%;
  background:#0f0d0b; border:4px solid var(--ink); box-shadow:var(--shadow);
  display:flex; align-items:center; justify-content:center; overflow:hidden;
  transition:width .2s}
.stage.drag{outline:4px dashed var(--pink-deep); outline-offset:6px}
#before,#after{position:absolute; inset:0; width:100%; height:100%; object-fit:contain}
#after{clip-path:inset(0 0 0 50%)}
#handle{position:absolute; top:0; bottom:0; left:50%; width:6px; margin-left:-3px;
  background:var(--yellow); border-left:3px solid var(--ink); border-right:3px solid var(--ink);
  cursor:ew-resize; touch-action:none}
#handle::after{content:""; position:absolute; top:50%; left:50%; width:30px; height:30px;
  margin:-15px 0 0 -15px; border:3px solid var(--ink); background:var(--pink);
  border-radius:50%; box-shadow:3px 3px 0 var(--ink)}
.tag{position:absolute; top:12px; font:10px/1 Consolas,monospace; letter-spacing:1.4px;
  text-transform:uppercase; color:var(--ink); background:var(--yellow);
  padding:6px 10px; border:3px solid var(--ink); box-shadow:3px 3px 0 var(--ink)}
.tag.l{left:14px}
.tag.r{right:14px; background:var(--pink)}
#busy{position:absolute; bottom:14px; right:14px; font:10px/1 Consolas,monospace;
  letter-spacing:1.4px; color:var(--ink); background:var(--yellow);
  padding:8px 12px; border:3px solid var(--ink); box-shadow:3px 3px 0 var(--ink);
  animation:blink 1s steps(2) infinite}
@keyframes blink{50%{background:var(--card)}}
.empty{position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
  flex-direction:column; gap:18px; background:#f7efdd;
  background-image:radial-gradient(#e4d9c2 2.2px, transparent 2.4px);
  background-size:18px 18px}
.empty .mascot{width:190px; border:4px solid var(--ink); box-shadow:6px 6px 0 var(--pink-deep);
  transform:rotate(-2deg)}
.empty h2{font-family:"Franklin Gothic Heavy","Arial Black","Microsoft YaHei",sans-serif;
  font-size:24px; margin:0; color:var(--ink); text-shadow:3px 3px 0 var(--yellow)}
.empty p{margin:0; color:var(--ash); font:11px/1.6 Consolas,monospace; letter-spacing:.8px}
.cast{display:flex; gap:9px; align-items:center; justify-content:center; padding:2px 0 4px}
.cast img{width:58px; height:58px; object-fit:cover; border:3px solid var(--ink);
  border-radius:50%; box-shadow:2px 2px 0 var(--ink); filter:grayscale(.3) contrast(.97);
  opacity:.78; transition:transform .16s, filter .16s, opacity .16s}
.cast img:hover{filter:none; opacity:1; transform:translateY(-5px) rotate(-7deg) scale(1.06)}
.blob{position:fixed; right:16px; bottom:150px; width:134px; z-index:0;
  pointer-events:none; border:3px solid var(--ink); background:var(--card); padding:6px;
  box-shadow:5px 5px 0 var(--ink); transform:rotate(-3deg); transition:transform .2s}
.blob:hover{transform:rotate(0deg) scale(1.04)}
.blob img{width:100%; display:block}
@media (max-width:1240px){ .blob{display:none} }
@media (max-width:980px){ .cast{flex-wrap:wrap} }
.autoline{font:11px/1.6 Consolas,monospace; color:var(--ash); padding:0 2px; letter-spacing:.3px}
.autoline b{color:var(--ink); background:var(--yellow); padding:1px 6px; border:2px solid var(--ink)}
.hint{font:10.5px/1.6 Consolas,monospace; color:var(--ash); letter-spacing:.3px}

.card{background:var(--card); border:3px solid var(--ink); box-shadow:var(--shadow);
  padding:12px; display:flex; flex-direction:column; gap:10px}
.field{display:flex; flex-direction:column; gap:8px}
.field label{font:10px/1 Consolas,monospace; letter-spacing:1.6px; text-transform:uppercase;
  color:var(--ash); display:flex; justify-content:space-between; gap:10px; align-items:center}
.field label b{color:var(--ink); background:var(--yellow); border:2px solid var(--ink);
  padding:2px 7px; font-weight:400; letter-spacing:1px}
input[type=range]{-webkit-appearance:none; appearance:none; width:100%; height:22px;
  background:transparent; cursor:pointer}
input[type=range]::-webkit-slider-runnable-track{height:10px; background:var(--card);
  border:3px solid var(--ink)}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none; width:16px; height:22px;
  background:var(--pink); border:3px solid var(--ink); margin-top:-9px; border-radius:0}
input[type=range]:disabled{opacity:.35; cursor:default}

.options{display:flex; flex-direction:column; gap:9px}
.optcard{padding:0; border:3px solid var(--ink); background:var(--card); cursor:pointer;
  display:flex; flex-direction:column; width:100%; font:inherit; color:inherit;
  text-align:left; box-shadow:3px 3px 0 var(--ink); transition:transform .1s,box-shadow .1s}
.optcard:hover{transform:translate(-2px,-2px); box-shadow:5px 5px 0 var(--ink)}
.optcard img{width:100%; height:58px; object-fit:cover; display:block;
  border-bottom:3px solid var(--ink)}
.optcard .optlabel{font:10px/1.7 Consolas,monospace; letter-spacing:1px; padding:4px 8px 0;
  color:var(--ink); text-transform:uppercase}
.optcard .optmeta{font:9.5px/1.5 Consolas,monospace; color:var(--ash); padding:0 8px 5px}
.optcard.rec{background:var(--yellow)}
.optcard.rec .optlabel{font-weight:700}
.optmsg{font:10px/1.6 Consolas,monospace; color:var(--ash); padding:4px 2px}

.histwrap{display:flex; flex-direction:column; gap:6px}
.histwrap span{font:9.5px/1 Consolas,monospace; letter-spacing:1.6px;
  text-transform:uppercase; color:var(--ash)}
#hist{display:block; border:3px solid var(--ink); background:var(--card)}
.metric{display:flex; flex-direction:column; gap:1px}
.metric b{font:9.5px/1 Consolas,monospace; letter-spacing:1.6px; text-transform:uppercase;
  color:var(--ash); font-weight:400; margin-bottom:5px}
.metric .row{display:flex; justify-content:space-between; font:10.5px/1.9 Consolas,monospace;
  color:var(--ash); border-bottom:2px dotted #d8cdb8}
.metric .row .v{color:var(--ink); font-weight:700}

footer{display:flex; gap:18px; align-items:center; padding:10px 26px 14px;
  font:10px/1 Consolas,monospace; color:var(--ash); letter-spacing:1.2px;
  flex-wrap:wrap; border-top:4px solid var(--ink); background:var(--paper)}
footer .sep{display:inline-block; width:2px; height:10px; background:var(--ink)}
footer .v{color:var(--ink); font-weight:700}

@keyframes rise{from{opacity:0; transform:translateY(10px)} to{opacity:1; transform:none}}
header{animation:rise .45s ease both}
.workbench{animation:rise .45s .07s ease both}
footer{animation:rise .45s .14s ease both}

@media (max-width:980px){
  .workbench{flex-direction:column; align-items:stretch}
  .side{flex:1 1 auto; width:auto}
  .stage{width:100%!important; height:auto!important; aspect-ratio:4/3}
}
"""

JS = """
var stage=document.getElementById('stage'), after=document.getElementById('after'),
    before=document.getElementById('before'), handle=document.getElementById('handle'),
    file=document.getElementById('file'), dlBtn=document.getElementById('dl'),
    statusEl=document.getElementById('status'), metaEl=document.getElementById('meta'),
    hist=document.getElementById('hist'), busy=document.getElementById('busy'),
    targetEl=document.getElementById('target'), tagL=document.getElementById('tagL'),
    tagR=document.getElementById('tagR'), autoline=document.getElementById('autoline');

var state={id:null,name:'',w:0,h:0}, timer=null;

function setSplit(px){
  var r=stage.getBoundingClientRect();
  var p=Math.max(0,Math.min(r.width,px));
  var pct=(p/r.width*100).toFixed(2)+'%';
  after.style.clipPath='inset(0 0 0 '+pct+')';
  handle.style.left=pct;
}
handle.addEventListener('pointerdown',function(e){
  handle.setPointerCapture(e.pointerId); e.preventDefault();
});
handle.addEventListener('pointermove',function(e){
  if(handle.hasPointerCapture(e.pointerId)) setSplit(e.clientX-stage.getBoundingClientRect().left);
});
function fitStage(){
  var wrap=stage.parentNode;
  if(!state.w||!state.h){
    stage.style.width=''; stage.style.height='';
    wrap.style.flex='1 1 520px'; wrap.style.width='';
    return;
  }
  var ar=state.w/state.h;
  if(window.innerWidth<=980){
    stage.style.width=''; stage.style.height='';
    wrap.style.flex='1 1 auto'; wrap.style.width='';
    return;
  }
  var availW=window.innerWidth-500;      /* 两侧各 200 + 间隙 */
  var h=window.innerHeight*0.70, w=h*ar;
  if(w>availW){ w=Math.max(availW,240); h=w/ar; }
  stage.style.width=w.toFixed(0)+'px';
  stage.style.height=h.toFixed(0)+'px';
  /* 让中间这一列正好等于照片宽度，三栏才会居中 */
  wrap.style.flex='0 0 auto';
  wrap.style.width=w.toFixed(0)+'px';
}
window.addEventListener('resize', fitStage);
function params(){
  return 'img='+encodeURIComponent(state.id)+'&target='+targetEl.value;
}
function drawHist(bins){
  var ctx=hist.getContext('2d'), W=hist.width, H=hist.height;
  ctx.fillStyle='#0a0908'; ctx.fillRect(0,0,W,H);
  var mx=1;
  for(var i=0;i<bins.length;i++) mx=Math.max(mx,bins[i]);
  for(var j=0;j<bins.length;j++){
    var w=W/bins.length, h=Math.max(1,(bins[j]/mx)*(H-4));
    ctx.fillStyle = j>20 ? '#d4552f' : '#7a6a3a';
    ctx.fillRect(j*w, H-h, Math.max(1,w-1.2), h);
  }
}
function refresh(){
  if(!state.id) return;
  var q=params();
  busy.style.display='block';
  after.onload=function(){ busy.style.display='none'; };
  after.onerror=function(){ busy.textContent='ERR'; };
  after.src='/render?'+q+'&t='+Date.now();
  fetch('/api/metrics?'+q).then(function(r){return r.json();}).then(function(d){
    metaEl.innerHTML='<b>质量指标</b>'+
      '<div class="row"><span>综合</span><span class="v">'+d.score+'</span></div>'+
      '<div class="row"><span>过曝</span><span class="v">'+(d.over*100).toFixed(2)+'%</span></div>'+
      '<div class="row"><span>噪声</span><span class="v">'+d.noise.toFixed(4)+'</span></div>'+
      '<div class="row"><span>对比度</span><span class="v">'+d.contrast.toFixed(3)+'</span></div>';
    drawHist(d.hist||[]);
  });
}
function debounce(){ clearTimeout(timer); timer=setTimeout(refresh,140); }

var brightBtn=document.getElementById('pickbright'), optionsBox=document.getElementById('options');
function loadOptions(){
  if(!state.id) return;
  optionsBox.style.display='flex';
  optionsBox.innerHTML='<div class="optmsg">\u8ba1\u7b97\u4e2d\u2026</div>';
  fetch('/api/options?img='+encodeURIComponent(state.id)).then(function(r){return r.json();})
    .then(function(d){
      optionsBox.innerHTML='';
      d.options.forEach(function(o){
        var card=document.createElement('button');
        card.className='optcard'+(o.recommended?' rec':'');
        var img=document.createElement('img'); img.src=o.image; card.appendChild(img);
        var lab=document.createElement('div'); lab.className='optlabel';
        lab.textContent=o.label+(o.recommended?' \u00b7 \u63a8\u8350':''); card.appendChild(lab);
        var meta=document.createElement('div'); meta.className='optmeta';
        meta.textContent='\u8fc7\u66dd '+(o.over*100).toFixed(1)+'%'; card.appendChild(meta);
        card.onclick=function(){
          targetEl.value=o.target.toFixed(2);
          document.getElementById('vtarget').textContent=targetEl.value;
          refresh();
        };
        optionsBox.appendChild(card);
      });
    });
}
brightBtn.addEventListener('click', loadOptions);

targetEl.addEventListener('input',function(){
  document.getElementById('vtarget').textContent=targetEl.value;
  debounce();
});

function applyInfo(a){
  autoline.innerHTML='<b>'+a.scene+'</b>　'+a.reason;
}
function loadImage(d){
  state={id:d.id,name:d.name,w:d.w||0,h:d.h||0};
  document.getElementById('empty').style.display='none';
  before.src='/origin?img='+encodeURIComponent(d.id)+'&t='+Date.now();
  before.style.display='block'; after.style.display='block';
  handle.style.display='block'; tagL.style.display='block'; tagR.style.display='block';
  stage.classList.remove('drag');
  fitStage();
  setSplit(stage.getBoundingClientRect().width*0.5);
  targetEl.disabled=false; dlBtn.disabled=false; brightBtn.disabled=false;
  document.querySelectorAll('.thumb').forEach(function(t){
    t.classList.toggle('on', t.dataset.id===d.id);
  });
  statusEl.innerHTML='<span class="v">'+d.name+'</span> '+state.w+'\\u00d7'+state.h;
  fetch('/api/info?img='+encodeURIComponent(d.id)).then(function(r){return r.json();})
    .then(function(a){ applyInfo(a); refresh(); });
}
before.addEventListener('load',function(){
  if(!state.w && before.naturalWidth){
    state.w=before.naturalWidth; state.h=before.naturalHeight;
    fitStage(); statusEl.innerHTML='<span class="v">'+state.name+'</span> '+state.w+'\\u00d7'+state.h;
  }
});

function upload(f){
  var reader=new FileReader();
  reader.onload=function(){
    statusEl.textContent='LOADING';
    fetch('/api/upload',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name:f.name,data:reader.result})})
    .then(function(r){ if(!r.ok) return r.text().then(function(t){throw new Error(t);}); return r.json(); })
    .then(loadImage)
    .catch(function(e){ statusEl.textContent='FAIL: '+e.message; });
  };
  reader.readAsDataURL(f);
}
document.getElementById('pick').addEventListener('click',function(){ file.click(); });
file.addEventListener('change',function(e){ if(e.target.files[0]) upload(e.target.files[0]); });
stage.addEventListener('dragover',function(e){ e.preventDefault(); stage.classList.add('drag'); });
stage.addEventListener('dragleave',function(e){ if(e.target===stage) stage.classList.remove('drag'); });
stage.addEventListener('drop',function(e){
  e.preventDefault(); stage.classList.remove('drag');
  if(e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
});
dlBtn.addEventListener('click',function(){ if(state.id) location='/download?'+params(); });
document.addEventListener('keydown',function(e){
  if(e.code==='Space'&&state.id){ e.preventDefault();
    handle.style.display=(handle.style.display==='none')?'block':'none'; }
});
document.querySelectorAll('.thumb').forEach(function(t){
  t.addEventListener('click',function(){
    loadImage({id:t.dataset.id,name:t.dataset.id+'.png',w:+t.dataset.w,h:+t.dataset.h});
  });
});
var q0=new URLSearchParams(location.search);
if(q0.get('img')){
  var id0=q0.get('img'), th0=document.querySelector('.thumb[data-id="'+id0+'"]');
  loadImage({id:id0,name:id0+'.png',w:th0?+th0.dataset.w:0,h:th0?+th0.dataset.h:0});
  if(q0.get('options')) setTimeout(loadOptions, 900);
}
"""

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>低照增强 · 多曝光融合</title>
<style>__CSS__</style></head>
<body>
<div class="bg" aria-hidden="true">
  <i class="circle"></i><i class="ring"></i><i class="dots"></i>
  <i class="stripes"></i><i class="squig"></i>
</div>
<header>
  <img class="avatar" src="/assets/mascot.png" alt="">
  <div>
    <div class="brand">低照增强 <em>·</em> 多曝光融合</div>
    <div class="sub">bimef &nbsp;/&nbsp; numpy only &nbsp;/&nbsp; no training</div>
  </div>
  <div class="spacer"></div>
  <div class="samples"><span class="cap">示例</span>__THUMBS__</div>
  <a class="btn" href="/verify">自检</a>
  <a class="btn" href="/batch">批量处理</a>
  <button class="btn solid" id="pick">上传照片</button>
  <input type="file" id="file" accept="image/*" hidden>
</header>

<aside class="blob" aria-hidden="true"><img src="/assets/blob.png" alt=""></aside>
<main>
  <div class="workbench">
    <aside class="side left">
      <div class="card"><div class="field"><label>目标亮度 <b id="vtarget">0.40</b></label>
        <input type="range" id="target" min="0.30" max="0.55" step="0.01" value="0.40" disabled></div>
      <button class="btn" id="pickbright" disabled>帮我挑亮度</button>
      <div class="hint">不会调参数就点它：渲染 4 种亮度直接挑。「推荐」＝再亮一点高光就会被切掉。</div>
      </div>
      <div class="options" id="options" style="display:none"></div>
    </aside>

    <div class="stage-wrap">
      <div class="stage" id="stage">
        <div class="empty" id="empty">
          <img class="mascot" src="/assets/mascot.png" alt="">
          <h2>把照片拖到这里</h2>
          <p>手机拍的暗照 / 夜景　或点右上角「上传照片」</p>
        </div>
        <img id="before" style="display:none" alt="">
        <img id="after" style="display:none" alt="">
        <div class="tag l" id="tagL" style="display:none">原图</div>
        <div class="tag r" id="tagR" style="display:none">增强后</div>
        <div id="handle" style="display:none"></div>
        <div id="busy" style="display:none">计算中…</div>
      </div>
      <div class="autoline" id="autoline">等待照片</div>
      <div class="cast" aria-hidden="true">
        <img src="/assets/cast1.jpg" alt=""><img src="/assets/cast2.jpg" alt="">
        <img src="/assets/cast3.jpg" alt=""><img src="/assets/cast4.jpg" alt="">
        <img src="/assets/cast5.jpg" alt=""><img src="/assets/cast6.jpg" alt="">
      </div>
    </div>

    <aside class="side right">
      <div class="card"><div class="histwrap"><span>亮度直方图</span>
        <canvas id="hist" width="198" height="46"></canvas></div>
      <div class="metric" id="meta"><b>质量指标</b><div class="row">—</div></div>
      <button class="btn solid" id="dl" disabled>下载结果</button>
      </div>
    </aside>
  </div>
</main>

<footer>
  <span id="status">等待上传</span>
  <span class="sep"></span><span>空格键隐藏对比线</span>
</footer>

<script>__JS__</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    low_dir: Path = config.EVAL_DIR / "low"
    uploads: dict[str, dict] = {}
    order: list[str] = []
    server_version = "LowLight/2.0"

    def _send(self, body: bytes, ctype: str, status: int = 200, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8", status)

    def _image_for(self, ident: str) -> tuple[np.ndarray, str]:
        if ident in self.uploads:
            item = self.uploads[ident]
            return item["arr"].astype(np.float64) / 255.0, item["name"]
        path = self.low_dir / f"{ident}.png"
        if not path.exists():
            raise FileNotFoundError(ident)
        return io.load(path), f"{ident}.png"

    def _params(self, qs: dict) -> methods.Params:
        return methods.Params(target=float(qs.get("target", ["0.40"])[0]))

    def _preview(self, qs: dict) -> np.ndarray:
        ident = qs.get("img", [""])[0]
        low, _ = self._image_for(ident)
        small = io.resize_to_long_edge(low, PREVIEW_EDGE)
        return methods.enhance(small, self._params(qs))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        path = parsed.path.rstrip("/") or "/"

        try:
            if path == "/":
                thumbs = []
                for p in sorted(self.low_dir.glob("*.png"))[:5]:
                    with Image.open(p) as im:
                        w, h = im.size
                    thumbs.append(
                        f'<button class="thumb-btn"><img class="thumb" data-id="{p.stem}" '
                        f'data-w="{w}" data-h="{h}" src="/thumb?img={p.stem}" alt="{p.stem}"></button>'
                    )
                html = (PAGE.replace("__CSS__", CSS).replace("__JS__", JS)
                        .replace("__THUMBS__", "".join(thumbs)))
                self._send(html.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/thumb":
                low, _ = self._image_for(qs.get("img", [""])[0])
                self._send(_jpeg_bytes(io.resize_to_long_edge(low, 160)), "image/jpeg")
                return

            if path == "/origin":
                low, _ = self._image_for(qs.get("img", [""])[0])
                self._send(_jpeg_bytes(io.resize_to_long_edge(low, PREVIEW_EDGE)), "image/jpeg")
                return

            if path == "/render":
                self._send(_jpeg_bytes(self._preview(qs)), "image/jpeg")
                return

            if path == "/download":
                ident = qs.get("img", [""])[0]
                low, name = self._image_for(ident)
                out = methods.enhance(
                    io.resize_to_long_edge(low, STORE_EDGE), self._params(qs)
                )
                stem = Path(name).stem or "result"
                self._send(_png_bytes(out), "image/png", 200,
                           {"Content-Disposition": f'attachment; filename="{stem}_enhanced.png"'})
                return

            if path == "/api/info":
                low, _ = self._image_for(qs.get("img", [""])[0])
                self._json(methods.analyze(io.resize_to_long_edge(low, PREVIEW_EDGE)))
                return

            if path == "/api/metrics":
                out = self._preview(qs)
                d = diagnose.diagnose(out)
                hist, _ = np.histogram(out.mean(axis=2), bins=24, range=(0.0, 1.0))
                d["hist"] = [int(v) for v in hist]
                self._json(d)
                return

            if path == "/batch":
                html = BATCH_PAGE.replace("__CSS__", CSS)
                self._send(html.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/options":
                low, _ = self._image_for(qs.get("img", [""])[0])
                self._json({"options": gallery.brightness_options(low)})
                return

            if path == "/download-all":
                ids = [x for x in qs.get("ids", [""])[0].split(",") if x]
                if not ids:
                    self._send(b"no ids", "text/plain", 400)
                    return
                target = float(qs.get("target", ["0.40"])[0])
                payload = []
                for uid in ids:
                    arr, name = self._image_for(uid)
                    payload.append((uid, name, arr))
                blob = gallery.build_zip(payload, target)
                self._send(blob, "application/zip", 200,
                           {"Content-Disposition": 'attachment; filename="enhanced.zip"'})
                return

            if path == "/verify":
                html = VERIFY_PAGE.replace("__CSS__", CSS)
                self._send(html.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/verify":
                self._json(verify.run_checks())
                return

            if path.startswith("/assets/"):
                name = path[len("/assets/"):]
                if "/" in name or ".." in name:
                    self._send(b"bad path", "text/plain", 400)
                    return
                fp = config.ASSETS_DIR / name
                if not fp.exists():
                    self._send(b"not found", "text/plain", 404)
                    return
                ctype = {"png": "image/png", "jpg": "image/jpeg",
                         "jpeg": "image/jpeg", "svg": "image/svg+xml"}.get(
                    fp.suffix.lower().lstrip("."), "application/octet-stream")
                self._send(fp.read_bytes(), ctype, 200,
                           {"Cache-Control": "public, max-age=3600"})
                return

            if path == "/health":
                self._json({"status": "ok", "uploads": len(self.uploads)})
                return

            self._send(b"<h1>404</h1>", "text/html", 404)
        except FileNotFoundError:
            self._send(b"<h1>404</h1><p>image not found</p>", "text/html", 404)
        except Exception as exc:
            self._send(f"<h1>500</h1><pre>{exc}</pre>".encode("utf-8"), "text/html", 500)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.rstrip("/") == "/api/batch":
            self._handle_batch()
            return
        if parsed.path.rstrip("/") != "/api/upload":
            self._send(b"<h1>404</h1>", "text/html", 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._send(b"too large", "text/plain", 413)
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            data = str(payload.get("data", ""))
            name = str(payload.get("name", "upload"))[:80]
            if "," in data:
                data = data.split(",", 1)[1]
            arr = _decode_upload(base64.b64decode(data))

            uid = "u" + uuid.uuid4().hex[:10]
            self.uploads[uid] = {"arr": arr, "name": name}
            self.order.append(uid)
            while len(self.order) > MAX_UPLOADS:
                self.uploads.pop(self.order.pop(0), None)
            h, w = arr.shape[:2]
            self._json({"id": uid, "name": name, "w": w, "h": h})
        except Exception as exc:
            self._send(str(exc).encode(), "text/plain", 400)

    def _handle_batch(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            ids = payload.get("ids", [])
            target = float(payload.get("target", 0.40))
            pairs, names, missing = [], [], []
            for uid in ids:
                try:
                    arr, name = self._image_for(uid)
                except FileNotFoundError:
                    missing.append(uid)          # 单张失效不该拖垮整批
                    continue
                pairs.append((uid, arr))
                names.append(name)
            if not pairs:
                self._json(
                    {"items": [], "missing": missing,
                     "error": "所有图片都已失效（服务重启过？），请重新选择照片"},
                    status=200,
                )
                return
            result = gallery.batch_render(pairs, target)
            for item, name in zip(result, names):
                item["name"] = name
            self._json({"items": result, "missing": missing})
        except Exception as exc:
            self._send(str(exc).encode(), "text/plain", 400)

    def log_message(self, fmt: str, *args) -> None:
        return


def _open_later(url: str, delay: float = 0.8) -> None:
    timer = threading.Timer(delay, lambda: webbrowser.open(url))
    timer.daemon = True
    timer.start()


def serve(host: str = config.DEFAULT_HOST, port: int = config.DEFAULT_PORT,
          open_browser: bool = False) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"[低照增强] 交互预览：{url}")
    if open_browser:
        _open_later(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[低照增强] 已停止")
    finally:
        httpd.server_close()
