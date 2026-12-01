"""批量页面模板（单独放一个文件，避免 web.py 过长）。"""

BATCH_PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>批量处理 · 低照增强</title>
<style>__CSS__</style>
<style>
.controls{display:flex; align-items:flex-end; gap:26px; padding:10px 0 14px; flex-wrap:wrap;
  border-bottom:4px solid var(--ink); margin-bottom:10px}
.controls .field{min-width:240px}
.controls .spacer{flex:1}
.controls .acts{display:flex; gap:10px; padding-bottom:2px}
.bgrid{display:flex; flex-wrap:wrap; gap:16px; padding:18px 0 10px; align-items:flex-start}
.bcard{border:3px solid var(--ink); background:var(--card); width:218px;
  box-shadow:4px 4px 0 var(--ink); transition:transform .12s,box-shadow .12s; cursor:pointer}
.bcard:hover{transform:translate(-2px,-2px); box-shadow:6px 6px 0 var(--ink)}
.bcard img{width:100%; height:150px; object-fit:cover; display:block;
  border-bottom:3px solid var(--ink)}
.bcard .bn{font:10px/1.7 Consolas,monospace; letter-spacing:.6px; padding:6px 9px 0;
  color:var(--ink); overflow:hidden; text-overflow:ellipsis; white-space:nowrap}
.bcard .bm{font:9.5px/1.6 Consolas,monospace; color:var(--ash); padding:0 9px 7px}
.bdrop{border:4px dashed var(--ink); padding:48px; text-align:center;
  margin:22px auto; max-width:640px; background:var(--card); box-shadow:6px 6px 0 var(--ink);
  display:flex; flex-direction:column; align-items:center; gap:14px}
.bdrop img{width:130px; border:3px solid var(--ink); box-shadow:4px 4px 0 var(--pink-deep);
  transform:rotate(-2deg)}
.bdrop h2{font-family:"Franklin Gothic Heavy","Arial Black","Microsoft YaHei",sans-serif;
  font-weight:400; font-size:23px; margin:0; text-shadow:3px 3px 0 var(--yellow)}
.bdrop p{margin:0; color:var(--ash); font-size:11px; font-family:Consolas,monospace;
  letter-spacing:.8px}
.bdrop.drag{border-color:var(--pink-deep); transform:scale(1.01)}
.blist{font:10px/1.8 Consolas,monospace; color:var(--ash); padding:4px 2px; letter-spacing:.6px}
</style></head>
<body>
<header>
  <img class="avatar" src="/assets/mascot.png" alt="">
  <div>
    <div class="brand">批量处理 <em>·</em> 低照增强</div>
    <div class="sub">batch develop &nbsp;/&nbsp; bimef</div>
  </div>
  <div class="spacer"></div>
  <a class="btn" href="/">← 单张模式</a>
  <button class="btn solid" id="pick">选择照片</button>
  <input type="file" id="file" accept="image/*" multiple hidden>
</header>

<main>
  <div class="bdrop" id="drop">
    <img src="/assets/mascot.png" alt="">
    <h2>把多张照片拖到这里</h2>
    <p>一次可以选很多张　·　处理完可以打包下载</p>
  </div>

  <div class="blist" id="list">尚未选择照片</div>

  <div class="controls" id="bar" style="display:none">
    <div class="field"><label>这批照片的亮度 <b id="vtarget">0.40</b></label>
      <input type="range" id="target" min="0.30" max="0.55" step="0.01" value="0.40"></div>
    <div class="spacer"></div>
    <div class="acts"><button class="btn solid" id="zipdl">打包下载全部</button></div>
  </div>

  <div class="autoline" id="status">等待选择照片</div>
  <div class="bgrid" id="grid"></div>
</main>

<footer>
  <span>处理尺寸 640 长边（下载为 1200）</span>
  <span class="sep"></span><span>点击任意一张可切换到单张模式继续调</span>
</footer>

<script>
var drop=document.getElementById('drop'), file=document.getElementById('file'),
    grid=document.getElementById('grid'), list=document.getElementById('list'),
    bar=document.getElementById('bar'), targetEl=document.getElementById('target'),
    vtarget=document.getElementById('vtarget'), statusEl=document.getElementById('status'),
    zipBtn=document.getElementById('zipdl');

var items=[];   /* [{id,name}] */
var timer=null;

function uploadOne(f){
  return new Promise(function(resolve, reject){
    var reader=new FileReader();
    reader.onload=function(){
      fetch('/api/upload',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({name:f.name,data:reader.result})})
        .then(function(r){ return r.ok ? r.json() : r.text().then(function(t){throw new Error(t);}); })
        .then(resolve).catch(function(e){ reject(new Error('上传失败：'+(e.message||e))); });
    };
    reader.onerror=reject;
    reader.readAsDataURL(f);
  });
}

function addFiles(files){
  var arr=Array.prototype.slice.call(files).filter(function(f){return f.type.indexOf('image')===0;});
  if(!arr.length) return;
  statusEl.textContent='上传中… 0/'+arr.length;
  var chain=Promise.resolve();
  arr.forEach(function(f, i){
    chain=chain.then(function(){ return uploadOne(f); }).then(function(d){
      items.push({id:d.id, name:d.name});
      statusEl.textContent='已上传 '+(i+1)+'/'+arr.length;
    });
  });
  chain.then(function(){ render(); }).catch(function(e){ statusEl.textContent='上传失败：'+e.message; });
}

function render(){
  if(!items.length) return;
  drop.style.display='none';
  bar.style.display='flex';
  statusEl.textContent='处理中…';
  grid.innerHTML='';
  fetch('/api/batch',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({ids:items.map(function(i){return i.id;}), target:parseFloat(targetEl.value)})})
    .then(function(r){
      if(!r.ok) return r.text().then(function(t){
        throw new Error('服务器返回 '+r.status+'：'+t.slice(0,80));
      });
      return r.json().catch(function(){
        throw new Error('服务器返回的不是 JSON（多半是旧版服务，重启一下 python run.py）');
      });
    })
    .then(function(d){
      if(d.error){ statusEl.textContent=d.error; return; }
      if(d.items.length===0){ statusEl.textContent='没有可处理的图片，请重新选择'; return; }
      if(d.missing && d.missing.length){
        statusEl.textContent='有 '+d.missing.length+' 张图片已失效（服务重启过？），已跳过';
      }
      grid.innerHTML='';
      d.items.forEach(function(it, i){
        var card=document.createElement('div'); card.className='bcard';
        var img=document.createElement('img'); img.src=it.image; card.appendChild(img);
        var n=document.createElement('div'); n.className='bn'; n.textContent=it.name || it.id; card.appendChild(n);
        var m=document.createElement('div'); m.className='bm';
        m.textContent='质量 '+it.score+' · 过曝 '+(it.over*100).toFixed(1)+'%'; card.appendChild(m);
        card.style.cursor='pointer';
        card.onclick=function(){ location='/?img='+encodeURIComponent(it.id); };
        grid.appendChild(card);
      });
      list.textContent='共 '+items.length+' 张';
      statusEl.textContent='完成 · 平均质量 '+
        (d.items.reduce(function(a,b){return a+b.score;},0)/d.items.length).toFixed(1);
    })
    .catch(function(e){ statusEl.textContent='处理失败：'+e.message; });
}

targetEl.addEventListener('input', function(){
  vtarget.textContent=targetEl.value;
  clearTimeout(timer); timer=setTimeout(render, 200);
});

zipBtn.addEventListener('click', function(){
  var ids=items.map(function(i){return i.id;}).join(',');
  location='/download-all?ids='+encodeURIComponent(ids)+'&target='+targetEl.value;
});

document.getElementById('pick').addEventListener('click', function(){ file.click(); });
file.addEventListener('change', function(e){ addFiles(e.target.files); });
['dragenter','dragover'].forEach(function(ev){
  drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.add('drag'); });
});
['dragleave','drop'].forEach(function(ev){
  drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.remove('drag'); });
});
drop.addEventListener('drop', function(e){ addFiles(e.dataTransfer.files); });

/* 支持 ?ids=a,b,c 预加载（也方便把一批结果分享给别人） */
var q=new URLSearchParams(location.search);
if(q.get('ids')){
  q.get('ids').split(',').filter(Boolean).forEach(function(id){
    items.push({id:id, name:id+'.png'});
  });
  if(q.get('target')){
    targetEl.value=parseFloat(q.get('target')).toFixed(2);
    vtarget.textContent=targetEl.value;
  }
  drop.style.display='none';
  render();
}
</script>
</body></html>"""
