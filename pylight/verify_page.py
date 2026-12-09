"""自检页面模板。"""

VERIFY_PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>自检 · 低照增强</title>
<style>__CSS__</style>
<style>
.vwrap{max-width:760px; margin:0 auto; padding:22px 0 10px}
.vintro{background:var(--card); border:3px solid var(--ink); box-shadow:var(--shadow);
  padding:18px 20px; margin-bottom:18px}
.vintro h2{font-family:"Franklin Gothic Heavy","Arial Black","Microsoft YaHei",sans-serif;
  font-size:20px; margin:0 0 8px}
.vintro p{margin:0; font:11.5px/1.8 Consolas,monospace; color:var(--ash)}
.vrow{display:flex; align-items:flex-start; gap:14px; background:var(--card);
  border:3px solid var(--ink); box-shadow:4px 4px 0 var(--ink); padding:12px 16px;
  margin-bottom:10px}
.vrow .mark{width:30px; height:30px; flex:none; border:3px solid var(--ink);
  display:flex; align-items:center; justify-content:center;
  font:16px/1 "Franklin Gothic Heavy",sans-serif}
.vrow.ok .mark{background:var(--mint)}
.vrow.bad .mark{background:var(--pink-deep); color:#fff}
.vrow .body{flex:1; min-width:0}
.vrow .nm{font:12px/1.6 Consolas,monospace; letter-spacing:1px; text-transform:uppercase}
.vrow .dt{font:11px/1.6 Consolas,monospace; color:var(--ash); word-break:break-all}
.vrow .ms{font:10px/1.6 Consolas,monospace; color:var(--ash); flex:none}
.vsum{font:12px/1.8 Consolas,monospace; padding:12px 0}
.vsum b{background:var(--yellow); border:2px solid var(--ink); padding:2px 8px}
.vspin{font:11px/1.8 Consolas,monospace; color:var(--ash); padding:8px 0}
</style></head>
<body>
<div class="bg" aria-hidden="true">
  <i class="circle"></i><i class="ring"></i><i class="dots"></i>
  <i class="stripes"></i><i class="squig"></i>
</div>
<header>
  <img class="avatar" src="/assets/mascot.png" alt="">
  <div>
    <div class="brand">自检 <em>·</em> 低照增强</div>
    <div class="sub">self check &nbsp;/&nbsp; 6 key assertions</div>
  </div>
  <div class="spacer"></div>
  <a class="btn" href="/">← 返回</a>
  <button class="btn solid" id="run">开始自检</button>
</header>

<main>
  <div class="vwrap">
    <div class="vintro">
      <h2>这个页面在做什么</h2>
      <p>
        点「开始自检」会在服务器上现场跑 6 条检查：依赖是否装好、示例数据在不在、
        同一张图跑两次结果是否完全一致、PSNR 是否等于基准值、是否打败基线、速度是否正常。
      </p>
    </div>
    <div class="vsum" id="sum">尚未运行</div>
    <div id="rows"></div>
  </div>
</main>

<footer>
  <span>完整测试：python -m unittest discover -s tests -t .</span>
</footer>

<script>
var runBtn=document.getElementById('run'), rows=document.getElementById('rows'),
    sum=document.getElementById('sum');

if(new URLSearchParams(location.search).get('run')) setTimeout(function(){ runBtn.click(); }, 120);

runBtn.addEventListener('click', function(){
  runBtn.disabled=true;
  sum.textContent='运行中…';
  rows.innerHTML='<div class="vspin">正在跑检查，大约 1~2 秒…</div>';
  fetch('/api/verify').then(function(r){return r.json();}).then(function(d){
    rows.innerHTML='';
    d.results.forEach(function(c){
      var row=document.createElement('div');
      row.className='vrow '+(c.ok?'ok':'bad');
      var mark=document.createElement('div'); mark.className='mark'; mark.textContent=c.ok?'✓':'✗';
      var body=document.createElement('div'); body.className='body';
      var nm=document.createElement('div'); nm.className='nm'; nm.textContent=c.name;
      var dt=document.createElement('div'); dt.className='dt'; dt.textContent=c.detail;
      body.appendChild(nm); body.appendChild(dt);
      var ms=document.createElement('div'); ms.className='ms'; ms.textContent=c.ms+'ms';
      row.appendChild(mark); row.appendChild(body); row.appendChild(ms);
      rows.appendChild(row);
    });
    sum.innerHTML=(d.ok
      ? '全部通过　<b>'+d.passed+' / '+d.total+'</b>'
      : '有失败项　<b>'+d.passed+' / '+d.total+'</b>');
    runBtn.disabled=false;
  }).catch(function(e){
    sum.textContent='请求失败：'+e.message;
    runBtn.disabled=false;
  });
});
</script>
</body></html>"""
