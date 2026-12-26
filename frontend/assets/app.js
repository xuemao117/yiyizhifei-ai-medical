let imgData=null, pieChart=null, pieChart2=null, barChart=null, curRec=null, lastReport=null, heatOn=true;

function go(id, el){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('on'));
  document.getElementById(id).classList.add('on');
  document.querySelectorAll('.nav div').forEach(d=>d.classList.remove('on'));
  el.classList.add('on');
  if(location.hash!=='#'+id) history.replaceState(null,'','#'+id);
  if(id==='rec') loadRec();
  if(id==='progress') loadProgress();
  if(id==='diag') loadDiagPatients();
  if(id==='home'){ loadStats(); setTimeout(()=>{ pieChart&&pieChart.resize(); },80); }
  if(id==='chart') loadChart();
  if(id==='pat') loadPat();
}

function countUp(el, target, suffix){
  let cur = 0, step = target / 30;
  const timer = setInterval(()=>{
    cur += step;
    if(cur >= target){ cur = target; clearInterval(timer); }
    el.textContent = (suffix ? Math.round(cur) + '%' : Math.round(cur));
  }, 24);
}


function resetHeat(){
  const h=document.getElementById('heat');
  h.removeAttribute('src'); h.style.display='none'; heatOn=true;
  document.getElementById('heatbtn').style.display='none';
  document.getElementById('heatbar').style.display='none';
}
function toggleHeat(){
  const h=document.getElementById('heat');
  if(!h.getAttribute('src')) return;
  heatOn=!heatOn;
  h.style.display=heatOn?'block':'none';
  document.getElementById('heatbtn').textContent=heatOn?'🔥 隐藏热力图':'🔥 显示热力图';
}
function setHeatOp(v){ document.getElementById('heat').style.opacity=v/100; }

/* 供鸿蒙端调用：相册选图后将 base64 注入页面，浏览器环境下不会触发 */
window.setImageFromNative=function(dataUrl){
  imgData=dataUrl;
  const p=document.getElementById('prev');
  p.src=imgData; p.style.display='block';
  document.getElementById('ph').style.display='none';
  resetHeat();
  document.getElementById('dlbtn').style.display='none';
};

function pick(e){
  const f=e.target.files[0]; if(!f) return;
  const r=new FileReader();
  r.onload=ev=>{ imgData=ev.target.result;
    const p=document.getElementById('prev'); p.src=imgData; p.style.display='block';
    document.getElementById('ph').style.display='none'; resetHeat(); };
  r.readAsDataURL(f);
}

/* 加载后端示例影像，用于无相册环境或演示场景
   kind: 'pneumonia' 肺炎片 / 'normal' 正常片 */
async function loadSample(ev, kind){
  const btn = ev ? ev.target : null;
  const map = {
    pneumonia: 'assets/xray_pneumonia.jpg',
    normal: 'assets/xray_normal.jpg',
  };
  const url = map[kind] || 'assets/xray_test.jpg';
  try{
    if(btn){ btn.disabled=true; }
    const r=await fetch(url);
    if(!r.ok) throw new Error('HTTP '+r.status);
    const b=await r.blob();
    const fr=new FileReader();
    fr.onload=ev2=>{
      window.setImageFromNative(ev2.target.result);
      document.getElementById('dlbtn').style.display='none';
      document.getElementById('report').innerHTML=
        '<div class="empty"><div class="e-ic">🩻</div><div class="e-tx">已加载'+
        (kind==='normal'?'正常':'肺炎')+'示例影像<br><span style="font-size:12px">点击「开始 AI 诊断」即可分析</span></div></div>';
    };
    fr.readAsDataURL(b);
  }catch(e){
    alert('示例影像加载失败：'+e.message);
  }finally{
    if(btn){ btn.disabled=false; }
  }
}

async function diag(){
  if(!imgData){ alert('请先选择一张 X 光图片'); return; }
  const btn=document.getElementById('btn');
  btn.disabled=true; btn.textContent='AI 分析中…';
  document.getElementById('report').innerHTML='<div class="empty"><div class="e-ic">⏳</div><div class="e-tx">AI 正在分析（约 5-15 秒）…</div></div>';
  try{
    const ps=document.getElementById('diagpat').value;
    const payload={image:imgData};
    if(ps){ const a=ps.split('|'); payload.patient_id=parseInt(a[0]); payload.patient_name=a[1]; }
    const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const d=await r.json();
    const bad=d.result==='肺炎';
    document.getElementById('report').innerHTML=
      '<span class="tagres '+(bad?'bad':'good')+'">'+(bad?'⚠️':'✅')+' '+d.result+' · 置信度 '+d.confidence+'%</span>'+
      '<div class="bar"><i style="width:'+d.confidence+'%"></i></div>'+d.report;
    lastReport={result:d.result,confidence:d.confidence,report:d.report,heat:d.heat||'',time:new Date().toLocaleString('zh-CN')};
    document.getElementById('dlbtn').style.display='inline-block';
    if(d.heat){
      const h=document.getElementById('heat'); h.src=d.heat; h.style.display='block';
      heatOn=true;
      const hb=document.getElementById('heatbtn'); hb.style.display='inline-block'; hb.textContent='🔥 隐藏热力图';
      document.getElementById('heatbar').style.display='flex';
    } else { resetHeat(); }
  }catch(e){ document.getElementById('report').textContent='请求失败：'+e; }
  btn.disabled=false; btn.textContent='开始 AI 诊断';
}

async function batchRun(){
  const files=document.getElementById('bfiles').files;
  if(!files.length){ alert('请先选择图片'); return; }
  const btn=document.getElementById('bbtn'); btn.disabled=true; btn.textContent='批量分析中…';
  const box=document.getElementById('blist'); box.innerHTML='';
  for(let i=0;i<files.length;i++){
    const f=files[i];
    const b64=await new Promise(res=>{ const r=new FileReader(); r.onload=e=>res(e.target.result); r.readAsDataURL(f); });
    try{
      const r=await fetch('/api/quick',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:b64})});
      const d=await r.json();
      const bad=d.result==='肺炎';
      box.innerHTML+='<div class="batch-item"><span class="nm">'+f.name+'</span><span class="tagres '+(bad?'bad':'good')+'" style="margin:0">'+(bad?'⚠️':'✅')+' '+d.result+' '+d.confidence+'%</span></div>';
    }catch(e){
      box.innerHTML+='<div class="batch-item"><span class="nm">'+f.name+'</span><span style="color:#be123c;font-weight:600">失败</span></div>';
    }
  }
  btn.disabled=false; btn.textContent='开始批量诊断';
}

function quick(el){ document.getElementById('q').value=el.textContent; ask(); }

async function ask(){
  const q=document.getElementById('q').value.trim(); if(!q) return;
  const box=document.getElementById('chatbox');
  box.innerHTML+='<div class="chat-row u"><div class="avatar usr">👤</div><div class="msg">'+q+'</div></div>'+
    '<div class="chat-row a" id="thinking"><div class="avatar ai">🩺</div><div class="msg">AI 思考中…</div></div>';
  box.scrollTop=box.scrollHeight;
  document.getElementById('q').value='';
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
    const d=await r.json();
    document.querySelector('#thinking .msg').textContent=d.answer;
  }catch(e){ document.querySelector('#thinking .msg').textContent='请求失败：'+e; }
  document.getElementById('thinking').id='';
  box.scrollTop=box.scrollHeight;
}

async function loadStats(){
  const r=await fetch('/api/stats'); const d=await r.json();
  countUp(document.getElementById('k1'), d.total);
  countUp(document.getElementById('k2'), d.pneumonia);
  countUp(document.getElementById('k3'), d.qa);
  countUp(document.getElementById('k5'), d.quick);
  countUp(document.getElementById('k6'), d.patients);
  countUp(document.getElementById('k4'), d.rate, true);
  if(!pieChart) pieChart=echarts.init(document.getElementById('pie'));
  pieChart.setOption({tooltip:{trigger:'item',formatter:'{b}: {c} ({d}%)'},
    legend:{bottom:0,icon:'circle',itemWidth:9,itemHeight:9,textStyle:{color:'#64748b',fontSize:12}},
    series:[{type:'pie',radius:['48%','72%'],center:['50%','44%'],avoidLabelOverlap:true,
      itemStyle:{borderRadius:8,borderColor:'#fff',borderWidth:3},
      label:{show:false},emphasis:{label:{show:true,fontSize:15,fontWeight:'bold'}},
      data:[{value:d.pneumonia||0,name:'肺炎',itemStyle:{color:'#fb7185'}},
            {value:d.normal||0,name:'正常',itemStyle:{color:'#2dd4bf'}}]}]});
  const rr=await fetch('/api/records'); const rd=await rr.json();
  const recent=rd.records.slice(0,5);
  document.getElementById('recent').innerHTML = recent.length ?
    recent.map(x=>'<div class="rec-item">'+
      '<span class="rec-ic" style="background:'+(String(x.content).indexOf('肺炎')>=0?'#fff1f2':'#ecfdf5')+'">'+
      (String(x.content).indexOf('肺炎')>=0?'⚠️':'✅')+'</span>'+
      '<div class="rec-main"><div class="rec-title">'+x.type+'</div>'+
      '<div class="rec-time">'+x.time+'</div></div>'+
      '<span class="rec-val">'+x.content+'</span></div>').join('')
    : '<div class="empty"><div class="e-ic">📭</div><div class="e-tx">暂无诊断记录</div></div>';
}

async function loadRec(){
  const r=await fetch('/api/records'); const d=await r.json();
  window.recData=d.records;
  document.getElementById('tb').innerHTML = d.records.length ?
    d.records.map((x,i)=>'<tr style="cursor:pointer" onclick="openModal('+i+')"><td style="color:#94a3b8;font-size:12.5px">'+x.time+'</td><td class="type">'+x.type+'</td><td>'+x.content+'</td></tr>').join('')
    : '<tr><td colspan="3"><div class="empty"><div class="e-ic">📋</div><div class="e-tx">暂无记录</div></div></td></tr>';
}

async function loadChart(){
  const r=await fetch('/api/stats'); const d=await r.json();
  if(!pieChart2) pieChart2=echarts.init(document.getElementById('pie2'));
  pieChart2.setOption({tooltip:{trigger:'item'},
    legend:{bottom:0,icon:'circle',itemWidth:9,itemHeight:9,textStyle:{color:'#64748b',fontSize:12}},
    series:[{type:'pie',radius:['45%','68%'],center:['50%','44%'],
      itemStyle:{borderRadius:8,borderColor:'#fff',borderWidth:3},
      data:[{value:d.pneumonia||0,name:'肺炎',itemStyle:{color:'#fb7185'}},
            {value:d.normal||0,name:'正常',itemStyle:{color:'#2dd4bf'}},
            {value:d.qa||0,name:'问答',itemStyle:{color:'#60a5fa'}}]}]});
  if(!barChart) barChart=echarts.init(document.getElementById('bar'));
  barChart.setOption({tooltip:{},grid:{left:46,right:22,top:24,bottom:32},
    xAxis:{type:'category',data:['AI诊断','检出肺炎','健康问答','快速诊断'],
      axisLine:{lineStyle:{color:'#e2e8f0'}},axisLabel:{color:'#64748b',fontSize:12}},
    yAxis:{type:'value',splitLine:{lineStyle:{color:'#f1f5f9'}},axisLabel:{color:'#94a3b8',fontSize:11}},
    series:[{type:'bar',data:[d.total,d.pneumonia,d.qa,d.quick],barWidth:38,
      itemStyle:{borderRadius:[8,8,0,0],color:new echarts.graphic.LinearGradient(0,0,0,1,[{offset:0,color:'#2dd4bf'},{offset:1,color:'#0f766e'}])}}]});
}

async function loadPat(){
  const r=await fetch('/api/patients'); const d=await r.json();
  window.patData = d.patients || [];
  const BS='padding:5px 12px;font-size:12px;border:1px solid #cbd5e1;background:#fff;border-radius:7px;cursor:pointer;color:#475569;font-family:inherit';
  const BD='padding:5px 12px;font-size:12px;border:1px solid #fecaca;background:#fef2f2;border-radius:7px;cursor:pointer;color:#be123c;font-family:inherit';
  document.getElementById('plist').innerHTML = window.patData.length ?
    window.patData.map((p,i)=>'<div class="pat-item">'+
      '<div style="display:flex;align-items:center">'+
        '<span class="pname">'+p.name+'</span>'+
        '<span style="margin-left:9px;font-size:11.5px;background:#f0fdfa;color:#0f766e;padding:2px 9px;border-radius:10px;font-weight:600">'+p.gender+' · '+p.age+'岁</span>'+
        '<span style="margin-left:auto;color:#94a3b8;font-size:11.5px">'+p.time+'</span>'+
      '</div>'+
      '<div class="pmeta">'+(p.note||'无备注')+'</div>'+
      '<div style="margin-top:10px;display:flex;gap:8px">'+
        '<button style="'+BS+'" onclick="viewPat('+i+')">📋 查看</button>'+
        '<button style="'+BS+'" onclick="editPat('+i+')">✏️ 编辑</button>'+
        '<button style="'+BD+'" onclick="delPat('+i+')">🗑 删除</button>'+
      '</div></div>').join('')
    : '<div class="empty"><div class="e-ic">👥</div><div class="e-tx">暂无患者档案</div></div>';
}

/* 查看患者：基本信息 + 历次检查报告 + 与上一次的对比说明 */
async function viewPat(i){
  const p=(window.patData||[])[i]; if(!p) return;
  let d;
  try{ d=await (await fetch('/api/patient/'+p.id)).json(); }
  catch(e){ alert('加载失败：'+e.message); return; }
  if(!d.ok){ alert(d.msg||'加载失败'); return; }

  const ex=d.exams||[];
  const head='<div style="padding:14px 16px;background:#f8fafc;border-radius:12px;margin-bottom:16px;font-size:13px;color:#475569;line-height:1.9">'+
    '<b style="color:#1e3a5f;font-size:15px">'+d.patient.name+'</b>'+
    '<span style="margin-left:10px">'+d.patient.gender+' · '+d.patient.age+' 岁</span>'+
    '<br>建档时间：'+d.patient.time+
    '<br>备注：'+(d.patient.note||'无')+'</div>';

  const cards = ex.length ? ex.slice().reverse().map(function(e){
    const bad = e.result==='肺炎';
    const dc = e.diff===null ? '#94a3b8' : (e.diff<0 ? '#0f766e' : (e.diff>0 ? '#be123c' : '#64748b'));
    const ic = e.diff===null ? '◦' : (e.diff<0 ? '↘' : (e.diff>0 ? '↗' : '→'));
    return '<div style="border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px;margin-bottom:12px">'+
      '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">'+
        '<b style="font-size:13.5px;color:#1e3a5f">'+e.time+'</b>'+
        '<span class="tagres '+(bad?'bad':'good')+'">'+e.result+'</span>'+
        '<span style="font-size:12.5px;color:#64748b">置信度 '+e.confidence+'% · 肺炎概率 '+e.pneumonia_prob+'%</span>'+
      '</div>'+
      '<div style="margin-top:8px;font-size:12.5px;color:'+dc+';font-weight:600">'+ic+' '+e.compare+'</div>'+
      '<div style="margin-top:10px;padding-top:10px;border-top:1px dashed #e2e8f0;font-size:12.5px;color:#475569;line-height:1.85;white-space:pre-wrap">'+(e.report||'（本次未生成报告）')+'</div>'+
    '</div>';
  }).join('') : '<div class="empty"><div class="e-ic">📋</div><div class="e-tx">该患者暂无检查记录</div></div>';

  document.getElementById('mTitle').textContent=d.patient.name+' · 共 '+ex.length+' 次检查';
  document.getElementById('mBody').innerHTML=head+cards;
  document.getElementById('modal').style.display='flex';
}

/* 编辑患者档案 */
function editPat(i){
  const p=(window.patData||[])[i]; if(!p) return;
  const esc=function(s){ return String(s==null?'':s).replace(/"/g,'&quot;'); };
  document.getElementById('mTitle').textContent='编辑患者 · '+p.name;
  document.getElementById('mBody').innerHTML=
    '<div class="field"><label>姓名</label><input id="e_name" value="'+esc(p.name)+'"></div>'+
    '<div class="field"><label>年龄</label><input id="e_age" value="'+esc(p.age)+'"></div>'+
    '<div class="field"><label>性别</label><select id="e_gender">'+
      '<option '+(p.gender==='男'?'selected':'')+'>男</option>'+
      '<option '+(p.gender==='女'?'selected':'')+'>女</option></select></div>'+
    '<div class="field"><label>备注</label><input id="e_note" value="'+esc(p.note)+'"></div>'+
    '<button class="btn" style="margin-top:8px" onclick="savePat('+p.id+')">保存修改</button>';
  document.getElementById('modal').style.display='flex';
}

async function savePat(pid){
  const name=document.getElementById('e_name').value.trim();
  if(!name){ alert('姓名不能为空'); return; }
  const body={name:name,
              age:document.getElementById('e_age').value,
              gender:document.getElementById('e_gender').value,
              note:document.getElementById('e_note').value};
  const r=await fetch('/api/patient/'+pid,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d=await r.json();
  if(!d.ok){ alert('保存失败'); return; }
  closeModal();
  loadPat();
  if(typeof loadDiagPatients==='function') loadDiagPatients();
}

/* 删除患者（连带其检查记录） */
async function delPat(i){
  const p=(window.patData||[])[i]; if(!p) return;
  if(!confirm('确定删除患者「'+p.name+'」？\n\n该患者名下的所有检查记录将一并删除，且无法恢复。')) return;
  const r=await fetch('/api/patient/'+p.id,{method:'DELETE'});
  const d=await r.json();
  if(!d.ok){ alert(d.msg||'删除失败'); return; }
  loadPat();
  if(typeof loadStats==='function') loadStats();
  if(typeof loadDiagPatients==='function') loadDiagPatients();
  alert('已删除患者「'+p.name+'」，同时清除 '+(d.deleted_exams||0)+' 条检查记录');
}

async function addPat(){
  const name=document.getElementById('pname').value.trim();
  if(!name){ alert('请填写姓名'); return; }
  await fetch('/api/patients',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name:name,age:document.getElementById('page').value,gender:document.getElementById('pgender').value,note:document.getElementById('pnote').value})});
  document.getElementById('pname').value=''; document.getElementById('page').value=''; document.getElementById('pnote').value='';
  loadPat();
}

function openModal(i){
  const x=window.recData[i]; if(!x) return;
  curRec=x;
  document.getElementById('mTitle').textContent=x.type+' · '+x.time;
  document.getElementById('mBody').innerHTML=
    '<div style="margin-bottom:14px"><span class="tagres '+(String(x.content).indexOf('肺炎')>=0?'bad':'good')+'">'+x.content+'</span></div>'+
    '<div style="white-space:pre-wrap;line-height:2;font-size:14px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:18px">'+(x.detail||'（无详细内容）')+'</div>';
  document.getElementById('modal').style.display='flex';
}
function closeModal(){ document.getElementById('modal').style.display='none'; }

function reportHTML(title, meta, tag, content, heat){
  return '<html><head><meta charset="utf-8"><title>'+title+'</title><style>'+
    'body{font-family:"Microsoft YaHei";padding:44px;max-width:740px;margin:0 auto;color:#0f172a;line-height:1.9}'+
    'h1{color:#0f766e;font-size:23px;border-bottom:3px solid #2dd4bf;padding-bottom:13px;margin-bottom:6px}'+
    '.meta{color:#64748b;font-size:13px;margin:14px 0}'+
    '.tag{display:inline-block;padding:7px 20px;border-radius:22px;font-weight:700;margin:12px 0;background:#f0fdfa;color:#0f766e;border:1px solid #99f6e4}'+
    '.content{white-space:pre-wrap;line-height:2;font-size:14px;background:#f8fafc;padding:22px;border-radius:12px;border:1px solid #e2e8f0;margin-top:14px}'+
    '.heat{width:100%;border-radius:12px;border:1px solid #e2e8f0;margin-top:16px}'+
    '.cap{font-size:12.5px;color:#64748b;margin-top:10px}'+
    '.foot{margin-top:32px;font-size:12px;color:#94a3b8;border-top:1px solid #e2e8f0;padding-top:15px}'+
    '</style></head><body><h1>'+title+'</h1><div class="meta">'+meta+'</div>'+
    '<div class="tag">'+tag+'</div><div class="content">'+content+'</div>'+
    (heat?'<div class="cap">AI 病灶热力图（红色为模型关注度最高的区域，仅供辅助参考）</div><img class="heat" src="'+heat+'">':'')+
    '<div class="foot">本报告由 AI 系统自动生成，仅供健康参考，不能替代医生诊断。<br>医询 AI · 端-云-智三层架构 · CNN + DeepSeek + RAG</div></body></html>';
}

function downloadModal(){
  if(!curRec) return;
  const html=reportHTML('AI 智慧医疗 · 诊断记录报告',
    '时间：'+curRec.time+'　|　类型：'+curRec.type, curRec.content, curRec.detail||'');
  const blob=new Blob([html],{type:'text/html;charset=utf-8'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);
  a.download='诊断记录_'+String(curRec.time).replace(/[: ]/g,'-')+'.html';
  a.click(); URL.revokeObjectURL(a.href);
}

function downloadReport(){
  if(!lastReport){ alert('请先完成一次诊断'); return; }
  const r=lastReport;
  const html=reportHTML('AI 智慧医疗 · 肺炎 X 光诊断报告',
    '生成时间：'+r.time, (r.result==='肺炎'?'⚠️':'✅')+' '+r.result+' · 置信度 '+r.confidence+'%', r.report, r.heat);
  const blob=new Blob([html],{type:'text/html;charset=utf-8'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);
  a.download='AI诊断报告_'+new Date().toISOString().slice(0,10)+'.html';
  a.click(); URL.revokeObjectURL(a.href);
}

/* 病情进展：历史检查纵向对比 */
let trendChart=null, progList=[];

async function loadProgress(){
  const r=await fetch('/api/exams'); const d=await r.json();
  const exams=d.exams||[];

  // 按患者聚合检查记录
  const map={};
  exams.forEach(e=>{
    const key = e.patient_id ? ('id'+e.patient_id) : (e.patient_name || 'none');
    if(!map[key]) map[key]={id:e.patient_id||0, name:e.patient_name||'未关联患者', count:0, last:e.time};
    map[key].count++;
    if(String(e.time)>String(map[key].last)) map[key].last=e.time;
  });
  progList=Object.values(map);

  document.getElementById('plist2').innerHTML = progList.length ?
    progList.map((p,i)=>'<div class="pat-item" style="cursor:pointer" onclick="showTrend('+i+')">'+
      '<div style="display:flex;align-items:center">'+
      '<span class="pname">'+p.name+'</span>'+
      '<span style="margin-left:9px;font-size:11.5px;background:#f0fdfa;color:#0f766e;padding:2px 9px;border-radius:10px;font-weight:600">'+p.count+' 次</span>'+
      '<span style="margin-left:auto;color:#94a3b8;font-size:11.5px">'+String(p.last).slice(5,16)+'</span></div></div>').join('')
    : '<div class="empty"><div class="e-ic">👥</div><div class="e-tx">暂无检查记录<br><span style="font-size:12px">在「智能诊断」关联患者后即可查看</span></div></div>';

  if(progList.length) showTrend(0);
  else {
    document.getElementById('trendsum').innerHTML='';
    document.getElementById('exams').innerHTML='<div class="empty"><div class="e-ic">🗂️</div><div class="e-tx">暂无检查记录</div></div>';
  }
}

async function showTrend(i){
  const p=progList[i]; if(!p) return;
  const qs = p.id ? ('patient_id='+p.id)
                  : ('patient_name='+encodeURIComponent(p.name==='未关联患者' ? '' : p.name));
  const r=await fetch('/api/progress?'+qs); const d=await r.json();
  renderTrend(d);
}

function renderTrend(d){
  const it=d.items||[];
  if(!trendChart) trendChart=echarts.init(document.getElementById('trend'));

  if(!it.length){
    trendChart.clear();
    document.getElementById('trendsum').innerHTML='<div class="empty"><div class="e-ic">📉</div><div class="e-tx">该患者暂无检查记录</div></div>';
    document.getElementById('exams').innerHTML='<div class="empty"><div class="e-ic">🗂️</div><div class="e-tx">暂无数据</div></div>';
    return;
  }

  const xs=it.map(x=>String(x.time).slice(5,16));
  const ys=it.map(x=>x.pneumonia_prob);

  trendChart.setOption({
    tooltip:{trigger:'axis',formatter:function(ps){
      const q=it[ps[0].dataIndex];
      return q.time+'<br/>结论：<b>'+q.result+'</b><br/>肺炎概率：<b>'+q.pneumonia_prob+'%</b>';
    }},
    grid:{left:56,right:26,top:34,bottom:46},
    xAxis:{type:'category',data:xs,boundaryGap:false,
      axisLine:{lineStyle:{color:'#e2e8f0'}},axisLabel:{color:'#64748b',fontSize:11}},
    yAxis:{type:'value',min:0,max:100,name:'肺炎概率 %',nameTextStyle:{color:'#94a3b8',fontSize:11},
      splitLine:{lineStyle:{color:'#f1f5f9'}},axisLabel:{color:'#94a3b8',fontSize:11}},
    series:[{
      type:'line',data:ys,smooth:true,symbolSize:10,
      lineStyle:{width:3,color:'#fb7185'},
      itemStyle:{color:'#fb7185',borderColor:'#fff',borderWidth:2},
      areaStyle:{color:new echarts.graphic.LinearGradient(0,0,0,1,[
        {offset:0,color:'rgba(251,113,133,.30)'},{offset:1,color:'rgba(251,113,133,.02)'}])},
      markLine:{silent:true,symbol:'none',
        data:[{yAxis:50,lineStyle:{color:'#f59e0b',type:'dashed'},
               label:{formatter:'50% 参考线',color:'#f59e0b',fontSize:10}}]}
    }]
  }, true);

  const color = d.trend==='好转' ? '#0f766e' : (d.trend==='加重' ? '#be123c' : '#475569');
  const ic    = d.trend==='好转' ? '📉' : (d.trend==='加重' ? '📈' : '➖');
  const deltaTxt = d.count>1 ? ('（较首次 '+(d.delta>0?'+':'')+d.delta+' 个百分点）') : '';

  document.getElementById('trendsum').innerHTML =
    '<div style="margin-top:14px;padding:14px 16px;background:#f8fafc;border-radius:12px;font-size:13.5px;color:#334155;line-height:1.85">'+
      '<b style="color:'+color+'">'+ic+' 趋势判定：'+d.trend+'</b>'+deltaTxt+
      '<br><span style="color:#64748b">'+d.advice+'</span>'+
    '</div>';

  document.getElementById('exams').innerHTML =
    '<table><thead><tr><th style="width:170px">时间</th><th style="width:90px">结论</th>'+
    '<th style="width:110px">置信度</th><th style="width:120px">肺炎概率</th></tr></thead><tbody>'+
    it.slice().reverse().map(x=>
      '<tr><td style="color:#94a3b8;font-size:12.5px">'+x.time+'</td>'+
      '<td><span class="tagres '+(x.result==='肺炎'?'bad':'good')+'">'+x.result+'</span></td>'+
      '<td>'+x.confidence+'%</td><td><b>'+x.pneumonia_prob+'%</b></td></tr>').join('')+
    '</tbody></table>';
}

async function loadDiagPatients(){
  try{
    const r=await fetch('/api/patients'); const d=await r.json();
    const sel=document.getElementById('diagpat');
    const cur=sel.value;
    sel.innerHTML='<option value="">不关联</option>'+
      (d.patients||[]).map(p=>'<option value="'+p.id+'|'+p.name+'">'+p.name+'（'+p.gender+' '+p.age+'岁）</option>').join('');
    sel.value=cur;
  }catch(e){}
}

(function(){
  const ids=['home','diag','batch','chat','rec','progress','chart','pat','about'];
  const i=ids.indexOf((location.hash||'').replace('#',''));
  if(i>0) go(ids[i], document.querySelectorAll('.nav div')[i]);
})();
loadStats();
loadDiagPatients();
