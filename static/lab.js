const $ = s => document.querySelector(s)
const families = ['Ring','Blur','Checker']
const form = $('form')
const offline = window.bundle
const options = names => names.map((x,i)=>`<option value="${i}">${x}</option>`).join('')
form.source.innerHTML = form.elements.target.innerHTML = options(families)
form.seed.innerHTML = options(Array.from({length:10},(_,i)=>i))
$('#slot').innerHTML = options(Array.from({length:90},(_,i)=>`Sample ${String(i+1).padStart(2,'0')} / 90`))
if(offline){
  form.seed.innerHTML=options([0])
  $('#slot').innerHTML=options(['Sample 01','Sample 02','Sample 46','Sample 47'])
  $('.status').innerHTML='<i></i> Offline demo'
}
const pct = x => (100*x).toFixed(1)+'%'
const fixed = x => x.toFixed(3)
const label = x => x?'Altered':'Unaltered'
const save = $('#export')
let current, requestID=0
function render(d){
  $('#truth').textContent='Actual · '+label(d.actual)
  const names=['Original','Heatmap','Keep only','Erase']
  const captions=[pct(d.confidence),'8 × 8 grid',pct(d.keep),pct(d.erase)]
  $('#gallery').innerHTML=names.map((title,i)=>`<figure><div class="frame"><img alt="${title} drawing" src="${d.images[[0,0,1,2][i]]}">${i===1?'<div id="map"></div>':''}</div><figcaption>${title}<span>${captions[i]}</span></figcaption></figure>`).join('')
  $('#hint').textContent='Select a heatmap patch to inspect its score.'
  const order=d.scores.map((_,i)=>i).sort((a,b)=>d.scores[b]-d.scores[a])
  d.scores.forEach((score,i)=>{
    const rank=order.indexOf(i)+1
    const btn=document.createElement('button')
    const color=rank<=4?'#d52c22de':rank<=10?'#ff7227d9':rank<=16?'#ffd661bd':rank<=32?'#16b99d80':'#103f745e'
    btn.style.background=color
    const info=`Patch ${i+1} · Rank ${rank} · Confidence drop ${score.toPrecision(4)} · ${d.selected.includes(i)?'Selected':'Excluded'}`
    btn.setAttribute('aria-label',info)
    btn.onfocus=btn.onclick=btn.onmouseenter=()=>$('#hint').textContent=info
    $('#map').append(btn)
  })
  const bar=(title,x)=>`<small>${title}</small><b>${pct(x)}</b><div class="track"><div style="width:${pct(x)}"></div></div>`
  $('#metrics').innerHTML=`<div class="card"><small>Faithfulness · F(x)</small><big>${fixed(d.faith)}</big><small>Random baseline &nbsp; ${fixed(d.random)} &nbsp; · &nbsp; 5 draws</small></div>
  <div class="card"><small>Model prediction</small><big>${label(d.predicted)}</big><small>${pct(d.confidence)} confidence &nbsp; · &nbsp; ${d.actual===d.predicted?'Correct':'Incorrect'}</small></div>
  <div class="card">${bar('Keep confidence',d.keep)}${bar('Erase confidence',d.erase)}</div>`
}
async function load(){
  const id=++requestID
  save.disabled=true
  const params=new URLSearchParams(new FormData(form))
  params.set('slot',$('#slot').value)
  $('#truth').textContent='Computing…'
  $('#gallery').style.opacity=.4
  $('#metrics').innerHTML=''
  try{
    const d=offline ? offline.samples[[params.get('source'),params.get('target'),params.get('budget'),params.get('fill'),params.get('slot')]] : await (await fetch('/sample?'+params)).json()
    if(id!==requestID)return
    current=d
    render(d)
    $('#gallery').style.opacity=1
    save.disabled=false
  }catch{
    if(id===requestID){
      $('#truth').textContent='Could not load sample. Check the server and retry.'
      $('#gallery').innerHTML=''
    }
  }
}
save.onclick=()=>{
  const a=document.createElement('a')
  const obj={...current,trainingFamily:families[current.source],testFamily:families[current.target]}
  a.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}))
  a.download=`sample-${obj.trainingFamily}-${obj.testFamily}-${obj.seed}-${obj.index}.json`
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
form.onchange=$('#slot').onchange=load
$('#swap').onclick=()=>{
  const t=form.elements.target
  ;[form.source.value,t.value]=[t.value,form.source.value]
  load()
}
for(const [id,n] of [['#prev',-1],['#next',1]])$(id).onclick=()=>{
  const count=$('#slot').length
  $('#slot').value=(+$('#slot').value+n+count)%count
  load()
}
load()

// Published means from the supplied paper, Table II and report Table 4.
const reference=[
 [1,1,.5,.240,.002,-.171,.480,0],
 [.5,.985,0,.085,.012,-.001,.164,-.005,.155,.012,-.35,.05],
 [.5,.603,0,.008,.002,-.001,.016,0,.232,.002,-.03,.01],
 [1,1,.5,.490,.005,-.138,.978,-.002,.002,.007,0,.01],
 [1,1,.5,.492,.004,-.118,.980,-.004],
 [.5,.004,0,.498,.004,-.174,.994,-.002,-.006,.005,-1.01,.01],
 [.5,1,0,.002,0,0,.002,-.001,.097,.003,-.02,0],
 [.5,.505,0,.001,0,0,.002,0,.098,.003,-.01,0],
 [1,1,.5,.099,.003,-.224,.267,.070]
].map(([accuracy,auc,rate,faith,f,random,comp,suff,cgfd,c,fadi,a],i)=>({
 source:families[Math.floor(i/3)],target:families[i%3],accuracy,auc,rate,faith,random,comp,suff,cgfd,fadi,
 delta:1-accuracy,sd:{faith:f,cgfd:c,fadi:a}
}))
const setting=$('#setting')
function table(rows,columns){
  return '<table><thead><tr><th>Train → Test</th>'+Object.keys(columns).map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(r=>`<tr class="${r.source===r.target?'id':''}"><td>${r.source} → ${r.target}</td>`+
    Object.values(columns).map(key=>{
      let val=['accuracy','rate','delta'].includes(key)?pct(r[key]):fixed(r[key])
      if(['faith','cgfd','fadi'].includes(key))val+=' ± '+fixed(r.sd[key])
      return '<td>'+val+'</td>'
    }).join('')+'</tr>').join('')+'</tbody></table>'
}
async function showResults(){
  const key=setting.value, paper=key==='paper'
  const rows=paper?reference:offline?offline.results[key].rows:(await (await fetch('/results/'+key+'.json')).json()).rows
  if(key!==setting.value)return
  $('#note').textContent=(paper?'Reported values from the paper.':'Computed locally on reconstructed drawings.')+' Means over 10 splits ± sample SD where shown. Shaded rows use the training family.'
  $('#csv').style.display=paper?'none':'flex'
  $('#csv').href=offline?'data:text/csv;charset=utf-8,'+encodeURIComponent(offline.csv[key]):'/results/'+key+'.csv'
  $('#csv').download=key+'.csv'
  $('#table').innerHTML=table(rows,{Accuracy:'accuracy',AUC:'auc','Altered rate':'rate',Faithfulness:'faith',Random:'random',Comp:'comp',Suff:'suff'})
  $('#loss').innerHTML=table(rows.filter(r=>r.source!==r.target),{'Accuracy drop':'delta',CGFD:'cgfd',FADI:'fadi'})
}
setting.onchange=showResults
document.querySelectorAll('nav button').forEach((btn,i)=>btn.onclick=async()=>{
  $('.active').classList.remove('active')
  btn.classList.add('active')
  document.querySelectorAll('section').forEach((s,j)=>s.hidden=i!==j)
  if(i!==1)return
  const keys=offline?Object.keys(offline.results):await (await fetch('/results')).json()
  const prev=setting.value
  setting.innerHTML=keys.map(k=>`<option value="${k}">Local · ${k.replace('-',' · ')}%</option>`).join('')+'<option value="paper">Paper · mean · 25%</option>'
  setting.value=prev || (keys.includes('mean-25')?'mean-25':'paper')
  showResults()
})
