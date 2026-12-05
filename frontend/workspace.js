'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names = {normal:'Normal operation',damper_fault:'Damper fault',cooling_valve_fault:'Cooling valve fault',heating_valve_fault:'Heating valve fault'};
const fields = [['Supply temperature','°C',-60,100],['Outdoor temperature','°C',-60,100],['Mixed temperature','°C',-60,100],['Return temperature','°C',-60,100],['Supply fan','0 off / 1 on',0,1],['Fan speed','Command 0–1',0,1],['Outdoor damper','Command 0–1',0,1],['Cooling valve','Command 0–1',0,1],['Heating valve','Command 0–1',0,1],['Occupied','0 no / 1 yes',0,1]];
const pct = value => value == null ? 'Not measured' : (100*value).toFixed(2)+'%';
const stamp = value => value ? new Date(value).toLocaleString() : '—';
let user=null, view='area', cohort='test', mode='window', raw=[], times=[], kind='manual_window', selected=null, captureTimer=null, refreshTimer=null, pollBusy=false, epoch=0, pendingRequest=null, features=[];
function message(text,error=false){$('message').innerHTML=text?`<div class="alert ${error?'error':''}">${esc(text)}</div>`:'';}
async function api(path,body){
  const response=await fetch(path,{credentials:'same-origin',headers:body?{'Content-Type':'application/json'}:{},method:body?'POST':'GET',body:body?JSON.stringify(body):undefined});
  const data=await response.json();
  if(!response.ok){if(response.status===401 && user) reset(); throw Error(data.error||'Request failed.');}
  return data;
}
function stopCapture(){clearInterval(captureTimer);captureTimer=null;}
function reset(){epoch++;user=null;stopCapture();clearInterval(refreshTimer);raw=[];times=[];selected=null;pendingRequest=null;$('content').replaceChildren();$('navigation').replaceChildren();$('account-label').textContent='';$('message').replaceChildren();$('workspace').hidden=true;$('login-screen').hidden=false;$('password').value='';}
function title(kicker,heading,subtitle){return `<div class="title-row"><div><p class="eyebrow">${kicker}</p><h1>${heading}</h1><p>${subtitle}</p></div><span class="pill">${cohort==='test'?'Demonstration':'Genuine operation'}</span></div>`;}
function cohortControl(){return `<label>Workspace data<select id="cohort"><option value="test" ${cohort==='test'?'selected':''}>Demonstration</option><option value="genuine" ${cohort==='genuine'?'selected':''}>Genuine operation</option></select></label>`;}
function bindCohort(){if($('cohort'))$('cohort').onchange=()=>{cohort=$('cohort').value;selected=null;pendingRequest=null;stopCapture();navigate(view);};}
function note(){return cohort==='test'?'<p class="cohort-note">Demonstration inputs and reviews are kept separate from genuine operation.</p>':'';}
function table(headers,rows){return rows.length?`<div class="table-wrap"><table><thead><tr>${headers.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(v=>`<td>${esc(v)}</td>`).join('')+'</tr>').join('')}</tbody></table></div>`:'<p class="empty">No results yet.</p>';}
function options(){return '<option value="">No confirmed class</option>'+Object.entries(names).map(([k,v])=>`<option value="${k}">${v}</option>`).join('');}
async function enter(identity){
  user=identity;epoch++;$('login-screen').hidden=true;$('workspace').hidden=false;$('area-label').textContent='YOUR AREA / '+identity.area_id;$('role-badge').textContent=identity.role.toUpperCase();$('account-label').textContent=identity.email;
  const tabs=[['area','Area overview']];if(identity.role!=='occupant')tabs.push(['review','Technician feedback']);if(identity.role==='admin')tabs.push(['live','Live input & prediction'],['comparison','V0 / V1 / V2'],['operations','System details']);
  $('navigation').innerHTML=tabs.map(([id,label])=>`<button data-view="${id}">${label}</button>`).join('');
  $('navigation').querySelectorAll('button').forEach(button=>button.onclick=()=>navigate(button.dataset.view));
  await navigate(identity.role==='admin'?'live':'area');
  clearInterval(refreshTimer);refreshTimer=setInterval(async()=>{if(!user||view!=='area'||pollBusy)return;pollBusy=true;try{await refreshArea();}catch(error){message(error.message,true);}finally{pollBusy=false;}},10000);
}
async function navigate(next){
  if(!user)return;
  if(next!==view)stopCapture();view=next;epoch++;message('');
  document.querySelectorAll('[data-view]').forEach(button=>{button.classList.toggle('active',button.dataset.view===view);button.setAttribute('aria-current',button.dataset.view===view?'page':'false');});
  const ownEpoch=epoch;
  try{if(view==='area')await areaPage(ownEpoch);else if(view==='review')await reviewPage(ownEpoch);else if(view==='live'&&user.role==='admin')await livePage(ownEpoch);else if(view==='comparison'&&user.role==='admin')await comparisonPage(ownEpoch);else if(view==='operations'&&user.role==='admin')await operationsPage(ownEpoch);}catch(error){message(error.message,true);}
}
function areaCard(data){const r=data.latest;const status=r?.status||'unavailable';const heading={normal:'Air handling looks normal',attention:'Your unit needs attention',review_required:'A review is needed',unavailable:r?'Assessment unavailable':'Waiting for an assessment'}[status];return `<article class="card status-card ${status}"><span class="pill">${esc(data.area_id)}</span><h2>${heading}</h2><p>${esc(r?.message||'Your area’s latest assessment will appear here when a new input is analyzed.')}</p><small>${r?'Last assessment · '+esc(stamp(r.created)):'No assessment has been submitted.'}</small></article><article class="card"><h3>What this means for your space</h3><p class="muted">AERIS helps your building team understand the air handling unit. A technician reviews uncertain results and decides what action is appropriate.</p><p class="fine">This page refreshes every 10 seconds. It does not control the unit or measure indoor air quality.</p><span class="pill">Updated ${new Date().toLocaleTimeString()}</span></article>`;}
async function areaPage(ownEpoch){$('content').innerHTML=title('YOUR SPACE, AT A GLANCE','How is your air handling unit?','A simple view of the latest assessment for your area.')+`<div class="toolbar">${cohortControl()}<button class="quiet" id="refresh-area">Refresh</button></div>`+note()+'<div class="two-col" id="area-cards"></div>';bindCohort();$('refresh-area').onclick=()=>refreshArea().catch(e=>message(e.message,true));await refreshArea(ownEpoch);}
async function refreshArea(ownEpoch=epoch){const data=await api('/area?cohort='+cohort);if(ownEpoch!==epoch||view!=='area'||!user)return;$('area-cards').innerHTML=areaCard(data);}
async function reviewPage(ownEpoch){
  const data=await api('/area?cohort='+cohort);if(ownEpoch!==epoch||!user)return;
  $('content').innerHTML=title('TECHNICIAN WORKSPACE','Add your inspection.','Review an assessment in your area and record what you found.')+`<div class="toolbar">${cohortControl()}<button id="refresh-reviews" class="quiet">Refresh cases</button></div>`+note()+`<div class="two-col"><article class="card"><h3>Recent assessments</h3><div id="review-cases"></div></article><article class="card" id="review-form-card"><p class="empty">Select an assessment to add feedback.</p></article></div>`;
  bindCohort();$('refresh-reviews').onclick=()=>navigate('review');
  $('review-cases').innerHTML=data.cases.length?data.cases.map((r,i)=>`<button class="case-button" data-case="${i}">${esc(names[r.assessment]||'Assessment unavailable')}<small>${esc(stamp(r.created))} · ${esc(r.status.replaceAll('_',' '))}</small></button>`).join(''):'<p class="empty">No assessments yet.</p>';
  $('review-cases').querySelectorAll('button').forEach(button=>button.onclick=()=>{document.querySelectorAll('.case-button').forEach(b=>b.classList.toggle('active',b===button));renderReview(data.cases[Number(button.dataset.case)]);});
}
function renderReview(record){
  $('review-form-card').innerHTML=`<h3>Technician feedback</h3><p class="muted">${esc(names[record.assessment]||'Assessment unavailable')} · ${esc(stamp(record.created))}</p><form id="review-form"><label>Do you agree with the assessment?<select id="agreement"><option value="unsure">Unsure</option><option value="agree">Agree</option><option value="disagree">Disagree</option></select></label><label>Confirmed condition<select id="verified-class">${options()}</select></label><label>Inspection evidence<input id="provenance" maxlength="4000" placeholder="What did you inspect or verify?"></label><label>Inspection notes<textarea id="review-note" rows="4" maxlength="4000"></textarea></label><label class="check-label"><input id="independent" type="checkbox">${cohort==='test'?'This is a demonstration review.':'I independently inspected this unit.'}</label><button class="primary full" id="save-review">Save feedback</button><p id="review-status" role="status" class="fine"></p></form>`;
  $('review-form').onsubmit=async event=>{event.preventDefault();const button=$('save-review');const label=$('verified-class').value;if(label&&(!$('provenance').value.trim()||!$('independent').checked)){message('Provide inspection evidence and confirm the review type before submitting a condition.',true);return;}button.disabled=true;const ownEpoch=epoch;try{await api('/feedback',{prediction_id:record.prediction_id,feedback:{agreement:$('agreement').value,verified_class:cohort==='genuine'?(label||null):null,corrected_class:cohort==='test'?(label||null):null,provenance:$('provenance').value,note:$('review-note').value}});if(ownEpoch===epoch)$('review-status').textContent='Feedback saved and linked to this assessment.';}catch(error){message(error.message,true);}finally{button.disabled=false;}};
}
function readingFields(){return fields.map(([label,unit,min,max],j)=>`<label>${label}<small>${unit}</small><input id="sensor-${j}" type="number" min="${min}" max="${max}" step="${[4,9].includes(j)?1:.01}" value="${[16,30,25,24,1,.6,.3,.4,0,1][j]}" required></label>`).join('');}
async function livePage(ownEpoch){
  const schema=await api('/admin/input-schema');if(ownEpoch!==epoch||!user)return;features=schema.features;
  $('content').innerHTML=title('LIVE DIAGNOSTIC WORKSPACE','Change the input.<br>See the prediction.','Enter a fresh sensor window. Every run uses the trained model and saves an auditable result.')+`<div class="toolbar">${cohortControl()}<label>AHU setting<select id="setting"><option>CoolingSeason</option><option>HeatingSeason</option><option>ShoulderSeason</option><option>SZVAV</option><option>SZCAV</option><option>Unknown</option></select></label><span class="spacer"></span><span class="pill">15 minutes · 10 channels</span></div>`+note()+`<article class="card"><div class="card-heading"><h2>Your sensor input</h2><span class="pill" id="input-kind"></span></div><div class="segmented" role="group" aria-label="Input method"><button data-mode="window">Edit a 15-minute window</button><button data-mode="capture">Capture current readings</button><button data-mode="csv">Upload or paste CSV</button></div><div id="input-editor"></div><label class="check-label"><input id="context-verified" type="checkbox">Sensor mapping and AHU operating context have been independently checked (SZVAV / SZCAV only).</label><div class="input-footer"><span class="fine" id="input-help">All samples must be complete and one minute apart.</span><button id="predict" class="primary">Run prediction now →</button></div><div id="prediction-status" role="status" aria-live="polite"></div></article><div id="prediction-result"></div>`;
  bindCohort();document.querySelectorAll('[data-mode]').forEach(button=>button.onclick=()=>{stopCapture();mode=button.dataset.mode;renderEditor();});renderEditor();$('predict').onclick=runPrediction;
  if(selected)renderPrediction(selected);
}
function renderEditor(){
  document.querySelectorAll('[data-mode]').forEach(button=>button.classList.toggle('selected',button.dataset.mode===mode));
  if(mode==='window'){
    $('input-editor').innerHTML=`<details><summary>Build an editable demonstration window</summary><p class="fine">These values create a new, constant 15-minute simulated window. Edit individual minutes below to demonstrate temporal changes. This is not a recorded measurement.</p><div class="sensor-fields">${readingFields()}</div><button id="build-window" class="secondary full">Use these values for 15 demo minutes</button></details><div class="toolbar"><button id="blank-window" class="quiet">Clear to blank window</button><button id="download-input" class="quiet">Download CSV</button></div><div id="window-grid"></div><div id="input-chart"></div>`;
    $('build-window').onclick=()=>{try{if(cohort!=='test')throw Error('Switch to Demonstration before creating simulated readings.');const values=readSensors();raw=Array.from({length:15},()=>[...values]);const end=Math.floor(Date.now()/60000)*60;times=Array.from({length:15},(_,i)=>end-(14-i)*60);kind='simulated_window';pendingRequest=null;renderGrid();}catch(error){message(error.message,true);}};
    $('blank-window').onclick=()=>{raw=[];times=[];kind='manual_window';pendingRequest=null;renderGrid();};$('download-input').onclick=downloadInput;renderGrid();
  }else if(mode==='capture'){
    raw=[];times=[];kind='live_samples';pendingRequest=null;
    $('input-editor').innerHTML=`<p class="muted">Enter the current readings from your instruments. Capture one sample per minute, or start automatic capture of the values in these fields. No sensor hardware is connected to this form.</p><div class="sensor-fields">${readingFields()}</div><div class="toolbar"><button id="capture-now" class="secondary">Capture this minute</button><button id="capture-auto" class="quiet">Start one-minute capture</button></div><p><strong class="live-count" id="capture-count">0 / 15</strong><span class="fine" id="capture-status">Waiting for readings</span></p>`;
    $('capture-now').onclick=()=>capture();$('capture-auto').onclick=()=>{if(captureTimer){stopCapture();$('capture-auto').textContent='Start one-minute capture';return;}capture();captureTimer=setInterval(capture,1000);$('capture-auto').textContent='Stop capture';};
  }else{
    $('input-editor').innerHTML=`<p class="fine">Use this exact header followed by fifteen complete rows. Temperatures are °C and commands are fractions from 0 to 1.</p><pre>${esc(['time_s',...features].join(','))}</pre><label for="csv-file">Upload a CSV file</label><input id="csv-file" type="file" accept=".csv,text/csv"><p id="csv-file-status" class="fine" role="status"></p><label for="csv-input">Or paste CSV text</label><textarea id="csv-input" rows="8" spellcheck="false"></textarea>`;
    const picker=$('csv-file'),editor=$('csv-input'),status=$('csv-file-status');
    picker.onchange=async()=>{
      const file=picker.files[0];if(!file)return;
      const isCurrent=()=>$('csv-file')===picker&&picker.files[0]===file;
      pendingRequest=null;editor.value='';$('prediction-result').replaceChildren();
      status.textContent='Reading '+file.name+'…';predictionMessage('');picker.dataset.loading='true';
      try{
        if(file.size>1024*1024)throw Error('Choose a sensor CSV under 1 MB.');
        const contents=await file.text();
        if(!isCurrent())return;
        editor.value=contents;
        parseCanonicalCSV(contents,features);
        status.textContent=file.name+' loaded. Click Run prediction now.';
      }catch(error){
        if(isCurrent()){
          status.textContent=file.name+' could not be loaded as a 15-row window.';
          predictionMessage(error.message,true);
        }
      }finally{if(isCurrent()){picker.dataset.loading='false';picker.value='';}}
    };
    editor.oninput=()=>{status.textContent='';pendingRequest=null;predictionMessage('');$('prediction-result').replaceChildren();};
  }
  updateKind();
}
function predictionMessage(text,error=false){
  const target=$('prediction-status');if(!target)return;
  target.innerHTML=text?`<div class="alert ${error?'error':''}">${esc(text)}</div>`:'';
}
function updateKind(){if($('input-kind'))$('input-kind').textContent=mode==='csv'?'CSV INPUT':kind==='simulated_window'?'SIMULATED INPUT':kind==='live_samples'?'CURRENT READINGS':'MANUAL INPUT';}
function readSensors(){return fields.map(([label,,min,max],j)=>{const input=$('sensor-'+j);if(!input.value.trim()||!input.checkValidity())throw Error('Check '+label.toLowerCase()+'.');const value=Number(input.value);if(!Number.isFinite(value)||value<min||value>max)throw Error('Invalid '+label.toLowerCase()+'.');return value;});}
function capture(){try{const t=Math.floor(Date.now()/60000)*60;if(times.at(-1)===t)return;const values=readSensors();if(times.length&&t-times.at(-1)!==60){raw=[];times=[];message('A minute was missed. Capture restarted so the window stays consecutive.',true);}raw.push(values);times.push(t);if(raw.length>15){raw.shift();times.shift();}pendingRequest=null;$('capture-count').textContent=raw.length+' / 15';$('capture-status').textContent='Last captured '+new Date(t*1000).toLocaleTimeString();}catch(error){stopCapture();message(error.message,true);}}
function renderGrid(){
  if(!raw.length){raw=Array.from({length:15},()=>Array(10).fill(''));const end=Math.floor(Date.now()/60000)*60;times=Array.from({length:15},(_,i)=>end-(14-i)*60);}
  $('window-grid').innerHTML=`<div class="table-wrap"><table><thead><tr><th>Minute</th>${fields.map(([label])=>`<th>${label}</th>`).join('')}</tr></thead><tbody>${raw.map((row,i)=>`<tr><td>${i+1}</td>${row.map((value,j)=>`<td><input type="number" aria-label="Minute ${i+1} ${fields[j][0]}" min="${fields[j][2]}" max="${fields[j][3]}" step="${[4,9].includes(j)?1:.01}" data-row="${i}" data-col="${j}" value="${esc(value)}" required></td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  $('window-grid').querySelectorAll('input').forEach(input=>input.oninput=()=>{raw[Number(input.dataset.row)][Number(input.dataset.col)]=input.value===''?'':Number(input.value);pendingRequest=null;renderChart();});updateKind();renderChart();
}
function renderChart(){if(!$('input-chart'))return;if(raw.some(row=>row.some(v=>v===''||!Number.isFinite(v)))){$('input-chart').innerHTML='';return;}const values=raw.flatMap(row=>row.slice(0,4));const lo=Math.min(...values)-2,hi=Math.max(...values)+2;const classes=['supply','outdoor','mixed','return'];$('input-chart').innerHTML=`<svg class="chart" viewBox="0 0 700 170" role="img" aria-label="Temperatures across the entered fifteen-minute window"><line class="chart-grid" x1="15" y1="150" x2="685" y2="150"/>${classes.map((name,j)=>`<polyline class="${name}" points="${raw.map((r,i)=>`${15+i*670/14},${150-(r[j]-lo)/(hi-lo)*130}`).join(' ')}"/>`).join('')}</svg><div class="legend"><span>Supply</span><span>Outdoor</span><span>Mixed</span><span>Return</span></div>`;}
function validateWindow(){
  if(raw.length!==15||raw.some(row=>row.length!==10||row.some(v=>v===''||!Number.isFinite(v))))throw Error('Complete all fifteen rows before running a prediction.');
  raw.forEach((row,i)=>row.forEach((value,j)=>{
    const [label,,min,max]=fields[j];
    // Match the server's tolerance for roundoff in normalized control commands.
    const tolerance=j>=5&&j<=8?1e-6:0;
    if(value<min-tolerance||value>max+tolerance)throw Error(`Row ${i+1}: ${label} must be between ${min} and ${max}.`);
  }));
  if(raw.some(row=>row[4]!==1||row[9]!==1))throw Error('This model supports occupied operation with the supply fan on.');
}
function downloadInput(){try{validateWindow();const content=[['time_s',...features].join(','),...raw.map((r,i)=>[times[i],...r].join(','))].join('\n');const url=URL.createObjectURL(new Blob([content],{type:'text/csv'}));const a=document.createElement('a');a.href=url;a.download='aeris-'+kind+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(error){message(error.message,true);}}
async function runPrediction(){
  const button=$('predict'),ownEpoch=epoch;try{
    if(mode==='csv'){if($('csv-file').dataset.loading==='true')throw Error('Wait for the CSV file to finish loading.');const parsed=parseCanonicalCSV($('csv-input').value,features);raw=parsed.raw;times=parsed.timestamps;kind='manual_window';}
    validateWindow();stopCapture();$('prediction-result').replaceChildren();const payload={raw,timestamps:times,cohort,setting:$('setting').value,input_kind:kind,context_verified:$('context-verified').checked};const signature=JSON.stringify(payload);
    if(!pendingRequest||pendingRequest.signature!==signature)pendingRequest={signature,id:crypto.randomUUID()};
    button.disabled=true;button.textContent='Running trained models…';predictionMessage('Analyzing this input and saving the comparison…');
    const result=await api('/admin/infer',{...payload,request_id:pendingRequest.id});if(ownEpoch!==epoch||!user)return;selected=result;renderPrediction(result);predictionMessage(result.record.result.status==='error'?'The model is unavailable. No prediction was invented. Check System details.':'Assessment saved. The area overview and technician review queue are updated.',result.record.result.status==='error');
    // A completed click is a new run next time; failed transport retries keep ID.
    pendingRequest=null;
  }catch(error){predictionMessage(error.message,true);}finally{button.disabled=false;button.textContent='Run prediction now →';}
}
function comparisonTable(rows){return table(['Stage','Prediction','Confidence','Decision','Inference + load','Reference match'],rows.map(r=>[r.stage.toUpperCase(),r.available?(names[r.result.class_name]||r.result.class_name):(r.reason||'Unavailable'),r.available?pct(r.result.confidence):'—',r.available?r.result.status.replaceAll('_',' '):'Unavailable',r.seconds==null?'—':(1000*r.seconds).toFixed(1)+' ms',r.match==null?'No confirmed label':r.match?'Correct':'Incorrect']));}
function renderPrediction(data){const r=data.record,result=r.result;$('prediction-result').innerHTML=`<article class="card"><div class="card-heading"><h2>${esc(names[result.class_name]||'No valid prediction')}</h2><span class="pill">${esc(result.status.replaceAll('_',' '))}</span></div><div class="stats"><div class="stat"><small>Active learning stage</small><strong>${esc(r.model_version.toUpperCase())}</strong></div><div class="stat"><small>Model confidence</small><strong>${pct(result.confidence)}</strong></div><div class="stat"><small>Assessment saved</small><strong>${esc(new Date(r.created).toLocaleTimeString())}</strong></div></div><p class="fine">Confidence is the model’s estimate, not measured accuracy. The same input is evaluated below by each available promoted stage.</p>${comparisonTable(data.comparisons)}<details><summary>Prediction and review details</summary><pre>${esc(JSON.stringify(r,null,2))}</pre></details><button id="explain-case" class="quiet full" ${result.class_id==null?'disabled':''}>Explain this prediction</button><div id="explanation"></div></article>`;$('explain-case').onclick=async()=>{const ownEpoch=epoch;try{const explanation=await api('/explain',{prediction_id:r.prediction_id});if(ownEpoch===epoch)$('explanation').innerHTML=table(['Sensor group','Contribution'],explanation.values.map(v=>[v.group,(100*v.shapley_value).toFixed(2)+' percentage points']))+`<p class="fine">${esc(explanation.limitation)}</p>`;}catch(error){message(error.message,true);}};}
async function comparisonPage(ownEpoch){
  const [benchmark,live]=await Promise.all([api('/admin/benchmarks'),api('/admin/cases?cohort='+cohort)]);if(ownEpoch!==epoch||!user)return;
  $('content').innerHTML=title('ADMIN · MODEL COMPARISON','V0 → V1 → V2.','Source learning, confident pseudo-label adaptation, and technician-label adaptation.')+`<div class="toolbar">${cohortControl()}<button id="refresh-comparison" class="quiet">Refresh comparisons</button></div><article class="card"><h2>General model benchmarks</h2><p class="fine">${esc(benchmark.scope)}</p><label>Evaluation partition<select id="partition"><option value="source_validation">Source validation</option><option value="source_test">Source test</option><option value="target_test">Target test · retrospective</option></select></label><div id="benchmark-table"></div><p class="fine">Measured ${esc(benchmark.measured_at||'date unavailable')}. These scores do not change when you submit a new input.</p></article><article class="card"><h2>Cases run in this workspace</h2>${note()}<p class="fine">${esc(live.scope)}</p>${table(['Stage','Matched labelled cases','Accuracy','Macro precision','Macro recall','Macro F1'],live.aggregate.map(r=>[r.stage.toUpperCase(),r.labelled_cases,pct(r.accuracy),pct(r.macro_precision),pct(r.macro_recall),pct(r.macro_f1)]))}<label>Select a submitted case<select id="case-select"><option value="">Choose a case</option>${live.cases.map((c,i)=>`<option value="${i}">${esc(stamp(c.record.created))} · ${esc(c.record.prediction_id.slice(0,8))} · ${esc(c.input_kind)}</option>`).join('')}</select></label><div id="case-table"></div></article>`;
  bindCohort();$('refresh-comparison').onclick=()=>navigate('comparison');const renderBench=()=>{$('benchmark-table').innerHTML=table(['Stage','Windows','Accuracy','Macro precision','Macro recall','Macro F1','Calibration error'],benchmark.rows.filter(r=>r.partition===$('partition').value).sort((a,b)=>a.stage.localeCompare(b.stage)).map(r=>[r.stage.toUpperCase(),r.windows,pct(r.accuracy),pct(r.macro_precision),pct(r.macro_recall),pct(r.macro_f1),pct(r.ece)]));};$('partition').onchange=renderBench;renderBench();
  $('case-select').onchange=()=>{const i=$('case-select').value;if(i===''){$('case-table').innerHTML='';return;}const c=live.cases[Number(i)];$('case-table').innerHTML=comparisonTable(c.comparisons.map(r=>({...r,match:r.available&&c.reference_label?r.result.class_name===c.reference_label:null})))+`<p class="fine">Reference: ${esc(c.reference_label?names[c.reference_label]:'No confirmed label — accuracy/F1 cannot be measured for this case.')}</p><details><summary>Input and saved audit</summary><pre>${esc(JSON.stringify(c,null,2))}</pre></details>`;};
}
async function operationsPage(ownEpoch){
  const result=await Promise.allSettled([api('/readyz'),api('/learning'),api('/summary'),api('/evidence'),api('/monitoring')]);if(ownEpoch!==epoch||!user)return;
  $('content').innerHTML=title('ADMIN · SYSTEM DETAILS','Behind the assessment.','Model availability, learning activity, evidence, and operational metrics.')+'<button id="refresh-operations" class="quiet">Refresh system details</button>'+['Model readiness','Learning lifecycle','Feedback metrics','Evaluation and assurance','Monitoring'].map((name,i)=>`<article class="card"><h3>${name}</h3><pre>${esc(JSON.stringify(result[i].status==='fulfilled'?result[i].value:{error:result[i].reason.message},null,2))}</pre></article>`).join('');$('refresh-operations').onclick=()=>navigate('operations');
}
$('login-form').onsubmit=async event=>{event.preventDefault();$('login-button').disabled=true;$('login-message').textContent='Signing in…';try{const identity=await api('/auth/login',{email:$('email').value.trim(),password:$('password').value});$('password').value='';await enter(identity);}catch(error){$('login-message').textContent=error.message;}finally{$('login-button').disabled=false;}};
$('signout').onclick=async()=>{try{await api('/auth/logout',{});reset();$('login-message').textContent='You have signed out.';}catch(error){message('Sign-out failed. Please retry before leaving this computer.',true);}};
(async()=>{try{const config=await api('/auth/config');$('login-message').textContent=config.configured?'Secure sign-in is ready.':'Supabase configuration is pending. Sign-in will be enabled after project setup.';if(config.configured){try{await enter(await api('/auth/me'));}catch{}}}catch(error){$('login-message').textContent=error.message;}})();
