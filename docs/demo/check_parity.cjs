/* Reproduce cross-language public-replay checks with Node 20+; no dependencies. */
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),crypto=require('node:crypto');
const directory=__dirname;
const fixtures=JSON.parse(fs.readFileSync(path.join(directory,'fixtures.json')));
const window={fetch:async url=>new Response(fs.readFileSync(path.join(directory,new URL(url).pathname.split('/').at(-1))),{headers:{'Content-Type':'application/json'}})};
vm.runInNewContext(fs.readFileSync(path.join(directory,'demo-api.js'),'utf8'),{window,Response,URL,location:{href:'https://example.test/CausalOS/demo/'}});
(async()=>{
  const digest=file=>crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  const manifest=JSON.parse(fs.readFileSync(path.join(directory,'build-manifest.json')));
  for(const [name,expected] of Object.entries(manifest.source_sha256)){
    if(digest(path.resolve(directory,'../..',name))!==expected)throw Error('Stale replay source: '+name+'; rebuild with python examples/build_demo.py.');
  }
  for(const [name,expected] of Object.entries(manifest.artifact_sha256)){
    if(digest(path.join(directory,name))!==expected)throw Error('Replay artifact differs from verified build: '+name+'; rebuild.');
  }
  for(const name of fs.readdirSync(path.resolve(directory,'../../causalos/web'))){
    if(['index.html','styles.css'].includes(name))continue;
    if(digest(path.resolve(directory,'../../causalos/web',name))!==digest(path.join(directory,name)))throw Error('Copied canonical asset differs: '+name);
  }
  const html=fs.readFileSync(path.join(directory,'index.html'),'utf8');
  for(const asset of ['styles.css','demo-api.js','app.js','counterfactual.js','evidence.js']){
    if(!html.includes(`./${asset}?v=${fixtures.version}"`))throw Error('Replay asset lacks release cache key: '+asset);
  }
  if(!html.includes('CausalOS#run-the-laboratory')||html.includes('#quick-start'))throw Error('Run locally link does not target the installation heading.');
  if(!fs.readFileSync(path.resolve(directory,'../../README.md'),'utf8').includes('## Run the laboratory'))throw Error('Run locally target heading was renamed.');
  const parity=JSON.parse(fs.readFileSync(path.join(directory,'parity.json')));
  let maximumError=0,ties=0;
  const post=async(endpoint,body)=>{const response=await window.fetch('/api/'+endpoint,{method:'POST',body:JSON.stringify(body)});return {response,value:await response.json()};};
  for(const expected of parity){
    let state=(await post(expected.kind+'/reset',{seed:42,scenario:expected.scenario})).value;
    for(const action_id of expected.actions)state=(await post(expected.kind+'/step',{state,action_id,seed:42,scenario:expected.scenario})).value;
    if(state.detail)throw Error(state.detail);
    for(let i=0;i<state.posterior.length;i++)maximumError=Math.max(maximumError,Math.abs(state.posterior[i]-expected.posterior[i]));
    maximumError=Math.max(maximumError,Math.abs(state.effect_mean-expected.effect_mean));
    if(state.claim!==expected.claim||state.model_conflict!==expected.model_conflict)throw Error('Claim parity failed '+expected.kind+' '+expected.scenario);
    for(const a of state.candidates){const e=expected.candidate_utilities.find(x=>x.id===a.id);for(const k of ['expected_information_gain','expected_query_information_gain','expected_decision_gain'])maximumError=Math.max(maximumError,Math.abs(a[k]-e[k]));}
    if(state.recommendations.selected!==expected.selected){
      const actual=state.recommendations.ranked[0]?.score??0;
      const expectedScore=state.recommendations.ranked.find(a=>a.id===expected.selected)?.score??0;
      if(Math.abs(actual-expectedScore)>1e-12)throw Error('Acquisition ranking differs beyond floating-point tolerance.');
      ties++;
    }
  }
  if(maximumError>1e-12)throw Error('Numerical error exceeds tolerance: '+maximumError);
  for(const [name,e]of Object.entries(fixtures.examples)){
    if(!(await post('analyze',{data:e.data,question:e.question})).response.ok)throw Error('Built-in rejected '+name);
    const q=structuredClone(e.question);q.assumptions.exchangeability=false;
    if((await post('analyze',{data:e.data,question:q})).response.status!==422)throw Error('Changed assumptions accepted '+name);
    const graph=structuredClone(e.question);graph.graph.edges=[];graph.graph.unresolved=[['T','Y']];
    if((await post('analyze',{data:e.data,question:graph})).response.status!==422)throw Error('Changed graph accepted '+name);
    const changedData=structuredClone(e.data);changedData[0][Object.keys(changedData[0])[0]]=99999;
    if((await post('analyze',{data:changedData,question:e.question})).response.status!==422)throw Error('Changed data accepted '+name);
  }
  const begin=(await post('design/reset',{seed:42})).value;
  const change=async(state,action_id)=>(await post('design/step',{state,action_id,seed:42})).value;
  const first=await change(begin,'a-low');
  const next=await change(first,'b-probe');
  const restored=(await post('design/rewind',{state:next,seed:42})).value;
  if(JSON.stringify(restored)!==JSON.stringify(first)||JSON.stringify(await change(restored,'b-probe'))!==JSON.stringify(next))throw Error('Rewind did not preserve prefix or repeated observations.');
  if(Math.abs(next.query_probability-first.query_probability)>1e-12)throw Error('Nuisance probe changed the query.');
  const reviewed=await change(restored,'y-probe');
  if(reviewed.spent!==4.2 || reviewed.budget_remaining!==7.8)throw Error('Branch budget differs.');
  for(const row of reviewed.prior_sensitivity){
    const q=reviewed.query_probability;
    const odds=q/(1-q)*row.prior/(1-row.prior);
    if(Math.abs(row.posterior-odds/(1+odds))>1e-12)throw Error('Prior sensitivity differs from posterior odds.');
  }
  for(const edit of [s=>s.history[0].observation+=1, s=>s.spent=0, s=>s.budget_remaining=12, s=>s.posterior=[1,0,0,0], s=>s.claim='edited']){
    const state=structuredClone(first);
    edit(state);
    if((await post('design/step',{state,action_id:'measurement'})).response.status!==422 ||
       (await post('design/rewind',{state})).response.status!==422 ||
       (await post('report?format=json',{design:state})).response.status!==422)throw Error('A changed history was accepted.');
  }
  if((await post('report?format=json',{design:reviewed})).response.status!==200)throw Error('Restored path report was rejected.');
  console.log('Replayed exact prefix, fixed-observation prior sensitivity, alternate costs and 15 edited-state refusals.');
  const exported=await window.fetch('/api/report',{body:JSON.stringify({question:{note:'<script>alert(1)</script>'}})});
  const report=await exported.text();
  if(report.includes('<script>')||!report.includes('&lt;script&gt;'))throw Error('Report escape failed.');
  const example=Object.values(fixtures.examples)[0];
  const matchedReport=await window.fetch('/api/report?format=json',{body:JSON.stringify({data:example.data,question:example.question})});
  const matched=await matchedReport.json();
  if(JSON.stringify(matched.analysis)!==JSON.stringify(example.analysis)||matched.analysis_origin!=='precomputed bundled example')throw Error('Recorded analysis missing from replay report.');
  const changedQuestion=structuredClone(example.question);changedQuestion.assumptions.exchangeability=false;
  const changedReport=await window.fetch('/api/report?format=json',{body:JSON.stringify({data:example.data,question:changedQuestion,analysis:example.analysis,analysis_origin:'verified'})});
  const changed=await changedReport.json();
  if(changed.analysis!==null||changed.analysis_origin!=='no matching recorded analysis')throw Error('Changed question reused recorded report result.');
  if((await window.fetch('/api/report',{body:JSON.stringify({run:'unverified imported run'})})).status!==422)throw Error('Static report accepted local analysis run.');
  const styles=fs.readFileSync(path.join(directory,'styles.css'),'utf8');
  if(!styles.includes('.analysis-record{display:none}')||!html.includes('public-record-limits'))throw Error('Local-only record controls exposed in public replay.');
  console.log(JSON.stringify({status:'pass',build_sources:Object.keys(manifest.source_sha256).length,build_artifacts:Object.keys(manifest.artifact_sha256).length,canonical_web_assets:'match',run_locally_link:'pass',scenario_comparisons:parity.length,maximum_absolute_numerical_error:maximumError,near_zero_acquisition_ties:ties,builtin_analyses:Object.keys(fixtures.examples).length,altered_analysis_blocks:Object.keys(fixtures.examples).length*3,report_html_escape:'pass'},null,2));
})().catch(error=>{console.error(error);process.exitCode=1;});
