
'use strict';
/* ================= Q-learning gridworld ================= */
var ROWS=9, COLS=9, MAX_STEPS=200;
var ACTIONS=[[-1,0],[1,0],[0,-1],[0,1]]; /* up down left right */
var ARROWS=['<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="transform:rotate(0deg)"><path d="M12 20V5M5 12l7-7 7 7"/></svg>','<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="transform:rotate(180deg)"><path d="M12 20V5M5 12l7-7 7 7"/></svg>','<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="transform:rotate(-90deg)"><path d="M12 20V5M5 12l7-7 7 7"/></svg>','<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="transform:rotate(90deg)"><path d="M12 20V5M5 12l7-7 7 7"/></svg>'];
var LS_KEY='tousi119-rl-lab-v1';

function defaultLayout(){
  return {
    start:[8,0], goal:[0,8],
    walls:[[2,2],[2,3],[2,4],[4,5],[5,5],[6,5],[6,2],[6,3],[1,6],[7,6]],
    pits:[[4,2],[3,6],[6,7]]
  };
}
var layout=defaultLayout();
var params={alpha:0.1,gamma:0.95,epsilon:0.3,decay:true,seed:42};
var Q=null, agent=null, stats=null, rewards=[];
var tool='none', liveTimer=null, rngState=42;

function rng(){ /* mulberry32 — seeded, reproducible */
  rngState|=0; rngState=(rngState+0x6D2B79F5)|0;
  var t=Math.imul(rngState^(rngState>>>15),1|rngState);
  t=(t+Math.imul(t^(t>>>7),61|t))^t;
  return ((t^(t>>>14))>>>0)/4294967296;
}
function key(r,c){return r+','+c;}
function cellType(r,c){
  if(layout.start[0]===r&&layout.start[1]===c) return 'start';
  if(layout.goal[0]===r&&layout.goal[1]===c) return 'goal';
  if(layout.walls.some(function(w){return w[0]===r&&w[1]===c;})) return 'wall';
  if(layout.pits.some(function(p){return p[0]===r&&p[1]===c;})) return 'pit';
  return 'empty';
}
function freshQ(){
  var q=[];
  for(var r=0;r<ROWS;r++){ q.push([]); for(var c=0;c<COLS;c++) q[r].push([0,0,0,0]); }
  return q;
}
function freshStats(){ return {episodes:0,totalSteps:0,goals:0,pits:0,timeouts:0,epReward:0,epSteps:0}; }
function resetLearning(reseed){
  Q=freshQ(); stats=freshStats(); rewards=[];
  agent={r:layout.start[0],c:layout.start[1]};
  if(reseed!==false) rngState=(params.seed|0)||42;
  save(); render();
}
function effectiveEpsilon(){
  if(!params.decay) return params.epsilon;
  return Math.max(0.02, params.epsilon*Math.pow(0.995,stats.episodes));
}
function chooseAction(r,c,epsilon){
  if(rng()<epsilon) return Math.floor(rng()*4);
  var best=0;
  for(var a=1;a<4;a++) if(Q[r][c][a]>Q[r][c][best]) best=a;
  /* break ties randomly so an untrained agent does not march into one wall forever */
  var ties=[0,1,2,3].filter(function(a){return Q[r][c][a]===Q[r][c][best];});
  return ties[Math.floor(rng()*ties.length)];
}
function stepOnce(epsilonOverride){
  var eps=(epsilonOverride===undefined)?effectiveEpsilon():epsilonOverride;
  var r=agent.r,c=agent.c;
  var a=chooseAction(r,c,eps);
  var nr=r+ACTIONS[a][0], nc=c+ACTIONS[a][1];
  var reward, done=false, outcome=null;
  if(nr<0||nr>=ROWS||nc<0||nc>=COLS||cellType(nr,nc)==='wall'){
    reward=-5; nr=r; nc=c; /* bump: stay put */
  }else{
    var t=cellType(nr,nc);
    if(t==='goal'){ reward=100; done=true; outcome='goal'; }
    else if(t==='pit'){ reward=-50; done=true; outcome='pit'; }
    else reward=-1;
  }
  var maxNext=done?0:Math.max.apply(null,Q[nr][nc]);
  Q[r][c][a]+=params.alpha*(reward+params.gamma*maxNext-Q[r][c][a]);
  agent={r:nr,c:nc};
  stats.totalSteps++; stats.epSteps++; stats.epReward+=reward;
  if(!done&&stats.epSteps>=MAX_STEPS){ done=true; outcome='timeout'; }
  if(done){
    stats.episodes++; rewards.push(stats.epReward);
    if(outcome==='goal') stats.goals++;
    else if(outcome==='pit') stats.pits++;
    else stats.timeouts++;
    var finished={reward:stats.epReward,steps:stats.epSteps,outcome:outcome};
    stats.epReward=0; stats.epSteps=0;
    agent={r:layout.start[0],c:layout.start[1]};
    return finished;
  }
  return null;
}
function trainEpisodes(n){
  n=Math.floor(Number(n));
  if(!(n>=1&&n<=100000)) return {ok:false,error:'Episodes must be between 1 and 100,000.'};
  var before=avg(rewards.slice(-50));
  for(var i=0;i<n;i++){ while(!stepOnce()){ /* run to episode end */ } }
  save(); render();
  return {ok:true,episodes:stats.episodes,avgBefore:before,avgAfter:avg(rewards.slice(-50))};
}
function greedyRun(){
  var savedAgent={r:agent.r,c:agent.c};
  var savedEp={reward:stats.epReward,steps:stats.epSteps};
  agent={r:layout.start[0],c:layout.start[1]};
  stats.epReward=0; stats.epSteps=0;
  var path=[[agent.r,agent.c]], finished=null, guard=0;
  /* greedy evaluation must not learn: snapshot Q rows it touches by disabling alpha */
  var savedAlpha=params.alpha; params.alpha=0;
  while(!finished&&guard++<MAX_STEPS+5){
    finished=stepOnce(0);
    path.push([agent.r,agent.c]);
  }
  params.alpha=savedAlpha;
  /* undo episode bookkeeping from the evaluation run */
  stats.episodes--; rewards.pop();
  if(finished&&finished.outcome==='goal') stats.goals--;
  else if(finished&&finished.outcome==='pit') stats.pits--;
  else if(finished) stats.timeouts--;
  stats.totalSteps-=finished?finished.steps:0;
  agent=savedAgent; stats.epReward=savedEp.reward; stats.epSteps=savedEp.steps;
  render();
  return {ok:true,outcome:finished?finished.outcome:'timeout',steps:finished?finished.steps:MAX_STEPS,
          reward:finished?finished.reward:0,path:path};
}
function avg(arr){ return arr.length?arr.reduce(function(s,x){return s+x;},0)/arr.length:0; }
function setCell(r,c,newTool){
  if(r<0||r>=ROWS||c<0||c>=COLS) return {ok:false,error:'Cell is outside the board.'};
  var cur=cellType(r,c);
  if(newTool==='wall'||newTool==='pit'){
    if(cur==='start') return {ok:false,error:'Cannot place a '+newTool+' on the start cell. Move the start first.'};
    if(cur==='goal') return {ok:false,error:'Cannot place a '+newTool+' on the goal cell. Move the goal first.'};
    layout.walls=layout.walls.filter(function(w){return !(w[0]===r&&w[1]===c);});
    layout.pits=layout.pits.filter(function(p){return !(p[0]===r&&p[1]===c);});
    (newTool==='wall'?layout.walls:layout.pits).push([r,c]);
  }else if(newTool==='goal'||newTool==='start'){
    var other=newTool==='goal'?'start':'goal';
    if(cur===other) return {ok:false,error:'Goal and start cannot share a cell.'};
    layout.walls=layout.walls.filter(function(w){return !(w[0]===r&&w[1]===c);});
    layout.pits=layout.pits.filter(function(p){return !(p[0]===r&&p[1]===c);});
    layout[newTool]=[r,c];
  }else if(newTool==='erase'){
    if(cur==='start'||cur==='goal') return {ok:false,error:'The '+cur+' cannot be erased — move it instead.'};
    layout.walls=layout.walls.filter(function(w){return !(w[0]===r&&w[1]===c);});
    layout.pits=layout.pits.filter(function(p){return !(p[0]===r&&p[1]===c);});
  }else return {ok:false,error:'Unknown tool.'};
  stopLive(); resetLearning(false);
  return {ok:true};
}
function setParams(p){
  if(p.alpha!==undefined){ var a=Number(p.alpha); if(!(a>0&&a<=1)) return {ok:false,error:'α must be in (0, 1].'}; params.alpha=a; }
  if(p.gamma!==undefined){ var g=Number(p.gamma); if(!(g>=0&&g<1)) return {ok:false,error:'γ must be in [0, 1).'}; params.gamma=g; }
  if(p.epsilon!==undefined){ var e=Number(p.epsilon); if(!(e>=0&&e<=1)) return {ok:false,error:'ε must be in [0, 1].'}; params.epsilon=e; }
  if(p.decay!==undefined) params.decay=!!p.decay;
  if(p.seed!==undefined){ var s=Math.floor(Number(p.seed)); if(!isFinite(s)) return {ok:false,error:'Seed must be a whole number.'}; params.seed=s; }
  save(); syncControls(); renderStats();
  return {ok:true};
}

/* ================= Persistence ================= */
function save(){
  try{ localStorage.setItem(LS_KEY,JSON.stringify({layout:layout,params:params,Q:Q,stats:stats,rewards:rewards.slice(-2000)})); }catch(e){}
}
function load(){
  try{
    var raw=localStorage.getItem(LS_KEY);
    if(raw){
      var d=JSON.parse(raw);
      if(d&&d.layout&&d.Q&&d.stats&&Array.isArray(d.rewards)){
        layout=d.layout; params=Object.assign(params,d.params); Q=d.Q; stats=d.stats; rewards=d.rewards;
        agent={r:layout.start[0],c:layout.start[1]}; rngState=(params.seed|0)||42;
        return;
      }
    }
  }catch(e){}
  resetLearning(true);
}

/* ================= Rendering ================= */
function el(id){return document.getElementById(id);}
function heatColor(v,min,max){
  if(max<=min) return '';
  var t=(v-min)/(max-min); /* 0 bad -> 1 good */
  var rC=Math.round(246-(246-160)*t), gC=Math.round(217-(217-225)*t), bC=Math.round(212-(212-180)*t);
  return 'rgb('+rC+','+gC+','+bC+')';
}
function renderBoard(){
  var showPolicy=el('showPolicy').checked, showHeat=el('showHeat').checked;
  var maxQ=-Infinity,minQ=Infinity,r,c;
  for(r=0;r<ROWS;r++)for(c=0;c<COLS;c++){
    var m=Math.max.apply(null,Q[r][c]);
    if(m>maxQ)maxQ=m; if(m<minQ)minQ=m;
  }
  var html='';
  for(r=0;r<ROWS;r++)for(c=0;c<COLS;c++){
    var t=cellType(r,c), isAgent=(agent.r===r&&agent.c===c);
    var content='', style='';
    if(t==='goal') content='<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 2.6l2.9 5.9 6.5.9-4.7 4.6 1.1 6.5L12 17.4l-5.8 3.1 1.1-6.5L2.6 9.4l6.5-.9z"/></svg>';
    else if(t==='pit') content='<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" aria-hidden="true"><path d="M5 5l14 14M19 5L5 19"/></svg>';
    else if(t==='wall') content='';
    else if(t==='start') content='S';
    if(showHeat&&t!=='wall') style='background:'+heatColor(Math.max.apply(null,Q[r][c]),minQ,maxQ)+';';
    if(showPolicy&&t!=='wall'&&t!=='goal'&&t!=='pit'&&stats.episodes>0){
      var best=0; for(var a=1;a<4;a++) if(Q[r][c][a]>Q[r][c][best]) best=a;
      if(Q[r][c][best]!==0) content=ARROWS[best];
      else if(t==='start') content='S';
    }
    if(isAgent) content='<span class="agentdot" title="Agent"></span>';
    html+='<div class="cell '+t+(isAgent?' agent':'')+'" data-r="'+r+'" data-c="'+c+'" style="'+style+'" role="gridcell" title="('+r+','+c+') '+t+' · best Q '+Math.max.apply(null,Q[r][c]).toFixed(1)+'">'+content+'</div>';
  }
  var board=el('board');
  board.style.gridTemplateColumns='repeat('+COLS+',1fr)';
  board.innerHTML=html;
}
function renderStats(){
  var last50=rewards.slice(-50), first50=rewards.slice(0,50);
  var items=[
    ['Episodes',stats.episodes.toLocaleString('en-IN')],
    ['Total steps',stats.totalSteps.toLocaleString('en-IN')],
    ['Goals reached',stats.goals.toLocaleString('en-IN')],
    ['Pit falls',stats.pits.toLocaleString('en-IN')],
    ['Avg reward (last 50)',rewards.length?avg(last50).toFixed(1):'—'],
    ['Avg reward (first 50)',rewards.length?avg(first50).toFixed(1):'—'],
    ['Current ε',effectiveEpsilon().toFixed(3)],
    ['This episode',stats.epSteps+' steps · '+stats.epReward]
  ];
  el('stats').innerHTML=items.map(function(it){
    return '<div class="stat"><div class="v">'+it[1]+'</div><div class="k">'+it[0]+'</div></div>';
  }).join('');
}
function drawChart(){
  var canvas=el('chart');
  var ctx=null;
  try{ ctx=canvas.getContext('2d'); }catch(e){}
  if(!ctx) return;
  var W=canvas.width,H=canvas.height,pad=44;
  ctx.clearRect(0,0,W,H);
  ctx.font='12px sans-serif'; ctx.fillStyle='#5d7268';
  if(!rewards.length){
    ctx.fillText('No episodes yet — press Train live or Train 100 episodes.',pad,H/2);
    return;
  }
  var data=rewards.slice(-600);
  var min=Math.min.apply(null,data.concat([-60])), max=Math.max.apply(null,data.concat([110]));
  function X(i){return pad+(W-pad-14)*(data.length===1?0.5:i/(data.length-1));}
  function Y(v){return 14+(H-44)*(1-(v-min)/(max-min));}
  ctx.strokeStyle='#d8d2bd'; ctx.lineWidth=1;
  [min,0,max].forEach(function(v){
    ctx.beginPath(); ctx.moveTo(pad,Y(v)); ctx.lineTo(W-14,Y(v)); ctx.stroke();
    ctx.fillText(String(Math.round(v)),8,Y(v)+4);
  });
  ctx.fillText('episode -> (last '+data.length+')',W-150,H-8);
  ctx.fillStyle='rgba(14,124,107,0.35)';
  data.forEach(function(v,i){ ctx.beginPath(); ctx.arc(X(i),Y(v),2,0,7); ctx.fill(); });
  ctx.strokeStyle='#e2701d'; ctx.lineWidth=2.5; ctx.beginPath();
  data.forEach(function(v,i){
    var win=data.slice(Math.max(0,i-19),i+1), m=avg(win);
    if(i===0) ctx.moveTo(X(i),Y(m)); else ctx.lineTo(X(i),Y(m));
  });
  ctx.stroke();
}
function render(){ renderBoard(); renderStats(); drawChart(); }
function syncControls(){
  el('alpha').value=params.alpha; el('alphaVal').textContent=Number(params.alpha).toFixed(2);
  el('gamma').value=params.gamma; el('gammaVal').textContent=Number(params.gamma).toFixed(2);
  el('epsilon').value=params.epsilon; el('epsilonVal').textContent=Number(params.epsilon).toFixed(2);
  el('decayEps').checked=params.decay; el('seed').value=params.seed;
}

/* ================= Live training ================= */
function stopLive(){
  if(liveTimer){ clearInterval(liveTimer); liveTimer=null; }
  el('liveBtn').textContent='Train live';
}
function startLive(){
  var perTick=Math.max(1,Math.floor(Number(el('speed').value))||5);
  el('liveBtn').textContent='Stop training';
  liveTimer=setInterval(function(){
    for(var i=0;i<perTick;i++) stepOnce();
    render();
    if(stats.episodes%20===0) save();
  },60);
}

/* ================= Wiring ================= */
function wire(){
  el('board').addEventListener('click',function(ev){
    var cell=ev.target.closest?ev.target.closest('.cell'):null;
    if(!cell||tool==='none') return;
    el('boardError').textContent=''; el('boardOk').textContent='';
    var r=setCell(Number(cell.dataset.r),Number(cell.dataset.c),tool);
    if(!r.ok){ el('boardError').textContent=r.error; return; }
    el('boardOk').textContent='World updated ('+tool+' at '+cell.dataset.r+','+cell.dataset.c+'). Learning reset — train again to see the agent adapt.';
  });
  el('tools').addEventListener('click',function(ev){
    var btn=ev.target.closest?ev.target.closest('button[data-tool]'):null;
    if(!btn) return;
    tool=btn.dataset.tool;
    Array.prototype.forEach.call(el('tools').querySelectorAll('button'),function(b){
      b.classList.toggle('active',b===btn);
    });
  });
  ['showPolicy','showHeat'].forEach(function(id){ el(id).addEventListener('change',renderBoard); });
  el('decayEps').addEventListener('change',function(){ setParams({decay:el('decayEps').checked}); });
  [['alpha','alpha'],['gamma','gamma'],['epsilon','epsilon']].forEach(function(pair){
    el(pair[0]).addEventListener('input',function(){
      var p={}; p[pair[1]]=Number(el(pair[0]).value); setParams(p);
    });
  });
  el('seed').addEventListener('change',function(){
    var r=setParams({seed:el('seed').value});
    el('trainError').textContent=r.ok?'':r.error;
    if(r.ok) el('trainStatus').textContent='Seed set to '+params.seed+'. It applies on Reset learning.';
  });
  el('liveBtn').addEventListener('click',function(){
    el('trainError').textContent='';
    if(liveTimer){ stopLive(); save(); el('trainStatus').textContent='Stopped at episode '+stats.episodes+'. Avg reward (last 50): '+(rewards.length?avg(rewards.slice(-50)).toFixed(1):'—')+'.'; }
    else { startLive(); el('trainStatus').textContent='Training live… watch the agent, the arrows, and the curve.'; }
  });
  el('speed').addEventListener('change',function(){ if(liveTimer){ stopLive(); startLive(); } });
  function fast(n){
    stopLive(); el('trainError').textContent='';
    var r=trainEpisodes(n);
    if(!r.ok){ el('trainError').textContent=r.error; return; }
    el('trainStatus').textContent='Trained '+n+' episodes (total '+r.episodes+'). Avg reward last 50: '
      +r.avgAfter.toFixed(1)+' (was '+r.avgBefore.toFixed(1)+' before this batch). Goals: '+stats.goals+', pits: '+stats.pits+'.';
  }
  el('fast100Btn').addEventListener('click',function(){fast(100);});
  el('fast500Btn').addEventListener('click',function(){fast(500);});
  el('greedyBtn').addEventListener('click',function(){
    stopLive();
    if(stats.episodes===0){ el('trainError').textContent='Train the agent first — an untrained policy is just random tie-breaking.'; return; }
    el('trainError').textContent='';
    var r=greedyRun();
    el('trainStatus').textContent='Greedy test (no exploration, no learning): '
      +(r.outcome==='goal'?'reached the goal':'ended in '+r.outcome)
      +' in '+r.steps+' steps, reward '+r.reward+'.';
  });
  el('resetQBtn').addEventListener('click',function(){
    stopLive(); resetLearning(true);
    el('trainStatus').textContent='Learning reset. Q-table zeroed, seed '+params.seed+' re-applied.';
  });
  el('resetLayoutBtn').addEventListener('click',function(){
    stopLive(); layout=defaultLayout(); resetLearning(true);
    el('trainStatus').textContent='World restored to the default layout and learning reset.';
  });
}

window.RLApp={
  trainEpisodes:trainEpisodes, greedyRun:greedyRun, setCell:setCell, setParams:setParams,
  resetLearning:function(){stopLive();resetLearning(true);},
  getState:function(){return JSON.parse(JSON.stringify({layout:layout,params:params,stats:stats,rewards:rewards,agent:agent,epsilon:effectiveEpsilon()}));},
  qValue:function(r,c){return Q[r][c].slice();}
};

load(); wire(); syncControls(); render();
