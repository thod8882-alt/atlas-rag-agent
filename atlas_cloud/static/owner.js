import {api,post} from './api.js';
import {
  badge,button,bytes,confirmAction,credentials,div,el,empty,field,format,heading,hint,
  icon,input,label,metric,modal,money,panel,pathId,pct,promptForm,select,showSecret,svg,table,toast
} from './ui.js';
import {auditTable,credit,planner,planOptions,terms} from './finance.js';

const statusBadge=status=>badge(label(status),
  ['active','healthy','completed'].includes(status)?'green':['unhealthy','stale','suspended'].includes(status)?'red':'');
const nodePath='owner/nodes';
const unit=(n,suffix)=>n==null?'—':format(n,1)+' '+suffix;
const alerts=messages=>messages.length?div('alerts',icon('alert'),div('stack tight',
  [...new Set(messages)].map(message=>el('p',{},message)))):null;

function provision(ctx,plans) {
  promptForm({title:'New organisation',submit:'Create organisation',
    fields:[field('Organisation name',input('name',{maxlength:64})),
      field('Plan',select('plan',planOptions(plans),'starter'),'Illustrative monthly pricing. No money will be collected.'),
      el('h3',{},'First administrator'),credentials()],
    run:data=>post('owner/orgs',data),done:result=>{
      ctx.go('orgs');
      toast(result.name+' created. Sign in as the administrator to open its workspace.');
    }});
}

function orgTable(overview,finance,ctx,compact=false) {
  if(!overview.orgs.length) return empty('company','No organisations yet',
    'Create an organisation and its first administrator to get started.');
  const customers=new Map(finance.customers.map(c=>[c.id,c]));
  const search=input('search',{type:'search',required:false,placeholder:'Search organisations','aria-label':'Search organisations'});
  const list=div('');
  function render() {
    const matching=overview.orgs.filter(o=>o.name.toLowerCase().includes(search.value.trim().toLowerCase()));
    const visible=compact?matching.slice(0,5):matching;
    if(!visible.length) {
      list.replaceChildren(empty('search','No matches','Try a different organisation name.'));
      return;
    }
    const rows=visible.map(org=>{
      const c=customers.get(org.id);
      const next=org.status==='active'?'suspended':'active';
      const title=next==='active'?'Reactivate':'Suspend';
      const manage=()=>modal(org.name,div('stack',
        table(['Workspace','Current value'],[
          ['Access',statusBadge(org.status)],['Default model',org.provider],['Team members',org.users],
          ['Documents',org.documents],['Stored files',bytes(c.storage_bytes)],
          ['Subscription',label(c.plan)+' · '+label(c.status)],['Monthly rate',c.monthly_vnd==null?'Custom':money(c.monthly_vnd)],
          ['Usage after credits',money(c.due_usage_vnd)],['Credits remaining',money(c.credits_vnd)]]),
        div('actions',
          button(title,()=>confirmAction(title+' access?',next==='active'?'Restore sign-in for this organisation.':
            'Members will lose access to this workspace.',title,()=>api('owner/orgs/'+pathId(org.id),'PATCH',{status:next}),
            ctx.reload,next!=='active'),null,next==='active'?'outline':'outline remove'),
          button('Grant credits',()=>credit(c,ctx),'money'),
          button('Edit subscription',()=>terms(c,finance.plans,ctx),'settings','primary'))),true);
      return [el('strong','break',org.name),label(org.plan),statusBadge(org.status),
        ...(compact?[]:[format(org.users),format(c?.requests)]),money(c?.mrr_vnd),
        c ? button('Manage',manage,null,'link') : 'Refresh'];
    });
    list.replaceChildren(table(['Organisation','Plan','Access',...(compact?[]:['Users','Requests']),'MRR','Actions'],rows));
  }
  search.oninput=render;
  render();
  return div('',!compact && div('filters',search),list);
}

function activePlans(finance) {
  const total=finance.active_organisations;
  const colours=['#11634f','#75ae92','#c9a156','#6c77ad'];
  let offset=0;
  const rings=[];
  const legend=finance.plans.map((plan,i)=>{
    const count=finance.customers.filter(c=>c.active && c.plan===plan.plan).length;
    const share=total?100*count/total:0;
    if(share) rings.push(svg('circle',{cx:58,cy:58,r:48,fill:'none',pathLength:100,stroke:colours[i],
      'stroke-width':12,'stroke-dasharray':share+' '+(100-share),'stroke-dashoffset':-offset,transform:'rotate(-90 58 58)'}));
    offset+=share;
    return div('legend',svg('svg',{width:10,height:10,viewBox:'0 0 10 10','aria-hidden':'true'},
      svg('circle',{cx:5,cy:5,r:5,fill:colours[i]})),label(plan.plan),el('strong',{},count));
  });
  return div('distribution',div('ring',
    svg('svg',{viewBox:'0 0 116 116','aria-hidden':'true'},
      svg('circle',{cx:58,cy:58,r:48,fill:'none',stroke:'#e9eee9','stroke-width':12}),...rings),
    div('',el('strong',{},total),hint('active'))),div('stack tight',legend));
}

function overviewPage(report,finance,nodes,ctx) {
  const perf=report.performance;
  const {summary}=nodes;
  const first=report.orgs.length===0;
  return div('page',
    heading('Platform overview','Subscription estimates and operational activity.',
      button('New organisation',()=>provision(ctx,finance.plans),'plus','primary')),
    alerts([...report.alerts,...summary.alerts]),
    first && div('banner',el('h2',{},'Set up a workspace'),el('p',{},'Create a customer organisation, then sign in with its administrator account to add documents and start a chat.')),
    div('metrics',metric('Monthly recurring revenue',money(finance.mrr_vnd),
      finance.unpriced_organisations?finance.unpriced_organisations+' unpriced contracts excluded':'Trial prices · No payments','money'),
      metric('Active organisations',format(finance.active_organisations),report.orgs.length+' total','company'),
      metric('Inference requests',format(finance.requests),format(finance.successful_requests)+' succeeded this month','chart'),
      metric('GPU utilisation',pct(summary.gpu_utilization_pct),summary.reporting_gpus+' reporting GPUs','cpu')),
    div('two-col',
      panel('Subscription mix',activePlans(finance),badge('Active plans','green')),
      panel('Computing economics',table(['This month','Estimate'],[
        ['Cost coverage',pct(finance.cost_coverage_pct,2)],
        ['Requests with a recorded cost',format(finance.costed_requests)+' / '+format(finance.requests)],
        ['Computing expenditure',money(finance.cost_vnd)],['Cost per request',money(finance.cost_per_request_vnd)],
        ['Cost per success',money(finance.cost_per_success_vnd)],['Gross margin',pct(finance.gross_margin_pct)]]),
        button('Plan costs',()=>ctx.go('planning'),'flow','link'))),
    hint('Estimates use configured prices and recorded costs. A dash means costs or demand are missing.'),
    panel('Organisations',orgTable(report,finance,ctx,true),button('View all',()=>ctx.go('orgs'),'arrow','link')),
    div('metrics',metric('Server availability',summary.healthy_nodes+' / '+summary.node_count,'Healthy real nodes','cpu'),
      metric('Mean latency',unit(perf.avg_ms,'ms'),format(perf.requests)+' recorded requests','clock'),
      metric('Request errors',format(perf.errors),'Recorded failures','alert'),
      metric('Security incidents',format(report.incidents),'Recorded incidents','shield')),
    report.models.length>0 && panel('Model performance',div('stack tight',
      table(['Answer route','Saved replies','Mean latency'],report.models.map(m=>[
        label(m.provider),format(m.requests),unit(m.avg_ms,'ms')])),
      hint('Includes completed replies and refusals in retained chats. Deleted chats and failed attempts are excluded.'))));
}

function registerNode(ctx) {
  const kind=select('kind',['simulated','local','rented','private'],'simulated');
  const models=input('modelList',{value:'demo-model',maxlength:128,required:false});
  const count=input('gpu_count',{type:'number',min:0,max:256,value:1});
  const ram=input('vram_total_gb',{type:'number',min:0,step:'any',value:24});
  kind.onchange=()=>{
    const simulated=kind.value==='simulated';
    models.value=simulated?'demo-model':'';
    ram.value=simulated?24:0;
    count.value=simulated?1:0;
  };
  promptForm({title:'Register node',submit:'Register node',wide:true,
    fields:[hint('A simulation uses synthetic telemetry. Real nodes must already exist and report heartbeats. This action does not rent hardware.'),
      div('pair',field('Name',input('name',{maxlength:64})),field('Type',kind),
        field('GPU model',input('gpu_model',{maxlength:100,required:false})),field('GPUs',count),
        field('Total VRAM (GB)',ram),field('Request slots',slotCount(2))),
      field('Desired models',models,'Separate names with commas or leave blank to assign models later.')],
    run:d=>post(nodePath,{name:d.name,kind:d.kind,models:parseModels(d.modelList),slots:Number(d.slots),
      gpu_count:Number(d.gpu_count),vram_total_gb:Number(d.vram_total_gb),gpu_model:d.gpu_model||null}),
    done:result=>nodeUpdated(result,ctx)});
}

const slotCount=n=>input('slots',{type:'number',min:1,max:64,value:n});
const parseModels=text=>text.split(',').map(s=>s.trim()).filter(Boolean);

function nodeUpdated(result,ctx) {
  ctx.reload();
  if(result.token) showSecret('Node token · '+result.node.name,result.token);
  else toast('Node updated.');
}

function reserve(models,ctx,simulated) {
  promptForm({title:simulated?'Run simulation':'Reserve worker capacity',submit:simulated?'Run simulation':'Reserve',
    fields:[hint(simulated?'The scheduler will use simulated nodes only. No customer data is sent.':
      'Reserve a slot on an existing worker. This sends no document data.'),
      field('Model',select('model',models.map(m=>[m,m]),models[0])),
      div('pair',field('Priority (0–9)',input('priority',{type:'number',min:0,max:9,value:5})),
        field('Seconds',input('duration_seconds',{type:'number',min:1,max:3600,value:60}))),
      field('VRAM needed (GB)',input('vram_gb',{type:'number',min:0,step:'any',value:0}))],
    run:d=>post(nodePath+(simulated?'/simulate':'/reservations'),
      {model:d.model,priority:Number(d.priority),duration_seconds:Number(d.duration_seconds),vram_gb:Number(d.vram_gb)}),
    done:job=>{ctx.reload();toast('Reservation '+job.status+'.');}});
}

function nodeInfo(n,ctx) {
  const url=nodePath+'/'+pathId(n.id);
  const change=(act,desc)=>confirmAction(label(act)+' '+n.name+'?',desc,label(act),
    ()=>post(url+'/'+act),r=>nodeUpdated(r,ctx),['revoke','rotate'].includes(act));
  const edit=()=>promptForm({title:'Model allocation',submit:'Save allocation',fields:[
    field('Desired models',input('models',{value:n.desired_models.join(', '),required:false}),
      'Separate names with commas or leave blank to clear the allocation.'),
    field('Concurrent slots',slotCount(n.slots)),
    hint('Drain active requests first. Workers receive the model list at their next heartbeat.')],
    run:d=>post(url+'/deploy',{models:parseModels(d.models),slots:Number(d.slots)}),done:r=>nodeUpdated(r,ctx)});
  const draining=n.status==='draining';
  modal(n.name,div('stack',div('spread',badge(label(n.kind),n.simulated?'amber':''),statusBadge(n.status)),
    el('code','break',n.id),
    table(['Metric','Latest report'],[
      ['GPU model',n.gpu_model||'—'],['GPU count',n.gpu_count],['Utilisation',pct(n.gpu_utilization_pct)],
      ['VRAM used / total',unit(n.vram_used_gb,'GB')+' / '+unit(n.vram_total_gb,'GB')],
      ['CPU / RAM',pct(n.cpu_pct)+' / '+pct(n.ram_pct)],['GPU temperature',unit(n.temp_c,'°C')],
      ['Total RAM',unit(n.ram_total_gb,'GB')],['Power',unit(n.power_w,'W')],['Latency',unit(n.latency_ms,'ms')],
      ['Disk free / total',unit(n.disk_free_gb,'GB')+' / '+unit(n.disk_total_gb,'GB')],
      ['Uptime',unit(n.uptime_seconds,'s')],['Active / queued',n.active_requests+' / '+n.queue_length],
      ['Available models',n.models.join(', ')||'—'],['Desired models',n.desired_models.join(', ')]]),
    n.status!=='revoked' && div('actions',
      button('Revoke',()=>change('revoke','Disable the node and invalidate its worker credentials.'),null,'link remove'),
      !n.simulated && button('Rotate token',()=>change('rotate','The old token will be invalid immediately.')),
      button(draining?'Resume':'Drain',()=>draining?change('resume','Accept new work when healthy.'):
        change('drain','Stop accepting new tasks while existing work finishes.')),
      button('Edit allocation',edit,'settings','primary'))),true);
}

function compute({nodes,summary,jobs,providers},ctx) {
  const nodeNames=new Map(nodes.map(n=>[n.id,n.name]));
  function pool(simulated,stats) {
    const group=nodes.filter(n=>n.simulated===simulated);
    const models=[...new Set(group.filter(n=>n.status!=='revoked').flatMap(n=>n.desired_models))];
    return panel(simulated?'Simulated nodes':'Registered workers',
    div('',simulated && div('filters',badge('Synthetic metrics only','amber')),
      stats.node_count>0 && div('inline-stats',[
        format(stats.gpu_count)+(stats.gpu_count===1?' GPU':' GPUs'),
        format(stats.available_slots)+(stats.available_slots===1?' free slot':' free slots'),
        format(stats.active_requests)+' active',format(stats.queue_length)+' queued'
      ].map(text=>el('span',{},text))),
      stats.node_count>0 && !models.length && div('filters',hint('Inspect a node to assign models before reserving capacity.')),
      table(['Node','Status','GPUs','Utilisation','Slots free','Details'],group.map(n=>[
        el('strong','break',n.name),statusBadge(n.status),n.gpu_count,pct(n.gpu_utilization_pct),n.available_slots+' / '+n.slots,
        button('Inspect',()=>nodeInfo(n,ctx),null,'link')]))),
    models.length>0 && button(simulated?'Run simulation':'Reserve capacity',()=>reserve(models,ctx,simulated),'plus','link'));
  }
  return div('page',heading('Compute','Register workers and check available capacity. Simulations run separately.',
    button('Register node',()=>registerNode(ctx),'plus','primary')),
    alerts(summary.alerts),
    div('metrics',metric('Real nodes',summary.node_count,summary.healthy_nodes+' healthy','cpu'),
      metric('Capacity',summary.available_slots+' / '+summary.slots,'Free worker slots','grid'),
      metric('GPU utilisation',pct(summary.gpu_utilization_pct),summary.reporting_gpus+' reporting GPUs','chart'),
      metric('Simulations',summary.simulated_nodes,'Synthetic nodes','flow')),
    !nodes.length && div('panel',empty('cpu','Your inventory is empty',
      'Register a simulated node to explore scheduling without hardware.')),
    nodes.some(n=>!n.simulated) && pool(false,summary),
    nodes.some(n=>n.simulated) && pool(true,summary.simulated),
    jobs.length>0 && panel('Latest reservations',table(['Model','Worker','Priority','State','Actions'],jobs.map(job=>[
      job.model,nodeNames.get(job.node_id)||'—',job.priority,statusBadge(job.status),
      ['queued','running'].includes(job.status)?button('Cancel',()=>confirmAction('Cancel reservation?',
        'Release this capacity reservation.','Release',()=>post(nodePath+'/jobs/'+pathId(job.id)+'/cancel'),ctx.reload),null,'link remove'):'—']))),
    panel('Optional providers',div('provider-list',providers.map(p=>div('spread',el('strong',{},label(p.id)),
      badge(p.enabled?'Enabled':'Off',p.enabled?'green':''))))),
    hint('Refresh for current telemetry. Unreported measurements appear as a dash.'));
}

export async function ownerPage(page,ctx) {
  if(page==='nodes') return compute(await api(nodePath),ctx);
  if(page==='planning') return planner();
  if(page==='audit') {
    const overview=await api('owner/overview');
    return div('page',heading('Audit log','Recent platform and workspace events.'),
      panel('Activity',auditTable(overview.audit,overview.orgs)));
  }
  const [report,finance]=await Promise.all([api('owner/overview'),api('owner/finance')]);
  if(page==='orgs') return div('page',heading('Organisations','Manage access, subscriptions and usage credits.',
    button('New organisation',()=>provision(ctx,finance.plans),'plus','primary')),
    panel('Customer accounts',orgTable(report,finance,ctx)),
    hint('Sign out and sign in with a customer account to open its workspace. MRR is the monthly recurring revenue estimate.'));
  return overviewPage(report,finance,await api(nodePath),ctx);
}
