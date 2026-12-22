import {api,post} from './api.js';
import {
  badge,button,bytes,date,div,el,empty,errorLine,field,format,handle,heading,hint,input,label,
  metric,modal,money,panel,pathId,pct,promptForm,select,svg,table,toast
} from './ui.js';

const rates=[
  ['request_vnd','Request'],['input_million_vnd','1M input tokens'],
  ['output_million_vnd','1M output tokens'],['gpu_hour_vnd','GPU-hour'],
  ['storage_gib_vnd','GiB uploaded']
];
const numeric=(name,value,min=0,max=1e12,step=1)=>input(name,{value,type:'number',min,max,step});
const period=seconds=>new Date(seconds*1000).toLocaleDateString('en-GB',
  {month:'long',year:'numeric',timeZone:'UTC'})+' · UTC';
const stamp=seconds=>date(seconds)+' · '+new Date(seconds*1000).toLocaleTimeString('en-GB',{hour:'2-digit',minute:'2-digit'});

export function auditTable(entries,orgs) {
  const names=orgs && new Map(orgs.map(o=>[o.id,o.name]));
  if(!entries.length) return empty('audit','No events yet','Account activity will appear here.');
  return table(['Time',...(names?['Organisation']:[]),'Event'],entries.map(e=>[
    stamp(e.at),...(names?[names.get(e.org_id)||(e.org_id?'Removed':'Platform')]:[]),
    el('code','break',e.action)]));
}

function usageBar(title,used,max,display) {
  return div('stack tight',div('spread',el('strong',{},title),hint(display(used)+' / '+display(max))),
    el('progress',{value:Math.min(used,max),max,'aria-label':title}));
}

function details(event) {
  modal('Usage event',div('stack',el('code','break',event.request_id),
    table(['Measurement','Quantity'],[
      ['Recorded',stamp(event.created)],['Result',event.success?'Success':'Failed'],
      ['Input tokens',format(event.input_tokens)],['Output tokens',format(event.output_tokens)],
      ['GPU time',format(event.gpu_ms)+' ms'],['Storage change',bytes(event.storage_delta)],
      ['Latency',event.latency_ms==null?'—':format(event.latency_ms)+' ms'],
      ['Gross usage fee',money(event.fee_vnd)],['Credits applied',money(event.credit_vnd)]
    ]),event.estimated_tokens && hint('Token counts are estimated.')));
}

export async function billingPage() {
  const [b,ledger]=await Promise.all([api('billing'),api('billing/ledger')]);
  const plans=()=>modal('Plan comparison',div('stack',hint('Illustrative pricing in VND. Payments are disabled.'),
    table(['Plan','Monthly','Requests','Storage'],b.plans.map(p=>[label(p.plan),p.monthly_vnd==null?'Custom':money(p.monthly_vnd),
      format(p.request_limit),bytes(p.storage_limit_bytes)]))),true);
  return div('page',heading('Usage & billing',period(b.period_start),button('Compare plans',plans,'money')),
    div('metrics',
      metric('Monthly plan',b.monthly_vnd==null?'Custom':money(b.monthly_vnd),label(b.plan)+' · '+label(b.status),'money'),
      metric('Net usage',money(b.due_usage_vnd),money(b.usage_vnd)+' before credits','chart'),
      metric('Credit balance',money(b.credits_vnd),money(b.credits_used_vnd)+' applied','check'),
      metric('GPU time',format(b.gpu_ms/3600000,4)+' h','Metered compute','cpu')),
    div('two-col',
      panel('Workspace limits',div('padded stack',
        usageBar('Successful requests',b.successful_requests,b.request_limit,format),
        usageBar('Storage',b.storage_bytes,b.storage_limit_bytes,bytes),
        hint(format(b.requests)+' total requests · '+format(b.input_tokens)+' input and '+format(b.output_tokens)+
          ' output tokens'+(b.estimated_tokens?' (estimated)':'')))),
      panel('Unit prices',table(['Unit','Price'],rates.map(([field,title])=>[title,money(b[field])])))),
    panel('Recent usage',ledger.events.length?
      table(['Time','Event','Result','Fee','Details'],ledger.events.map(e=>[stamp(e.created),label(e.kind),
        badge(e.success?'Success':'Failed',e.success?'green':'red'),money(e.fee_vnd),button('View',()=>details(e),null,'link')])) :
      empty('chart','No usage yet','Ask a question or upload a document to start recording activity.')),
    hint('Prices are experimental. No payments are processed. Contact your administrator about plan changes.'));
}

export const planOptions=plans=>plans.map(p=>[p.plan,label(p.plan)+' · '+
  (p.monthly_vnd==null?'Custom pricing':money(p.monthly_vnd)+' / month')]);

export function terms(customer,plans,ctx) {
  const options=select('plan',planOptions(plans),customer.plan);
  const status=select('status',['active','suspended','cancelled'],customer.status);
  const amount=numeric('monthly_vnd',customer.monthly_vnd);
  const requests=numeric('request_limit',customer.request_limit,1,1e8);
  const storage=numeric('storage_limit_bytes',customer.storage_limit_bytes,1,1e14);
  const rateInputs=rates.map(([field])=>numeric(field,customer[field]));
  options.onchange=()=>{
    const same=options.value===customer.plan;
    const choice=same?customer:plans.find(p=>p.plan===options.value);
    amount.value=choice.monthly_vnd??'';
    requests.value=choice.request_limit;
    storage.value=choice.storage_limit_bytes;
    rateInputs.forEach(i=>{i.value=same?customer[i.name]:0;});
  };
  promptForm({title:'Subscription · '+customer.name,submit:'Save subscription',wide:true,
    fields:[hint('Amounts are in VND. A plan change resets the limits and unit prices. Payments are disabled.'),
      div('pair',field('Plan',options),field('Subscription status',status),field('Monthly price',amount),
        field('Requests per month',requests),field('Storage in bytes',storage)),
      el('h3',{},'Unit prices'),div('pair',rates.map(([,title],i)=>field(title,rateInputs[i])))],
    run:({plan,status,...data})=>api('owner/subscriptions/'+pathId(customer.id),'PUT',
      {plan,status,...numbers(data)}),done:()=>{ctx.reload();toast('Subscription saved.');}});
}

export function credit(customer,ctx) {
  promptForm({title:'Grant credits · '+customer.name,submit:'Grant credits',
    fields:[hint('Add prepaid usage credits to the internal ledger. No money will be collected.'),
      field('Amount in VND',numeric('amount_vnd',null,1)),
      field('Unique reference',input('reference',{minlength:8,maxlength:64,autocomplete:'off'}),
        'Use 8–64 letters, digits, dots, hyphens, colons or underscores. Keep the same reference if you retry.')],
    run:({amount_vnd,reference})=>post('owner/credits/'+pathId(customer.id),{amount_vnd:Number(amount_vnd),reference}),
    done:()=>{ctx.reload();toast('Credit balance updated.');}});
}

const numbers=obj=>Object.fromEntries(Object.entries(obj).map(([k,v])=>[k,Number(v)]));
const modeNames={api:'External API',rented:'Rented GPU',owned:'Owned server',colocation:'Colocation',data_centre:'Data centre'};
const assumptions=[
  ['Capacity & sales',[
    ['gpus','GPU count',1,100000],['monthly_hours','Hours per GPU',1,744],
    ['utilisation_pct','Utilisation (%)',0,100,'any'],['revenue_per_gpu_hour_vnd','Revenue per GPU-hour']]],
  ['Providers & hardware',[
    ['api_per_hour_vnd','API per equivalent hour'],['rental_per_hour_vnd','Rental per active hour'],
    ['hardware_vnd','Hardware purchase'],['life_months','Life (months)',12,360],
    ['watts_per_gpu','Active W per GPU',0,100000],['idle_watts_per_gpu','Idle W per GPU',0,100000],
    ['electricity_per_kwh_vnd','Power per kWh'],['pue','Power usage effectiveness',1,10,'any'],
    ['maintenance_pct','Annual maintenance (%)',0,100,'any']]],
  ['Facilities & operations',[
    ['colocation_monthly_vnd','Colocation per month'],['facility_capex_vnd','Data centre purchase'],
    ['facility_monthly_vnd','Data centre per month'],['overhead_monthly_vnd','Monthly overhead'],
    ['cac_vnd','Acquisition per customer'],['new_customers','New customers per month',0,1e7]]]
];

function projection(row) {
  const flows=row.cash_flow_vnd;
  const min=Math.min(0,...flows);
  const max=Math.max(0,...flows);
  const y=v=>132-108*(v-min)/(max-min||1);
  const points=flows.map((v,i)=>[20+i*40,y(v)]);
  const graph=svg('svg',{viewBox:'0 0 520 164',class:'projection',role:'img',
    'aria-label':'Cumulative cash flow in VND from '+money(flows[0])+' to '+money(flows.at(-1))},
    svg('line',{x1:20,x2:500,y1:y(0),y2:y(0),stroke:'#9aaba1','stroke-dasharray':'5 4'}),
    svg('polyline',{fill:'none',stroke:'#11634f','stroke-width':3,points:points.join(' ')}),
    ...points.map(([cx,cy],m)=>svg('circle',{cx,cy,r:4,fill:'#11634f'},svg('title',{},'Month '+m+' · '+money(flows[m])))),
    ...[0,3,6,9,12].map(m=>svg('text',{x:20+m*40,y:156,'text-anchor':'middle'},'M'+m)));
  modal(modeNames[row.mode]+' · '+label(row.scenario),div('stack',
    div('stack tight',el('h3',{},'Cumulative cash flow'),graph,
      div('spread',hint('Initial · '+money(flows[0])),hint('Month 12 · '+money(flows[12])))),
    table(['Monthly calculation','VND'],[
      ['Revenue per active hour',money(row.revenue_per_gpu_hour_vnd)],['Electricity',money(row.electricity_vnd)],
      ['Cooling and overhead power',money(row.cooling_vnd)],['Cloud charges',money(row.cloud_vnd)],
      ['Depreciation',money(row.depreciation_vnd)],['Maintenance reserve',money(row.maintenance_vnd)],
      ['Facility',money(row.facility_vnd)],['Direct costs',money(row.cost_vnd)],
      ['Customer acquisition',money(row.acquisition_vnd)],['Other overhead',money(row.overhead_vnd)],
      ['Operating profit',money(row.operating_profit_vnd)]])),true);
}

export async function planner() {
  const initial=await api('owner/scenarios');
  const fields=assumptions.map(([title,group])=>el('fieldset','stack',el('legend',{},title),
    div('pair',group.map(([key,title,min=0,max=1e15,step=1])=>
      field(title,numeric(key,initial.assumptions[key],min,max,step))))));
  const edit=el('details','panel edit',el('summary',{},'Edit assumptions'),
    el('form','padded stack',hint('Enter whole amounts in VND. All prices begin at zero. Scenarios are temporary.'),
      ...fields,errorLine(),div('row',el('button',{type:'submit',class:'primary'},'Calculate scenarios'))));
  const scenario=select('scenario',['conservative','baseline','optimistic'],'baseline','Scenario');
  const results=div('stack');
  let report=initial;
  function update() {
    const rows=report.results.filter(row=>row.scenario===scenario.value);
    const spec=rows[0];
    results.replaceChildren(div('metrics',
      metric('Utilisation',pct(spec.utilisation_pct),label(scenario.value),'chart'),
      metric('Active GPU-hours',format(spec.gpu_hours,2),'Per month','cpu'),
      metric('Revenue',money(spec.revenue_vnd),'Monthly estimate','money'),
      metric('New customers',format(report.assumptions.new_customers),'Per month','people')),
    panel('Monthly comparison',table(['Infrastructure','Cost per hour','Direct costs','Gross margin','Operating profit'],
      rows.map(r=>[button(modeNames[r.mode],()=>projection(r),null,'link'),money(r.cost_per_gpu_hour_vnd),
        money(r.cost_vnd),pct(r.gross_margin_pct),money(r.operating_profit_vnd)]))),
    panel('Investment outlook',table(['Infrastructure','Capital','Break-even usage','Annual ROI','Payback'],
      rows.map(r=>[button(modeNames[r.mode],()=>projection(r),null,'link'),money(r.capital_vnd),pct(r.break_even_utilisation_pct),
        pct(r.roi_pct),r.payback_months==null?'—':format(r.payback_months,1)+' months']))));
  }
  handle(edit.querySelector('form'),async data=>{
    report=await post('owner/scenarios',numbers(data));
    update();
    edit.open=false;
    results.scrollIntoView({block:'start'});
  });
  scenario.onchange=update;
  update();
  return div('page',heading('Cost planner','Explore five infrastructure options at the same demand.',badge('Simulation','amber')),
    edit,div('spread',hint('Conservative uses 70% of baseline utilisation. Optimistic uses 130%, capped at full capacity.'),scenario),
    results,
    hint('Select an infrastructure option for the cost breakdown and cash flow. A dash means the ratio is undefined.'),
    el('details','panel',el('summary',{},'How the projections work'),
      div('padded stack',hint('Revenue = active GPU-hours × revenue per hour. Direct costs include cloud usage, power, cooling, depreciation, maintenance and facilities.'),
        hint('Operating profit = revenue − direct costs − acquisition − overhead. Annual return = 12 × monthly profit ÷ capital.'),
        hint('Monthly cash flow adds depreciation back to profit. Payback divides capital by positive monthly cash flow.'),
        hint('Break-even usage divides monthly fixed costs by the contribution at full capacity. A figure above 100% means capacity is insufficient at these rates.'))));
}
