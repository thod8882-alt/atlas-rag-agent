// All labels, messages and document data are inserted as text nodes.
const svgNS = 'http://www.w3.org/2000/svg';
const icons = {
  alert:'M12 3 1.8 21H22L12 3Z M12 9V14M12 17v.5',
  arrow:'M4 12h16m-6-6 6 6-6 6',
  arrowUp:'M12 20V4m-7 7 7-7 7 7',
  chat:'M20.5 11.5a8.5 8.5 0 0 1-12 7.75L3 21l1.35-5.7a8.5 8.5 0 1 1 16.15-3.8Z',
  check:'m4 12 5 5L20 6',
  close:'M6 6l12 12M6 18 18 6',
  menu:'M3 6h18M3 12h18M3 18h18',
  eye:'M2 12c4-9 16-9 20 0-4 9-16 9-20 0Zm7 0a3 3 0 1 0 6 0 3 3 0 0 0-6 0',
  eyeOff:'m3 3 18 18M8 6q9-2 14 6l-3 4M5 8l-3 4q5 9 14 6',
  plus:'M5 12h14M12 5v14',
  books:'M4 4v16M8 4v16M12 6v14m3-15 5 15M4 8h4m-4 9h4',
  agent:'m12 2 3 7 7 3-7 3-3 7-3-7-7-3 7-3ZM19 2v4m-2-2h4M5 17v4m-2-2h4',
  file:'M4 4a2 2 0 0 1 2-2h8l6 6v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2ZM14 2v6h6M8 13h8m-8 4h5',
  upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
  download:'M12 3v13m-5-5 5 5 5-5M4 15v5h16v-5',
  chart:'M4 3v17h17M9 15v-5m5 5V5m5 10V8',
  money:'M3 5h18v14H3ZM3 10h18M7 15h3',
  company:'M3 21h18M5 21V3h10v18m0-12h5v12M9 7h2M9 11h2m-2 4h2',
  people:'M11 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0ZM1 20c0-7 12-7 12 0M15 5a3 3 0 1 1 0 6M16 15q6 0 6 5',
  key:'M21 8a5 5 0 0 1-7 4.6L6 21H2v-4l8.5-8.5A5.3 5.3 0 0 1 21 8Zm-4-1h.1M6 14l2 2',
  audit:'M5 6H2v14h15v-3M7 3h14v13H7ZM11 7h6m-6 4h4',
  copy:'M8 8h12v13H8ZM16 5V3H4v14h1',
  clock:'M21 12a9 9 0 1 0-18 0 9 9 0 0 0 18 0ZM12 7v5l3 2',
  logout:'M10 3H4v18h6m-1-9h12m-5-5 5 5-5 5',
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  trash:'M3 6h18M9 6V3h6v3m4 0-1 15H6L5 6m5 4v7m4-7v7',
  lock:'M5 10h14v11H5ZM8 10V7a4 4 0 0 1 8 0v3M12 14v3',
  shield:'m12 2 8 3v7q0 6-8 10-8-4-8-10V5ZM9 12l2 2 4-5',
  settings:'M4 6h5m4 0h7M4 12h9m4 0h3M4 18h3m4 0h9M9 4h4v4H9ZM13 10h4v4h-4ZM7 16h4v4H7Z',
  cpu:'M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3',
  refresh:'M20 4v6h-6m-10 10v-6h6m10-4A8.4 8.4 0 0 0 4 9m0 5a8.4 8.4 0 0 0 16 1',
  flow:'M3 17l6-6 4 4 8-9m-7 0h7v7',
  folder:'M2 20V5h7l2 3h11v12Z',
  search:'M17 10A7 7 0 1 1 3 10a7 7 0 0 1 14 0Zm-2 5 6 6',
};

export function svg(tag, attrs, ...children) {
  const node = document.createElementNS(svgNS, tag);
  for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
  node.append(...children);
  return node;
}

export function icon(name) {
  return svg('svg', {viewBox:'0 0 24 24', class:'glyph', 'aria-hidden':'true'}, svg('path',{d:icons[name]}));
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  if (typeof attrs === 'string') attrs = {class:attrs};
  for (const [key,val] of Object.entries(attrs)) {
    if (val === null || val === undefined || val === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2),val);
    else node.setAttribute(key,val === true ? '' : val);
  }
  node.append(...children.flat().filter(v => v !== undefined && v !== null && v !== false));
  return node;
}

export const div = (css,...children) => el('div', css, ...children);
export const hint = text => el('p', 'muted', text);
export const badge = (text, tone = '') => el('span','badge ' + tone,text);
export const button = (label, click, glyph, css='outline') =>
  el('button',{type:'button',onclick:click,class:css}, glyph && icon(glyph), label);
export const action = (label, glyph, click, css='') =>
  el('button',{type:'button',class:'icon ' + css,onclick:click,'aria-label':label,title:label},icon(glyph));
export const format = (n,precision=0) => n == null ? '—' :
  Number(n).toLocaleString('en-GB', {maximumFractionDigits:precision});
export const money = n => n == null ? '—' : format(n,4) + ' ₫';
export const pct = (n,precision=1) => n == null ? '—' : format(n,precision) + '%';
export const bytes = n => n == null ? '—' : n<0 ? '−'+bytes(-n) : n >= 2**30 ? format(n/2**30,2)+' GiB' :
  n >= 2**20 ? format(n/2**20,2)+' MiB' : n >= 1024 ? format(n/1024,1)+' KiB' : n+' B';
export const date = n => n == null ? '—' : new Date(n * 1000).toLocaleDateString('en-GB',
  {day:'numeric',month:'short',year:'numeric'});
export const label = text => String(text || '—').replaceAll('_',' ').replace(/^./,s=>s.toUpperCase());
export const pathId = id => encodeURIComponent(id);

export function heading(title, description, ...controls) {
  return div('heading',div('',el('h1',{},title),description && hint(description)),...controls);
}

export function metric(title, value, detail, glyph) {
  return div('metric',div('metric-head',title,glyph && icon(glyph)),el('strong',{},value),detail && hint(detail));
}

export function panel(title, content, control) {
  return el('section','panel',div('panel-head',el('h2',{},title),control),content);
}

export function empty(glyph, title, text, extra) {
  return div('empty',div('tile',icon(glyph)),el('h3',{},title),hint(text),extra);
}

export function table(headers, rows) {
  return div('table-wrap',el('table',headers.length>2?'records':'',
    el('thead',{},el('tr',{},headers.map(h=>el('th',{scope:'col'},h)))),
    el('tbody',{},rows.map(row=>el('tr',{},row.map((c,i)=>el('td',{'data-label':headers[i]},c ?? '—')))))));
}

export const input = (name,attrs={}) => el('input',{name,required:true,...attrs});
export const field = (title, control, description) =>
  el('label','field',el('span',{},title),control,description && el('small',{},description));

export function select(name, values, value, aria) {
  return el('select',{name,'aria-label':aria}, values.map(v=>{
    const [id,title] = Array.isArray(v) ? v : [v,label(v)];
    return el('option',{value:id,selected:value===id},title);
  }));
}

export function passwordField(title,name,create=false) {
  const password = input(name,{type:'password',minlength:12,maxlength:128,
    autocomplete:create?'new-password':'current-password'});
  password.addEventListener('input',()=>{
    password.setCustomValidity(password.value && password.value.trim().length<12
      ? 'Use at least 12 characters, excluding leading and trailing spaces.' : '');
  });
  const reveal = action('Show '+title.toLowerCase(),'eye',()=>{
    const hidden = password.type === 'password';
    password.type = hidden ? 'text' : 'password';
    reveal.title = (hidden?'Hide ':'Show ')+title.toLowerCase();
    reveal.setAttribute('aria-label',reveal.title);
    reveal.replaceChildren(icon(hidden ? 'eyeOff' : 'eye'));
  });
  // Keep the reveal button outside the password's label.
  password.id='account-'+name;
  return div('field',el('label',{for:password.id},title),div('password',password,reveal),
    create && name!=='confirmation' && el('small',{},'Use 12 to 128 characters.'));
}

export function credentials(create=true) {
  const email = input('email',{type:'email',autocomplete:create?'off':'username',
    autocapitalize:'none',spellcheck:'false',maxlength:254,placeholder:'you@company.com'});
  return div('stack',field('Email address',email),passwordField('Password','password',create));
}

let noticeTimer;
export function toast(message) {
  const region = document.querySelector('#notice');
  clearTimeout(noticeTimer);
  region.textContent = message;
  region.hidden = false;
  noticeTimer = setTimeout(()=>{region.hidden=true;},2600);
}

export function errorLine() {
  return div({role:'alert',class:'error'});
}

function busy(form, pending) {
  const submit = form.querySelector('[type="submit"]');
  form.setAttribute('aria-busy',String(pending));
  if (submit) submit.disabled=pending;
  const dialog=form.closest('dialog');
  if(dialog) for(const control of dialog.querySelectorAll('button')) control.disabled=pending;
}

export function handle(form, handler, settled) {
  form.addEventListener('submit',async event=>{
    event.preventDefault();
    if (form.getAttribute('aria-busy') === 'true') return;
    const error = form.querySelector('[role="alert"]');
    error.textContent='';
    busy(form,true);
    try {
      const fields = new FormData(form);
      await handler(Object.fromEntries(fields), fields);
    } catch (err) {
      error.textContent=err.message;
      error.scrollIntoView({block:'nearest'});
    } finally {
      busy(form,false);
      settled?.();
    }
  });
  return form;
}

export function modal(title, content, wide=false) {
  const dialog=document.querySelector('#modal');
  dialog.className=wide?'wide':'';
  dialog.replaceChildren(div('panel-head',el('h2',{id:'dialog-title'},title),
    action('Close','close',()=>dialog.close())),content);
  if (!dialog.open) dialog.showModal();
  return dialog;
}

export function promptForm({title,fields,submit,run,done,danger=false,wide=false}) {
  const form=el('form','stack',fields,errorLine(),div('actions',
    button('Cancel',()=>dialog.close()),el('button',{type:'submit',class:danger?'danger':'primary'},submit)));
  const dialog=modal(title,form,wide);
  handle(form,async (data,body)=>{
    const result=await run(data,body);
    if (dialog.contains(form)) dialog.close();
    if (done) await done(result);
  });
}

export function confirmAction(title, description, submit, run, done, danger=true) {
  promptForm({title,fields:hint(description),submit,run,done,danger});
}

export function showSecret(title, secret) {
  const text=el('input',{type:'text',readonly:true,'aria-label':'One-time secret',value:secret,
    autocomplete:'off',spellcheck:'false'});
  const copy=button('Copy',async ()=>{
    text.select();
    try {await navigator.clipboard.writeText(secret); copy.textContent='Copied';}
    catch {copy.textContent='Selected · Ctrl+C';}
  },'copy');
  modal(title,div('stack',hint('Copy this secret now and store it securely. You can only see it once.'),
    div('secret',text,copy),button('Done',()=>document.querySelector('#modal').close(),null,'primary')));
  text.select();
}
