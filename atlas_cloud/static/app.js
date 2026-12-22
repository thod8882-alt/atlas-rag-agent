import {api,post,session,setSession} from './api.js';
import {action,button,credentials,div,el,errorLine,handle,hint,icon,modal,passwordField,promptForm,toast} from './ui.js';
import {customerPage,historyList} from './workspace.js';
import {ownerPage} from './owner.js';

const app=document.getElementById('app');
const dialog=document.getElementById('modal');
const tabs='BroadcastChannel' in window ? new BroadcastChannel('atlas-cloud-login') : null;
const mobile=matchMedia('(max-width: 860px)');

document.querySelector('.skip').addEventListener('click',event=>{
  event.preventDefault();
  document.getElementById('main')?.focus();
});

function dismiss() {
  if (dialog.open) dialog.close();
  dialog.replaceChildren();
  const notice=document.getElementById('notice');
  notice.hidden=true;
  notice.textContent='';
}
dialog.addEventListener('close',()=>{if(!dialog.open) dialog.replaceChildren();});
dialog.addEventListener('cancel',event=>{
  if(dialog.querySelector('form[aria-busy="true"]')) event.preventDefault();
});

function brand() {
  return div('brand',el('img',{src:'/static/icon.svg',alt:''}),'Atlas',el('span',{},'AI Cloud'));
}

function reset({passwordChanged=false}={}) {
  dismiss();
  window.onpopstate=null;
  mobile.onchange=null;
  app.replaceChildren();
  setSession(null);
  history.replaceState(null,'',location.pathname);
  start(passwordChanged);
}

if(tabs) tabs.onmessage=reset;
window.addEventListener('pageshow',event=>{if(event.persisted) reset();});

async function verify() {
  if(!session?.user) return;
  const previous=session;
  try {
    const current=await api('session');
    if(previous===session && (current.user?.id!==previous.user.id || current.csrf!==previous.csrf)) reset();
  } catch { /* The next action will report a lost connection. */ }
}
window.addEventListener('focus',verify);
window.addEventListener('atlas:check-session',verify);
window.addEventListener('atlas:signed-out',reset);
document.addEventListener('visibilitychange',()=>{if(!document.hidden) verify();});

async function logout() {
  try {
    await post('logout');
    tabs?.postMessage('logout');
    reset();
  } catch(err) {toast(err.message);}
}

function changePassword() {
  promptForm({title:'Change password',submit:'Update password',
    fields:[
      hint('Changing your password signs you out on every device.'),
      passwordField('Current password','current_password'),
      passwordField('New password','new_password',true),
      passwordField('Confirm new password','confirmation',true)
    ],
    run:({current_password,new_password,confirmation})=>{
      if(new_password===current_password) throw new Error('Choose a different password.');
      if(new_password!==confirmation) throw new Error('The new passwords do not match.');
      return post('password',{current_password,new_password});
    },
    done:()=>{
      tabs?.postMessage('logout');
      reset({passwordChanged:true});
    }});
}

function auth(bootstrap,passwordChanged) {
  const title=bootstrap ? 'Create owner account' : 'Welcome back';
  document.title=title+' · Atlas AI Cloud';
  const form=el('form','auth-form',el('h1',{},title),
    passwordChanged ? div({class:'success',role:'status'},icon('check'),
      'Password changed. You are signed out on all devices. Sign in with your new password.') :
    hint(bootstrap ? 'Set up Atlas on this server. You can add organisations and their administrators after signing in.'
      : 'Sign in to your Atlas workspace.'),
    credentials(bootstrap),errorLine(),el('button',{class:'primary',type:'submit'},
      bootstrap ? 'Create account' : 'Sign in',icon('arrow')));
  handle(form,async data=>{
    data.email=data.email.trim().toLowerCase();
    const next=await post(bootstrap?'bootstrap':'login',data);
    form.reset();
    setSession(next);
    tabs?.postMessage('login');
    if(next.user) openConsole();
    else start();
  });
  app.replaceChildren(el('main',{class:'auth',id:'main',tabindex:'-1'},
    el('section','art',brand(),div('art-copy',el('h2',{},'Your knowledge,',el('br'),'within reach.'),
      el('p',{},'Ask questions, find sources and work with AI agents in your private workspace.'))),
    div('auth-panel',div('auth-box',form,
      div('auth-hint',icon(bootstrap?'shield':'lock'),bootstrap?'First-time setup · Platform owner'
        :'For access, contact your organisation administrator.')))));
}

const platform=[
  ['overview','Overview','grid'],['orgs','Organisations','company'],
  ['nodes','Compute','cpu'],['planning','Cost planner','flow'],['audit','Audit log','audit']
];
const workspace=[['chat','Chat','chat'],['documents','Knowledge bases','books'],['agents','Agents','agent'],
  ['billing','Usage & billing','chart']];
const admin=[['team','Team','people'],['keys','API keys','key'],['settings','Settings','settings']];

function openConsole() {
  const {user}=session;
  const owner=user.role==='owner';
  const account=()=>modal('Account & security',div('stack',
    el('strong','break',user.email),
    hint(owner ? 'The platform owner manages organisations, subscription settings and compute. Only organisation users can read their documents and conversations.'
      : 'All members can use and delete shared documents and agents. Administrators can export all team conversations. The selected provider may receive questions and document excerpts.'),
    button('Change password',changePassword,'key'),button('Sign out',logout,'logout')));
  const pages=owner?platform:workspace.concat(user.role==='admin'?admin:[]);
  const nav=el('nav',{'aria-label':'Main navigation'});
  const historyPane=div('recent');
  const rail=el('aside',{id:'rail'},div('rail-brand',brand(),action('Close navigation','close',()=>drawer(false),'mobile')),
    div('rail-links',nav,historyPane),
    div('account',el('button',{type:'button',class:'profile',onclick:account,title:'Account & security','aria-label':'Account settings'},
      el('span','avatar',user.email[0].toUpperCase()),el('span','truncate',el('strong',{title:user.email},user.email),
        el('small',{},owner?'Platform owner':user.role==='admin'?'Administrator':'Member'))),
      action('Sign out','logout',logout)));
  const scrim=button('Close navigation',()=>drawer(false),null,'scrim');
  const pageTitle=el('strong');
  const header=el('header','bar',action('Open navigation','menu',()=>drawer(true),'mobile'),
    el('span','truncate',owner?'Platform':user.org_name),el('span','slash','/'),pageTitle,
    div('push'),action('Refresh','refresh',()=>load(current,options)),
    action('Account & security','shield',account));
  const main=el('main',{id:'main',tabindex:'-1'});
  const body=div('body',header,main);
  app.replaceChildren(div('shell',rail,scrim,body));

  function drawer(open) {
    const expanded=mobile.matches && open;
    rail.classList.toggle('shown',expanded);
    rail.inert=mobile.matches && !expanded;
    body.inert=expanded;
    header.querySelector('button').setAttribute('aria-expanded',String(expanded));
    if(expanded) rail.querySelector('button').focus();
  }
  drawer(false);
  mobile.onchange=()=>drawer(false);
  rail.addEventListener('keydown',e=>{if(e.key==='Escape'){drawer(false);header.querySelector('button').focus();}});

  let current,options,version=0;
  const routes=new Map(pages.map(([id,title,glyph])=>{
    const link=button(title,()=>go(id),glyph,'nav-link');
    if(id==='team') nav.append(el('p','eyebrow','Manage'));
    nav.append(link);
    return [id,{title,link}];
  }));

  function go(page,params={}) {
    if(!rail.isConnected) return;
    if(location.hash!=='#'+page) history.pushState(null,'','#'+page);
    return load(page,params);
  }
  window.onpopstate=()=>{if(rail.isConnected) load(location.hash.slice(1));};
  async function load(page,params={}) {
    if(!rail.isConnected) return;
    dismiss();
    const selected=++version;
    current=routes.has(page)?page:pages[0][0];
    options=params;
    const active=()=>version===selected && rail.isConnected;
    drawer(false);
    const title=routes.get(current).title;
    pageTitle.textContent=title;
    document.title=title+' · Atlas AI Cloud';
    for(const [id,{link}] of routes) {
      if(id===current) link.setAttribute('aria-current','page');
      else link.removeAttribute('aria-current');
    }
    main.replaceChildren(div({class:'loader',role:'status'},'Loading…'));
    main.setAttribute('aria-busy','true');
    const ctx={
      go,params,active,
      reload:()=>active() && load(current,options),
      updateHistory(data,id) {
        if(!active()) return;
        if(current==='chat' && id) options={id};
        historyPane.replaceChildren(historyList(data.chats,go,id));
      },
      signedOut() {
        if(!active()) return;
        tabs?.postMessage('logout');
        reset();
      }
    };
    try {
      const view=await (owner?ownerPage:customerPage)(current,ctx);
      if(!active()) return;
      main.replaceChildren(view);
      main.scrollTop=0;
      main.focus({preventScroll:true});
      const feed=main.querySelector('.feed');
      if(feed) feed.scrollTop=feed.scrollHeight;
    } catch(err) {
      if(active()) main.replaceChildren(div('empty',icon('alert'),el('h2',{},'Couldn’t load this page'),hint(err.message),
        button('Try again',()=>load(current,options),'refresh')));
    } finally {if(active()) main.setAttribute('aria-busy','false');}
  }
  load(location.hash.slice(1));
}

async function start(passwordChanged=false) {
  try {
    const state=await api('session');
    setSession(state);
    if(state.user) openConsole();
    else auth(state.bootstrap,passwordChanged);
  } catch(err) {
    if(!session) app.replaceChildren(el('main',{id:'main',class:'splash'},hint(err.message),button('Retry',()=>start(passwordChanged),'refresh')));
  }
}

start();
