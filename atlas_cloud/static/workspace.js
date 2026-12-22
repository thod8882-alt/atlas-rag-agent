import {api,post,remove,session} from './api.js';
import {
  action,badge,button,bytes,confirmAction,credentials,date,div,el,empty,errorLine,field,format,
  handle,heading,hint,icon,input,label,panel,pathId,promptForm,select,showSecret,table,toast
} from './ui.js';
import {auditTable,billingPage} from './finance.js';

const models={auto:'Automatic',extractive:'Local extraction',reranker:'BGE · local reranking','local-qwen':'Qwen · local',
  ollama:'Ollama',vllm:'vLLM',huggingface:'Hugging Face',external:'External API'};
const modelName=id=>models[id]||label(id);
const providers=()=>session.providers.map(id=>[id,modelName(id)]);
const bases=(data,extra=[])=>[...new Set(['General',...data.kbs,...extra])].map(kb=>[kb,kb]);
const nameField=title=>field(title,input('name',{maxlength:64,autocomplete:'off'}));

export function historyList(chats, go, id) {
  return div('history',el('p','eyebrow','Conversations'),chats.length
    ? chats.map(chat=>el('button',{type:'button',class:'nav-link',title:chat.title,
      onclick:()=>go('chat',{id:chat.id}),'aria-current':chat.id===id?'true':null},
      icon('chat'),el('span','truncate',chat.title)))
    : hint('Saved chats appear here.'));
}

function message({role,content,sources,provider,refused,latency_ms,fallback}) {
  if(role==='user') return el('article','outgoing',el('span','sr','You'),el('p','prose',content));
  return el('article','answer',div('author',el('img',{src:'/static/icon.svg',alt:''}),'Atlas',
    refused && badge('No supporting evidence','amber'),fallback && badge('Fallback','amber')),
    el('p','prose',content),
    sources?.length && sources.length>0
      ? div('sources',sources.map(source=>el('span','source',icon('file'),source))) : null,
    provider && el('small','muted',modelName(provider),latency_ms!=null ? ' · '+format(latency_ms)+' ms' : ''));
}

async function chatPage(data,ctx) {
  const {go,params,active}=ctx;
  let id=params.id;
  const saved=id?await api('chats/'+pathId(id)):{};
  const agent=saved.agent_id||params.agent;
  const selected=data.agents.find(a=>a.id===agent);
  const kb=select('kb',bases(data,saved.kb?[saved.kb]:[]),saved.kb||selected?.kb||params.kb||'General','Knowledge base');
  const agents=[['','No agent'],...data.agents.map(a=>[a.id,a.name])];
  const choices=providers().filter(([id])=>id!=='external'||data.org.provider==='external');
  const missingAgent=Boolean(agent && !selected);
  const missingModel=Boolean(saved.provider && !choices.some(([id])=>id===saved.provider));
  if(missingAgent) agents.push([agent,'Removed agent']);
  if(missingModel) choices.push([saved.provider,modelName(saved.provider)+' · unavailable']);
  const agentField=select('agent_id',agents,agent||'','Agent');
  const model=select('provider',choices,saved.provider||data.org.provider,'Model');
  const question=el('textarea',{name:'question','aria-label':'Question',required:true,rows:2,
    maxlength:2000,placeholder:'Ask about your documents…'});
  const send=el('button',{class:'primary send',type:'submit','aria-label':'Send question',title:'Send question'},icon('arrowUp'));
  const note=el('p','chat-note');
  const error=errorLine();
  const docCount=el('p','muted');
  const feed=div({class:'feed',role:'log','aria-label':'Messages'},(saved.messages||[]).map(message));
  const addFile=button('Upload a document',()=>upload(ctx,kb.value,data,uploaded=>{
    // Stay on this page so a new upload never clears the draft question.
    data.documents.push(uploaded);
    if(!data.kbs.includes(uploaded.kb)) {
      data.kbs.push(uploaded.kb);
      kb.add(new Option(uploaded.kb,uploaded.kb));
    }
    if(uploaded.kb!==kb.value) agentField.value='';
    kb.value=uploaded.kb;
    update();
    question.focus();
  }),'upload','link');
  const hero=div('welcome',div('welcome-art'),el('h1',{},'Ask your workspace'),docCount,addFile);
  const controls=div('composer-options',field('Knowledge base',kb),field('Agent',agentField),field('Model',model));
  const form=el('form','compose',div('paper',question,div('composer-bar',controls,send)),error,note);
  const shell=div('chat-screen');
  shell.append(div('chat-header',
    el('strong','truncate',data.chats.find(c=>c.id===id)?.title||'New conversation'),
    div('actions',action('Delete chat','trash',()=>confirmAction('Delete chat?',
      'This conversation and its answers will be removed.','Delete chat',
      ()=>remove('chats/'+pathId(id)),()=>go('chat')),'remove'),
    button('New chat',()=>go('chat'),'plus'))),feed,hero,form);

  function update() {
    const chosen=data.agents.find(a=>a.id===agentField.value);
    if(chosen) kb.value=chosen.kb;
    kb.disabled=Boolean(chosen||id);
    agentField.disabled=Boolean(id);
    model.disabled=Boolean(id);
    const available=data.documents.filter(d=>d.kb===kb.value).length;
    docCount.textContent=available ? available+' document'+(available===1?'':'s')+' in '+kb.value+
      (chosen?' · '+label(chosen.workflow):'') : 'Add a document to '+kb.value+' to get an answer with sources.';
    addFile.hidden=available>0;
    question.disabled=missingAgent||missingModel;
    send.disabled=question.disabled||!question.value.trim()||form.getAttribute('aria-busy')==='true';
    const remote=!['auto','extractive','reranker','local-qwen'].includes(model.value);
    note.textContent=question.disabled?'This agent or model is no longer available. Start a new chat to continue.':
      (remote?'Sending shares your question and document excerpts with this provider. ':'Check the cited sources. ')+
      'Administrators can export all team conversations.';
    shell.classList.toggle('has-turns', Boolean(id));
    shell.querySelector('.remove').hidden=!id;
    hero.hidden=Boolean(id);
    feed.hidden=!id;
  }
  for(const field of [agentField,kb,model]) field.addEventListener('change',update);
  question.addEventListener('input',update);
  question.addEventListener('keydown',event=>{
    if(event.key==='Enter' && !event.isComposing && !event.shiftKey && !send.disabled) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  update();
  handle(form,async()=>{
    const prompt=question.value.trim();
    if(!prompt) return;
    const request={question:prompt,kb:kb.value,provider:model.value};
    if(id) request.chat_id=id;
    if(agentField.value) request.agent_id=agentField.value;
    const user=message({role:'user',content:prompt});
    const waiting=div('loader','Checking the knowledge base…');
    feed.append(user,waiting);
    shell.classList.add('has-turns');
    hero.hidden=true;
    feed.hidden=false;
    feed.scrollTop=feed.scrollHeight;
    question.value='';
    question.readOnly=true;
    for(const control of shell.querySelectorAll('button,select')) control.disabled=true;
    try {
      const result=await post('ask',request);
      if(!active()) return;
      id=result.chat_id;
      const reply=message({...result,role:'assistant',content:result.answer});
      waiting.replaceWith(reply);
      reply.scrollIntoView({block:'nearest'});
      shell.querySelector('.chat-header strong').textContent=id===params.id ?
        data.chats.find(c=>c.id===id)?.title||prompt : prompt;
      try {
        const fresh=await api('workspace');
        ctx.updateHistory(fresh,id);
        shell.querySelector('.chat-header strong').textContent=fresh.chats.find(c=>c.id===id)?.title||prompt;
      } catch {if(active()) toast('Refresh to see the latest conversation list.');}
    } catch(err) {
      user.remove();
      waiting.remove();
      question.value=prompt;
      throw err;
    } finally {
      question.readOnly=false;
      for(const control of shell.querySelectorAll('button,select')) control.disabled=false;
      if(active()) question.focus({preventScroll:true});
    }
  },update);
  return shell;
}

function upload(ctx,kb,data,done=ctx.reload) {
  const list=el('datalist',{id:'known-bases'},bases(data).map(([v])=>el('option',{value:v})));
  const file=input('file',{type:'file',accept:'.md,.txt,.pdf'});
  promptForm({title:'Upload a document',submit:'Upload',fields:[
    field('Knowledge base',input('kb',{value:kb,maxlength:64,list:list.id,autocomplete:'off'}),
      'Choose an existing base or type a new name.'),list,
    field('Document',file,'Text, Markdown or PDF · Up to 2 MiB. All members can use and delete this file.')],
    run:async (fields,form)=>{
      if(file.files[0].size>2*1024*1024) throw new Error('Choose a file of 2 MiB or less.');
      const base=fields.kb.trim();
      if(!base) throw new Error('Enter a knowledge base name.');
      form.set('kb',base);
      const {id}=await post('documents',form);
      return {id,kb:base,name:fields.file.name};
    },done:uploaded=>{done(uploaded);toast('Document uploaded.');}});
}

function documents(data,ctx) {
  const create=()=>upload(ctx,'General',data);
  const filter=select('filter',[['','All bases'],...bases(data)],'','Filter by knowledge base');
  const listing=div('');
  function render() {
    const docs=data.documents.filter(d=>!filter.value||filter.value===d.kb);
    const rows=docs.map(doc=>[
      div('name',icon('file'),el('strong','break',doc.name)),doc.kb,bytes(doc.bytes),date(doc.created),
      div('actions',action('Ask about '+doc.kb,'chat',()=>ctx.go('chat',{kb:doc.kb})),
        action('Delete '+doc.name,'trash',()=>confirmAction('Delete document?',
          doc.name+' will be removed from '+doc.kb+'. Previously saved replies can still contain excerpts.',
          'Delete document',()=>remove('documents/'+pathId(doc.id)),ctx.reload),'remove'))]);
    listing.replaceChildren(rows.length?table(['Document','Knowledge base','Size','Added','Actions'],rows):
      empty('folder','No documents yet','Upload a file to make it searchable by your team.',
        button('Select a file',()=>upload(ctx,filter.value||'General',data),'upload')));
  }
  filter.onchange=render;
  render();
  return div('page',heading('Knowledge bases','All members can use and delete documents in these shared knowledge bases.',
    button('Upload document',create,'upload','primary')),
    panel('Documents · '+data.documents.length,listing,filter));
}

const workflows={research:'Find evidence for a specific question.',summarize:'Summarise the relevant parts of the knowledge base.',
  compare:'Compare the evidence for two topics.'};
function agents(data,ctx) {
  const add=()=>promptForm({title:'Create agent',submit:'Create agent',run:d=>post('agents',d),done:ctx.reload,
    fields:[nameField('Agent name'),field('Workflow',select('workflow',Object.keys(workflows),'research')),
      field('Knowledge base',select('kb',bases(data),'General')),
      hint('Agents stay within the selected base and use a predefined workflow.')]});
  return div('page',heading('Agents','All members can run and delete shared agents.',
    button('Create agent',add,'plus','primary')),
    data.agents.length ? div('cards',data.agents.map(agent=>
      el('section','panel padded stack',div('spread',div('tile',icon('agent')),
        action('Delete '+agent.name,'trash',()=>confirmAction('Delete agent?',
          'Remove '+agent.name+' from the organisation?','Delete agent',
          ()=>remove('agents/'+pathId(agent.id)),ctx.reload),'remove')),
      div('stack tight',el('h2','break',agent.name),badge(label(agent.workflow)),hint(workflows[agent.workflow])),
      div('name',icon('books'),agent.kb),
      button('Use agent',()=>ctx.go('chat',{agent:agent.id}),'arrow')))) :
      div('panel',empty('agent','Create your first agent','Choose a research, summary or comparison workflow.')));
}

function team(data,ctx) {
  const add=()=>promptForm({title:'Add team member',fields:[credentials(),
    field('Role',select('role',[['member','Member'],['admin','Administrator']],'member'),
      'Administrators can also manage users, models, API keys and organisation data.')],
    submit:'Create account',run:d=>post('team',d),done:ctx.reload});
  return div('page',heading('Team',data.org.name,button('Add member',add,'plus','primary')),
    panel('People · '+data.team.length,table(['Email address','Role','Actions'],data.team.map(person=>[
      el('strong','break',person.email),badge(label(person.role)),person.id===session.user.id ? 'You':
        button('Remove',()=>confirmAction('Remove member?',person.email+' will lose access to this workspace.',
          'Remove',()=>remove('team/'+pathId(person.id)),ctx.reload),null,'link remove')]))));
}

function keys(data,ctx) {
  const reveal=result=>{ctx.reload();showSecret('API key',result.key);};
  const add=()=>promptForm({title:'Create API key',submit:'Create key',
    fields:[nameField('Key name'),hint('The key can list documents and ask questions in this organisation.')],
    run:d=>post('keys',d),done:reveal});
  return div('page',heading('API keys','Connect an application to this organisation.',
    button('Create key',add,'plus','primary')),
    panel('Active keys',data.keys.length ? table(['Name','Prefix','Created','Actions'],data.keys.map(key=>[
      el('strong','break',key.name),el('code',{},key.prefix+'…'),date(key.created),div('actions',
        button('Rotate',()=>confirmAction('Rotate key?','The previous key will stop working immediately.',
          'Rotate',()=>post('keys/'+pathId(key.id)+'/rotate'),reveal),'refresh','outline'),
        action('Revoke '+key.name,'trash',()=>confirmAction('Revoke key?',key.name+' will stop working immediately.',
          'Revoke',()=>remove('keys/'+pathId(key.id)),ctx.reload),'remove'))])) :
      empty('key','No active keys','Create a key for each integration so you can revoke it separately.')),
    panel('Developer API',div('padded stack tight',hint('Send the key in an Authorization header. Keep it on your server.'),
      el('code','sample','POST /v1/ask\nAuthorization: Bearer <your API key>\nContent-Type: application/json\n\n'+
        JSON.stringify({kb:'General',question:'When does the office open?'},null,2)))));
}

function settings(data,ctx) {
  const {org}=data;
  const form=el('form','padded stack',
    field('Default model',select('provider',providers(),org.provider),
      session.providers.includes('external')?'Selecting External API lets this team send questions and excerpts to the configured external provider.':'Only enabled providers are listed.'),
    field('Evidence limit',input('context_limit',{type:'number',min:500,max:8000,value:org.context_limit}),
      'Characters of document context per request, from 500 to 8,000.'),
    errorLine(),div('row',el('button',{class:'primary',type:'submit'},'Save settings')));
  handle(form,async d=>{
    await api('settings','PATCH',{...d,context_limit:Number(d.context_limit)});
    ctx.reload();toast('Workspace settings saved.');
  });
  const erase=()=>promptForm({title:'Delete organisation?',danger:true,submit:'Delete permanently',
    fields:[hint('All team accounts, documents, agents and chats in this organisation will be deleted. This cannot be undone.'),
      field('Enter the organisation name',input('confirm',{autocomplete:'off'})),
      field('Your password',input('password',{type:'password',autocomplete:'current-password'}))],
    run:d=>{
      if(d.confirm!==org.name) throw new Error('Enter the exact name '+org.name+' to continue.');
      return remove('organisation',d);
    },done:ctx.signedOut});
  return div('page',heading('Settings',org.name),
    div('two-col',panel('Model & context',form),panel('Organisation data',div('padded stack',
      hint('Exports include all team conversations and shared documents. Store this data securely.'),
      el('a',{class:'outline button',href:'/v1/export',download:'atlas-export.json'},icon('download'),'Export data'),
      el('hr'),hint('Permanently delete your organisation and its data.'),
      button('Delete organisation',erase,'trash','outline remove')))),
    panel('Recent activity',auditTable(data.audit)));
}

export async function customerPage(page,ctx) {
  const data=await api('workspace');
  ctx.updateHistory(data,ctx.params.id);
  if(page==='chat') return chatPage(data,ctx);
  if(page==='billing') return billingPage();
  return ({team,documents,agents,keys,settings})[page](data,ctx);
}
