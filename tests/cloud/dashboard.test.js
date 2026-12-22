// Browser integration test. Set ATLAS_TEST_CHROMIUM to a local Chromium executable,
// install playwright-core for Node, then run node --test tests/cloud/dashboard.test.js.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { randomUUID } = require('node:crypto');
const { once } = require('node:events');
const { mkdirSync } = require('node:fs');
const { join } = require('node:path');
const { createInterface } = require('node:readline');

const root = join(__dirname, '..', '..');
const python = process.env.ATLAS_TEST_PYTHON || join(root,'.venv',
  process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const executablePath = process.env.ATLAS_TEST_CHROMIUM;

async function server(t) {
  const script = `
import os
import socket
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
for key in list(os.environ):
    if key.startswith(('ATLAS_', 'GEMINI_', 'LANGSMITH_', 'LANGCHAIN_')):
        os.environ.pop(key, None)
import uvicorn
from atlas_cloud.app import create_app
with TemporaryDirectory() as home, socket.socket() as sock:
    app = create_app(Path(home) / 'test.db')
    sock.bind(('127.0.0.1', 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level='warning', proxy_headers=False))
    worker = threading.Thread(target=srv.run, kwargs={'sockets':[sock]}, daemon=True)
    worker.start()
    try:
        while not srv.started:
            if not worker.is_alive():
                raise RuntimeError('Temporary server failed')
            time.sleep(.04)
        print('http://127.0.0.1:' + str(sock.getsockname()[1]), flush=True)
        sys.stdin.readline()
    finally:
        srv.should_exit = True
        worker.join(10)
`;
  const proc = spawn(python, ['-B','-c',script], {cwd:root,windowsHide:true,stdio:['pipe','pipe','inherit']});
  const closed = once(proc,'close');
  t.after(async () => {proc.stdin.end(); await closed;});
  const line = once(createInterface({input:proc.stdout}),'line');
  const [url] = await Promise.race([line,closed]);
  assert.match(String(url),/^http:\/\/127\.0\.0\.1:\d+$/);
  return url;
}

test('Atlas Cloud role views, isolated upload and chat, one-time keys, usage and planning', {
  skip:!executablePath, timeout:120000
}, async t => {
  const {chromium} = require('playwright-core');
  const base = await server(t);
  const browser = await chromium.launch({headless:true, executablePath});
  t.after(()=>browser.close());
  const context = await browser.newContext({viewport:{width:1400,height:900}});
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',m=>{if(m.type()==='error') errors.push(m.text().slice(0,100));});
  await context.route('**/*',route=>{
    if(new URL(route.request().url()).origin!==base) {
      errors.push('Unexpected external request');
      return route.abort();
    }
    return route.continue();
  });
  page.setDefaultTimeout(6000);
  const click = name=>page.getByRole('button',{name, exact:true}).click();
  const dialog = page.locator('dialog');
  const submit = async () => {
    await dialog.locator('button[type=submit]').click();
    await dialog.locator('button[type=submit]').waitFor({state:'hidden'});
  };
  const credentials = async (user,secret=password)=>{
    await page.locator('input[name=email]').fill(user+'@example.org');
    await page.locator('input[name=password]').fill(secret);
  };
  const nav = async (button,title=button)=>{
    if(page.viewportSize().width<=860) await click('Open navigation');
    await click(button);
    if(title) await page.getByRole('heading',{name:title,exact:true}).first().waitFor();
  };
  const shot = async name=>{
    for(const width of [1400,390,320]){
      await page.setViewportSize({width,height:width===1400?900:830});
      await page.waitForFunction(()=>document.querySelector('main')?.getAttribute('aria-busy')!=='true');
      assert.ok(await page.evaluate(()=>[document.documentElement,document.querySelector('main')].every(
        n=>n.scrollWidth<=n.clientWidth+1)),name+' horizontal overflow at '+width);
      if(process.env.ATLAS_TEST_SHOTS) {
        const out=join(root,'output','refinement','cloud-ui');
        mkdirSync(out,{recursive:true});
        await page.screenshot({path:join(out,name+'-'+width+'.png')});
      }
    }
    await page.setViewportSize({width:1400,height:900});
  };
  const password=randomUUID();
  try {
    await page.goto(base);
    await page.getByRole('heading',{name:'Create owner account'}).waitFor();
    await shot('setup');
    const passwordInput=page.locator('input[name=password]');
    await passwordInput.fill('  12345678901   ');
    assert.equal(await passwordInput.evaluate(control=>control.checkValidity()),false);
    await credentials('owner');
    await click('Create account');
    await page.getByText('Platform overview',{exact:true}).waitFor();
    await page.getByText('Cost coverage',{exact:true}).waitFor();
    const costMetric=label=>page.locator('tr').filter({hasText:label}).locator('td').last().textContent();
    assert.equal(await costMetric('Cost coverage'),'—');
    assert.equal(await costMetric('Requests with a recorded cost'),'0 / 0');
    await shot('overview');
    await click('Account settings');
    await click('Change password');
    await dialog.locator('[name=current_password]').waitFor();
    await click('Cancel');
    await click('New organisation');
    await dialog.locator('input[name=name]').fill('Test organisation');
    await credentials('workspace');
    await submit();
    await click('Manage');
    await click('Edit subscription');
    await dialog.locator('select[name=plan]').selectOption('business');
    await submit();
    await page.getByText('Business',{exact:true}).waitFor();
    await click('Manage');
    await click('Grant credits');
    await dialog.locator('[name=amount_vnd]').fill('12000');
    await dialog.locator('[name=reference]').fill(randomUUID());
    await submit();
    await click('Manage');
    await dialog.getByText('12,000 ₫',{exact:true}).waitFor();
    await click('Close');
    await nav('Compute');
    await click('Register node');
    await dialog.locator('[name=name]').fill('Synthetic compute');
    await dialog.locator('[name=modelList]').fill('');
    await submit();
    const assign=async model=>{
      await click('Inspect');
      await click('Edit allocation');
      await dialog.locator('[name=models]').fill(model);
      await dialog.locator('[name=slots]').fill('3');
      await submit();
    };
    await page.getByText(/Inspect a node to assign/).waitFor();
    await assign('demo-model');
    await page.getByRole('button',{name:'Run simulation'}).waitFor();
    await assign('');
    await page.getByText(/Inspect a node to assign/).waitFor();
    assert.equal(await page.getByRole('button',{name:'Run simulation'}).count(),0);
    await assign('demo-model');
    await click('Run simulation');
    await submit();
    await page.getByRole('heading',{name:'Latest reservations'}).waitFor();
    await shot('compute');
    await nav('Cost planner');
    await page.locator('.edit summary').click();
    await page.locator('[name=revenue_per_gpu_hour_vnd]').fill('5000');
    await click('Calculate scenarios');
    await page.locator('.edit form').waitFor({state:'hidden'});
    await shot('roi');
    await page.getByRole('button',{name:'Owned server'}).first().click();
    await dialog.locator('svg.projection').waitFor();
    await click('Close');
    await nav('Audit log');
    await click('Sign out');
    await page.locator('form.auth-form').waitFor();
    await shot('login');
    await credentials('workspace');
    await click('Sign in');
    await page.getByRole('heading',{name:'Ask your workspace'}).waitFor();
    await shot('chat');
    await page.locator('textarea').fill('Draft question');
    await click('Upload a document');
    await dialog.locator('[name=kb]').fill('First base');
    await dialog.locator('[type=file]').setInputFiles({name:'project.md',mimeType:'text/markdown',
      buffer:Buffer.from('The next team meeting starts at 10:30.')});
    await submit();
    assert.equal(await page.locator('textarea').inputValue(),'Draft question');
    assert.equal(await page.locator('select[name=kb]').inputValue(),'First base');
    await nav('Knowledge bases');
    await click('Upload document');
    await dialog.locator('[name=kb]').fill('Archives');
    await dialog.locator('[type=file]').setInputFiles({name:'hours.txt',mimeType:'text/plain',
      buffer:Buffer.from('The archive opens at 09:15 every morning.')});
    await submit();
    await page.getByText('hours.txt',{exact:true}).waitFor();
    await shot('documents');
    await nav('Agents');
    await click('Create agent');
    await dialog.locator('[name=name]').fill('Guide');
    await dialog.locator('[name=kb]').selectOption('Archives');
    await submit();
    await click('Use agent');
    await page.locator('textarea').fill('When does the archive open?');
    await click('Send question');
    await page.locator('.answer').getByText(/09:15/).waitFor();
    await page.locator('.source').filter({hasText:'hours.txt'}).waitFor();
    await page.locator('.compose[aria-busy="false"]').waitFor();
    assert.equal(await page.getByRole('button',{name:'Send question'}).isDisabled(),true);
    await shot('answer');
    await nav('Agents');
    await click('Delete Guide');
    await submit();
    await page.locator('.history .nav-link').first().click();
    await page.getByText(/no longer available/).waitFor();
    assert.equal(await page.locator('textarea').isDisabled(),true);
    await nav('Usage & billing');
    await shot('usage');
    await nav('API keys');
    await click('Create key');
    await dialog.locator('[name=name]').fill('Integration test');
    await submit();
    const token=dialog.locator('.secret input');
    await token.waitFor();
    const key=await token.inputValue();
    assert.ok(key.startsWith('atlas_'));
    await click('Done');
    await page.waitForFunction(()=>!document.querySelector('.secret'));
    assert.equal(await page.evaluate(k=>[document.body.innerHTML,location.href,
      JSON.stringify(localStorage),JSON.stringify(sessionStorage)].some(x=>x.includes(k)),key),false);
    await click('Rotate');
    await submit();
    await token.waitFor();
    assert.ok(await token.inputValue()!==key);
    await click('Done');
    await click('Revoke Integration test');
    await submit();
    await page.getByText('No active keys',{exact:true}).waitFor();
    await nav('Team');
    await click('Add member');
    await credentials('member');
    await submit();
    await page.getByText('member@example.org',{exact:true}).waitFor();
    await nav('Settings');
    await click('Account & security');
    await dialog.getByText(/Administrators can export all team conversations/).waitFor();
    await click('Change password');
    await click('Cancel');
    await page.setViewportSize({width:390,height:844});
    await nav('Knowledge bases');
    const other=await context.newPage();
    other.setDefaultTimeout(6000);
    await other.goto(base+'/#documents');
    await other.getByText('hours.txt',{exact:true}).waitFor();
    await nav('Sign out',null);
    await other.locator('form.auth-form').waitFor();
    assert.equal(await other.getByText('hours.txt',{exact:true}).count(),0);
    await other.close();
    await credentials('member');
    await click('Sign in');
    await nav('Knowledge bases');
    assert.equal(await page.locator('nav').getByText('API keys').count(),0);
    assert.equal(await page.locator('nav').getByText('Organisations').count(),0);
    const replacement=randomUUID();
    await click('Account & security');
    await click('Change password');
    assert.equal(await dialog.locator('input[type=password]').count(),3);
    await dialog.locator('[name=current_password]').fill(password);
    await dialog.locator('[name=new_password]').fill(replacement);
    await dialog.locator('[name=confirmation]').fill(randomUUID());
    await click('Update password');
    await dialog.getByText(/new passwords do not match/).waitFor();
    await dialog.locator('[name=confirmation]').fill(replacement);
    await submit();
    await page.getByText(/Password changed/).waitFor();
    assert.equal(await page.evaluate(k=>[document.body.innerHTML,location.href,
      JSON.stringify(localStorage),JSON.stringify(sessionStorage)].some(x=>x.includes(k)),replacement),false);
    assert.equal(await page.locator('input[name=password]').inputValue(),'');
    await credentials('member',replacement);
    await click('Sign in');
    await page.getByRole('heading',{name:'Ask your workspace'}).waitFor();
    await context.clearCookies();
    await page.evaluate(()=>window.dispatchEvent(new Event('focus')));
    await page.locator('form.auth-form').waitFor();
    assert.equal(await page.locator('aside').count(),0);
    await credentials('owner');
    await click('Sign in');
    await page.getByText('Platform overview',{exact:true}).waitFor();
    assert.equal(await costMetric('Cost coverage'),'0%');
    assert.equal(await costMetric('Requests with a recorded cost'),'0 / 1');
    assert.equal(await costMetric('Cost per success'),'—');
    assert.deepEqual(errors,[]);
  } catch(err) {
    console.log('Dashboard diagnostics',errors,await page.locator('[role=alert]').allTextContents());
    throw err;
  }
});
