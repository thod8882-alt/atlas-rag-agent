// A session lives only in memory. The browser holds the HttpOnly cookie.
export let session;
export function setSession(next) {
  session = next;
}

function detail(result) {
  const d=result?.detail;
  if (typeof d === 'string') return d;
  if (Array.isArray(d)) return d.map(issue=>{
    const field=issue.loc?.at(-1);
    return (typeof field === 'string' ? field.replaceAll('_',' ')+' — ' : '') + issue.msg;
  }).join('. ');
  return 'Atlas could not complete the request. Please try again.';
}

export async function api(path, method='GET', body) {
  const current=session;
  const headers={Accept:'application/json'};
  if (method!=='GET' && current?.csrf) headers['X-CSRF-Token']=current.csrf;
  if (body && !(body instanceof FormData)) {
    headers['Content-Type']='application/json';
    body=JSON.stringify(body);
  }
  let response;
  try {
    response=await fetch('/v1/'+path,{method,headers,body,credentials:'same-origin',redirect:'error',cache:'no-store'});
  } catch {
    throw new Error('Connection lost. Refresh before retrying a change.');
  }
  const result=response.status===204 ? {} : await response.json().catch(()=>null);
  if (current !== session) throw new Error('Session changed.');
  if (!response.ok || !result) {
    if (current?.user) {
      if(response.status===401) window.dispatchEvent(new Event('atlas:signed-out'));
      else if(path!=='session' && response.status===403) window.dispatchEvent(new Event('atlas:check-session'));
    }
    throw new Error(detail(result));
  }
  return result;
}

export const post = (path,data={}) => api(path,'POST',data);
export const remove = (path,data) => api(path,'DELETE',data);
