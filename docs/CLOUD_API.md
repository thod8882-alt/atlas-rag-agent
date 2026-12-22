# Atlas AI Cloud HTTP contract

Use same-origin JSON. Errors contain `detail`. Dates are Unix seconds. GET /v1/session sets no credentials and returns `{bootstrap:boolean,user:null|{id,email,role,org_id,org_name},csrf:string|null,providers:string[]}`. Logins set HttpOnly cookies and return the same shape. Use the returned CSRF token in `X-CSRF-Token` on mutations. API clients use `Authorization: Bearer <key>` for inference and document listing. No browser storage of passwords or keys.

## Sessions and organisations

- POST /v1/password {current_password,new_password} changes the signed-in user's password, clears every session for this user and requires a new login. Service keys are managed separately.

- POST /v1/bootstrap {email,password} creates the initial platform owner on the local host. Passwords require 12–128 characters.
- POST /v1/login {email,password}, POST /v1/logout {}. Roles are owner (platform), admin (organisation), member (organisation).
- GET /v1/owner/overview returns {orgs:[{id,name,status,created,provider,users,documents,plan}],audit:[{action,at,org_id}],incidents:number,performance:{requests,errors,avg_ms},alerts:string[]}.
- POST /v1/owner/orgs {name,email,password,plan} creates an organisation and its first administrator. Plan is starter, professional, business or enterprise. Return {id,name}. PATCH /v1/owner/orgs/{id} {status:"active"|"suspended"}. Owner has no document or chat access. See the separate compute and economics contracts.

## Customer workspace

- GET /v1/workspace returns {org:{id,name,provider,context_limit},documents:[{id,name,bytes,created,kb}],agents:[{id,name,workflow,kb}],chats:[{id,title,created}],kbs:string[],team:[{id,email,role}],keys:[{id,name,prefix,created}],audit:[{action,at}]}. Team, keys and audit are empty for non-admins. Use "General" as the default kb and a free text kb name for a new one.
- POST /v1/documents multipart fields file (txt, md or pdf, 2 MiB maximum), kb. DELETE /v1/documents/{id}. POST /v1/agents {name,workflow:"research"|"summarize"|"compare",kb}, DELETE /v1/agents/{id}. All members may create and delete documents and agents in their organisation. No raw HTML rendering.
- POST /v1/ask {question, kb, chat_id?, agent_id?, provider?} returns {answer,sources:string[],chat_id,provider,latency_ms,refused,request_id,fallback}. Omit chat_id on a new chat. GET /v1/chats/{id} returns {messages:[{role:"user"|"assistant",content,sources:string[]}]}. DELETE /v1/chats/{id}. Chats belong to that user. Provider may be "auto" or a value in session.providers. The chat model chooser also serves as the playground.
- Admin PATCH /v1/settings {provider,context_limit} sets the organisation default and evidence character limit (500–8000). POST /v1/team {email,password,role:"member"|"admin"}, DELETE /v1/team/{id}. POST /v1/keys {name}, POST /v1/keys/{id}/rotate return {key,id,prefix}. DELETE /v1/keys/{id} revokes it.
- Admin GET /v1/export returns a JSON download including all organisation chats, user contact information, documents and billing activity. DELETE /v1/organisation {confirm:organisation name,password} deletes the organisation and signs out. Require explicit confirmation. GET /v1/billing is available to members.

Mutations return {ok:true} unless the response is described above. Lists are refreshed with GET after a change. For authentication use lowercased unique email addresses across organisations. After provisioning the first customer, sign out of the owner account and sign in as that organisation's admin.
