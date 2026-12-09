"""FastAPI adapter for existing DOC AI Colab notebook. No model reload."""
from pathlib import Path
import secrets, time, threading, sqlite3, tempfile, re, shutil, os
from fastapi import FastAPI, Depends, Header, HTTPException, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

class Login(BaseModel):
    username: str = Field(min_length=1,max_length=100)
    password: str = Field(min_length=1,max_length=72)
class NewUser(BaseModel):
    username: str = Field(min_length=3,max_length=60,pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=12,max_length=72)
    role: str
class RoleChange(BaseModel):
    role: str
class Question(BaseModel):
    question: str = Field(min_length=1,max_length=4000)

EXTENSIONS={'.pdf','.docx','.xlsx','.png','.jpg','.jpeg','.txt'}
MAX_FILE=20*1024*1024

def create_app(ns, frontend_dir, db_path='document_system.db'):
    required=['authenticate','get_role','rag_chatbot','embedding_model','documents','chunks','index','save_chat','get_chat_history','log_action']
    missing=[k for k in required if k not in ns]
    if missing: raise RuntimeError('Run previous Colab cells first: '+', '.join(missing))
    app=FastAPI(title='Document Intelligence AI Workspace',docs_url=None,redoc_url=None,openapi_url=None)
    db_path=str(Path(db_path).resolve())
    sessions={}; attempts={}; guard=threading.RLock(); kb=ns.get('kb_lock',threading.RLock())
    def audit(user,action,details=''):
        ns['log_action'](user,action,details)
    def who(
        authorization: str | None = Header(default=None),
        x_docai_session: str | None = Header(default=None)
    ):
        token = x_docai_session

        if not token and authorization and authorization.startswith('Bearer '):
            token = authorization[7:]

        if not token:
            raise HTTPException(401, 'Sign in required')
        with guard:
            s=sessions.get(token)
            if not s or s[1]<time.time():
                sessions.pop(token,None); raise HTTPException(401,'Session expired')
        role=ns['get_role'](s[0]);
        if role not in ('admin','operations','employee'): raise HTTPException(401,'Account unavailable')
        return {'username':s[0],'role':role,'token':token}
    def allowed(u,roles):
        if u['role'] not in roles:
            audit(u['username'],'ACCESS_DENIED');raise HTTPException(403,'Permission denied')
    @app.middleware('http')
    async def security_headers(request,call_next):
        response=await call_next(request)
        response.headers['Cache-Control']='no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        return response
    @app.post('/api/login')
    def login(body:Login, request:Request):
        # Per-account throttling, independent of proxy IP.
        now=time.time(); name=body.username.strip()
        with guard:
            if len(attempts)>2000:
                for key in list(attempts):
                    if now-attempts[key][0]>300: attempts.pop(key,None)
                if len(attempts)>2000: raise HTTPException(429,'Try again later')
            start,n=attempts.get(name,(now,0))
            if now-start>300: start,n=now,0
            if n>=8: raise HTTPException(429,'Try again in five minutes')
            attempts[name]=(start,n+1)
        if len(body.password.encode())>72 or not ns['authenticate'](name,body.password): raise HTTPException(401,'Invalid username or password')
        role=ns['get_role'](name)
        if role not in ('admin','operations','employee'): raise HTTPException(401,'Invalid account')
        token=secrets.token_urlsafe(32)
        with guard:
            attempts.pop(name,None)
            for key in list(sessions):
                if sessions[key][1]<now: sessions.pop(key,None)
            sessions[token]=(name,now+8*3600)
        audit(name,'LOGIN');return {'token':token,'username':name,'role':role}
    @app.post('/api/logout')
    def logout(u=Depends(who)):
        with guard: sessions.pop(u['token'],None)
        audit(u['username'],'LOGOUT');return {'ok':True}
    @app.get('/api/me')
    def me(u=Depends(who)):return {'username':u['username'],'role':u['role']}
    @app.get('/api/documents')
    def documents(u=Depends(who)):
        with kb:
            groups={}
            for d in ns['documents']:
                name=d['filename']; groups.setdefault(name,set()).add(str(d['page']))
            return [{'name':name,'format':Path(name).suffix.lstrip('.').upper(),'sections':len(pages),'status':'Indexed'} for name,pages in sorted(groups.items())]
    @app.get('/api/stats')
    def stats(u=Depends(who)):
        with kb:return {'documents':len({d['filename'] for d in ns['documents']}),'sections':len(ns['documents']),'chunks':len(ns['chunks']),'model':str(ns.get('MODEL_ID', 'Qwen CPU'))}
    @app.post('/api/chat')
    def chat(q:Question,u=Depends(who)):
        question=q.question.strip()
        if not question:raise HTTPException(400,'Enter a question')
        with kb: answer=ns['rag_chatbot'](question)
        ns['save_chat'](u['username'],question,answer);audit(u['username'],'AI_QUERY')
        return split_answer(answer)
    @app.get('/api/history')
    def history(u=Depends(who)):
        return [{'date':r[2],'question':r[0],**split_answer(r[1])} for r in ns['get_chat_history'](u['username'])[:100]]
    @app.get('/api/audit')
    def logs(u=Depends(who)):
        allowed(u,{'admin'})
        with sqlite3.connect(db_path) as conn:
            rows=conn.execute('SELECT created_at,username,action,details FROM audit_logs ORDER BY id DESC LIMIT 200').fetchall()
        return [{'date':r[0],'user':r[1],'action':r[2],'details':r[3]} for r in rows]
    @app.get('/api/users')
    def users(u=Depends(who)):
        allowed(u,{'admin'})
        with sqlite3.connect(db_path) as conn:rows=conn.execute('SELECT username,role FROM users ORDER BY username').fetchall()
        return [{'username':r[0],'role':r[1]} for r in rows]
    @app.post('/api/users')
    def add_user(body:NewUser,u=Depends(who)):
        allowed(u,{'admin'})
        if body.role not in {'admin','operations','employee'} or len(body.password.encode())>72:
            raise HTTPException(400,'Invalid role or password')
        if 'create_user' not in ns:raise HTTPException(503,'Run the Colab user creation function first')
        with guard:
            if ns['get_role'](body.username):raise HTTPException(409,'Username already exists')
            ns['create_user'](body.username,body.password,body.role)
        audit(u['username'],'USER_CREATED',body.username+': '+body.role);return {'ok':True}
    @app.patch('/api/users/{name}')
    def change_role(name:str,body:RoleChange,u=Depends(who)):
        allowed(u,{'admin'})
        if body.role not in {'admin','operations','employee'}:raise HTTPException(400,'Invalid role')
        if name==u['username']:raise HTTPException(400,'Cannot change your own role')
        with guard, sqlite3.connect(db_path) as conn:
            cur=conn.execute('UPDATE users SET role=? WHERE username=?',(body.role,name))
            if not cur.rowcount:raise HTTPException(404,'User not found')
        audit(u['username'],'ROLE_CHANGED',name+': '+body.role);return {'ok':True}
    @app.get('/api/settings')
    def settings(u=Depends(who)):
        allowed(u,{'admin'})
        return {
            'model': str(ns.get('MODEL_ID', 'Qwen CPU')),
            'retrieval': 'Hybrid Search + Spatial Analysis',
            'temperature': 'Deterministic',
            'max_new_tokens': '768',
            'top_p': 'Disabled',
            'top_k': 'Disabled',
            'ocr': 'Arabic + English',
            'chunk_size': '900',
            'overlap': '200',
            'note': 'Development preview - CPU mode'
        }
    @app.post('/api/upload')
    def upload(files:list[UploadFile]=File(...),u=Depends(who)):
        allowed(u,{'admin','operations'})
        raise HTTPException(503,'Uploads temporarily disabled during storage integration')
        if not 1<=len(files)<=20:raise HTTPException(400,'Select 1–20 files')
        added=[]; outcomes=[]
        with kb: existing={d['filename'].casefold() for d in ns['documents']}
        with tempfile.TemporaryDirectory(prefix='docai-') as tmp:
            for f in files:
                name=Path((f.filename or '').replace('\\','/')).name
                ext=Path(name).suffix.lower()
                if not name or ext not in EXTENSIONS:
                    outcomes.append({'name':name,'status':'Rejected: unsupported format'});continue
                if name.casefold() in existing:
                    outcomes.append({'name':name,'status':'Skipped: filename already indexed'});continue
                folder=Path(tempfile.mkdtemp(dir=tmp)); path=folder/name
                data=f.file.read(MAX_FILE+1)
                if len(data)>MAX_FILE or not data:
                    outcomes.append({'name':name,'status':'Rejected: empty or over 20 MB'});continue
                try:
                    path.write_bytes(data); docs=ns['extract_document'](str(path))
                    if not docs: raise ValueError('No extracted text')
                    added.extend(docs);existing.add(name.casefold());outcomes.append({'name':name,'status':'Extracted','sections':len(docs)})
                except Exception:
                    outcomes.append({'name':name,'status':'Failed: extraction error'});audit(u['username'],'UPLOAD_FAILED',name)
        if added:
            import numpy as np, faiss
            with kb:
                current_names={d['filename'].casefold() for d in ns['documents']}
                if any(d['filename'].casefold() in current_names for d in added):
                    raise HTTPException(409,'Another upload indexed the same filename. Refresh and retry.')
                merged={(d['filename'],str(d['page']),d['text']):d for d in ns['documents']+added}
                docs=list(merged.values()); chunks=[]
                for d in docs:
                    for start in range(0,len(d['text']),500):
                        text=d['text'][start:start+600]
                        if text.strip():chunks.append({'filename':d['filename'],'page':d['page'],'text':text})
                vectors=np.asarray(ns['embedding_model'].encode(['passage: '+c['text'] for c in chunks],normalize_embeddings=True),dtype='float32')
                index=faiss.IndexFlatIP(vectors.shape[1]);index.add(vectors)
                ns.update(documents=docs,chunks=chunks,index=index)
            audit(u['username'],'KNOWLEDGE_BASE_UPDATED',str(len(added))+' extracted sections')
            for outcome in outcomes:
                if outcome['status']=='Extracted': outcome['status']='Indexed'
        return {'files':outcomes,'added_sections':len(added)}
    root=Path(frontend_dir).resolve()
    if not (root/'index.html').is_file():raise RuntimeError('Build the React frontend first')
    if (root/'assets').is_dir():app.mount('/assets',StaticFiles(directory=root/'assets'),name='assets')
    @app.get('/')
    def home():return FileResponse(root/'index.html')
    return app

def split_answer(raw):
    raw=str(raw); match=re.search(r'\n\s*(Sources:|Retrieved Sources:|Related Documents \(Unverified Citations\):|Warning: No valid source citation generated\.)',raw,re.I)
    if not match:return {'answer':raw,'sources':'','source_type':'none'}
    label=match.group(1);text=raw[match.end():].strip()
    kind='cited' if label.lower()=='sources:' else 'retrieved' if text else 'none'
    return {'answer':raw[:match.start()].strip(),'sources':text,'source_type':kind}
