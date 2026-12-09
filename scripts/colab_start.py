"""Run via exec(...) from the original DOC AI Colab notebook, not a fresh runtime."""
def start_document_workspace():
    import sys, subprocess, time, threading, importlib.util, shutil, html
    from pathlib import Path
    from IPython import get_ipython
    from IPython.display import display, HTML
    from google.colab import output

    ns = get_ipython().user_ns
    root = Path('/content/document_workspace/document_workspace')
    required = ['authenticate','get_role','create_user','rag_chatbot','embedding_model','documents','chunks','index','save_chat','get_chat_history','log_action']
    missing = [key for key in required if key not in ns]
    if missing:
        raise RuntimeError('Run the previous notebook cells first: ' + ', '.join(missing))
    db = (Path(__file__).resolve().parents[1] / 'database' / 'document_system.db').resolve()
    if not db.is_file():
        raise RuntimeError('document_system.db not found. Use the original notebook working directory.')
    if not shutil.which('npm'):
        raise RuntimeError('Node.js and npm must be installed in this Colab runtime.')
    subprocess.run([sys.executable,'-m','pip','install','-q','fastapi','uvicorn','python-multipart'],check=True)
    frontend=root/'frontend'
    subprocess.run(['npm','install','--no-audit','--no-fund'],cwd=frontend,check=True)
    subprocess.run(['npm','run','build'],cwd=frontend,check=True)
    import uvicorn
    spec=importlib.util.spec_from_file_location('document_workspace_backend',root/'backend.py')
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    app=module.create_app(ns,frontend/'dist',db)
    # Stop old instances before serving the same notebook data.
    old=ns.get('docai_server'); thread=ns.get('docai_server_thread')
    if old is not None:
        old.should_exit=True
        if thread is not None:thread.join(timeout=10)
        if thread is not None and thread.is_alive():raise RuntimeError('Previous server still running; stop it first.')
    demo=ns.get('demo')
    if demo is not None and hasattr(demo,'close'):
        demo.close()
    server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=7861,log_level='warning'))
    thread=threading.Thread(target=server.run,daemon=True)
    ns['docai_server']=server;ns['docai_server_thread']=thread
    thread.start()
    for _ in range(100):
        if server.started:break
        if not thread.is_alive():raise RuntimeError('FastAPI server failed to start. Check port 7861.')
        time.sleep(.1)
    if not server.started:raise RuntimeError('FastAPI did not start.')
    url=output.eval_js('google.colab.kernel.proxyPort(7861)')
    display(HTML(f'<a href="{html.escape(url,quote=True)}" target="_blank" rel="noopener noreferrer">Open Document Intelligence Workspace</a>'))
    print('Private development preview. Keep this runtime connected. Use synthetic documents only until production security is ready.')

start_document_workspace()
