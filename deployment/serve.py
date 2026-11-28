from pathlib import Path
import sys,os,subprocess,signal
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dotenv import load_dotenv
load_dotenv(ROOT/'.env')
from aeris.service import start
server,service=start(ROOT,os.environ.get('AERIS_BIND','127.0.0.1'),int(os.environ.get('AERIS_PORT','8001')))
def stop(*args):
    server.shutdown()
    if service.ledger.pool:service.ledger.pool.close()
    raise SystemExit(0)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
print('AERIS authenticated UI: http://127.0.0.1:'+os.environ.get('AERIS_PORT','8001'),flush=True)
# The legacy Streamlit workspace is not launched: it has no role-aware session.
import threading
threading.Event().wait()
