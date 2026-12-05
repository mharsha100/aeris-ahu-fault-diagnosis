"""Offline pattern check. Prints paths and rule names only. Review findings manually."""
import gzip, io, re, subprocess, sys, zipfile
from pathlib import Path

RULES = {
    'private key': rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----',
    'provider token': rb'(?:gh[pousr]_[\w]{30,}|github_pat_[\w]{50,}|sk-(?:proj-)?[\w-]{32,}|AKIA[A-Z0-9]{16}|AIza[\w-]{35}|xox[baprs]-[\w-]{20,}|sb_secret_[\w-]{20,})',
    'signed token': rb'eyJ[\w-]{12,}\.eyJ[\w-]{12,}\.[\w-]{12,}',
    'database URL': rb'postgres(?:ql)?://[^/\s:@]+:[^$<{\s@]{6,}@',
    'literal credential': rb'''(?i)\b(?:password|passwd|api_key|access_token|secret_key|client_secret|service_role_key|grafana_admin_password)\s*["']?\s*[:=]\s*["'][a-zA-Z0-9_./+=-]{10,}["']''',
}
patterns = {k:re.compile(v) for k,v in RULES.items()}
findings = set()

def scan(name, data):
    if data.startswith(b'PK\x03\x04') and zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for item in z.namelist():
                scan(name + '/' + item, z.read(item))
        return
    if data.startswith(b'\x1f\x8b'):
        data = gzip.decompress(data)
    if data.startswith(b'%PDF'):
        try:
            import fitz
        except ImportError:
            print('PDF text requires PyMuPDF or separate manual inspection:',name)
        else:
            with fitz.open(stream=data,filetype='pdf') as doc:
                data += '\n'.join(p.get_text() for p in doc).encode()
    if name in ('.env.example', 'scripts/audit_history.py'):
        data = data.replace(b'postgresql://aeris_runtime.YOUR_PROJECT_REF:ENCODED_PASSWORD@YOUR_POOLER_HOST', b'documented placeholder')
    for rule, pattern in patterns.items():
        if pattern.search(data):
            findings.add((name,rule))

def main():
    root=Path(__file__).resolve().parents[1]
    objects=subprocess.check_output(['git','rev-list','--objects','--all'],cwd=root).splitlines()
    proc=subprocess.Popen(['git','cat-file','--batch'],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    count=0
    for line in objects:
        sha,_,path=line.partition(b' ')
        proc.stdin.write(sha+b'\n');proc.stdin.flush()
        _,kind,size=proc.stdout.readline().split()
        data=proc.stdout.read(int(size))
        if proc.stdout.read(1)!=b'\n':raise RuntimeError('Incomplete Git object')
        if kind in (b'blob',b'commit',b'tag'):
            scan(path.decode(errors='replace') or sha.decode()[:12],data)
            count+=1
    proc.stdin.close()
    if proc.wait():raise RuntimeError('git cat-file failed')
    print('Objects checked:',count,' Findings:',len(findings))
    for name,rule in sorted(findings):print(rule,name)
    return int(bool(findings))

if __name__=='__main__':sys.exit(main())
