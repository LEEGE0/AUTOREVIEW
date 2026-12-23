import subprocess,re,glob,sys,os
os.chdir('/tmp/full')
prod={}
for f in glob.glob('*.py'):
    for x in re.findall(r"(res/[\w]+\.pkl)'\s*,\s*'wb'",open(f).read()): prod.setdefault(x,[]).append(f[:-3])
done=set()
def run(m,depth=0):
    while True:
        print('  '*depth+'run',m,flush=True)
        p=subprocess.run(['python3',m+'.py'],capture_output=True,text=True,timeout=7200)
        if p.returncode==0: print('  '*depth+'ok',m,p.stdout[-300:].replace('\n',' | '),flush=True); return
        mm=re.search(r"No such file or directory: '(?:/tmp/full/)?(res/\w+\.pkl)'",p.stderr)
        if not mm: print(p.stderr[-1500:]); sys.exit(1)
        r=mm.group(1)
        if r not in prod: print('no producer',r); sys.exit(1)
        run(prod[r][0],depth+1)
run(sys.argv[1])
