import sys,os,fcntl,random,traceback,concurrent.futures as cf
from engine import *
jobs=[(u,g,r,m) for r in range(100) for u in (1,2) for g in range(5) for m in range(5 if g in (0,4) else 4)]
assert len(set(jobs))==4400
def check():
 for line in open('hashes.txt'):
  h,p=line.split()
  if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise ValueError(p)
 for u in (1,2):
  for g in range(5):
   x=np.load(f'data/{u}_{g}.npy')
   assert x.shape==(100,1000,14 if u==1 else 10)
   for i,st in enumerate(truth[f'{u}_{g}']['states']):
    assert x[:,:,i].min()>=0 and x[:,:,i].max()<len(st)
 print('Verified 1000 datasets, 10 parameter sets, 4400 jobs')
def file(root,j):return root/'raw'/('%d_%d_%03d_%d.npz'%j)
def read(root,j,cap):
 with np.load(file(root,j)) as z:
  a=json.loads(str(z['rec']))
  u,g,r,m=j
  assert (a['unit'],a['gen'],a['rep'],a['model'],a['cap'])==(u,names[g],r,names[m],3000 if m==4 and cap==1000 else cap)
  assert np.isfinite(z['params']).all()
  return a
def worker(task):
 root,j,cap=task
 try:
  p=file(root,j)
  if p.exists():return read(root,j,cap),1
  a,b=fit(j,cap)
  tmp=p.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,rec=json.dumps(a),params=np.concatenate(b))
  tmp.replace(p)
  return read(root,j,cap),0
 except Exception:return traceback.format_exc(),0
def main():
 mode=sys.argv[1];workers=int(sys.argv[2])
 assert mode in ['trial','check','smoke','pilot','run','status','summary'] and workers>0
 check()
 if mode=='check':return
 smoke=mode in ('smoke','trial');cap=1 if smoke else 1000
 root=Path('smoke_test' if smoke else 'output')
 (root/'raw').mkdir(exist_ok=True,parents=True)
 todo=jobs[:44] if mode in ('trial','pilot') else ([j for j in jobs if j[2]==0 and j[1]==0] if smoke else jobs.copy())
 if mode in ('status','summary'):
  from tables import summary
  summary(root,[read(root,j,cap) for j in jobs if file(root,j).exists()],mode=='summary')
  return
 lock=open(root/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 random.Random(2761).shuffle(todo)
 todo.sort(key=lambda j:(not file(root,j).exists()))
 n=0;cache=0;errors=0;result=[];t=time.time()
 print('workers',workers,'cap',cap,'threads',os.environ['OMP_NUM_THREADS'])
 with cf.ProcessPoolExecutor(max_workers=workers) as pool:
  futures={pool.submit(worker,(root,j,cap)):j for j in todo}
  for f in cf.as_completed(futures):
   a,c=f.result();n+=1;cache+=c
   if isinstance(a,str):
    errors+=1;print('ERROR',futures[f],a);continue
   result.append(a)
   print(f"{n}/{len(todo)} {futures[f]} {a['gen']} -> {a['model']} fine={a['fine']} ok={a['ok']} s={a['seconds']} cached={c} elapsed={time.time()-t:.1f}")
 print('errors',errors,'cached',cache,'converged',sum(a['ok'] for a in result))
 if errors:sys.exit(1)
 from tables import summary
 summary(root,result,mode=='run')
if __name__=='__main__':main()
