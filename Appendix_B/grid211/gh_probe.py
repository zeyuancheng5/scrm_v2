import model as M
from model import *
old=axes
def gh(k,m):
 if k>0:return old(k,m)
 x,w=roots_hermitenorm(-k);i=abs(x)<=10;x=x[i];l=np.log(w[i])+x*x/2
 return x,x if m!=3 else np.zeros(1),l[:,None]+(l[None,:] if m!=3 else 0)
M.axes=gh
if __name__=='__main__':
 for u,m in [(1,0),(3,0),(2,0)]+[(u,m) for u in (1,2) for m in range(1,5)]:
  p=np.load(get(u,m,211))['p']
  def ev(k):
   F=Fit(u,m,k);a,b,*_=F.func(p,True);return -2*a,b
  a,b=ev(211)
  for n in [31,101,201,401,601,801,1001,1201,1501,1801,2201,2601,3201,4001]:
   c,d=ev(-n);print(u,m,n,c-a,abs(b-d).max(),flush=True)
