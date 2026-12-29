exec(open('summary.py').read().split('rows=[]')[0])
ref=np.genfromtxt('../output_s1_sensitivity_N893/backscore_all917_N893.csv',names=True,delimiter=',')
assert excluded.sum()==24
full=[];red=[]
for u in (1,2):
 F,p=params(u);s,r=obs(F)
 for name,x in zip('sr',[s,r]):assert np.allclose(x.mean(1),ref[f'mean_{name}_u{u}'])
 e=F.func(p,True)[1];assert np.allclose(e,np.load(f'fits/eap{u}_0.npy'))
 print(u,np.corrcoef(s.mean(1),r.mean(1))[0,1],np.corrcoef(e.T)[0,1])
 full.append(e)
 q=params(3)[1] if u==1 else np.load('paired893/u2.npz')['p']
 red.append(F.func(q,True)[1][~excluded])
 print(q[-1])
A=np.hstack(full)
out=[]
for tag,x in [('full',A),('retained_original',A[~excluded]),('retained_refit',np.hstack(red))]:
 c=np.corrcoef(x.T)[:2,2:];print(tag,c)
 out.append([tag,len(x),*c.flatten()])
pd.DataFrame(out,columns=['sample','N','phi1_phi2','phi1_theta2','theta1_phi2','theta1_theta2']).to_csv('cross_unit_check.csv',index=False)
