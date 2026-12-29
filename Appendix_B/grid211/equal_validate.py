s=open("equal_comparison.py").read().split("df=pd")[0]
exec(s+"""
 if label in ['direct','equal','GH211','GH1201']:
  A=Fit(1,0,301)
  ll3,e3=A.func(q,True)[:2]
  print(label,'D301',-2*ll3,'integration',2*(ll3-ll),'score integration',abs(e3-e).max(0))
""")
