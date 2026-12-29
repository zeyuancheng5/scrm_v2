from pathlib import Path
import hashlib
with open('hashes.txt','w') as f:
 for p in sorted([Path('truth.json'),*Path('data').glob('*.npy'),*Path('estimators').rglob('*.py'),Path('fast.py'),Path('engine.py'),Path('absfit.py')]):
  print(hashlib.sha256(p.read_bytes()).hexdigest(),p,file=f)
