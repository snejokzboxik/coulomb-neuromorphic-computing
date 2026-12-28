import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs('metadata',exist_ok=True)
import json,subprocess,concurrent.futures,pathlib
ids='10.1038/s41586-021-04223-6 10.1126/scirobotics.abq7278 10.1038/s44335-024-00015-z 10.1038/s41467-025-65677-0 10.1016/j.physrep.2023.03.004 10.1038/s41928-024-01133-z 10.1038/s44488-026-00001-3 10.3389/fncom.2017.00024 10.1038/s41578-022-00434-z 10.1038/s41467-024-52345-y 10.1126/sciadv.abh0693 10.5937/jaes0-28342'.split()
def fetch(d):
 p=pathlib.Path('metadata/'+d.split('/')[1]+'.json')
 if not p.exists():subprocess.run(['curl','-sL','--retry','2','https://api.crossref.org/works/'+d,'-o',str(p)])
 try:return json.loads(p.read_bytes())['message']
 except: print('error',d)
with open('references.bib','w',encoding='utf8') as f:
 for i,m in enumerate(concurrent.futures.ThreadPoolExecutor(6).map(fetch,ids),1):
  if not m:continue
  date=m.get('published-online',m['published'])['date-parts'][0]
  print(i,date,m['title'][0])
  a=' and '.join(x.get('family','')+', '+x.get('given','') for x in m['author'])
  f.write('@article{r%d, author={%s}, title={{%s}}, journal={%s}, year={%d}, doi={%s}}\n'%(i,a,m['title'][0],m['container-title'][0],date[0],m['DOI']))



 f.write(pathlib.Path('supplement.bib').read_text(encoding='utf-8-sig'))
