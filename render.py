from markdown_it import MarkdownIt
from pathlib import Path
import re,base64,zipfile
md=MarkdownIt().enable('table')
body=md.render(Path('RESULTS_RU.md').read_text(encoding='utf-8-sig'))
def embed(m):
 path=Path(m[1]).with_suffix('.svg')
 return 'src="data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
body=re.sub('src="(fig/[^"]+)"',embed,body)
assert body.count('data:image/')==10
style="""body{max-width:880px;margin:auto;padding:4vw;color:#172b3d;font:18px/1.58 Georgia,serif}h1,h2,table,header{font-family:Arial,sans-serif}h1{font-size:2.3em;line-height:1.13}h2{margin-top:2em;font-size:1.45em}header{color:#246486;letter-spacing:.1em;font-size:13px;border-bottom:2px solid;padding-bottom:16px}img{display:block;width:100%;max-height:65vh;object-fit:contain;margin:24px auto}table{display:block;overflow-x:auto;border-collapse:collapse;font-size:14px}td,th{padding:8px;border-bottom:1px solid #d8e2e6;text-align:right}th{background:#eaf1f5}td:first-child,th:first-child{text-align:left}a{color:#155b88}li{margin-bottom:9px}figcaption{font:14px/1.5 Arial;color:#486579;text-align:center}figure{margin:2em 0;break-inside:avoid}@media print{body{font-size:11pt}h2{break-after:avoid}table{font-size:9pt}}"""
body=re.sub(r'<p>(<img .*?alt="([^"]*)".*?>)</p>',r'<figure>\1<figcaption>\2</figcaption></figure>',body)
Path('REPORT_RU.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Кулоновские кристаллы в воздухе</title><style>'+style+'</style><body><header>ВЫЧИСЛИТЕЛЬНАЯ ФИЗИКА &nbsp; / &nbsp; ИССЛЕДОВАТЕЛЬСКИЙ ОТЧЁТ</header>'+body+'</body></html>',encoding='utf8')
with zipfile.ZipFile('Coulomb_air.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in Path('.').rglob('*'):
  if p.is_file() and (p.parts[0] in ['raw','data','metadata','fig'] or len(p.parts)==1 and p.suffix in ['.py','.md','.html','.bib','.json','.txt']):z.write(p)
with zipfile.ZipFile('Coulomb_air.zip') as z:
 assert not z.testzip()
 print(len(z.namelist()),body.count('<figure>'))

