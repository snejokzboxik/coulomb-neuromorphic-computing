"""Bundle the Russian PNN review and inline figures without external scripts."""
from markdown_it import MarkdownIt
import base64,re
from pathlib import Path
root=Path(__file__).resolve().parents[2]
folder=root/'reports'
remote='https://github.com/snejokzboxik/coulomb-neuromorphic-computing/blob/v03-comprehensive-study/'
md=MarkdownIt('commonmark',{'html':False}).enable('table')
parts={'FINAL':'Выводы','AUDIT':'Аудит','DYNAMICS':'Динамика','PNN':'Обучение','ROBUSTNESS':'Устойчивость','EXPERIMENTAL':'Лаборатория'}
def render(k):
    html=md.render((folder/f'V03_{k}_RU.md').read_text(encoding='utf8'))
    def image(match):
        path=folder/match[1]
        return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
    html=re.sub('src="([^"]+)"',image,html)
    html=re.sub('href="V03_(.*?)_RU.md"',lambda m:'href="#'+m[1]+'"',html)
    html=html.replace('href="../','href="'+remote)
    html=html.replace('href="THREE_RU.md"','href="'+remote+'reports/THREE_RU.md"')
    html=re.sub('<table>(.*?)</table>',r'<div class="scroll"><table>\1</table></div>',html,flags=re.S)
    return '<section id="'+k+'">'+html+'</section>'
css="""
body{margin:0 auto;padding:0 5vw 8em;max-width:1020px;color:#182c40;font:17px/1.58 system-ui,sans-serif}
nav{padding:1em 0;display:flex;flex-wrap:wrap;gap:1em;border-bottom:1px solid #b6c8d6}
h1,h2,h3{line-height:1.18;color:#12385a}h1{font-size:2em}h2{margin-top:1.8em}
section{padding-top:1.5em}section+section{border-top:3px solid #146b68;margin-top:3em}
a{color:#0a6277}img{max-width:100%;display:block;margin:1em auto}
.scroll,pre{overflow:auto}table{border-collapse:collapse;font-size:.89em;width:100%}
td,th{padding:.48em .7em;border-bottom:1px solid #c9d7e1;vertical-align:top}
th{background:#173d5b;color:white;text-align:left}tr:nth-child(even),pre{background:#f0f5f8}
pre{padding:1em}code{font-size:.91em}li{margin-bottom:.4em}
@media print{body{font-size:10pt;padding:0}nav{display:none}section+section{break-before:page}
tr,img{break-inside:avoid}h1,h2,h3{break-after:avoid}pre{white-space:pre-wrap}.scroll{overflow:visible}}
"""
nav=''.join(f'<a href="#{k}">{v}</a>' for k,v in parts.items())
doc='<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V0.3 · Обучаемая физическая сеть</title><style>'+css+'</style><body><nav>'+nav+'</nav>'+''.join(map(render,parts))+'</body></html>'
assert doc.count('data:image/png;base64,')==5
(folder/'V03_FINAL_RU.html').write_text(doc,encoding='utf8')
