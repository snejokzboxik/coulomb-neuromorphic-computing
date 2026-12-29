"""Validate Markdown paths against Git, including filename case on Windows."""
from pathlib import Path
import subprocess
import unittest
from urllib.parse import unquote, urlsplit
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]


class Documentation(unittest.TestCase):
    def test_documents(self):
        files = set(subprocess.check_output(
            ['git','ls-files','-z'], cwd=ROOT).decode().strip('\0').split('\0'))
        paths = files | {d.as_posix() for name in files for d in Path(name).parents}
        md = MarkdownIt().enable('table')
        links = {}
        for name in sorted(files):
            self.assertFalse(name.lower().endswith(('.html','.htm')), name)
            if not name.endswith('.md'):
                continue
            links[name] = set()
            images = 0
            for token in md.parse((ROOT/name).read_text(encoding='utf-8-sig')):
                for child in token.children or []:
                    url = child.attrGet('href') or child.attrGet('src')
                    if not url:
                        continue
                    parts = urlsplit(url)
                    if parts.scheme or parts.netloc or not parts.path:
                        continue
                    target = ((ROOT/name).parent/unquote(parts.path)).resolve().relative_to(ROOT).as_posix()
                    self.assertIn(target, paths, (name, target))
                    links[name].add(target)
                    if child.type == 'image':
                        images += 1
                        self.assertIn(Path(target).suffix.lower(), ('.png','.svg'))
                        self.assertGreater((ROOT/target).stat().st_size, 100)
            if name.startswith('reports/') and name != 'reports/README.md':
                self.assertGreater(images, 0, name)
                self.assertTrue(any(k.startswith('data/') for k in links[name]), name)
        archived = {k for k in files if k.startswith('figures/') and
                    (k.endswith('.png') or (k.endswith('.svg') and k[:-4]+'.png' not in files))}
        embedded = set().union(*(v for k,v in links.items() if k.startswith('reports/')))
        self.assertFalse(archived - embedded, archived - embedded)
        for name in ['README.md','README_RU.md','reports/README.md']:
            missing = {k for k in links if k.startswith('reports/') and k!=name} - links[name]
            self.assertFalse(missing, (name, missing))
