"""Bundle the local scripts and style so one HTML file can travel on its own."""
import base64
import hashlib
from pathlib import Path
import re
import sys


def bundle():
    root = Path(__file__).resolve().parents[1] / 'docs'
    html = (root / 'index.html').read_text()
    scripts = []
    hashes = []

    def embed(match):
        source = (root / match[1]).read_text()
        if '</script' in source.lower():
            raise ValueError(f'Unexpected closing tag in {match[1]}')
        digest = hashlib.sha256(source.encode()).digest()
        hashes.append("'sha256-" + base64.b64encode(digest).decode() + "'")
        scripts.append(f'<script>{source}</script>')
        return ''

    html = re.sub(r'<script defer src="([\w.-]+)"></script>', embed, html)
    html = html.replace("script-src 'self'", "script-src " + " ".join(hashes))
    css = (root / 'style.css').read_text()
    html = html.replace('<link rel="stylesheet" href="style.css" />', f'<style>{css}</style>')
    return html.replace('</body>', '\n'.join(scripts) + '\n</body>')


if __name__ == '__main__':
    Path(sys.argv[1]).write_bytes(bundle().encode())
