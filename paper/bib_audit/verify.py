"""Verify local entries against saved official BibTeX, without synthesizing fields."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER = ROOT.parent


def entries(text):
    result = {}
    for match in re.finditer(r'^@(\w+)\s*\{([^,]+),', text, re.M):
        start = match.start()
        pos = match.end()
        depth = 1
        while depth:
            assert pos < len(text), 'Unbalanced BibTeX braces'
            char = text[pos]
            if char == '{' and (pos == 0 or text[pos - 1] != '\\'):
                depth += 1
            elif char == '}' and (pos == 0 or text[pos - 1] != '\\'):
                depth -= 1
            pos += 1
        key = match.group(2).strip()
        assert key not in result, f'Duplicate key: {key}'
        result[key] = {'type': match.group(1).lower(), 'raw': text[start:pos]}
    return result


def fields(entry):
    text = entry['raw']
    result = {}
    pos = text.index(',') + 1
    while True:
        match = re.match(r'\s*,?\s*(\w+)\s*=\s*', text[pos:])
        if not match:
            break
        name = match.group(1).lower()
        pos += match.end()
        start = pos
        if text[pos] == '{':
            depth = 1
            pos += 1
            while depth:
                if text[pos] == '{' and text[pos - 1] != '\\':
                    depth += 1
                elif text[pos] == '}' and text[pos - 1] != '\\':
                    depth -= 1
                pos += 1
            value = text[start + 1:pos - 1]
        elif text[pos] == '"':
            pos += 1
            while text[pos] != '"' or text[pos - 1] == '\\':
                pos += 1
            value = text[start + 1:pos]
            pos += 1
        else:
            end = re.search(r'[,\n}]', text[pos:])
            value = text[pos:pos + end.start()].strip()
            pos += end.start()
        result[name] = re.sub(r'\s+', ' ', value).strip()
    return result


def title_identity(value):
    value = unicodedata.normalize('NFKD', value).lower()
    return ''.join(c for c in value if c.isalnum())


def official_entry(key, record):
    source = entries(record['bibtex'])
    assert len(source) == 1, f'{key}: expected exactly one official entry'
    entry = next(iter(source.values()))
    text = re.sub(r'^(@\w+\s*\{)[^,]+', lambda m: m.group(1) + key, entry['raw'], count=1)
    transforms = []
    if re.search(r'(?<!\\)&', text):
        text = re.sub(r'(?<!\\)&', r'\\&', text)
        transforms.append('Literal & escaped as \\& for LaTeX')
    if 'S^3-Rec' in text:
        text = text.replace('S^3-Rec', 'S$^3$-Rec')
        transforms.append('S^3-Rec rendered as S$^3$-Rec for LaTeX')
    for natural, comma in [('Hye-young Kim', 'Kim, Hye-young'), ('Kuang-chih Lee', 'Lee, Kuang-chih')]:
        if natural in text:
            text = text.replace(natural, comma)
            transforms.append(f'Author {natural} formatted as {comma} to prevent BibTeX from misparsing the lowercase hyphenated given name as a surname particle')
    return text, transforms


def verify():
    source = json.loads((ROOT / 'sources.json').read_text())
    original = entries((ROOT / 'original.bib').read_text())
    current = entries((PAPER / 'main.bib').read_text())
    assert set(current) == set(original), 'Citation keys changed'
    verified = 0
    for key, entry in current.items():
        record = source.get(key, {})
        if record.get('ok'):
            assert title_identity(fields(original[key])['title']) == title_identity(fields(next(iter(entries(record['bibtex']).values())))['title']), f'Wrong paper: {key}'
            expected, _ = official_entry(key, record)
            assert entry['raw'] == expected, f'Entry differs from official source: {key}'
            verified += 1
        else:
            assert entry['raw'] == original[key]['raw'], f'Unverified entry was changed: {key}'
    tex_bytes = (PAPER / 'main.tex').read_bytes()
    manifest = json.loads((ROOT / 'audit.json').read_text())
    assert hashlib.sha256(tex_bytes).hexdigest() == manifest['main_tex_sha256'], 'main.tex changed since audit'
    tex = re.sub(r'(?m)(?<!\\)%.*$', '', tex_bytes.decode())
    cited = {key.strip() for value in re.findall(r'\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}', tex) for key in value.split(',')}
    assert cited <= set(current), f'Missing keys: {cited - set(current)}'
    assert len(current) == 54 and len(cited) == 51
    print(f'PASS: {verified} official entries; {len(current)-verified} unverified entries unchanged; {len(cited)} cited keys; main.tex unchanged.')


if __name__ == '__main__':
    verify()
