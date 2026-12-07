import json, re, sys, glob, os
D = sys.argv[1]
norm = lambda t: re.sub(r'[^a-z0-9]', '', (t or '').lower())[:120]
recs, by_key = [], {}
for f in sorted(glob.glob(f'{D}/raw_*.jsonl')):
    for line in open(f, encoding='utf-8'):
        r = json.loads(line)
        doi = (r.get('doi') or '').lower().strip() or None
        keys = [k for k in (('doi', doi) if doi else None, ('t', norm(r['title'])) if norm(r['title']) else None) if k]
        hit = next((by_key[k] for k in keys if k in by_key), None)
        if hit is None:
            hit = {'rid': f'R{len(recs) + 1:04d}', 'title': r['title'], 'abstract': r['abstract'], 'year': r['year'],
                   'venue': r['venue'], 'doi': doi, 'sources': []}
            recs.append(hit)
        if len(r.get('abstract') or '') > len(hit['abstract'] or ''):
            hit['abstract'] = r['abstract']
        hit['doi'] = hit['doi'] or doi
        if r['src'] not in hit['sources']:
            hit['sources'].append(r['src'])
        for k in keys:
            by_key[k] = hit
recs = [r for r in recs if (r['year'] or '0') >= "1995"]
with open(f'{D}/records.jsonl', 'w', encoding='utf-8') as f:
    for r in recs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('unique records:', len(recs), '| no abstract:', sum(not r['abstract'] for r in recs))
