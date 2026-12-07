"""Run the protocol searches; writes <out>/raw_<source>.jsonl and <out>/search_log.json."""
import urllib.request, urllib.parse, json, sys, time, re, xml.etree.ElementTree as ET
OUT = sys.argv[1]
def get(u, tries=7):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'sysrev-script/1.0'}), timeout=90).read()
        except Exception as e:
            if k == tries - 1: raise
            time.sleep(5 * (k + 1))
log = {}
def dump(name, recs, query):
    with open(f'{OUT}/raw_{name}.jsonl', 'w', encoding='utf-8') as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    log[name] = {'query': query, 'n': len(recs), 'date': time.strftime('%Y-%m-%d')}
    print(name, len(recs), flush=True)

GEN = ['generative adversarial', 'GAN', 'GANs', 'diffusion model', 'diffusion models', 'denoising diffusion', 'latent diffusion',
       'stable diffusion', 'ControlNet', 'synthetic image', 'synthetic images', 'synthetic fundus', 'image synthesis',
       'image generation', 'generative model', 'generative models', 'counterfactual', 'counterfactuals', 'image-to-image',
       'inpainting', 'synthesized', 'synthesised']
DRC = ['diabetic retinopathy', 'lesion', 'lesions', 'microaneurysm', 'microaneurysms', 'hemorrhage', 'hemorrhages',
       'haemorrhage', 'haemorrhages', 'exudate', 'exudates']
IMG = ['fundus', 'retinal', 'retina', 'diabetic retinopathy']
q_ = lambda t: f'"{t}"' if ' ' in t or '-' in t else t

# PubMed
A = '(fundus[tiab] OR retina*[tiab] OR "diabetic retinopathy"[tiab])'
B = '(' + ' OR '.join(f'{q_(t)}[tiab]' for t in GEN[:-6]) + ' OR counterfactual*[tiab] OR "image-to-image"[tiab] OR inpaint*[tiab] OR synthesized[tiab] OR synthesised[tiab])'
C = '("diabetic retinopathy"[tiab] OR lesion*[tiab] OR microaneurysm*[tiab] OR hemorrhage*[tiab] OR haemorrhage*[tiab] OR exudate*[tiab])'
q = f'{A} AND {B} AND {C} AND 2017:2026[dp]'
ids = json.loads(get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=5000&term=' + urllib.parse.quote(q)))['esearchresult']['idlist']
recs = []
for i in range(0, len(ids), 150):
    x = ET.fromstring(get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id=' + ','.join(ids[i:i + 150])))
    for a in x.iter('PubmedArticle'):
        t = ''.join(a.find('.//ArticleTitle').itertext())
        ab = ' '.join(''.join(e.itertext()) for e in a.iter('AbstractText'))
        doi = next((e.text for e in a.iter('ArticleId') if e.get('IdType') == 'doi'), None)
        y = a.findtext('.//PubDate/Year') or (a.findtext('.//PubDate/MedlineDate') or '')[:4]
        recs.append({'src': 'pubmed', 'id': a.findtext('.//PMID'), 'title': t, 'abstract': ab, 'year': y,
                     'venue': a.findtext('.//Journal/Title'), 'doi': doi})
    time.sleep(0.5)
dump('pubmed', recs, q)

# Europe PMC (adds preprints)
f = lambda ts: '(' + ' OR '.join(f'TITLE_ABS:{q_(t)}' for t in ts) + ')'
q = f'{f(IMG)} AND {f(GEN)} AND {f(DRC)} AND PUB_YEAR:[2017 TO 2026]'
recs, cur = [], '*'
while True:
    r = json.loads(get('https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=1000&cursorMark=' + urllib.parse.quote(cur) + '&query=' + urllib.parse.quote(q)))
    for a in r['resultList']['result']:
        recs.append({'src': 'europepmc', 'id': a.get('id'), 'title': a.get('title', ''), 'abstract': re.sub('<[^>]+>', '', a.get('abstractText', '') or ''),
                     'year': a.get('pubYear'), 'venue': (a.get('journalInfo') or {}).get('journal', {}).get('title') or a.get('bookOrReportDetails', {}).get('publisher') or a.get('source'), 'doi': a.get('doi')})
    if r.get('nextCursorMark') in (None, cur) or not r['resultList']['result']: break
    cur = r['nextCursorMark']
dump('europepmc', recs, q)

# arXiv
g = lambda ts: '(' + ' OR '.join(f'abs:{urllib.parse.quote(q_(t))}' for t in ts) + ')'
q = f'{g(IMG)}+AND+{g(GEN)}+AND+{g(DRC)}'.replace(' ', '+')
recs = []
for start in range(0, 2000, 200):
    x = ET.fromstring(get(f'http://export.arxiv.org/api/query?search_query={q}&start={start}&max_results=200'))
    ns = {'a': 'http://www.w3.org/2005/Atom', 'x': 'http://arxiv.org/schemas/atom'}
    es = x.findall('a:entry', ns)
    for e in es:
        y = e.findtext('a:published', '', ns)[:4]
        if y < '2017': continue
        recs.append({'src': 'arxiv', 'id': e.findtext('a:id', '', ns).split('/abs/')[-1], 'title': ' '.join(e.findtext('a:title', '', ns).split()),
                     'abstract': ' '.join(e.findtext('a:summary', '', ns).split()), 'year': y, 'venue': 'arXiv', 'doi': e.findtext('x:doi', None, ns)})
    if len(es) < 200: break
    time.sleep(3)
dump('arxiv', recs, urllib.parse.unquote(q))

# OpenAlex
def inv(ii):
    if not ii: return ''
    pos = sorted((p, w) for w, ps in ii.items() for p in ps)
    return ' '.join(w for _, w in pos)
def oa_rec(w, src):
    return {'src': src, 'id': w['id'].split('/')[-1], 'title': w.get('title') or '', 'abstract': inv(w.get('abstract_inverted_index')),
            'year': str(w.get('publication_year')), 'venue': ((w.get('primary_location') or {}).get('source') or {}).get('display_name'),
            'doi': (w.get('doi') or '').replace('https://doi.org/', '') or None}
def oa_all(filt, src):
    """Page-number paging: OpenAlex now needs an API key for cursor paging."""
    out, page = [], 1
    while True:
        r = json.loads(get(f'https://api.openalex.org/works?per-page=200&page={page}&filter=' + urllib.parse.quote(filt, safe=':,|')))
        out += [oa_rec(w, src) for w in r['results']]
        if len(out) >= r['meta']['count'] or not r['results']: return out
        page += 1
        time.sleep(0.3)
h = lambda ts: '(' + ' OR '.join(q_(t) for t in ts) + ')'
q = f'{h(IMG)} AND {h(GEN)} AND {h(DRC)}'
dump('openalex', oa_all(f'title_and_abstract.search:{q},from_publication_date:2017-01-01', 'openalex'), q)

# Citation chasing from the three anchor papers (found by title in OpenAlex)
SEED_TITLES = ['Lesion-fidelity-aware synthetic data augmentation for diabetic retinopathy grading',
               'High-fidelity diabetic retina fundus image synthesis from freestyle lesion maps',
               'DR-GAN: Conditional Generative Adversarial Network for Fine-Grained Lesion Synthesis on Diabetic Retinopathy Images']
seeds = []
for t in SEED_TITLES:
    r = json.loads(get('https://api.openalex.org/works?per-page=3&filter=' + urllib.parse.quote('title.search:' + t.replace(':', ' '), safe=':')))['results']
    if r:
        seeds.append(r[0]); print('seed:', r[0]['display_name'], r[0]['id'], r[0].get('doi'), flush=True)
    else:
        print('seed NOT FOUND:', t, flush=True)
recs = []
for w in seeds:
    refs = w.get('referenced_works', [])
    for i in range(0, len(refs), 50):
        recs += oa_all('openalex:' + '|'.join(r.split('/')[-1] for r in refs[i:i + 50]), 'backward')
    recs += oa_all('cites:' + w['id'].split('/')[-1], 'forward')
dump('snowball', recs, 'seeds: ' + '; '.join(f"{w.get('display_name')} ({w['id'].split('/')[-1]})" for w in seeds))
json.dump(log, open(f'{OUT}/search_log.json', 'w'), indent=1)
