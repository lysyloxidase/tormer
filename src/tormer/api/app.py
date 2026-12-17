"""TORmer, step 12: a page for asking questions. A small web server from Python's standard library;
the page talks only to this program on your own computer.

Run:  python -m tormer app                 then open http://127.0.0.1:8000 in a browser   (stop with Ctrl+C)
      python -m tormer app --port 8001     when another program already uses port 8000
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tormer.engine import OUT, Answer, Engine

ENGINE: Engine | None = None
EXAMPLES = ['How does insulin act on mTORC1?', 'What happens to autophagy when amino acids run out?', 'Does AMPK activate mTORC1?',
            'Which kinases phosphorylate Akt?', 'What is mTORC2 made of?', 'Why is mTORC1 found on lysosomes?', 'What does rapamycin treat?']
MODES = {'KAG': 'answered from the knowledge graph', 'RAG': 'answered from a text passage', 'DEFINE': 'entity card', 'OOD': 'outside the pathway',
         'NONE': 'no answer'}


def view(eng: Engine, r: Answer) -> dict[str, Any]:
    """The result of Engine.answer as plain data for the page."""
    label = lambda i: eng.G.nodes[i].l
    v = {'q': r.q, 'text': r.text, 'mode': r.mode, 'mode_name': MODES[r.mode], 'notes': r.notes, 'ms': round(1000 * r.t_total),
         'entities': [{'label': label(m.id), 'surface': m.surface, 'fuzzy': m.fuzzy} for m in r.ments],
         'reading': {'text': eng.lf_text(r.parse.lf), 'confidence': round(100 * r.parse.p_intent),
                     'alternatives': [[it, round(100 * p)] for it, p in r.parse.alts],
                     'signs': eng.sign_text(r.parse.lf, r.parse.signs) if r.parse.signs else None,
                     'signs_label': 'which way' if r.parse.lf.intent == 'PERTURB' else 'which list'} if eng.model else None,
         'sources': [{'label': '%s %d' % (s.first, s.year), 'title': s.title, 'journal': s.journal, 'doi': s.doi,
                      'mark': '' if s.read.startswith('full text') else 'not read in full'} for s in r.sources]}
    if r.verify:
        v['check'] = {'status': r.verify.status, 'detail': r.verify.detail, 'ok': r.verify.ok, 'raw': r.raw if r.raw and not r.verify.ok else None}
    if r.mode == 'KAG':
        p = r.plan
        v['pre'], v['body'], v['post'] = r.pre, r.body, r.post
        v['facts'] = [{'text': eng.real.arrow([e]), 'site': e.site, 'note': e.note, 'refs': ', '.join(e.refs)} for e in p.facts + (p.extra or [])]
        if p.res and len(p.facts) > 1:
            v['route'] = eng.real.arrow(p.facts)
        if p.effects:
            v['effects'] = [[label(t.id), t.sign] for t in p.effects]
        v['support'] = [{'id': c.id, 'sec': c.sec, 'text': c.text} for c in r.support or []]
    if r.passage:
        v['passage'] = {'id': r.passage.id, 'sec': r.passage.sec, 'text': r.passage.text, 'sentence': r.sentence}
    return v


def facts_about_this_model() -> dict[str, Any]:
    """Numbers for the foot of the page: the model, its training, and what evaluate.py measured (when it was run)."""
    assert ENGINE is not None                            # set before the server starts
    info = {'examples': EXAMPLES, 'entities': len(ENGINE.G.nodes), 'relations': len(ENGINE.G.edges), 'passages': len(ENGINE.kb.chunks),
            'sources': len(ENGINE.kb.refs), 'model': None, 'eval': None}
    if ENGINE.model:
        from tormer.model.model import n_params
        info['model'] = dict(ENGINE.model.cfg, parameters=n_params(ENGINE.model.P))
    path = os.path.join(OUT, 'eval.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            e = json.load(f)
        info['eval'] = {k: {x: y for x, y in v.items() if isinstance(y, int)} for k, v in e.items()}
    return info


class Handler(BaseHTTPRequestHandler):
    def send(self, body: str, kind: str = 'application/json') -> None:
        data = body.encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == '/':
            self.send(PAGE, 'text/html')
        elif self.path == '/info':
            self.send(json.dumps(facts_about_this_model()))
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path != '/ask':
            return self.send_error(404)
        q = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0)) or 0) or b'{}').get('q', '')
        assert ENGINE is not None
        self.send(json.dumps(view(ENGINE, ENGINE.answer(q)), ensure_ascii=False))

    def log_message(self, fmt: str, *args: Any) -> None:                   # keep the terminal quiet
        pass


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TORmer</title>
<style>
  :root { --paper: #f7f4ec; --ink: #22201c; --pencil: #6f6a5f; --rule: #d9d3c4; --marker: #ffe86a; --pen: #1f4e8c; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--paper); color: var(--ink); font: 17px/1.55 Georgia, 'Iowan Old Style', 'Times New Roman', serif; }
  main { max-width: 43rem; margin: 0 auto; padding: 2.5rem 1.2rem 4rem; }
  h1 { font-size: 1.6rem; margin: 0 0 .2rem; font-weight: normal; letter-spacing: .01em; }
  h2 { font: 600 .78rem/1.2 system-ui, sans-serif; letter-spacing: .09em; text-transform: uppercase; color: var(--pencil); margin: 2.2rem 0 .5rem; }
  p { margin: .5rem 0; }
  .lead, .small { color: var(--pencil); }
  .small { font: .85rem/1.45 system-ui, sans-serif; }
  form { display: flex; gap: .5rem; margin: 1.4rem 0 .6rem; }
  input { flex: 1; font: inherit; padding: .55rem .7rem; border: 1px solid var(--ink); border-radius: 2px; background: #fffdf7; color: var(--ink); min-width: 0; }
  button { font: 600 .9rem system-ui, sans-serif; padding: 0 1rem; border: 1px solid var(--ink); border-radius: 2px; background: var(--ink); color: var(--paper); cursor: pointer; }
  button:disabled { opacity: .5; }
  .examples a { color: var(--pen); margin-right: .9rem; white-space: nowrap; cursor: pointer; text-decoration: underline; text-decoration-color: var(--rule); }
  #answer { font-size: 1.22rem; line-height: 1.5; margin: 1.6rem 0 .3rem; }
  mark { background: linear-gradient(transparent 42%, var(--marker) 42%, var(--marker) 92%, transparent 92%); color: inherit; padding: 0 .1em; }
  dl { margin: 0; display: grid; grid-template-columns: 7.5rem 1fr; gap: .3rem .8rem; font: .9rem/1.45 system-ui, sans-serif; }
  dt { color: var(--pencil); }
  dd { margin: 0; overflow-wrap: anywhere; }
  .route { font: 1rem/1.7 system-ui, sans-serif; }
  ol, ul { margin: .3rem 0; padding-left: 1.2rem; font: .9rem/1.5 system-ui, sans-serif; }
  li { margin: .25rem 0; }
  a { color: var(--pen); }
  blockquote { margin: .5rem 0; padding: .1rem 0 .1rem .9rem; border-left: 2px solid var(--rule); }
  hr { border: 0; border-top: 1px solid var(--rule); margin: 2.4rem 0 1rem; }
  .tag { font: .75rem system-ui, sans-serif; color: var(--pencil); border: 1px solid var(--rule); border-radius: 2px; padding: 0 .3rem; margin-left: .3rem; white-space: nowrap; }
  [hidden] { display: none; }
</style>
<main>
  <h1>TORmer</h1>
  <p class="lead">A small language model that knows one thing: the mTOR signalling pathway. It reads your question, looks the answer up in its knowledge graph or its text passages, and shows how it got there.</p>
  <form id="form"><input id="q" autocomplete="off" placeholder="Ask about the mTOR pathway" aria-label="Your question"><button id="go">Ask</button></form>
  <p class="small examples" id="examples"></p>
  <section id="out" hidden>
    <p id="answer"></p>
    <p class="small" id="mode"></p>
    <div id="routebox"><h2>The route through the graph</h2><p class="route" id="route"></p></div>
    <h2>How this answer was made</h2>
    <dl id="trace"></dl>
    <div id="factbox"><h2>Facts used</h2><ol id="facts"></ol></div>
    <div id="passagebox"><h2>Passage</h2><blockquote id="passage"></blockquote></div>
    <div id="sourcebox"><h2>Sources</h2><ul id="sources"></ul></div>
  </section>
  <hr>
  <p class="small" id="about"></p>
  <p class="small">This is a study project, not medical advice. Do not type personal or health details into the box: the page runs only on this computer, but questions can end up in screenshots and logs you share. Many sources were read only as abstracts; they are marked.</p>
</main>
<script>
const $ = (id) => document.getElementById(id), esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
async function ask(q) {
  $('q').value = q; $('go').disabled = true;
  try {
    const r = await (await fetch('/ask', { method: 'POST', body: JSON.stringify({ q }) })).json();
    show(r);
  } catch (e) { $('out').hidden = false; $('answer').textContent = 'The program did not answer. Is python -m tormer app still running?'; }
  $('go').disabled = false;
}
function show(r) {
  $('out').hidden = false;
  let a = esc(r.text);
  if (r.mode === 'KAG') a = r.pre.map(esc).concat(['<mark>' + esc(r.body) + '</mark>'], r.post.map(esc)).join(' ');
  if (r.mode === 'RAG' && r.passage) a = esc(r.text);
  $('answer').innerHTML = a;
  $('mode').textContent = r.mode_name + ' · ' + r.ms + ' ms';
  $('routebox').hidden = !r.route; if (r.route) $('route').textContent = r.route;
  const rows = [];
  if (r.entities.length) rows.push(['entities found', r.entities.map((e) => esc(e.label) + (e.fuzzy ? ' <span class="tag">from “' + esc(e.surface) + '”</span>' : '')).join(', ')]);
  if (r.reading) rows.push(['question read as', '<code>' + esc(r.reading.text) + '</code> · the model was ' + r.reading.confidence + '% sure' +
    (r.reading.alternatives.length > 1 ? ' <span class="tag">' + r.reading.alternatives.slice(0, 3).map((x) => x[0] + ' ' + x[1] + '%').join(', ') + '</span>' : '')]);
  if (r.reading && r.reading.signs) rows.push([r.reading.signs_label, esc(r.reading.signs)]);
  if (r.check) rows.push(['wording', esc(r.check.detail) + (r.check.raw ? '<br>The model wrote: “' + esc(r.check.raw) + '”' : '')]);
  for (const n of r.notes) rows.push(['note', esc(n)]);
  $('trace').innerHTML = rows.map((x) => '<dt>' + x[0] + '</dt><dd>' + x[1] + '</dd>').join('');
  $('factbox').hidden = !(r.facts && r.facts.length);
  if (r.facts) $('facts').innerHTML = r.facts.map((f) => '<li>' + esc(f.text) + (f.site ? ' at ' + esc(f.site) : '') + (f.note ? ' <span class="tag">' + esc(f.note) + '</span>' : '') + ' <span class="tag">' + esc(f.refs) + '</span></li>').join('');
  const p = r.passage || (r.support && r.support[0]);
  $('passagebox').hidden = !p;
  if (p) $('passage').innerHTML = (p.sentence ? esc(p.text).replace(esc(p.sentence), '<mark>' + esc(p.sentence) + '</mark>') : esc(p.text)) + ' <span class="tag">' + esc(p.sec) + ' · ' + esc(p.id) + '</span>';
  $('sourcebox').hidden = !r.sources.length;
  $('sources').innerHTML = r.sources.map((s) => '<li>' + esc(s.label) + ', <i>' + esc(s.journal) + '</i>' + (s.mark ? ' (' + s.mark + ')' : '') + '. ' + esc(s.title) + '. <a href="https://doi.org/' + encodeURI(s.doi) + '" target="_blank" rel="noopener">doi</a></li>').join('');
}
$('form').addEventListener('submit', (e) => { e.preventDefault(); const q = $('q').value.trim(); if (q) ask(q); });
fetch('/info').then((r) => r.json()).then((i) => {
  $('examples').innerHTML = 'Try: ' + i.examples.map((x) => '<a>' + esc(x) + '</a>').join(' ');
  for (const a of $('examples').querySelectorAll('a')) a.onclick = () => ask(a.textContent);
  let s = 'Knowledge base: ' + i.entities + ' entities, ' + i.relations + ' relations, ' + i.passages + ' passages, ' + i.sources + ' source papers. ';
  s += i.model ? 'Model: a transformer with ' + i.model.parameters.toLocaleString('en') + ' parameters (' + i.model.L + ' layers, width ' + i.model.D + '), trained from scratch on this computer. '
               : 'No trained model yet: answers come from templates and word overlap. ';
  const e = i.eval;
  if (e) s += 'Measured on held-out material: questions read correctly ' + e.parse.exact + ' of ' + e.parse.n + '; answer wordings that pass the check ' + ((e.kag.match || 0) + (e.kag.paraphrase || 0)) + ' of ' + e.kag.n +
    '; hand-written questions read correctly ' + e.natural_dev.parse + ' of ' + e.natural_dev.n + (e.natural_test ? ' (development half) and ' + e.natural_test.parse + ' of ' + e.natural_test.n + ' (held-back half)' : '') + '.';
  $('about').textContent = s;
});
</script>
</html>
"""

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='TORmer: a page for asking questions')
    ap.add_argument('model', nargs='?', help='the model file (default: out/model.json)')
    ap.add_argument('--port', type=int, default=8000, help='the port of the page (default: 8000)')
    a = ap.parse_args()
    ENGINE = Engine.load(a.model)
    try:
        server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    except OSError as e:
        sys.exit('cannot listen on port %d (%s).\nAnother program may be using it; try:  python -m tormer app --port %d' % (a.port, e, a.port + 1))
    print('TORmer is listening on http://127.0.0.1:%d  (Ctrl+C stops it)%s' % (a.port, '' if ENGINE.model else '  [no trained model found]'))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nstopped')
