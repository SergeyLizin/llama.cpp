# split C3 requests of a rag-planner-ab pass into prefix / docs / suffix pieces (Gemma 4 chat template)
# usage: python3 prep.py pass_main.jsonl out_dir
import json, os, re, sys

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
R = [r for r in map(json.loads, open(src)) if r['config'] == 'C3']
for r in R:
    m = r['proxy']['e2b'][0]['request']['messages']
    assert [x['role'] for x in m] == ['system', 'user'], r['qid']
    u = m[1]['content']
    a = u.index('>\n', u.index('<retrieved_documents')) + 2
    b = u.index('</retrieved_documents>')
    docs = [x.group(0) for x in re.finditer(r'<doc .*?</doc>\s*', u[a:b], re.S)]
    assert ''.join(docs) == u[a:b], r['qid']
    pre = '<bos><|turn>system\n' + m[0]['content'] + '<turn|>\n<|turn>user\n' + u[:a]
    suf = u[b:] + '<turn|>\n<|turn>model\n'
    open(os.path.join(out, r['qid'] + '.txt'), 'w').write('\x1e'.join([pre] + docs + [suf]))
    print(r['qid'], len(docs))
