"""Coalesce short pages while preserving the original page checkpoints."""
import json
import time

import httpx

from .archive import PROMPT, ask, write


def packets(paths, limit=4300):
    group = []
    size = 0
    for p in paths:
        d = json.loads(p.read_text(encoding="utf8"))
        if d.get('done') or d['scan']:
            continue
        length = len(json.dumps(d['source'],ensure_ascii=False))
        if group and (p.parent != group[0].parent or size + length > limit or len(group)>=5):
            yield group
            group, size = [], 0
        group.append(p)
        size += length
    if group:
        yield group


def process(client, paths):
    records = {p:json.loads(p.read_text(encoding='utf8')) for p in paths}
    entries = [(p,k,v) for p,d in records.items() if not d.get('done')
               for k,v in d['source'].items() if k not in d.get('ru',{})]
    if not entries:
        return
    payload = json.dumps({str(i):v for i,(_,_,v) in enumerate(entries)}, ensure_ascii=False)
    for model in ('gpt-6.1-terra','glm-5.3-flash'):
        try:
            result, usage = ask(client,PROMPT,payload,model)
            break
        except httpx.HTTPStatusError as exc:
            print(model,exc.response.status_code,flush=True)
            if exc.response.status_code in (401,402,403):
                raise
            if exc.response.status_code == 429:
                time.sleep(30)
        except (httpx.HTTPError,ValueError,TypeError,KeyError,IndexError) as exc:
            print(model,type(exc).__name__,flush=True)
    else:
        return
    records[entries[0][0]].setdefault('usage',[]).append([model,usage])
    for i,(p,k,v) in enumerate(entries):
        value = result.get(str(i))
        if isinstance(value,str) and value.strip():
            records[p].setdefault('ru',{})[k] = value.strip()
    for path,d in records.items():
        if d.get('done'):
            continue
        if set(d.get('ru',{})) == set(d['source']):
            d['done'] = True
            d.pop('error',None)
        write(path,d)
    print(model,paths[0].parent.name,paths[0].stem,len(paths),len(entries),flush=True)
