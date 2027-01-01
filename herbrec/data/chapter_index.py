"""根据公开方书同首字条目的编号分布，补足缺失或明显异常的区段信息。"""
from herbrec.paths import EXTERNAL_DATA, RAW_EXTERNAL
import json
import re
import hashlib
from collections import defaultdict
from statistics import median

import numpy as np

from herbrec.data.shizhen_extract import ROOT, SHA, extractor


def centers(observations):
    result = {}
    for key, numbers in observations.items():
        if len(numbers) < 4:
            continue
        center = median(numbers)
        if sum(abs(v-center) < 2000 for v in numbers) >= .75*len(numbers):
            result[key] = int(center)
    return result


def resolve(key, number, lookup):
    c = lookup.get(key)
    if c is None:
        return number, 'observed' if number else 'missing'
    if not number:
        return c, 'imputed'
    if abs(c-number) > 3500:
        return c, 'outlier'
    return number, 'observed'


def build(path):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA:
            raise ValueError('方剂库 SHA256 校验失败')
    parse=extractor()
    observations=defaultdict(list)
    train=defaultdict(list)
    check=[]
    pairs={}
    with path.open(encoding='utf8') as stream:
        for i,line in enumerate(stream):
            item=json.loads(line)
            key=item['name'].strip()[:1]
            fields=item['fields']
            number=re.search(r'(?<!\d)(\d{5})(?!\d)',fields.get('主治',''))
            if '方源' in fields and key and number:
                n=int(number[1])
                observations[key].append(n)
                if i%5==0:
                    check.append((key,n))
                else:
                    train[key].append(n)
            row=parse(item)
            if row:
                k=(row['x'],tuple(row['y']))
                if k not in pairs or row['hits']<pairs[k][1]['hits']:
                    pairs[k]=(key,row)
    reduced=centers(train)
    err=np.asarray([abs(reduced[k]-n) for k,n in check if k in reduced])
    report=dict(held=len(check),covered=len(err),median_abs=float(np.median(err)),
                within_1000=float((err<=1000).mean()),within_2500=float((err<=2500).mean()))
    lookup=centers(observations)
    values=[]
    for key,row in pairs.values():
        values.append(resolve(key,row['number'],lookup) if row['dictionary'] else (row['number'],'outside'))
    original=json.loads((EXTERNAL_DATA / 'shizhen_pairs.json').read_text(encoding='utf8'))['rows']
    for (_,r),old in zip(pairs.values(),original,strict=True):
        assert list(r['x'])==old['x'] and r['y']==old['y'] and r['number']==old['number']
    report['counts']={tag:sum(t==tag for _,t in values) for tag in sorted({v[1] for v in values})}
    return {'report':report,'values':values}


if __name__=='__main__':
    index=build(RAW_EXTERNAL / 'formulas.jsonl')
    print(index['report'])
    with (EXTERNAL_DATA / 'chapter_index.json').open('x',encoding='utf8') as stream:
        json.dump(index,stream)
