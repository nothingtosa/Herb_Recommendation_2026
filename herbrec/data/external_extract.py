"""把 TCM19W Part1 的公开指令样本转换为弱监督症状和药品 ID 集合。"""
from herbrec.paths import EXTERNAL_DATA, RAW_EXTERNAL
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from herbrec.paths import ROOT
SOURCE = 'https://huggingface.co/datasets/cduoduo/TCM_19W_DataSet-SFT'
ALIASES = {'头疼':'头痛','头部疼痛':'头痛','眩晕':'头晕','头晕目眩':'头晕','气短':'短气',
           '大便干结':'大便秘结','便秘':'大便秘结','腹部疼痛':'腹痛','肚子疼':'腹痛',
           '心慌':'心悸','心跳加快':'心悸','失眠':'不寐','没有食欲':'食欲不振','食欲减退':'食欲不振',
           '食欲下降':'食欲不振','水肿':'浮肿','腰部疼痛':'腰痛','乏力':'疲乏','疲劳':'疲乏',
           '腹胀':'腹满','咽痛':'咽喉痛','咽喉疼痛':'咽喉痛','流鼻血':'鼻衄','咯血':'咳血',
           '血尿':'尿血','腹部胀满':'腹满','泄泻':'腹泻','拉肚子':'腹泻','大便稀溏':'大便溏',
           '肢体麻木':'四肢麻木','喘息':'气喘','胸部疼痛':'胸痛','惊悸':'心悸','癫痫':'痫'}
HERB_ALIASES = {'丹皮':'牡丹皮','云苓':'茯苓','元胡':'延胡索','生地':'生地黄','熟地':'熟地黄',
                '苡仁':'薏苡仁','枣仁':'酸枣仁','川贝':'川贝母','浙贝':'浙贝母','白芨':'白及',
                '双花':'金银花','川断':'续断','黄耆':'黄芪','枸杞':'枸杞子','山萸肉':'山茱萸'}


def vocab(name):
    with (ROOT/'data'/(name+'.csv')).open(encoding='utf-8-sig') as stream:
        return {n:int(i) for i,n in list(csv.reader(stream))[1:]}


def matcher(vocabulary, aliases, symptoms=False):
    names = {w:i for w,i in vocabulary.items() if symptoms or len(w)>1}
    for term, canonical in aliases.items():
        if canonical in vocabulary:
            names.setdefault(term,vocabulary[canonical])
    pattern = re.compile('|'.join(map(re.escape, sorted(names,key=len,reverse=True))))

    def extract(text):
        hits = set()
        for match in pattern.finditer(unicodedata.normalize('NFKC',text)):
            before = match.string[max(0,match.start()-7):match.start()]
            after = match.string[match.end():match.end()+18]
            if symptoms:
                if re.search(r'(?:没有|无|否认|不伴|未出现|不曾)(?:明显|出现|伴有)?$',before):
                    continue
            else:
                # 仅保留有明确数量标记的成分，排除方名、解释、煎煮时间等。
                if not re.match(r'^[\s\*：:、-]*(?:\([^)]{1,10}\)\s*)?(?:各|约)?\s*\d+(?:\.\d+)?\s*(?:[gG]|克|钱|枚|片|两|分(?!钟)|粒|斤|毫升)',after):
                    continue
            hits.add(names[match.group()])
        return tuple(sorted(hits))
    return extract


def extract(directory, pages):
    symptoms = matcher(vocab('symptoms'),ALIASES,True)
    herbs = matcher(vocab('items'),HERB_ALIASES)
    pairs = set()
    total, eligible = 0,0
    digest = hashlib.sha256()
    for offset in range(0,100*pages,100):
        payload = json.loads((directory/f'rows_{offset}.json').read_bytes())
        if [r['row_idx'] for r in payload['rows']] != list(range(offset,offset+100)):
            raise ValueError(f'分页不完整 {offset}')
        for row in payload['rows']:
            total += 1
            if row['truncated_cells']:
                continue
            data = row['row']
            digest.update(json.dumps(data,sort_keys=True,ensure_ascii=False).encode('utf8'))
            prompt = data['instruction'].split('根据上面')[0]+' '+data['input']
            reply = data['output']
            diagnosis = re.split(r'治疗方案|处方|方剂|方药|治疗方法|药物组成|\d+\s*(?:g|克)',reply,maxsplit=1)[0][:240]
            sx, rx = symptoms(prompt+'。'+diagnosis), herbs(reply)
            if 0<len(sx)<=12 and 3<=len(rx)<=30:
                eligible += 1
                pairs.add((sx,rx))
    return dict(source=SOURCE, raw=total, eligible=eligible, unique=len(pairs),
                sha256_canonical_rows=digest.hexdigest(),pairs=sorted(pairs))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages',type=int,default=100)
    parser.add_argument('--input',type=Path,default=RAW_EXTERNAL / 'tcm19')
    parser.add_argument('--output',type=Path,default=EXTERNAL_DATA / 'external_pairs.json')
    args=parser.parse_args()
    data=extract(args.input,args.pages)
    with args.output.open('x',encoding='utf8') as stream:
        json.dump(data,stream,ensure_ascii=False)
    print({k:v for k,v in data.items() if k!='pairs'})
