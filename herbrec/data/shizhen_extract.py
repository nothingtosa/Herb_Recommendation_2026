"""从公开 ShizhenGPT 方剂条目抽取课程词表中的症状与药品集合。"""
from herbrec.paths import EXTERNAL_DATA, RAW_EXTERNAL
import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from herbrec.data.external_extract import matcher, vocab, ALIASES, HERB_ALIASES, ROOT

SHA = 'a1d00aaca38abeb9b53fe5a8d3df9c7b365f8606e1c56b306d30a248d57cb14c'
URL = 'https://huggingface.co/datasets/wulezhi/tcm-kb-shizhengpt/resolve/main/entries/formulas.jsonl'
SYM = {**ALIASES, '咳逆':'咳嗽','喘急':'气喘','喘促':'气喘','喘咳':'咳嗽','咳喘':'咳嗽',
       '痰嗽':'咳嗽','久嗽':'咳嗽','咽喉肿痛':'咽喉痛','衄血':'鼻衄','大便不通':'大便秘结',
       '大便不利':'大便秘结','腹中痛':'腹痛','小便涩':'小便不利','小便淋涩':'小便不利',
       '头目昏眩':'头晕','头眩':'头晕','不思饮食':'食欲不振','便溏':'大便溏',
       '咽燥':'咽干','心腹痛':'腹痛','口眼歪斜':'口眼歪斜','心下满':'腹满','不得眠':'不寐'}
DRUG = {**HERB_ALIASES,'黄茋':'黄芪','芎藭':'川芎','芎劳':'川芎','芎䓖':'川芎','芎穷':'川芎',
        '陈橘皮':'陈皮','橘皮':'陈皮','桂心':'肉桂','干地黄':'生地黄','熟干地黄':'熟地黄',
        '白茯苓':'茯苓','赤茯苓':'茯苓','白芍药':'白芍','赤芍药':'赤芍','山栀子':'栀子',
        '朱砂':'朱砂','辰砂':'朱砂','白芍藥':'白芍','半夏曲':'半夏','白僵蚕':'僵蚕','甘菊花':'菊花',
        '酸枣人':'酸枣仁','薏苡人':'薏苡仁','贝母':'川贝母','瓜蒌仁':'瓜蒌','木通':'木通'}


def extractor():
    symptoms = matcher(vocab('symptoms'),SYM,True)
    literal = matcher(vocab('symptoms'),{},True)
    names = {k:v for k,v in vocab('items').items() if len(k)>1}
    for k,v in DRUG.items():
        if v in names:
            names.setdefault(k,names[v])
    herbs = re.compile('|'.join(map(re.escape,sorted(names,key=len,reverse=True))))

    def parse(item):
        fields = item['fields']
        def field(*choices):
            return next((fields[k] for k in choices if fields.get(k)), '')
        rx = unicodedata.normalize('NFKC',field('组成','处方','配方','原料'))
        sx = unicodedata.normalize('NFKC',field('主治','功能主治','功效主治','适应症','适应证','治'))
        if not sx or not rx or len(rx)>600 or len(sx)>450:
            return
        # OCR 经常把下一方的编号和说明接在本条结尾。
        marker = re.search(r'(?<!\d)(\d{5})(?!\d)',sx)
        number = int(marker[1]) if marker else None
        if marker:
            sx = sx[:marker.start()]
        if not sx or '见该条' in sx or '之异名' in sx:
            return
        rx = re.sub(r'\([^()]{0,50}\)','',rx)
        rx = re.split(r'上为|上药|用法|制法|水煎服|\d{5}',rx)[0]
        rx = re.sub(r'\s+','',rx)
        y = sorted({names[w] for w in herbs.findall(rx)})
        if not 2<=len(y)<=28:
            return
        x = symptoms(sx)
        if not 1<=len(x)<=10:
            return
        metric = bool(re.search(r'\d+(?:\.\d+)?(?:克|g|G|千克)',rx))
        return dict(x=x,literal=literal(sx),y=y,number=number,metric=metric,
                    dictionary='方源' in fields, hits=item['hits'])
    return parse


def extract(path):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA:
            raise ValueError('原始方剂库校验失败')
    parse = extractor()
    pairs = {}
    with path.open(encoding='utf8') as stream:
        for n,line in enumerate(stream,1):
            record=parse(json.loads(line))
            if record:
                key=(record['x'],tuple(record['y']))
                if key not in pairs or record['hits']<pairs[key]['hits']:
                    pairs[key]=record
    return dict(source=URL,sha256=SHA,raw=n,rows=list(pairs.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=RAW_EXTERNAL / 'formulas.jsonl')
    p.add_argument('--output',type=Path,default=EXTERNAL_DATA / 'shizhen_pairs.json')
    args=p.parse_args()
    data=extract(args.input)
    with args.output.open('x',encoding='utf8') as stream:
        json.dump(data,stream,ensure_ascii=False)
    print(data['raw'],len(data['rows']))
