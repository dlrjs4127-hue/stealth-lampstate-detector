import json,re,runpy
from pathlib import Path
from collections import Counter
R=runpy.run_path('report/report_content_kr.py')
B=R['BLOCKS']; A=R['ABSTRACT']
def load(n): return json.loads(Path('results/'+n+'.json').read_text(encoding='utf-8'))
H=load('final_hybrid_eval'); I=load('final_its_eval'); C=load('final_lamp_cnn'); L=load('final_latency')
rows=[]
def add(label,body,value,source,digits=None):
    b=float(body)
    ok=abs(b-value)<1e-9 if digits is None else abs(b-round(value,digits))<1e-9
    rows.append((label,str(body),str(value),source,'일치' if ok else '불일치'))
def para(start): return next(b[1] for b in B if b[0]=='p' and b[1].startswith(start))
def table(start): return next(b[3] for b in B if b[0]=='table' and b[1].startswith(start))
def capture(txt,pat):
    m=re.search(pat,txt); assert m,pat
    return m.groups()
def multi(label,txt,pat,values,sources,digits):
    for i,(b,v,src,d) in enumerate(zip(capture(txt,pat),values,sources,digits,strict=True)):
        add(label+' '+str(i+1),b,v,src,d)
clean=H['by_condition']['clean']; ctrl=H['control_pairs']; agg=I['agg']
for row,key in zip(table('표 5.'),['rule','rule_decisive_only','cnn','hybrid_and','hybrid_or','hybrid_rescue'],strict=True):
    for col,metric in zip(row[1:4],['on_acc','off_acc','balanced_acc']):
        add('표 5 '+row[0]+' '+metric,col,clean[key][metric],f'hybrid.clean.{key}.{metric}',3)
    if '%' in row[4]: add('표 5 '+row[0]+' UNKNOWN',row[4].split('%')[0],100*clean[key]['unknown_rate'],f'hybrid.clean.{key}.unknown_rate ×100',1)
for row,key in zip(table('표 6.'),['rule','rescue','or','and'],strict=True):
    for col,metric in zip(row[1:],['veh','on','off','unk','ev']):
        add('표 6 '+row[0]+' '+metric,col.split()[0],agg[key][metric],f'its.agg.{key}.{metric}')
    if '(' in row[4]: add('표 6 UNKNOWN %',capture(row[4],r'\((\d+)%\)')[0],100*agg[key]['unk']/agg[key]['veh'],'its.agg.rule.unk/veh ×100',0)
multi('초록 규칙/CNN',A,r'accuracy\s+([\d.]+)\(UNKNOWN ([\d.]+)%\)를,.*?([\d.]+)\(ON ([\d.]+) / OFF ([\d.]+)\)',[clean['rule']['balanced_acc'],100*clean['rule']['unknown_rate'],C['test']['balanced_acc'],C['test']['on_acc'],C['test']['off_acc']],['hybrid.clean.rule.balanced_acc','hybrid.clean.rule.unknown_rate ×100','lamp.test.balanced_acc','lamp.test.on_acc','lamp.test.off_acc'],[3,1,3,3,3])
multi('초록 통제쌍',A,r'통제쌍 (\d+)쌍에서는 규칙 ([\d.]+), CNN ([\d.]+).*?정확도가 ([\d.]+)',[ctrl['n_pairs'],ctrl['rule']['balanced_acc'],ctrl['cnn']['balanced_acc'],ctrl['cnn']['on_acc']],['hybrid.control_pairs.n_pairs','hybrid.control_pairs.rule.balanced_acc','hybrid.control_pairs.cnn.balanced_acc','hybrid.control_pairs.cnn.on_acc'],[None,3,3,2])
multi('초록 ITS',A,r'검출 사례 (\d+)건.*?ON (\d+) / OFF (\d+) / UNKNOWN (\d+)건\(UNKNOWN (\d+)%\)',[agg['rule'][k] for k in ['veh','on','off','unk']]+[100*agg['rule']['unk']/agg['rule']['veh']],['its.agg.rule.'+k for k in ['veh','on','off','unk','unk/veh ×100']],[None,None,None,None,0])
offs=[agg[k]['off'] for k in ['or','rescue']]
multi('초록 결합 OFF 범위',A,r'OFF 출력이 (\d+)~(\d+)건',[min(offs),max(offs)],['its.agg.or.off','its.agg.rescue.off'],[None,None])
multi('4.4 CNN 학습',para('96×96 입력'),r'(\d+)×96.*?(\d+) epoch.*?train 분할 (\d+)장.*?CPU (\d+)초',[C['size'],C['epochs'],C['train']['n'],C['train_seconds']],['lamp.size','lamp.epochs','lamp.train.n','lamp.train_seconds'],[None,None,None,0])
multi('5.3 통제쌍',para('등화 외 단서가 통제된'),r'(\d+)쌍에서 규칙은 균형 ([\d.]+)\(ON ([\d.]+) / OFF ([\d.]+)\), CNN은 ([\d.]+)\(ON ([\d.]+) / OFF ([\d.]+)\).*?ON 사례의 (\d+)%',[ctrl['n_pairs'],ctrl['rule']['balanced_acc'],ctrl['rule']['on_acc'],ctrl['rule']['off_acc'],ctrl['cnn']['balanced_acc'],ctrl['cnn']['on_acc'],ctrl['cnn']['off_acc'],100*(1-ctrl['cnn']['on_acc'])],['hybrid.control_pairs.'+k for k in ['n_pairs','rule.balanced_acc','rule.on_acc','rule.off_acc','cnn.balanced_acc','cnn.on_acc','cnn.off_acc','1-cnn.on_acc ×100']],[None,3,2,2,3,2,2,0])
rr=[H['by_condition'][k]['rule']['balanced_acc'] for k in ['jpeg','blur','dark']]
cc=[H['by_condition'][k]['cnn']['balanced_acc'] for k in ['jpeg','blur','dark']]
multi('5.4 열화',para('JPEG 품질'),r'규칙은 ([\d.]+)~([\d.]+), CNN은 ([\d.]+)~([\d.]+)였다.*?\(([\d.]+)→([\d.]+)\)',[min(rr),max(rr),min(cc),max(cc),clean['cnn']['balanced_acc'],min(cc)],['hybrid.degraded.rule.min','hybrid.degraded.rule.max','hybrid.degraded.cnn.min','hybrid.degraded.cnn.max','hybrid.clean.cnn.balanced_acc','hybrid.dark.cnn.balanced_acc'],[3]*6)
multi('5.5 ITS',para('규칙 단독에서는'),r'검출 사례 (\d+)건 중 (\d+)건\((\d+)%\).*?UNKNOWN이 (\d+)건까지.*?OFF 출력이 (\d+)~(\d+)건',[agg['rule']['veh'],agg['rule']['unk'],100*agg['rule']['unk']/agg['rule']['veh'],agg['rescue']['unk'],min(offs),max(offs)],['its.agg.rule.veh','its.agg.rule.unk','its.agg.rule.unk/veh ×100','its.agg.rescue.unk','its.agg.or.off','its.agg.rescue.off'],[None,None,0,None,None,None])
multi('5.6 지연',para('CPU(960px'),r'검출 ([\d.]+)ms 평균·([\d.]+)ms p90.*?([\d.]+)ms 평균·([\d.]+)ms p90',[L[k] for k in ['det_mean','det_p90','post_mean','post_p90']],['latency.'+k for k in ['det_mean','det_p90','post_mean','post_p90']],[0,0,1,1])
multi('5.2 본문',para('규칙 단독은 균형'),r'균형 ([\d.]+).*?ON 정확도가 ([\d.]+).*?CNN은 ([\d.]+).*?OR가 ([\d.]+).*?OFF 정확도를 ([\d.]+)',[clean['rule']['balanced_acc'],clean['rule_decisive_only']['on_acc'],clean['cnn']['balanced_acc'],clean['hybrid_or']['balanced_acc'],clean['hybrid_or']['off_acc']],['hybrid.clean.'+k for k in ['rule.balanced_acc','rule_decisive_only.on_acc','cnn.balanced_acc','hybrid_or.balanced_acc','hybrid_or.off_acc']],[3]*5)
multi('6.2 CNN',para('CNN은 일반 대응쌍'),r'에서 ([\d.]+)으로.*?ON 정확도가 ([\d.]+)',[C['test']['balanced_acc'],ctrl['cnn']['on_acc']],['lamp.test.balanced_acc','hybrid.control_pairs.cnn.on_acc'],[3,2])
multi('결론',para('본 연구는 야간 고정식 ITS CCTV에서 차량을 검출하고'),r'ON 정확도 ([\d.]+).*?UNKNOWN이 ([\d.]+)%\(실제 ITS (\d+)%\).*?CNN은 ([\d.]+).*?통제쌍에서 ([\d.]+)',[clean['rule_decisive_only']['on_acc'],100*clean['rule']['unknown_rate'],100*agg['rule']['unk']/agg['rule']['veh'],C['test']['balanced_acc'],ctrl['cnn']['balanced_acc']],['hybrid.clean.rule_decisive_only.on_acc','hybrid.clean.rule.unknown_rate ×100','its.agg.rule.unk/veh ×100','lamp.test.balanced_acc','hybrid.control_pairs.cnn.balanced_acc'],[3,1,0,3,3])
# independent re-count from stored per-image results
raw=[json.loads(l) for l in Path('results/final_hybrid_rows.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
assert len(raw)==188
counts=Counter((r['truth'],r['rule']) for r in raw)
on=sum(r['truth']==1 for r in raw); off=len(raw)-on
correct=(counts[1,'on']/on+counts[0,'off']/off)/2
binary=(counts[1,'on']/on+(counts[0,'off']+counts[0,'unknown'])/off)/2
cnn3on=sum(r['truth']==1 and r['p_on']>=.7 for r in raw)/on
cnn3off=sum(r['truth']==0 and r['p_on']<=.3 for r in raw)/off
cnn3=(cnn3on+cnn3off)/2
bad=[r for r in rows if r[-1]=='불일치']
lines=['# 보고서 수치 독립 감사','',f'검사 {len(rows)}개 / 일치 {len(rows)-len(bad)}개 / 불일치 {len(bad)}개. 표기 자릿수 기준 반올림 허용. 동일 지표의 반복 문장도 별도 항목으로 셈.','', '출처 약칭: hybrid=final_hybrid_eval.json, its=final_its_eval.json, lamp=final_lamp_cnn.json, latency=final_latency.json.','', '| 본문 문장 요지 | 본문 값 | JSON 값 | JSON 경로 | 판정 |','|---|---:|---:|---|---|']
lines+=['| '+' | '.join(r)+' |' for r in rows]
lines+=['','## 수치 불일치 목록']+['- '+r[0]+': '+r[1]+' vs '+r[2] for r in bad]
lines+=['','## 지표 정의와 구현의 별도 감사 (수치 일치와 별개)',f'- 규칙 clean 혼동 집계: ON 정답 {on}장 중 ON {counts[1,"on"]}, OFF {counts[1,"off"]}, UNKNOWN {counts[1,"unknown"]}; OFF 정답 {off}장 중 ON {counts[0,"on"]}, OFF {counts[0,"off"]}, UNKNOWN {counts[0,"unknown"]}.',f'- final_hybrid_eval.py는 UNKNOWN을 0(OFF)으로 매핑한다. JSON 방식 balanced accuracy {binary:.4f}, 보고서 정의(UNKNOWN 오답) 재계산 ON {counts[1,"on"]/on:.4f}, OFF {counts[0,"off"]/off:.4f}, balanced accuracy {correct:.4f}.',f'- CNN 0.5 이진 분류와 0.3~0.7 UNKNOWN 비율을 혼용한다. 실제 deadband 적용시 ON {cnn3on:.4f}, OFF {cnn3off:.4f}, balanced accuracy {cnn3:.4f}.', '- 통제쌍/열화 조건 규칙도 UNKNOWN→OFF 동일 구현이며 원시 행은 clean만 저장되어 해당 조건의 보수적 수치는 이 감사에서 미재산출.', '- AND/OR 역시 UNKNOWN을 OFF로 이진화한 결과이며 ITS 운용 3분류와 정의를 구분해야 한다.', '- 자료 분할, 모델 크기, 외부 연구·법령, 동영상 시연 등 네 지정 JSON으로 확인 불가능한 수치는 본 감사 건수에서 제외. 원본 JSON의 진실성/실제 차량 독립성은 별도 검증 필요.', '- 수치 비교는 명시적으로 매핑한 표/문장에 한정되며 전체 본문의 모든 숫자를 자동 의미 연결한 것이 아님.']
p=Path('docs/AUDIT_REPORT_NUMBERS.md')
with p.open('x',encoding='utf-8') as f: f.write('\n'.join(lines)+'\n')
print(json.dumps({'checks':len(rows),'matches':len(rows)-len(bad),'mismatches':bad,'rule_counts':{str(k):v for k,v in counts.items()},'rule_strict_bal':correct,'rule_binary_bal':binary,'cnn_deadband_bal':cnn3},ensure_ascii=False,indent=2))

