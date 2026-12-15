import json,hashlib,statistics as st
from pathlib import Path

def report(root,out):
    def load(p):return json.loads(p.read_text(encoding='utf8'))
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    lines=['# 单种子测试对比（seed 0）','','每格 MSE / MAE。改善 = 100 × (1 − segment / 对照)，正数表示 segment 误差更小。各组合等权。仅纳入四模型齐全的组合。MixLinear 两配置均保存测试记录，只按验证 MSE 选择 LPF。SARAF 固定 10 轮，segment 继承后另训 10 轮（含第 0 轮选点），两论文方法各 10 轮选点。批量 MixLinear 256，其余 32。','']
    rows=[]
    for h in (96,192,336,720):
        for d,(target,_) in load(root/'datasets.json').items():
            tag=f'{d}_h{h}_s0'
            paths=[root/'paper_runs'/s for s in ('VPNet_'+tag,'MixLinear_'+tag+'_lpf1','MixLinear_'+tag+'_lpf5')]
            if not all((p/'test_result.json').exists() for p in paths):continue
            b=load(root/'runs'/tag/'test_result.json');r=[]
            for p in paths:
                j=load(p/'test_result.json');lock=load(p/'lock.json')
                assert j['complete'] and (j['dataset'],j['horizon'],j['seed'])==(d,h,0)
                assert sha(p/'best.pt')==lock['checkpoint_sha256']==j['checkpoint_sha256']
                assert all(j[k]==b['segment_test'][k] for k in ('valid_elements','target_elements','windows'))
                v=min(j['validation_history'],key=lambda x:x['validation']['mse'])
                assert v['epoch']==j['best_epoch']==lock['best_epoch']
                r.append((v['validation']['mse'],j))
            mix=min(r[1:],key=lambda x:x[0])[1]
            rows.append((d,h,target,mix['lpf'],[b['segment_test'],b['baseline_test'],r[0][1],mix]))
    for prefix,title in [('','全变量标准化'),('target_raw_','目标原尺度')]:
        lines.extend([f'## {title} · {len(rows)}/28','','|数据集|H|目标|LPF|segment|SARAF|VPNet|MixLinear|对 SARAF|对 VPNet|对 MixLinear|','|---|---:|---|---:|---|---|---|---|---|---|---|'])
        gains=[]
        for d,h,t,lpf,a in rows:
            metrics=[prefix+m for m in ('mse','mae')]
            scores=[' / '.join(f'{j[m]:.6g}' for m in metrics) for j in a]
            g=[100*(1-a[0][m]/j[m]) for j in a[1:] for m in metrics];gains.append(g)
            fmt=lambda v:[' / '.join(f'{x:+.2f}%' for x in v[i:i+2]) for i in (0,2,4)]
            lines.append('|'+ '|'.join([d,str(h),t,str(lpf)]+scores+fmt(g))+'|')
        if gains:lines.extend(['','平均改善（SARAF、VPNet、MixLinear）：'+'；'.join(fmt(list(map(st.mean,zip(*gains))))),''])
    out.write_text('\n'.join(lines),encoding='utf8');return len(rows)
if __name__=='__main__':
    import sys
    print(report(Path(sys.argv[1]),Path(sys.argv[2])))
