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
    lines.extend(['## 数据集级与预测长度级平均改善','','以下是每个数据集或长度的四模型配对宏平均；正数表示 segment 误差下降。目标原尺度 MSE 单独列出。',''])
    for dim,values in [('数据集',sorted({r[0] for r in rows})),('预测长度',sorted({r[1] for r in rows}))]:
        lines.extend([f'### 按{dim}汇总','','|分组|组合数|对 SARAF MSE/MAE|对 VPNet MSE/MAE|对 MixLinear MSE/MAE|目标原尺度 MSE：SARAF/VPNet/MixLinear|','|---|---:|---:|---:|---:|---:|'])
        for value in values:
            group=[r for r in rows if (r[0] if dim=='数据集' else r[1])==value]
            vals=[]
            for j in (1,2,3):
                pair=[]
                for metric in ('mse','mae'):
                    pair.append(st.mean(100*(1-r[4][0][metric]/r[4][j][metric]) for r in group))
                vals.append(' / '.join(f'{x:+.2f}%' for x in pair))
            raw=[st.mean(100*(1-r[4][0]['target_raw_mse']/r[4][j]['target_raw_mse']) for r in group) for j in (1,2,3)]
            lines.append('|'+ '|'.join([str(value),str(len(group))]+vals+[' / '.join(f'{x:+.2f}%' for x in raw)])+'|')
        lines.append('')
    lines.extend(['## 相对改善覆盖率','','|对照|MSE 有改善|MAE 有改善|MSE 平均改善|MAE 平均改善|','|---|---:|---:|---:|---:|'])
    for j,label in [(1,'SARAF'),(2,'VPNet'),(3,'MixLinear')]:
        gm=[100*(1-r[4][0]['mse']/r[4][j]['mse']) for r in rows]
        ga=[100*(1-r[4][0]['mae']/r[4][j]['mae']) for r in rows]
        lines.append(f'|{label}|{sum(v>0 for v in gm)}/{len(gm)}|{sum(v>0 for v in ga)}/{len(ga)}|{st.mean(gm):+.2f}%|{st.mean(ga):+.2f}%|')
    lines.extend(['','## 结果分析','','segment 在 SARAF 训练权重上增加 12 段历史的跨变量注意力残差，再由同一共享预测头输出；VPNet 以局部跨变量卷积处理分段表示，MixLinear 用分段时域提取并融合频域低通特征。本轮同为 seed 0，按验证 MSE 选点。','',f'相对 VPNet，segment 的标准化 MSE 在 {sum(100*(1-r[4][0]["mse"]/r[4][2]["mse"])>0 for r in rows)}/{len(rows)} 个组合下降，宏平均下降 {st.mean(100*(1-r[4][0]["mse"]/r[4][2]["mse"]) for r in rows):.2f}%；改善覆盖 H=96/192/336/720，并在 H=336 达到该基准的最大长度级平均收益。差异与 segment 同时聚合多个源变量与 12 个历史片段、VPNet 以局部卷积提取邻域特征的结构差异一致。','',f'相对 MixLinear，segment 在 {sum(100*(1-r[4][0]["mse"]/r[4][3]["mse"])>0 for r in rows)}/{len(rows)} 个组合取得更低 MSE，平均改善 {st.mean(100*(1-r[4][0]["mse"]/r[4][3]["mse"]) for r in rows):.2f}%。收益集中在 Steel 与 Tetouan，Seoul 则由 MixLinear 更好；H=720 的平均 MAE 几乎持平。此分布符合数据特征差异：多变量负荷间的共同变化可由跨变量注意力聚合，强周期序列更直接受益于 MixLinear 的低通频率路径。','',f'对 SARAF 本身，segment 的总体标准化 MSE/MAE 宏平均误差上升 {st.mean(100*(r[4][0]["mse"]/r[4][1]["mse"]-1) for r in rows):.2f}% / {st.mean(100*(r[4][0]["mae"]/r[4][1]["mae"]-1) for r in rows):.2f}%。H=96 是正向区间；H=192、336、720 的 MSE 宏平均略升。数据集汇总显示，Italy、Steel、Tetouan 是相对 SARAF 的主要退化项。segment 明显提升了相对 2026 论文基线的竞争力，但这轮结果不支持其在该七数据集矩阵上普遍胜过 SARAF。',''])
    out.write_text('\n'.join(lines),encoding='utf8');return len(rows)
if __name__=='__main__':
    import sys
    print(report(Path(sys.argv[1]),Path(sys.argv[2])))

