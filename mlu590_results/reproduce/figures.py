"""Generate vector figures directly from the verified derived values."""
from html import escape
from math import log2
class Plot:
    def __init__(self,w,h,title,desc):
        self.lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',f'<title>{escape(title)}</title><desc>{escape(desc)}</desc>',f'<rect width="{w}" height="{h}" fill="white"/>','<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#162e46">']
        self.txt(32,43,title,25,weight=700)
        self.txt(32,75,desc,16,color='#425970')
    def txt(self,x,y,t,size=16,color='#162e46',anchor='start',weight=400):
        self.lines.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{escape(str(t))}</text>')
    def line(self,x,y,u,v,c='#b7c6cf',w=1):
        self.lines.append(f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{c}" stroke-width="{w}" fill="none"/>')
    def rect(self,x,y,w,h,c):
        self.lines.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}"/>')
    def write(self,path):
        path.write_text('\n'.join(self.lines+['</g>','</svg>'])+'\n')
def figures(data,dest):
    pairs=data['ratios'][:2]
    if not data['legacy_matches_best'] and all(a['gmean'] for a in pairs):
        p=Plot(960,438,'同一张 MLU590 上的参数迁移','历史耗时 / 重调耗时的几何平均。横轴为对数刻度，1× 左侧表示重调后减速。')
        def pos(q):return 550+620*log2(q)
        for q in [.75,.8,.9,1,1.1,1.2,1.3]:
            x=pos(q)
            p.txt(x,115,f'{q:g}×',15,anchor='middle')
            p.line(x,125,x,392,'#465972' if q==1 else '#e3e9ed',2 if q==1 else 1)
        for j,pair in enumerate(pairs):
            for i,(tag,key) in enumerate([('全部 33 例','gmean'),('单位 17 例','unit17'),('非单位 16 例','nonunit16')]):
                y=151+142*j+39*i
                if i==0:p.txt(32,y+5,['db','xreuse'][j],17,weight=700)
                p.txt(119,y+5,tag,16)
                q=pair[key];x=pos(q)
                p.rect(min(x,550),y-10,abs(x-550),20,'#ad4a2e' if q<1 else '#117a71')
                p.txt(930,y+6,f'{q:.4f}×',17,anchor='end',weight=600)
        p.line(32,260,928,260,'#d4dde3')
        p.txt(32,417,'每例先取三轮算术平均。两种实现共享按 db 搜索得到的参数。',15,color='#52667b')
        p.write(dest/'migration.svg')
    rows=data['decoder']
    if len(rows)!=27 or any(z['speedup'] is None for z in rows):return
    p=Plot(1060,608,'单层 Decoder 的端到端加速比','相对同形状默认 mlu_baseline，数值越大越快。每轮从空缓存开始计时 1000 步，共三轮。')
    palette=['#345597','#87a9d6','#096859','#58a896','#b55125','#e5a275']
    maximum=max(x['speedup'] for x in rows)*1.18
    for col,shape in enumerate(['Large','Small','Medium']):
        base=202+col*281
        p.txt(base,119,shape,18,weight=700)
        vals=[z for z in rows if z['shape']==shape]
        for i,z in enumerate(vals):
            y=153+47*i
            if col==0:
                text=z['backend'][4:].replace('tile_sram_db','db').replace('tile_sram_xreuse','xreuse')+(' · BO' if z['build']=='bo' else '')
                p.txt(32,y+5,text,16,weight=600 if i in (4,5,7,8) else 400)
            width=z['speedup']/maximum*229
            p.rect(base,y-11,width,22,palette[col*2+int(z['build']=='bo')])
            p.txt(base+width+6,y+5,f"{z['speedup']:.2f}×",15,weight=500)
        p.line(base,132,base,551,'#c2cdd5')
    p.line(32,458,1028,458,'#a8b8c7')
    p.txt(32,585,'各列共用线性刻度。浅色两行为按形状重调后的 db 和沿用该参数的 xreuse。',15,color='#52667b')
    p.write(dest/'decoder_speedup.svg')
