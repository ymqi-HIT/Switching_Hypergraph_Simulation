"""Fig. 4 combines a replayed DFA mechanism with audited archival summaries."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm

_FONT_DIR = Path('/home/qiyimeng/workspace/Font')
for _ttf in ('TIMES.TTF', 'TIMESBD.TTF', 'TIMESBI.TTF', 'TIMESI.TTF'):
    _fp = _FONT_DIR / _ttf
    if _fp.is_file():
        _fm.fontManager.addfont(str(_fp))
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from pilot import prepare

HERE=Path(__file__).resolve().parent.parent
NAVY='#1B4965'
BLUE='#3B7EA1'
CRIMSON='#B23A48'
AMBER='#D18228'
SLATE='#5B6B73'
GRID='#E8EEF2'
LIGHT='#F0F6FA'
INK='#243841'
GRAY='#90A3AF'

plt.rcParams.update({
    'font.family':'serif','font.serif':['Times New Roman','Times','STIXGeneral','DejaVu Serif'],'font.size':7.2,'text.color':INK,'axes.labelcolor':INK,
    'xtick.color':SLATE,'ytick.color':INK,'axes.edgecolor':'#C0CED6','pdf.fonttype':42,
    'svg.fonttype':'none','axes.linewidth':.65,'savefig.facecolor':'white',
    'mathtext.fontset':'stix','xtick.labelsize':7,
})

def text(ax,x,y,s,**kw):
    return ax.text(x,y,s,va='center',transform=ax.transAxes,**kw)

def label(ax,letter,title):
    text(ax,0,1.11,letter,color=NAVY,weight='bold',fontsize=12)
    text(ax,.068 if letter=='A' else .087,1.11,title,color=NAVY,weight='bold',fontsize=9.2)

def chip(ax,xy,w,h,label,fill=LIGHT,color=NAVY):
    x,y=xy
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.002,rounding_size=.012',
                               linewidth=0,facecolor=fill,transform=ax.transAxes))
    text(ax,x,y,label,ha='center',color=color,fontsize=7.3,weight='medium')

def arrow(ax,start,end,color=BLUE,lw=.9,style='-|>',size=7):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=size,color=color,lw=lw,
                                transform=ax.transAxes,shrinkA=0,shrinkB=0,clip_on=False))

def get_trial(data,driver,model):
    return next(x for x in data['transfer'] if (x['variant'],x['condition'],x['weight'],x['set'],x['model'])==
                ('buffered','prime','unit',driver,model))

def panel_a(ax,results,dfa,archive):
    _,_,records,*_=prepare(dfa)
    ax.set_axis_off()
    label(ax,'A','A driver set can lose a dimension after transfer')
    text(ax,0,.971,'Primed pentose phosphate panel  ·  12 metabolites',color=SLATE,fontsize=7.65)
    text(ax,.581,.844,'Average',ha='center',color=NAVY,weight='bold')
    text(ax,.828,.844,'Chronological switching',ha='center',color=NAVY,weight='bold')
    ax.plot([.452,.452],[.026,.863],color=GRID,lw=1,transform=ax.transAxes)
    text(ax,0,.837,'Carbon transfers',weight='bold',color=NAVY)
    text(ax,.358,.837,'Windows',ha='center',weight='bold',color=NAVY)
    names={'r5p[c]':'R5P','xu5p-D[c]':'Xu5P','g3p[c]':'G3P','s7p[c]':'S7P','e4p[c]':'E4P','f6p[c]':'F6P'}
    for k,x in enumerate((.316,.359,.402),1):
        text(ax,x,.756,str(k),ha='center',color=SLATE,fontsize=6.4)
    for j,reaction in enumerate(('TKT1','TALA','TKT2')):
        y=.635-.245*j
        wins={int(r['sigma']):r for r in records if r['condition']=='prime' and r['reaction']==reaction}
        tail,head=wins[3]['tail_nodes'],wins[3]['head_nodes']
        chip(ax,(.134,y),.062,.089,reaction,fill='#E0EFF6')
        for i,(src,dst) in enumerate(zip(tail,head)):
            yy=y+(.050 if i==0 else -.050)
            chip(ax,(.033,yy),.061,.077,names[src])
            chip(ax,(.239,yy),.062,.077,names[dst])
            arrow(ax,(.064,yy),(.102,y))
            arrow(ax,(.166,y),(.207,yy))
        for i,x in enumerate((.316,.359,.402),1):
            r=wins.get(i)
            assert r is not None
            pair=(r['tail_nodes'],r['head_nodes'])
            assert pair in ((tail,head),(head,tail))
            forward=pair==(tail,head)
            text(ax,x,y,'→' if forward else '←',ha='center',fontsize=11,weight='bold',color=BLUE if forward else CRIMSON)
    x1,x2,x3=.575,.828,.828
    for dx,yy,driver,model,col in [(x1,.64,'xu','average',NAVY),
                                   (x2,.64,'xu','chronological',CRIMSON),
                                   (x3,.312,'e4','chronological',NAVY)]:
        r=get_trial(results,driver,model)
        assert r['lower']==r['upper'] and len(r['drivers'])==3
        text(ax,dx,yy,'Xu5P' if driver=='xu' else 'E4P',ha='center',color=col,weight='bold',fontsize=9)
        text(ax,dx,yy-.138,f"{r['lower']} / {r['n']}",ha='center',color=col,fontsize=16,weight='bold')
    arrow(ax,(.631,.59),(.754,.59),color=CRIMSON,lw=1.4)
    text(ax,.693,.67,'same set',ha='center',fontsize=6.6,color=CRIMSON)
    text(ax,.575,.30,'3 drivers',ha='center',color=NAVY,weight='bold')
    text(ax,.575,.20,'Exact minimum in both models',ha='center',color=SLATE,fontsize=6.5)
    text(ax,.480,.971,'Shared drivers  ·  6-phosphogluconolactone and NADP⁺',ha='left',color=SLATE,fontsize=6.8)
    text(ax,.913,.31,'reselect',ha='left',color=AMBER,fontsize=6.6)
    arrow(ax,(.906,.565),(.906,.31),color=AMBER,lw=1.15)
    text(ax,.747,.026,r'$x_{\mathrm{F6P}} + x_{\mathrm{S7P}} = x_{\mathrm{E4P}} + x_{\mathrm{G3P}}$  with Xu5P',ha='center',color=CRIMSON,fontsize=7.5)
    text(ax,0,-.028,'Windows on export clock  ·  0–0.5, 0.5–1, 1–2',fontsize=6.6,color=SLATE)

def common_axes(ax):
    for side in ['top','right','left']:
        ax.spines[side].set_visible(False)
    ax.grid(axis='x',color=GRID,zorder=0,lw=.65)
    ax.tick_params(axis='y',length=0,pad=4)
    ax.tick_params(axis='x',length=3,pad=3)

def bounded(ax,y,lo,hi,color,lw=1.7,ms=6):
    if lo==hi:
        ax.plot(lo,y,'o',color=color,ms=3.6,zorder=4)
    else:
        ax.plot([lo,hi],[y,y],'-',color=color,linewidth=lw,zorder=4)
        ax.plot([lo,hi],[y,y],'|',color=color,ms=ms,mew=.95,zorder=5)

def panel_b(ax,archive):
    title=ax.inset_axes([-.607,.99,1.72,.18]);title.axis('off')
    label(title,'B','Equal-budget driver selection')
    text(title,0,.43,'139 of 156 planned episodes  ·  seven scores',color=SLATE,fontsize=7.1)
    names={'thac_forward':'Forward THAC','temporal_broadcast_ratio':'Broadcast ratio','net_exposure':'Net exposure',
           'union_hyperdegree':'Static hyperdegree','random':'Random (8 draws)','activation_closeness':'Activation closeness',
           'temporal_closeness':'Temporal closeness'}
    common_axes(ax)
    rows=[(x,names[x['metric']]) for x in archive['summary']]
    yy=list(range(len(rows)))
    ax.set(yticks=yy,yticklabels=[s for _,s in rows],ylim=(6.8,-.58),xlim=(77,92.0))
    ax.set_xlabel('Mean terminal dimension (% of nodes)',fontsize=7.4,labelpad=5)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    for (row,name),y in zip(rows,yy):
        lo,hi=map(float,(row['mean_rho_lower_pct'],row['mean_rho_upper_pct']))
        c={'thac_forward':NAVY,'union_hyperdegree':CRIMSON,'random':AMBER}.get(row['metric'],GRAY)
        bounded(ax,y-.13,lo,hi,c,2)
        ax.text((lo+hi)/2,y+.20,f'{lo:.1f}–{hi:.1f}',ha='center',va='center',fontsize=6.4,color=c)
    for tick,(row,_) in zip(ax.get_yticklabels(),rows):
        if row['metric']=='thac_forward':
            tick.set_weight('bold');tick.set_color(NAVY)

def panel_c(ax,archive):
    title=ax.inset_axes([-.66,.99,1.98,.18]);title.axis('off')
    label(title,'C','Paired gains over static hyperdegree')
    text(title,0,.43,'Same episodes and budgets  ·  gain in percentage points',color=SLATE,fontsize=7.1)
    files=archive['subgroups']
    native=[('DFA_hyperedges_naive','DFA naïve'),('DFA_hyperedges_prime','DFA primed'),
            ('DFA_hyperedges_lin28+','DFA lin28+'),('DFA_hyperedges_lin28-','DFA lin28−'),
            ('Witvliet_hyperedges','Witvliet'),('SoCal_hyperedges','SoCal-derived')]
    assigned=[('NDC-classes','NDC classes'),('congress-bills','Congress bills'),('email-Enron','Enron email'),
              ('email-Eu','EU email'),('threads-ask-ubuntu','Ask Ubuntu'),
              ('contact-primary-school','Primary school'),('contact-high-school','High school')]
    assert set(files)=={k for k,_ in native+assigned}
    items=[('Native direction',archive['native'],True,NAVY)]+[(name,files[k],False,BLUE) for k,name in native]
    items += [('Assigned direction',archive['assigned'],True,NAVY)]+[(name,files[k],False,BLUE) for k,name in assigned]
    yy=[i+(.4 if i>=7 else 0) for i in range(len(items))]
    common_axes(ax)
    ax.set(yticks=yy,yticklabels=[s for s,_,_,_ in items],ylim=(15.12,-1.04),xlim=(-26,28))
    ax.axvline(0,color=SLATE,lw=.85,linestyle=':',zorder=1)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel('Forward THAC − static hyperdegree (pp)',fontsize=7.4,labelpad=5)
    for y,(_,r,emph,base) in zip(yy,items):
        lo,hi=float(r['gain_lower_pp']),float(r['gain_upper_pp'])
        col=AMBER if lo<=0<=hi else base
        bounded(ax,y,lo,hi,col,lw=2 if emph else 1.1,ms=5.0)
        ax.text(1.025,y,f"{r['paired_cases']}/{r['planned_cases']}",transform=ax.get_yaxis_transform(),
                ha='left',va='center',fontsize=6.45,color=INK,fontweight='bold' if emph else 'normal')
        s='/'.join(r[k] for k in ('wins','losses','ties','unresolved_pairs'))
        ax.text(1.25,y,s,transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=6.5,color=INK,
                fontweight='bold' if emph else 'normal')
        if emph:
            ax.axhspan(y-.42,y+.42,color=LIGHT,zorder=-1)
    ax.text(1.025,-.77,'Pairs',transform=ax.get_yaxis_transform(),ha='left',va='center',weight='bold',fontsize=6.35,color=SLATE)
    ax.text(1.25,-.77,'W/L/T/U',transform=ax.get_yaxis_transform(),ha='left',va='center',weight='bold',fontsize=6.35,color=SLATE)
    for tick,(_,_,emph,_) in zip(ax.get_yticklabels(),items):
        tick.set_fontsize(6.6)
        if emph:
            tick.set_color(NAVY);tick.set_weight('bold')

def render(dfa):
    results=json.loads((HERE/'sensitivity_certificates.json').read_text())
    archive=json.loads((HERE/'topk_audit.json').read_text())
    fig=plt.figure(figsize=(7.58,5.82),facecolor='white')
    panel_a(fig.add_axes([.047,.624,.906,.306]),results,dfa,archive)
    fig.add_artist(Line2D([.047,.953],[.591,.591],transform=fig.transFigure,color=GRID,lw=1.05))
    panel_b(fig.add_axes([.175,.120,.215,.373]),archive)
    panel_c(fig.add_axes([.577,.120,.246,.373]),archive)
    fig.text(.047,.033,'Fixed parameter values.  B–C use corrected DFA directions.  W/L/T/U = win/loss/tie/unresolved.',
             fontsize=6.65,color=SLATE)
    for ext in ('pdf','png','svg'):
        fig.savefig(HERE/f'PNAS_Fig4.{ext}',dpi=330)
        if ext=='pdf':
            (HERE/'manuscript'/'figures').mkdir(parents=True,exist_ok=True)
            fig.savefig(HERE/'manuscript'/'figures'/'fig4_dfa.pdf',dpi=330)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dfa',type=Path)
    render(p.parse_args().dfa)
