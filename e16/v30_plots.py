"""Six paper figure groups, only observed/identified outputs; empty data labelled."""
from collections import defaultdict
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plots(out,valid,eff,anytime,demand,identity,budget,degree,summaries,cohort,eff_budget,costs,reversals,refs):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'pdf.fonttype':42})
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.pdf'),bbox_inches='tight');fig.savefig(out/(name+'.png'),bbox_inches='tight');plt.close(fig)
    def empty(ax):ax.text(.5,.5,'No identified observations',ha='center',va='center',transform=ax.transAxes);ax.set_xticks([]);ax.set_yticks([])
    def bounds(ax,rows,key,title):
        if not rows:empty(ax);ax.set_title(title);return
        for i,r in enumerate(rows):
            l,u=r['lower'],r['upper'];ax.plot([l,u],[i,i],lw=2);ax.plot([l,u],[i,i],'|',ms=7)
        ax.set_yticks(range(len(rows)),[str(r.get(key,'')) for r in rows]);ax.axvline(0,color='0.5',ls='--',lw=.8);ax.set_title(title)
    fig,ax=plt.subplots(1,3,figsize=(12,3.6))
    for a,scope,truth,l,u in [(ax[0],'point','rank_truth','rank_lower','rank_upper'),(ax[1],'point','minimum_truth','m_lower','m_upper'),(ax[2],'generic','minimum_truth','m_lower','m_upper')]:
        z=[r for r in valid if r['scope']==scope and isinstance(r.get(truth),(int,float)) and r.get(l) is not None]
        if z:
            for r in z:a.plot([r[truth]]*2,[r[l],r[u]],'o-',ms=2,alpha=.65)
            m=max(max(r[truth],r[u]) for r in z);a.plot([0,m],[0,m],'--',color='.5');a.set_xlabel('Independent truth');a.set_ylabel('Certified bounds')
        else:empty(a)
        a.set_title(scope+' '+truth.replace('_',' '))
    save(fig,'Fig1_correctness_genericity')
    fig,ax=plt.subplots(2,2,figsize=(10,7))
    methods=sorted(set(r['method'] for r in eff));z=[r for r in eff if r['domain']=='switching']
    for method in methods:
        rr=[r for r in z if r['method']==method and r.get('native_seconds') is not None];xy=defaultdict(list)
        for r in rr:xy[r['n']].append(r['native_seconds'])
        if xy:ax[0,0].plot(sorted(xy),[np.median(xy[k]) for k in sorted(xy)],'o-',label=method,ms=3)
        rr=[r for r in z if r['method']==method and r.get('driver_count') is not None and r.get('terminal_success')];xy=defaultdict(list)
        for r in rr:xy[r['n']].append(r['driver_count']/r['n'])
        if xy:ax[0,1].plot(sorted(xy),[np.mean(xy[k]) for k in sorted(xy)],'o-',label=method,ms=3)
    ax[0,0].set(title='Native runtime (switching benchmark)',xlabel='n',ylabel='seconds');ax[0,1].set(title='Certified terminal success only',xlabel='n',ylabel='driver fraction')
    for a in ax[0]:
        if a.lines:a.legend(fontsize=6)
        else:empty(a)
    zz=[r for r in anytime if r['method']=='proposed' and r.get('domain')=='switching' and r.get('upper') is not None]
    if zz:
        for base in sorted(set(r['base'] for r in zz))[:10]:
            q=[r for r in zz if r['base']==base];ax[1,0].step([r['seconds'] for r in q],[r['upper']/r['n'] for r in q],where='post',alpha=.65);ax[1,0].step([r['seconds'] for r in q],[r['lower']/r['n'] for r in q],where='post',ls='--',alpha=.65)
    else:empty(ax[1,0])
    ax[1,0].set(title='Proposed anytime bounds (first 10 frozen IDs)',xlabel='seconds',ylabel='driver fraction')
    if z:
        frac=[sum(r['terminal_success'] is True for r in z if r['method']==m)/max(1,sum(r['method']==m for r in z)) for m in methods];ax[1,1].barh(methods,frac);ax[1,1].set_xlim(0,1)
    else:empty(ax[1,1])
    ax[1,1].set_title('Certified success / all scheduled')
    save(fig,'Fig2_efficiency_anytime')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for a,domain in zip(axes.ravel(),('linear','homogeneous_symmetric','static_mixed','switching')):
        for method in methods:
            q=[r for r in eff_budget if r['domain']==domain and r['method']==method and 'b' in r];g=defaultdict(list)
            for r in q:g[round(r['b']/r['n'],2)].append((r['lower']/r['n'],r['upper']/r['n']))
            if g:
                xs=sorted(g);lo=[np.mean(g[k],axis=0)[0] for k in xs];hi=[np.mean(g[k],axis=0)[1] for k in xs];a.plot(xs,lo,'o-',ms=2,label=method);a.fill_between(xs,lo,hi,alpha=.08)
        a.set(title=domain,xlabel='actual budget / n',ylabel='terminal rank / n',ylim=(0,1.02))
        if a.lines:a.legend(fontsize=6)
        else:empty(a)
    fig.suptitle('Observed certified fixed-budget comparisons (see inventory for coverage)');save(fig,'Fig2S_common_budget')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    z=[r for r in summaries if r['table']=='demand' and r.get('pair')=='static__original' and r.get('scope')=='generic' and r['experiment']=='E5'];z=[dict(r,label=f"tail={r.get('tail')},head={r.get('head')}") for r in z];bounds(ax[0],z,'label','Factorial driver gain')
    z=[r for r in demand if r['experiment']=='E3' and r['family']=='coupling' and r['pair']=='static__original' and r['scope']=='generic'];g=defaultdict(list)
    for r in z:g[r['level']].append(r)
    bounds(ax[1],[dict(label=k,lower=np.mean([r['lower'] for r in v]),upper=np.mean([r['upper'] for r in v])) for k,v in sorted(g.items())],'label','Coupling driver gain')
    save(fig,'Fig3_competing_mechanisms')
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    z=[r for r in summaries if r['table']=='cost_decomposition' and r['experiment']=='E3' and r.get('scope')=='generic' and r.get('pair')=='static__original'];bounds(ax[0],[dict(r,label=str(r['family'])+' '+r['component']) for r in z],'label','Nested screening costs')
    z=[r for r in demand if r['experiment']=='E3' and r['family']=='broadcast' and r['pair']=='static__original' and r['scope']=='generic'];g=defaultdict(list)
    for r in z:g[r['groups']].append(r)
    bounds(ax[1],[dict(label=k,lower=np.mean([r['lower'] for r in v]),upper=np.mean([r['upper'] for r in v])) for k,v in sorted(g.items())],'label','Separated flux groups');save(fig,'Fig3S_flux_and_costs')
    fig,ax=plt.subplots(1,2,figsize=(11,4));q=[r for r in identity if r['experiment']=='E4' and r['pair']=='original__reverse' and r['scope']=='point' and r['identity_tv'] is not None]
    if q:ax[0].scatter([r['n'] for r in q],[r['identity_tv'] for r in q],s=10,alpha=.6);ax[0].set(xlabel='n',ylabel='TV (equal minimum only)')
    else:empty(ax[0])
    ax[0].set_title('Order-induced optimal-family changes')
    z=[r for r in summaries if r['table']=='identity_budget' and r.get('source')=='static' and r.get('target')=='original' and r['experiment']=='E4'];z=[dict(r,label=str(r['family'])+' '+f"{r['fraction']:.2f}") for r in z];bounds(ax[1],z[:20],'label','Same-budget rank gain (first 20 strata)')
    save(fig,'Fig4_driver_identity')
    fig,ax=plt.subplots(1,3,figsize=(13,3.9))
    for a,f in zip(ax[:2],['head','tail']):
        for m in ('static','original','reverse'):
            z=sorted([r for r in summaries if r['table']=='degree_curve' and r['experiment']=='E5' and r.get('scope')=='point' and r.get('feature')==f and r.get('mode')==m and r.get('mandatory')==False],key=lambda r:r['degree'])
            if z:
                x=[r['degree'] for r in z];l=[r['lower'] for r in z];u=[r['upper'] for r in z];a.plot(x,l,label=m);a.fill_between(x,l,u,alpha=.15)
        if a.lines:a.legend(fontsize=7);a.set(xlabel=f+' occurrence degree',ylabel='optimal membership bounds',ylim=(0,1))
        else:empty(a)
    z=[r for r in summaries if r['table']=='feature_slope' and r.get('feature')=='lag' and r['experiment']=='E5' and r.get('pair')=='static__original' and r.get('scope')=='point'];bounds(ax[2],z,'estimand','Lag slope controlling degree')
    save(fig,'Fig5_temporal_degree_preference')
    fig,ax=plt.subplots(1,2,figsize=(12,4));z=[r for r in summaries if r['table']=='feature_slope' and r['experiment']=='E5' and r.get('pair')=='static__original' and r.get('scope')=='point' and r.get('feature') in ('activation_marginal','rank_marginal')];bounds(ax[0],[dict(r,label=str(r['feature'])+' b='+str(r.get('b'))) for r in z],'label','Marginal screen feature / optimal membership')
    z=[r for r in reversals if r['experiment']=='E5' and r['scope']=='point' and r['pair']=='static__original'];g=defaultdict(list)
    for r in z:g[r['feature']].append(r)
    if g:ax[1].barh(list(g),[sum(r['strict_reversal'] for r in v)/len(v) for v in g.values()]);ax[1].set_xlim(0,1)
    else:empty(ax[1])
    ax[1].set_title('Opposite identified slope signs / analyzable networks');save(fig,'Fig5S_marginals_and_reversal')
    fig,ax=plt.subplots(1,2,figsize=(10,4));z=[r for r in budget if r['experiment']=='E6' and r['source']=='static' and r['target']=='original'];g=defaultdict(list)
    for r in z:g[r.get('dataset','')].append(r)
    bounds(ax[0],[dict(label=k,lower=np.mean([r['lower'] for r in v]),upper=np.mean([r['upper'] for r in v])) for k,v in sorted(g.items())],'label','Empirical equal-budget rank gain')
    if g:ax[1].barh(list(g),[sum(r['strict_rescue'] for r in v)/len(v) for v in g.values()]);ax[1].set_xlim(0,1)
    else:empty(ax[1])
    ax[1].set_title('Strict rescue / planned comparisons');save(fig,'Fig6_empirical_generalization')
