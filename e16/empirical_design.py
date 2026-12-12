"""Predeclared P3 empirical sampling and replayed publication summaries."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
import random

from .data import BUILD_ORIENTATIONS, build, rebin_equal_time
from .model import seed_for
from .story_networks import integrated_terms


class InteractionSampler:
    """Randomly grow complete observed interactions to a fixed node count."""

    def __init__(self, events, max_size):
        self.groups = sorted({tuple(sorted(e['nodes'])) for e in events if 2 <= len(e['nodes']) <= max_size})
        self.index = defaultdict(list)
        self.members = [frozenset(g) for g in self.groups]
        for i, group in enumerate(self.groups):
            for v in group:
                self.index[v].append(i)
        self.eligible = {}

    def draw(self, size, seed, attempts, used):
        rng = random.Random(seed)
        if size not in self.eligible:
            self.eligible[size] = [i for i, g in enumerate(self.groups) if len(g) <= size]
        seeds = self.eligible[size]
        if not seeds:
            return None
        for _ in range(attempts):
            nodes = set(self.members[rng.choice(seeds)])
            adjacent = {i for v in nodes for i in self.index[v]}
            while len(nodes) < size:
                options = []
                for i in adjacent:
                    added = len(self.members[i] - nodes)
                    if 0 < added <= size - len(nodes):
                        options.append(i)
                if not options:
                    break
                added = self.members[rng.choice(sorted(options))] - nodes
                nodes.update(added)
                adjacent.update(i for v in added for i in self.index[v])
            selected = tuple(sorted(nodes))
            if len(selected) == size and selected not in used:
                return selected
        return None


def validate_p3(emp, names, windows):
    spec = emp['p3_sampling']
    if set(spec['orientation_profiles']) != set(names):
        raise ValueError('P3 orientation profiles must cover each empirical source exactly once')
    for profile in spec['orientation_profiles'].values():
        laws = [profile['primary'], *profile['sensitivity']]
        if len(laws) != len(set(laws)) or not set(laws) <= BUILD_ORIENTATIONS:
            raise ValueError('P3 expects unique, declared orientation laws')
    for key in ('interaction_draws', 'growth_attempts', 'min_nonempty_windows','large_subset_budget'):
        if type(spec[key]) is not int or spec[key]<1:
            raise ValueError('positive integer P3 sampling control required: '+key)
    sizes = spec['sizes']
    if (not sizes or sizes != sorted(set(sizes)) or any(type(n) is not int or n<2 for n in sizes)
            or type(spec['role_size_max']) is not int or spec['role_size_max'] not in sizes
            or not 0<Q(spec['min_active_fraction'])<=1
            or not 2<=spec['min_nonempty_windows']<=windows
            or type(spec['resolution_sensitivity']) is not int or spec['resolution_sensitivity']<=windows):
        raise ValueError('invalid P3 core or temporal design')


def interaction_profile(case):
    active = {v for snap in case['snapshots'] for e in snap for v in e['tail']+e['head']}
    counts = [len(snap) for snap in case['snapshots']]
    return dict(retained_interactions=sum(counts), interaction_nodes=len(active),
                isolated_nodes=case['n']-len(active), window_event_counts=counts,
                nonempty_windows=sum(count>0 for count in counts))


def eligible(profile, n, spec):
    return (profile['nonempty_windows']>=spec['min_nonempty_windows'] and
            profile['interaction_nodes']>=n*Q(spec['min_active_fraction']))


def calibrated_models(events,nodes,raw,name,spec,seed,windows,duration,exposure,audit):
    """Generate matched orientation and resolution models on each frozen core."""
    if exposure!='integrated_occurrence_one':
        raise ValueError('P3 requires integrated_occurrence_one')
    ordered=sorted(events,key=lambda e:(Q(e['timestamp']),e['id']))
    sampler=InteractionSampler(events,max(spec['sizes']))
    activity=Counter(v for e in events if len(e['nodes'])>=2 for v in e['nodes'])
    active_order=sorted(activity,key=lambda v:(-activity[v],v))
    profile=spec['orientation_profiles'][name]
    laws=[profile['primary'],*profile['sensitivity']]
    for n in spec['sizes']:
        active=tuple(sorted(active_order[:n])) if len(active_order)>=n else None
        uniform=tuple(sorted(random.Random(seed_for(seed,name,n,'uniform_audit')).sample(nodes,n))) if len(nodes)>=n else None
        used={active}
        samples=[('uniform_audit',0,uniform),('active',0,active)]
        for rep in range(spec['interaction_draws']):
            sample=sampler.draw(n,seed_for(seed,name,n,rep,'interaction_core'),spec['growth_attempts'],used)
            used.add(sample)
            samples.append(('interaction',rep,sample))
        for kind,rep,sample in samples:
            core=f'emp_{name}_{kind}_{n}_{rep}'
            record=dict(core=core,dataset=name,n=n,core_kind=kind,sample_repeat=rep,
                        nodes=list(sample) if sample else [],raw_events=len(events),raw_nodes=len(nodes),
                        analysis_scheduled=False)
            audit.append(record)
            if sample is None:
                record['status']='requested_core_unavailable'
                continue

            def model(law):
                return build(events,nodes,raw,name,windows,'equal_time',
                             seed_for(seed,name,law,'orientation'),law,duration,exposure,
                             'retain_observations',selected_nodes=sample,ordered_events=ordered,
                             normalize_occurrence_parameters=True)
            primary=model(laws[0])
            metrics=interaction_profile(primary)
            record.update(metrics)
            if kind=='uniform_audit':
                record['status']='uniform_node_audit'
                continue
            if not eligible(metrics,n,spec):
                record['status']='insufficient_interaction_coverage'
                continue
            record.update(status='analysis_scheduled',analysis_scheduled=True)
            selected_laws=laws if spec.get('sensitivity_policy')!='v28_focused' or (n<=spec['role_size_max'] and (kind=='active' or (kind=='interaction' and n==10 and rep==0))) else laws[:1]
            record['orientation_laws_scheduled']=selected_laws
            for j,law in enumerate(selected_laws):
                case=primary if j==0 else model(law)
                case['metadata'].update(p3_core_id=core,subnetwork_scope=kind,requested_core_size=n,
                                        sample_repeat=rep,orientation_repeat=0,
                                        orientation_stratum='primary' if j==0 else 'sensitivity',
                                        resolution_stratum='primary',time_windows=windows)
                refined=None
                if j==0 and kind=='active' and n<=spec['role_size_max']:
                    refined=rebin_equal_time(case,spec['resolution_sensitivity'])
                    if integrated_terms(refined)!=integrated_terms(case):
                        raise AssertionError('P3 resolution comparison changed integrated terms')
                    refined['metadata'].update(resolution_stratum='sensitivity',time_windows=spec['resolution_sensitivity'])
                    record['resolution_sensitivity_scheduled']=eligible(interaction_profile(refined),n,spec)
                yield core+'_'+law,case
                if refined is not None and record['resolution_sensitivity_scheduled']:
                    yield core+'_'+law+'_L'+str(spec['resolution_sensitivity']),refined


def stratified_transfer(rows):
    strata=defaultdict(list)
    keys=('dataset','cohort','n','orientation_stratum','orientation','time_windows','kind','direction')
    for row in rows:
        strata[tuple(row.get(k) for k in keys)].append(row)
    output=[]
    for key,rr in sorted(strata.items(),key=lambda item:str(item[0])):
        optimal=[r for r in rr if r.get('source_minimum_certified') is True]
        f=sum(r['terminal_full']=='no' for r in optimal)
        p=sum(r['terminal_full']=='yes' for r in optimal)
        u=len(optimal)-f-p
        output.append(dict(zip(keys,key),planned_pairs=len(rr),source_optima_proved=len(optimal),
                           proved_failures=f,proved_successes=p,unresolved_targets=u,
                           failure_fraction_lower=str(Q(f,len(optimal))) if optimal else None,
                           failure_fraction_upper=str(Q(f+u,len(optimal))) if optimal else None))
    return output
