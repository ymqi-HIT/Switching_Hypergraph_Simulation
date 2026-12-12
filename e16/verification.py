"""Independent replay of dimension AND driver-optimality claims."""
from __future__ import annotations
import itertools
from pathlib import Path
from .model import Budget,with_drivers,dynamic_hash,read_json,resolve_path,logical_path,require_piecewise_constant
from .algebra import screen,activation,common_invariants,driver_lower
from .certificates import verify

def evaluation_policy(task):
    cfg=task['certificate']
    return ('ambient_only' if task['kind']=='algebraic' else
            'activation_only' if cfg.get('screen_mode')=='activation_only' else 'graph_screen')


def check_evaluation_policy(record, config=None, expected=None):
    scope=(record.get('necessary') or {}).get('scope')
    inferred={'ambient_dimension_only':'ambient_only', 'activation_only_necessary_bound':'activation_only',
              'fixed_realization_all_admissible_controls':'graph_screen'}.get(scope)
    proof=record.get('upper_proof_kind',inferred or 'graph_screen')
    if proof not in ('ambient_only','activation_only','graph_screen') or (inferred is not None and proof!=inferred):
        raise ValueError('inconsistent upper proof provenance')
    if expected is not None and (proof!=expected or (scope is not None and inferred!=expected)):
        raise ValueError('upper proof does not match frozen method')
    if config is not None:
        modules=set(config['modules'])
        for c in record.get('certificates',[]):
            k=c['kind']
            module={'actuated_flux_span':'zero','switching_linear_space':'zero','static_linear_zero':'zero','static_quadratic_span':'zero','zero_reference':'zero','suffix_clamping':'clamp',
                    'exact_dag_endpoint':'dag','validated_full_nonlinear_endpoint':'nonlinear',
                    'fixed_linear_lift_jet':'fixed_linear_lift_jet','scaled_projected_taylor':'scaled_projected_taylor','fixed_amplitude_jet':'fixed_amplitude_jet','modular_dag_endpoint':'modular_dag','strong_lie_rest':'strong_lie','validated_taylor_endpoint':'validated_taylor'}.get(k)
            if k=='within_window_kalman': module='clamp' if c.get('R') else 'zero'
            if module and module not in modules:raise ValueError('disabled certificate module: '+module)
            if c.get('R') and (len(c['R'])>config.get('clamp_max_size',4) or (c.get('clamp_values') is not None and not config.get('clamp_nonuniform',False))):raise ValueError('unplanned clamping configuration')
            if k=='static_linear_zero' and not config.get('exact_static_linear',False):raise ValueError('disabled static linear shortcut')
            if k=='static_quadratic_span' and not config.get('exact_static_quadratic',False):raise ValueError('disabled static quadratic shortcut')
            if k=='one_undriven_positive_flux' and not config.get('positive_flux_incumbent',False):raise ValueError('disabled positive flux certificate')
            if k not in ('direct_coordinate_inputs','one_undriven_positive_flux') and module is None:raise ValueError('unplanned certificate kind: '+k)
        if record.get('invariants') and record['invariants']['degree_searched']>config.get('invariant_degree',0):raise ValueError('unplanned invariant proof')
    return proof


def verify_evaluation(case,record,budget=None,*,config=None,expected_proof=None):
    require_piecewise_constant(case, "verification.verify_evaluation")
    budget=budget or Budget();n=case["n"]
    if record.get("case_sha256")!=dynamic_hash(case):raise ValueError("evaluation fingerprint mismatch")
    if record.get("n")!=n or record.get("drivers")!=case["drivers"]:
        raise ValueError("evaluation identity mismatch")
    if any(type(record.get(k)) is not int or not 0<=record[k]<=n for k in ("rho_lower","rho_upper")):
        raise ValueError("invalid dimension interval")
    proof_kind=check_evaluation_policy(record,config,expected_proof)
    upper=n;lower=len(case["drivers"])
    for cert in record.get("certificates",[]):
        budget.tick();verify(case,cert,budget);lower=max(lower,cert["rank_lower"])
        if cert["kind"] in ("exact_dag_endpoint","static_linear_zero","static_quadratic_span", "switching_linear_space", "actuated_flux_span", "ordered_invariant_motifs", "static_quadratic_motifs") and cert["dimension_exact"] is True:upper=min(upper,cert["rank_lower"])
    if record.get("invariants"):
        inv=common_invariants(case,case["drivers"],record["invariants"]["degree_searched"],budget)
        upper=min(upper,inv["rho_upper"])
    if upper>record["rho_upper"]:
        if proof_kind=="graph_screen":
            upper=min(upper,screen(case,budget=budget)["rho_upper"])
        elif proof_kind=="activation_only":
            upper=min(upper,len(activation(case,case["drivers"],budget)[-1]))
        elif proof_kind=="ambient_only":
            pass
        else:
            raise ValueError(f"unsupported upper_proof_kind: {proof_kind}")
    if record["rho_lower"]>lower or record["rho_upper"]<upper:
        raise ValueError("dimension bound lacks a replayed proof")
    if record["rho_lower"]>record["rho_upper"]:raise ValueError("contradictory saved bounds")
    expected="certified_accessible" if record["rho_lower"]==n else (
             "certified_inaccessible" if record["rho_upper"]<n else "undetermined")
    if record.get("status")!=expected:raise ValueError("incorrect dimension status label")
    return {"verified":True,"replayed_lower":lower,"replayed_upper":upper}

def verify_search(case,record,budget=None,*,expected_required=(),expected_allowed=None,config=None):
    require_piecewise_constant(case, "verification.verify_search")
    budget=budget or Budget();n=case["n"]
    from .algebra import mandatory
    required=set(record.get("required",[]))
    if not required<=set(range(n)):raise ValueError("invalid required actuators")
    must=mandatory(case)|required
    initial=len(must)
    if record["m_lower"]>initial or record.get("status")=="certified_infeasible_available_actuators":
        from .algebra import driver_topology_lower
        initial=max(driver_topology_lower(case,budget)['m_lower'],initial)
        if record['m_lower']>initial or record.get('status')=='certified_infeasible_available_actuators':
            initial=max(driver_lower(case,budget)['m_lower'],initial)
    allowed=set(record.get("allowed",range(n)))
    if not allowed<=set(range(n)):raise ValueError("invalid allowed actuators")
    expected_allowed=set(range(n)) if expected_allowed is None else set(expected_allowed)
    if required!=set(expected_required) or allowed!=expected_allowed:
        raise ValueError("search constraints differ from frozen problem")
    if record.get("n",n)!=n:raise ValueError("search dimension mismatch")
    lower=record["m_lower"];upper=record["m_upper"]
    if type(lower) is not int or not 0 <= lower <= n or (
            upper is not None and (type(upper) is not int or not lower <= upper <= n)):
        raise ValueError("invalid driver bracket")
    for key in ("exact","exact_optimum"):
        if key in record and record[key] is not (upper is not None and lower==upper):raise ValueError("incorrect exact-optimum label")
    if "trivial_upper" in record and record["trivial_upper"] is not (upper==n):raise ValueError("incorrect trivial-upper label")
    if config is not None:
        if record.get('search_exclusion')!=('certified_upper' if config.get('combined_exclusions',False) else 'graph_upper'):
            raise ValueError('search exclusion differs from frozen method')
        for key,default in (('greedy_scan','full'),('stage2_tie_break','index')):
            if record.get(key,default)!=config.get(key,default):raise ValueError('search strategy differs from frozen method: '+key)
    if "activation_bound" in record:
        if config is not None and not config.get("activation_seed_seconds", 0):
            raise ValueError("disabled ordered activation lower bound")
        from .activation_minimum import replay_activation_bounds
        activation_lower = replay_activation_bounds(case, record["activation_bound"], budget)
        if lower < activation_lower:
            raise ValueError("search omits its certified activation lower bound")
        initial = max(initial, activation_lower)
    candidates=record.get("candidate_records",record.get("records",[]))
    lookup={tuple(r["drivers"]):r for r in candidates}
    if config is not None:
        for entry in candidates:
            ev=entry.get('evaluation') or (read_json(entry['evidence_path']) if entry.get('evidence_path') else None)
            if ev is not None:check_evaluation_policy(ev,config,'graph_screen')
    D=record.get("drivers",record.get("best_drivers"))
    if "D_suff" in record and record["D_suff"]!=D:
        raise ValueError("D_suff differs from the certified incumbent")
    if upper is not None:
        if D is None or len(set(D))!=len(D) or len(D)!=upper or not must<=set(D)<=allowed:raise ValueError("invalid feasible driver set")
        c=with_drivers(case,D)
        if set(D)!=set(range(n)):
            best=record.get("best_certificate")
            if best is None or "rho_lower" not in best:
                evidence=lookup.get(tuple(sorted(D)),{}).get("evidence_path")
                if not evidence:raise ValueError("nontrivial driver upper has no evidence")
                best=read_json(evidence)
            verify_evaluation(c,best,budget,config=config,expected_proof="graph_screen" if config is not None else None)
            if best["rho_lower"]!=n:raise ValueError("driver upper is not certified full dimension")
    infeasible=record.get("status")=="certified_infeasible_available_actuators"
    if infeasible and upper is not None:raise ValueError("infeasible with feasible upper")
    if infeasible and record.get("obstruction")=="mandatory_or_required_actuator_unavailable":
        if must<=allowed:raise ValueError("unproved unavailable mandatory actuator")
        return {"verified":True,"obstruction":"mandatory_or_required_actuator_unavailable"}
    if infeasible and record.get("obstruction")=="driver_lower_exceeds_available":
        if initial<=len(allowed):raise ValueError("unproved driver lower obstruction")
        return {"verified":True,"obstruction":"driver_lower_exceeds_available"}
    if infeasible and record.get("obstruction")=="maximal_allowed_upper":
        ev=record["maximal_allowed_evaluation"]
        verify_evaluation(with_drivers(case,allowed),ev,budget)
        if ev["rho_upper"]>=n:raise ValueError("maximal allowed set not ruled out")
        return {"verified":True,"obstruction":"maximal_allowed_upper"}
    if not must<=allowed and not infeasible:
        raise ValueError("inconsistent availability status")
    last=len(allowed)+1 if infeasible else lower
    for size in range(initial,last) if must<=allowed else ():
        for rest in itertools.combinations(sorted(allowed-must),size-len(must)):
            budget.tick();D=must|set(rest);c=with_drivers(case,D)
            s=screen(c,budget=budget)
            if s["rho_upper"]<n:continue
            if record.get("search_exclusion")=="graph_upper":
                raise ValueError("smaller candidate passes the required graph upper bound")
            entry=lookup.get(tuple(sorted(D)),{})
            evidence=entry.get("evidence_path")
            ev=entry.get("evaluation") or (read_json(evidence) if evidence else None)
            if ev is None:raise ValueError("smaller unresolved candidate prevents claimed driver lower")
            verify_evaluation(c,ev,budget,config=config,expected_proof="graph_screen" if config is not None else None)
            if ev["rho_upper"]>=n:raise ValueError("smaller candidate has not been ruled out")
    if "total_candidates" in record:
        from .oracles import exact_dimension
        if int(record["total_candidates"])!=2**n or len(candidates)!=record["visited"]:
            raise ValueError("inconsistent subset denominators")
        known=exact_hits=exact_dimensions=0
        seen=set()
        for candidate in candidates:
            budget.tick()
            key=tuple(candidate["drivers"])
            if key in seen or key!=tuple(sorted(set(key))) or not set(key)<=set(range(n)):
                raise ValueError("invalid or duplicate driver set")
            seen.add(key)
            ev=read_json(candidate["evidence_path"])
            dcase=with_drivers(case,key)
            if ev["case_sha256"]!=dynamic_hash(dcase) or any(ev[k]!=candidate[k] for k in ("rho_lower","rho_upper","status")):
                raise ValueError("candidate and certificate evidence differ")
            verify_evaluation(dcase,ev,budget)
            truth=exact_dimension(case,key,budget)
            if truth!=candidate.get("oracle_dimension") or (truth is not None and not ev["rho_lower"]<=truth<=ev["rho_upper"]):
                raise ValueError("candidate and independent reference disagree")
            known+=int(truth is not None)
            exact_hits+=int(truth is not None and ev["rho_lower"]==truth==ev["rho_upper"])
            exact_dimensions+=int(ev["rho_lower"]==ev["rho_upper"])
        import math
        sizes = [len(r["drivers"]) for r in candidates if r.get("oracle_dimension")==n]
        smallest = min(sizes, default=None)
        truth_minimum = None
        if smallest is not None:
            smaller_negative = sum(len(r["drivers"]) < smallest and
                r.get("oracle_dimension") is not None and r["oracle_dimension"] < n
                for r in candidates)
            if smaller_negative == sum(math.comb(n,k) for k in range(smallest)):
                truth_minimum = smallest
        if "smallest_known_full_size" in record and record["smallest_known_full_size"]!=smallest:
            raise ValueError("incorrect smallest independently known full set")
        if record.get("truth_accessible_minimum") != truth_minimum:
            raise ValueError("independent minimum lacks complete exclusions below it")
        if (known,exact_hits,exact_dimensions)!=(record.get("independent_truth_count",0),record.get("exact_hits",0),record["exact_dimension_count"]):
            raise ValueError("incorrect exhaustive validation counts")
    if record.get("complete") and "total_candidates" in record:
        keys={tuple(r["drivers"]) for r in candidates}
        if any(tuple(sorted(set(d)))!=d or not set(d)<=set(range(n)) for d in keys):
            raise ValueError("invalid candidate in exhaustive enumeration")
        if len(keys)!=len(candidates) or len(keys)!=2**n or record["visited"]!=2**n:
            raise ValueError("exhaustive completion claim is incomplete")
    return {"verified":True,"m_lower":lower,"m_upper":upper,"smaller_sizes_replayed":list(range(initial,lower))}
