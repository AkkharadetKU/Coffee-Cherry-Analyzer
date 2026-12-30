"""Phase 5.2: exploratory CIELAB nearest-reference inference, NOT validated maturity."""
from math import isfinite, sqrt
from collections import Counter

SOURCE = 'Martinez et al. (2017), Vitae 24(1), Tables 2-3, DOI:10.17533/udea.vitae.v24n1a06'
STAGES = ('Unripe', 'Semi-ripe', 'Ripe', 'Overripe')
REFERENCES = {
    'caturra': ((48.58,-12.78,36.16),(43.31,13.84,26.65),(34.66,29.84,14.74),(28.16,19.04,6.53)),
    'colombia': ((45.04,-14.16,30.69),(51.64,15.74,33.15),(34.98,27.68,14.51),(28.30,21.19,7.27)),
}
GEISHA_SOURCE = ('Estela Mondragon & Carranza Cabrera (2025), Universidad Nacional de Jaen, '
                 'Table 2, https://hdl.handle.net/20.500.14689/815; overripe extrapolated from '+SOURCE)
GEISHA_OBSERVED = ((28.65,-18.28,22.26),(25.16,9.26,28.02),(15.00,30.63,10.54))
_G = GEISHA_OBSERVED[2]
ABS_OVER = tuple(g+sum(r[3][i]-r[2][i] for r in REFERENCES.values())/2
                 for i,g in enumerate(_G))
REL_OVER = tuple(g*sum(r[3][i]/r[2][i] for r in REFERENCES.values())/2
                 for i,g in enumerate(_G))
MODEL_REFS = {'red':REFERENCES,
              'geisha_absolute':{'geisha':GEISHA_OBSERVED+(ABS_OVER,)},
              'geisha_relative':{'geisha':GEISHA_OBSERVED+(REL_OVER,)}}
MODEL_LABELS = {'red':'Model 1 - Caturra + Colombia',
                'geisha_absolute':'Model 2 - Geisha (absolute change)',
                'geisha_relative':'Model 3 - Geisha (relative change)',
                'yellow':'Yellow - not assessed'}
MODEL_SOURCES = {'red':SOURCE,'geisha_absolute':GEISHA_SOURCE,
                 'geisha_relative':GEISHA_SOURCE,'yellow':'No implemented yellow reference'}
LABELS = tuple(s+'-like' for s in STAGES)+('Uncertain','Not assessed')
# BGR for OpenCV; do not alter actual fruit pixels or masks.
COLORS = {'Unripe-like':(65,185,45),'Semi-ripe-like':(0,160,255),
          'Ripe-like':(45,45,240),'Overripe-like':(205,70,160),
          'Uncertain':(0,225,235),'Not assessed':(165,165,165)}

def classify(row, model='red'):
    result = dict(maturity_stage='Not assessed', maturity_qc='', maturity_model=model,
                  maturity_source=MODEL_SOURCES.get(model,'Unknown model'))
    if model not in MODEL_REFS:
        result['maturity_qc']='yellow model not implemented; no red reference applied' if model=='yellow' else 'unknown maturity model'
        return result
    if row.get('color_quality')!='ok':
        result['maturity_qc']='color unavailable'
        return result
    if row.get('color_status')!='chart_adjusted_provisional':
        result['maturity_qc']='uncalibrated color; classification withheld'
        return result
    try:
        lab=tuple(float(row[k]) for k in ('L','a','b'))
        if not all(isfinite(v) for v in lab):raise ValueError()
    except (KeyError,TypeError,ValueError):
        result['maturity_qc']='invalid CIELAB'
        return result
    chosen=[]; flags=[]
    for name,refs in MODEL_REFS[model].items():
        distances=[sqrt(sum((x-y)**2 for x,y in zip(lab,ref))) for ref in refs]
        order=sorted(range(4),key=lambda i:distances[i])
        first,second=order[:2]
        for s,d in zip(STAGES,distances):
            result[f'dE76_{name}_{s.lower().replace("-","_")}']=d
        result[f'{name}_nearest']=STAGES[first]+'-like'
        result[f'{name}_nearest_dE76']=distances[first]
        margin=distances[second]-distances[first]
        result[f'{name}_margin_dE76']=margin
        if margin<3:flags.append(name+' near tie')
        # Heuristic warning only: not a validated cutoff or a prediction interval.
        if distances[first]>15:flags.append(name+' distant reference')
        chosen.append(result[f'{name}_nearest'])
    result['maturity_stage']=chosen[0] if len(set(chosen))==1 else 'Uncertain'
    if len(set(chosen))!=1:flags.append('reference disagreement')
    if model.startswith('geisha_'):
        result['maturity_reference_type']='estimated' if result['maturity_stage']=='Overripe-like' else 'literature'
        if result['maturity_stage']=='Overripe-like':flags.append('estimated overripe reference')
    if row.get('status')!='ok':flags.append('shape/identity review')
    if max(row.get('below_chart_luma_pct') or 0,row.get('above_chart_luma_pct') or 0)>50:
        flags.append('>50% pixels outside chart luminance range')
    result['maturity_qc']='; '.join(flags) if flags else 'provisional'
    return result

def summarize(rows,model):
    observed=[r for r in rows if r.get('status')!='missing']
    counts=Counter(r.get('maturity_stage','Not assessed') for r in observed)
    n=len(observed)
    return {'model':model,'model_label':MODEL_LABELS.get(model,model),'source':MODEL_SOURCES.get(model,'Unknown model'),
            'reference_values':{name:dict(zip(STAGES,refs)) for name,refs in MODEL_REFS.get(model,{}).items()},
            'overripe_estimated':model.startswith('geisha_'),
            'status':'exploratory_not_validated','n_detected':n,
            'counts':{s:counts[s] for s in LABELS},
            'percent_detected':{s:100*counts[s]/n if n else 0 for s in LABELS},
            'caveat':'Color similarity only; cross-cultivar references and chart calibration provisional. Not physiological maturity or Brix.'}
