"""Conservative, fixed rule-based factual scoring for temporal team wording.

Exact canonical wording is secondary. Explicit role/quantity/window association
is required for descriptions; unresolved paraphrases stay unscored rather than
receiving inferred credit. No LLM judge or changes after seeing generated text.
"""
import re

QUANTITIES=('offense_x','offense_y','defense_x','defense_y','ball_x','ball_y',
            'offense_spread','defense_spread','ball_offense_distance',
            'ball_defense_distance','team_distance')


def normalized(text):
    return re.sub(r'\s+',' ',text.lower().strip()).rstrip('.').strip()


def scalar_labels(text):
    found=set()
    if re.search(r'\b(?:decreas\w*|closer|nearer|smaller|compact\w*)\b',text):found.add('decreases')
    if re.search(r'\b(?:increas\w*|farther|further|larger)\b|\bmore spread out\b',text):found.add('increases')
    if re.search(r'\bunchanged\b|\bsame\b|\bno (?:net )?change\b|\bstable\b',text):found.add('unchanged')
    return found


def axis_labels(text, axis):
    found=set()
    for word in ('negative','positive'):
        if re.search(r'\b'+word+r'\s+'+axis+r'\b|\b'+axis+r'(?:[- ](?:direction|coordinate|position))?\s+(?:is |moves? |becomes? )?'+word+r'\b',text):found.add(word)
    if re.search(r'\bunchanged(?:\s+\w+){0,3}\s+(?:along |in )?'+axis+r'\b|\b'+axis+r'(?:[- ](?:coordinate|position|direction))?\s+(?:stays? |remains? |is )?(?:approximately )?(?:unchanged|the same)\b',text):found.add('unchanged')
    # Explicit coordinate comparisons, e.g. "x coordinate decreases".
    match=re.search(r'\b'+axis+r'(?:[- ](?:coordinate|position))?\s+(?:is |stays? |remains? )?(?:approximately )?(decreas\w*|increas\w*|unchanged)\b',text)
    if match:
        found.add('negative' if match[1].startswith('decreas') else 'positive' if match[1].startswith('increas') else 'unchanged')
    return found


def parse_segment(segment):
    parsed={}
    for clause in re.split(r'[.;\n]|\bwhile\b|\bbut\b',segment.lower()):
        offense=bool(re.search(r'\boffens\w*\b|\battacking\b',clause))
        defense=bool(re.search(r'\bdefens\w*\b|\bdefending\b',clause))
        ball=bool(re.search(r'\bball\b',clause))
        centre=bool(re.search(r'\bcent(?:er|re)s?\b|\bcentroids?\b',clause))
        distance='distance' in clause or 'separation' in clause
        if distance and centre:
            keys=[]
            if ball and offense:keys.append('ball_offense_distance')
            if ball and defense:keys.append('ball_defense_distance')
            if not ball and ((offense and defense) or re.search(r'\b(?:two|both) team\b',clause)):
                keys.append('team_distance')
            for key in keys:parsed.setdefault(key,set()).update(scalar_labels(clause))
        if not distance:
            for subject,exists in [('offense',offense),('defense',defense),('ball',ball)]:
                if exists:
                    for axis in ('x','y'):
                        labels=axis_labels(clause,axis)
                        if labels:parsed.setdefault(subject+'_'+axis,set()).update(labels)
            if re.search(r'\bspread\b|\bcompact\w*\b',clause):
                for subject,exists in [('offense',offense),('defense',defense)]:
                    if exists:parsed.setdefault(subject+'_spread',set()).update(scalar_labels(clause))
    return {key:next(iter(values)) if len(values)==1 else 'AMBIGUOUS'
            for key,values in parsed.items() if values}


def score(answer, case, hit_cap=False):
    text=normalized(answer);canonical=normalized(case['answer'])
    expected={(c.get('window','Earlier_vs_Later'),c['quantity']):c['target'] for c in case['claims']}
    rich=case['module']=='G3'
    order=True;role=True
    if not rich:
        # Basic questions request one label; reject conflicting categories.
        if case['module']=='G1':
            values=set(re.findall(r'\b(?:negative|positive|unchanged)\b',text))
            if not values:
                values={ {'decreases':'negative','increases':'positive','unchanged':'unchanged'}[v]
                         for v in scalar_labels(text)}
        elif case['family']=='ball_speed':
            values=set(re.findall(r'\b(?:slower|faster|similar)\b',text))
            if re.search(r'\bunchanged\b|\bsame speed\b',text):values.add('similar')
        else:values=scalar_labels(text)
        predicted={next(iter(expected)):next(iter(values)) if len(values)==1 else 'AMBIGUOUS'} if values else {}
    else:
        markers=list(re.finditer(r'\b(earlier|middle|later)(?:\s+window)?\s*:',answer,re.I))
        names=[m[1].title() for m in markers]
        order=names==['Earlier','Middle','Later']
        predicted={}
        if order:
            for i,m in enumerate(markers):
                segment=answer[m.end():markers[i+1].start() if i+1<len(markers) else len(answer)]
                for quantity,value in parse_segment(segment).items():predicted[(m[1].title(),quantity)]=value
        role=all(key in expected for key in predicted)
    correct=sum(predicted.get(key)==value for key,value in expected.items())
    denominator=len(expected)+len(predicted)
    f1=2*correct/denominator if denominator else 0.
    full=order and role and predicted==expected and not hit_cap
    return {'strict_canonical_correct':text==canonical and not hit_cap,
            'claim_f1':f1,'expected_claims':len(expected),'parsed_claims':len(predicted),
            'correct_claims':correct,'all_facts_correct':full,'window_order_complete':order,
            'roles_quantities_consistent':role,'hit_cap':hit_cap,
            'parsed':[{ 'window':w,'quantity':q,'value':v} for (w,q),v in predicted.items()]}
