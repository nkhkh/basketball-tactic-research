"""Conservative answer-meaning scoring; supplemental, never prompt selection."""
import re


def meaning(answer,family,options):
    value=answer.lower().strip().rstrip('.').strip()
    value=re.sub(r'^(?:the answer is|answer is|answer:)\s*','',value)
    synonyms=({'negative':'negative','decrease':'negative','decreased':'negative','positive':'positive','increase':'positive','increased':'positive','unchanged':'unchanged','no change':'unchanged'} if family=='ball_direction' else
              {'closer':'closer','nearer':'closer','decrease':'closer','decreased':'closer','farther':'farther','further':'farther','increase':'farther','increased':'farther','unchanged':'unchanged','no change':'unchanged'} if family=='distance_change' else {})
    if synonyms:
        return synonyms.get(value)
    if family=='relative_proximity':
        if value in ('tie','equal distance','same distance'): return 'tie'
        match=re.fullmatch(r'([ad][1-5])(?: is (?:closer|nearer)(?: to (?:the )?ball)?)?',value)
        candidate=match.group(1).upper() if match else None
        return candidate if candidate in options else None
    names=re.findall(r'\b[ad][1-5]\b',value)
    remainder=re.sub(r'\b[ad][1-5]\b',' ',value)
    remainder=re.sub(r'[^a-z ]',' ',remainder)
    allowed={'start','end','then','at','the','and','player','nearer','closer','is','to','ball','both'}
    if len(names)==2 and set(remainder.split())<=allowed:
        candidate=' '.join(names).upper()
        return candidate if candidate in options else None
    return None


def correct(row,case):
    value=row['generated'].strip().rstrip('.').strip()
    # A letter plus explanation must agree with both the requested code and meaning.
    match=re.fullmatch(r'([A-Da-d])(?:\s*[:),.-]\s*(.+))?',value)
    expected=row['expected_output']
    if len(expected)==1 and expected in 'ABCD' and match:
        if match.group(1).upper()!=expected: return False
        return match.group(2) is None or meaning(match.group(2),case['family'],case['options'])==case['target']
    return meaning(value,case['family'],case['options'])==case['target']
