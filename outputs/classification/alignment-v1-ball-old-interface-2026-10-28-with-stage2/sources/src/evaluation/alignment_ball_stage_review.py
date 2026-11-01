"""Apply the saved continuation review heuristics, without fitting or inference."""

def review_player_ball(baseline, final):
    details={};passed=True
    for method in ('generation','choice'):
        before,after=baseline[method],final[method]
        changes={f:100*(after['matched']['by_family'][f]['accuracy']-before['matched']['by_family'][f]['accuracy'])
            for f in ('x_direction','y_direction','separation','ball_movement')}
        initial=before['matched']['by_family']['player_ball']['accuracy']
        new=after['matched']['by_family']['player_ball']['accuracy']
        zero=after['zero']['by_family']['player_ball']['accuracy']
        contrasting=after['contrasting']['by_family']['player_ball']['accuracy']
        checks={'old_retention_pass':all(delta>=-5-1e-8 for delta in changes.values()),
            'gain_pass':new>=initial+.1-1e-8 if initial<.9 else new>=initial-.05,
            'input_controls_pass':new>=max(zero,contrasting)+.1-1e-8}
        details[method]={'old_family_changes_pp':changes,'initial':initial,'final':new,
            'gain_pp':100*(new-initial),'zero':zero,'contrasting':contrasting,**checks}
        passed &= all(checks.values())
    return {'heuristics_pass':bool(passed),'details':details,
        'limits':'Declared development retention/input-use heuristics; one seed and reused Validation, not significance.'}
