"""Turn toward the lamp and go there. Slow down near others. No memory."""

gain = parameter(0.66, "How strongly the robot turns toward the lamp: part of the fastest turn, per radian", unit="1/rad", low=0.1, high=2)
near = parameter(0.7, "Proximity reading above which the robot turns away", low=0.1, high=1)
bright = parameter(0.9, "Light above which the robot stops", low=0.3, high=1)


@state
def go():
    front = max(prox[7], prox[0], prox[1])
    if front > near:
        turn = -1 if prox[1] + prox[2] > prox[7] + prox[6] else 1
    else:
        turn = clamp(gain * light_dir, -1, 1)
    speed = 1 - front if light < bright else 0
