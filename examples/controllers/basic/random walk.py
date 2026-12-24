"""Walk straight, turn to a random side at random moments, and turn away from what is close."""

tau = parameter(10, "Mean time between turns", unit="s", low=1, high=60)
longest_turn = parameter(0.7, "Longest turn", unit="s", low=0.1, high=1.4)
near = parameter(0.6, "Proximity reading above which the robot turns away", low=0.1, high=1)

side = variable(1, "Side of the turn: 1 left, -1 right")
duration = variable(0, "How long the turn lasts")


@state
def walk():
    speed = 1
    turn = 0
    if max(prox[7], prox[0], prox[1]) > near:
        return avoid
    if chance(1 / tau):
        return tumble


@state
def tumble():
    if entering:
        side = 1 if noise > 0 else -1
        duration = longest_turn * abs(noise2)
    speed = 0
    turn = side
    if time_in_state >= duration:
        return walk


@state
def avoid():
    if entering:
        side = -1 if prox[1] + prox[2] > prox[7] + prox[6] else 1
    speed = 0
    turn = side
    if max(prox[7], prox[0], prox[1]) < near:
        return walk
