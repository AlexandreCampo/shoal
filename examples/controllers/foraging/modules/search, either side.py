"""Explore without a cue, as a direction for a part that moves. No direction, hence straight ahead, and to the left for a random time at random moments or when something has stayed close for a second. No input is needed."""

tau = parameter(30)
longest_turn = parameter(1.39, "Longest turn: time for a full turn", unit="s", low=0.1, high=5)

dy = output('direction', 'Left component of the direction to follow: 1 while turning, 0 while going straight ahead.')

dur = variable(0)
side = variable(1)


@state
def run():
    dy = 0
    if time_in_state > 1 and max(prox[0], prox[1], prox[2], prox[6], prox[7]) > 0.8:
        return tumble
    if chance(1 / tau):
        return tumble


@state
def tumble():
    if entering:
        dur = longest_turn * abs(noise)
        side = -1 if noise2 < 0 else 1
    dy = side
    if time_in_state >= dur:
        return run
