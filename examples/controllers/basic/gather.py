"""Walk at random. Stop near others, for longer when they are many. A group grows because it keeps its robots."""

tau = parameter(8, "Mean time between turns", unit="s", low=1, high=60)
join = parameter(0.4, "Chance per second to stop, for each neighbour close by", unit="1/s", low=0, high=3)
leave = parameter(0.3, "Chance per second to leave when alone", unit="1/s", low=0, high=3)
reach = parameter(0.4, "Distance at which a neighbour counts, as a share of the range at which robots see each other", low=0.15, high=1)

side = variable(1, "Side of the turn: 1 left, -1 right")


def close():
    return count(nb for nb in neighbours if nb.dist < reach)


@state
def walk():
    speed = 1
    turn = 0
    if prox[0] > 0.7 or prox[1] > 0.7 or prox[7] > 0.7:
        turn = -1 if prox[1] + prox[2] > prox[7] + prox[6] else 1
        speed = 0
    if chance(join * close()):
        return stay
    if chance(1 / tau):
        return tumble


@state
def tumble():
    if entering:
        side = 1 if noise > 0 else -1
    speed = 0
    turn = side
    if chance(2):
        return walk


@state
def stay():
    speed = 0
    turn = 0
    if chance(leave * exp(-2 * close())):
        return walk
