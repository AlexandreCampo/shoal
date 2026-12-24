"""Move in the direction (dx, dy) when there is one, otherwise walk at random: straight runs separated by turns on the spot to a random side. Left and right are equivalent. No obstacle avoidance."""

free_time = parameter(4.2, "Mean duration of a straight run of the random walk, at full speed", unit="s", low=0.4, high=40)
turn_time = parameter(0.33, "Mean duration of a turn of the random walk, at the fastest turn", unit="s", low=0.02, high=1.4)
gain = parameter(0.66, "Part of the fastest turn, per radian of bearing when following a direction", unit="1/rad", low=0.02, high=2)

dx = input("direction", 0, "Forward component of the direction to follow, in the robot's frame.")
dy = input("direction", 0, "Left component of the direction to follow, in the robot's frame.")
v = input("level", 1, "Maximum forward speed, 0 to 1.")
w = input("level", 1, "Maximum turning speed, 0 to 1.")

speed = output("motor", "Forward speed.")
turn = output("motor", "Turn rate, positive to the left.")

side = variable(1, "Side of the turn: 1 left, -1 right")


@state
def walk():
    if dx != 0 or dy != 0:
        return follow
    speed = clamp(v, 0, 1)
    turn = 0
    if chance(speed / free_time):
        return tumble


@state
def tumble():
    if entering:
        side = 1 if rand() < 0.5 else -1
    if dx != 0 or dy != 0:
        return follow
    speed = 0
    turn = side * clamp(w, 0, 1)
    if w <= 0 or chance(abs(turn) / turn_time):
        return walk


@state
def follow():
    if entering:
        side = 1 if rand() < 0.5 else -1
    if dx == 0 and dy == 0:
        return walk
    # Exactly behind, both sides are equally good: use the side drawn at random.
    angle = side * pi if dy == 0 and dx < 0 else atan2(dy, dx)
    limit = clamp(w, 0, 1)
    turn = clamp(gain * angle, -limit, limit)
    speed = clamp(v, 0, 1) * max(0, cos(angle))
