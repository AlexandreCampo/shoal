"""Steer toward a direction given as a vector. Turn on the spot when it is farther from straight ahead than a limit, otherwise turn in proportion to its bearing and slow down while turning. A zero vector means straight ahead. No memory, no obstacle avoidance."""

gain = parameter(0.331, 'Part of the fastest turn, per radian of bearing.', unit='1/rad')
face = parameter(0.6, 'Bearing in radians above which the robot turns on the spot. Above 3.15 it never does.')

dx = input('direction', 1, "Forward component of the direction to follow, in the robot's frame.")
dy = input('direction', 0, "Left component of the direction to follow, in the robot's frame.")

speed = output('motor', 'Forward speed.')
turn = output('motor', 'Turn rate.')
v = output('level', 'Forward speed as a share of the maximum, for a part that modifies the movement.')
w = output('level', 'Turn rate as a share of the maximum, positive to the left, for a part that modifies the movement.')

angle = variable(0)


@state
def steer():
    angle = 0 if dx == 0 and dy == 0 else atan2(dy, dx)
    if abs(angle) > face:
        w = sign(angle)
        v = 0
    else:
        w = clamp(gain * angle, -1, 1)
        v = 1 - abs(w)
    speed = v
    turn = w
