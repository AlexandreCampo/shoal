"""Carry out a wanted movement. When an obstacle ahead is closer than a limit, turn away from the more crowded side at full rate and slow down. When both sides read the same, keep a side drawn at random until the way is clear. A turn on the spot is never interrupted."""

v = input('level', 1, 'Wanted forward speed as a share of the maximum.')
w = input('level', 0, 'Wanted turn rate as a share of the maximum, positive to the left.')
limit = input('level', 0.6667, 'Front proximity reading above which the robot turns away. A reading L means a gap of (1 - L) times the sensor range.')

speed = output('motor', 'Forward speed after avoidance.')
turn = output('motor', 'Turn rate after avoidance.')

bound = variable(0.6667)
near = variable(0)
side = variable(0)
pref = variable(1)


@state
def act():
    bound = clamp(limit, 0, 0.99)
    near = max(prox[7], prox[0], prox[1])
    side = prox[1] + prox[2] - (prox[7] + prox[6])
    if near <= bound:
        pref = -1 if noise < 0 else 1
    if v > 0 and near > bound:
        turn = -1 if side > 0 else 1 if side < 0 else pref
        speed = v * clamp((1 - near) / (1 - bound), 0, 1)
    else:
        turn = w
        speed = v
