"""Forage with two feedbacks. Loaded: toward the lamp, leaving marks up to the nest. After a delivery, walk round the edge of the nest and accept a trail with a rate that rises non-linearly with its marks. On the way out, after a contact in front, turn back to the lamp with a small chance per second and choose again."""

dose = parameter(0.05, 'Marks left in each step while going home with food.')
m = parameter(2, 'Steepness of the response to marks. 1 is a saturating linear response.')
half = parameter(0.5, 'Marks at which the acceptance rate is half its maximum.')
rate = parameter(4, 'Largest acceptance rate per second.')
base = parameter(0.5, 'Acceptance rate per second of any trail, however weak.')
back_rate = parameter(0, 'Chance per second to turn back while something touches the front on the way out.')
band = parameter(0.4, 'Largest angle to the lamp allowed on the way home.')
fade = parameter(0, 'Time over which the marks weaken on the way home, in seconds. 0: they do not.')
along = parameter(0, '1: loaded robots follow marks that lead toward the lamp, so that paths join into one trail.')
ahead = parameter(1)
near = parameter(0.9)
look_time = parameter(1.39, "Time spent turning on the spot to find the trail: a full turn", unit="s", low=0.1, high=5)

dx = output('direction', 'Forward component of the direction.')
dy = output('direction', 'Left component of the direction.')
mark = output('level', 'Marks to leave in this step.')
level = output('level', 'Marks at the last acceptance, for measurement only.')
turned = output('level', 'Number of times the robot turned back, for measurement only.')
read = output('level', 'Marks at the last acceptance before the robot left the nest, for measurement only.')
left_nest = output('level', 'Number of departures from the nest along a trail, for measurement only.')

way = variable(1)
met = variable(0)
lean = variable(1.5)
side = variable(1)


def aim(to_x, to_y, on):
    """Direction to follow and whether to leave marks."""
    dx = to_x
    dy = to_y
    mark = on * dose * (exp(-time_in_state / fade) if fade > 0 else 1)


@state
def search():
    aim(0, 0, 0)
    if carrying > 0:
        return home
    if pheromone > 0:
        return follow


@state
def follow():
    aim(cos(pheromone_dir) if pheromone > 0 else 0, sin(pheromone_dir) if pheromone > 0 else 0, 0)
    if carrying > 0:
        return home
    if max(prox[7], prox[0], prox[1]) > near and chance(back_rate):
        return back
    if pheromone <= 0 or abs(wrap(light_dir)) < ahead:
        return look


@state
def look():
    if entering:
        side = -1 if noise < 0 else 1
    aim(0, side, 0)
    if carrying > 0:
        return home
    if pheromone > 0 and abs(wrap(light_dir)) > pi / 2:
        return follow
    if time_in_state >= look_time:
        return search


@state
def home():
    if along > 0.5 and pheromone > 0 and abs(wrap(light_dir - pheromone_dir)) < 0.6:
        aim(cos(pheromone_dir), sin(pheromone_dir), 1)
    else:
        aim(cos(light_dir) if abs(wrap(light_dir)) > band else 0, sin(light_dir) if abs(wrap(light_dir)) > band else 0, 1)
    if carrying < 1:
        return choose


@state
def back():
    if entering:
        turned = turned + 1
    aim(cos(light_dir), sin(light_dir), 0)
    if carrying > 0:
        return home
    if ground > 0:
        return choose


@state
def choose():
    if entering:
        way = -1 if noise < 0 else 1
        met = 0
    lean = 1.8 if ground > 0 else 1.4
    aim(cos(light_dir - way * lean), sin(light_dir - way * lean), 0)
    met = max(met, pheromone)
    if carrying > 0:
        return home
    if pheromone > 0 and chance(base + rate * pheromone ** m / (half ** m + pheromone ** m)):
        return leave
    if time_in_state >= 90:
        return search


@state
def leave():
    if entering:
        level = pheromone
        read = pheromone
        left_nest = left_nest + 1
    aim(-cos(light_dir), -sin(light_dir), 0)
    if carrying > 0:
        return home
    if abs(wrap(light_dir)) > 2.2 and pheromone > 0:
        return follow
    if time_in_state > 3:
        return choose
