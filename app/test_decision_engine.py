from types import SimpleNamespace
from decision_engine import choose_destination, classify_objects


class Box:
    def __init__(self, c, conf, xy):
        self.cls = [SimpleNamespace(item=lambda: c)]
        self.conf = [SimpleNamespace(item=lambda: conf)]
        self.xyxy = [SimpleNamespace(tolist=lambda: xy)]


class Result:
    def __init__(self, boxes):
        self.boxes = boxes


# Normal routing
assert choose_destination('plastic') == 'Recycling'
assert choose_destination('organic') == 'Trash'
assert choose_destination('battery') == 'Battery Collection'
assert choose_destination('unknown') == 'Manual Review'

# Conflicting material and battery detection -> Manual Review
r = classify_objects(
    Result([Box(0, .95, [10, 10, 100, 100])]),
    Result([Box(0, .88, [20, 20, 90, 90])])
)
assert r[0]['destination'] == 'Manual Review'

# General model battery prediction without battery confirmation
r = classify_objects(
    Result([Box(6, .91, [10, 10, 100, 100])]),
    Result([])
)
assert r[0]['destination'] == 'Manual Review'

# Battery model alone -> Manual Review
r = classify_objects(
    Result([]),
    Result([Box(1, .90, [10, 10, 100, 100])])
)
assert len(r) == 1
assert r[0]['destination'] == 'Manual Review'

# Both models confirm the same battery -> Battery Collection
r = classify_objects(
    Result([Box(6, .95, [10, 10, 100, 100])]),
    Result([Box(1, .92, [10, 10, 100, 100])])
)
assert len(r) == 1
assert r[0]['destination'] == 'Battery Collection'

# Paper cup falsely detected as battery -> Manual Review, never Battery Collection
r = classify_objects(
    Result([Box(1, .85, [10, 10, 100, 100])]),
    Result([
        Box(2, .755, [10, 10, 100, 100]),
        Box(2, .716, [12, 12, 98, 98])
    ])
)
assert len(r) == 1
assert r[0]['destination'] == 'Manual Review'

print('All decision-engine safety tests passed.')
