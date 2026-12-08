"""Generate uniquely solvable, original ARC-style packing puzzles."""
from itertools import combinations, product
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
SOLVER = ROOT.parent / "arc-packing-solver"
TEMPLATES = (
    ((0,0),(1,0),(2,0),(2,1)),
    ((0,1),(0,2),(1,0),(1,1)),
)
NEUTRAL = 9
CATALOG = {
    "I": ((0,0),(0,1),(0,2),(0,3)),
    "O": ((0,0),(0,1),(1,0),(1,1)),
    "L": TEMPLATES[0],
    "S": TEMPLATES[1],
    "T": ((0,0),(0,1),(0,2),(1,1)),
}


def normalize(points):
    top = min(r for r,c in points)
    left = min(c for r,c in points)
    return tuple(sorted((r-top,c-left) for r,c in points))


def orientations(shape):
    return sorted({normalize([(sr * a, sc * b) for a,b in
                              [(c,r) if swap else (r,c) for r,c in shape]])
                   for swap,sr,sc in product((False,True),(-1,1),(-1,1))})


def render(height, width, colored):
    grid = [[0]*width for _ in range(height)]
    for (r,c),v in colored.items():
        grid[r][c] = v
    return grid


def board_placements(height,width,shapes):
    forms = sorted({form for shape in shapes for form in orientations(shape)})
    return [frozenset((r+y,c+x) for y,x in form)
            for form in forms
            for r in range(height-max(y for y,x in form))
            for c in range(width-max(x for y,x in form))]


def search(canvas, shapes, seed_only=False, expected=None):
    height,width = len(canvas),len(canvas[0])
    active = {(r,c) for r,row in enumerate(canvas) for c,v in enumerate(row) if v}
    seeds = {(r,c):v for r,row in enumerate(canvas) for c,v in enumerate(row)
             if v not in (0, NEUTRAL)}
    by_cell = {p:[] for p in sorted(active)}
    for footprint in board_placements(height,width,shapes):
        markers = footprint & seeds.keys()
        if not footprint <= active or len(markers) != 1:
            continue
        marker, = markers
        if expected is not None and any(expected[r][c] != seeds[marker] for r,c in footprint):
            continue
        for point in sorted(footprint):
            by_cell[point].append(footprint)

    stats = {"nodes":0,"branches":0,"dead_ends":0}
    solutions = []

    def visit(remaining, path):
        stats["nodes"] += 1
        if not remaining:
            colored = {}
            for piece in path:
                seed, = piece & seeds.keys()
                colored.update(dict.fromkeys(piece,seeds[seed]))
            solutions.append(render(height,width,colored))
            return
        choices = sorted(remaining & seeds.keys()) if seed_only else sorted(remaining)
        options = min(([p for p in by_cell[cell] if p <= remaining] for cell in choices),key=len)
        if not options:
            stats["dead_ends"] += 1
        if len(options) > 1:
            stats["branches"] += 1
        for option in options:
            visit(remaining-option,path+[option])
            if len(solutions) == 2:
                return

    visit(active,[])
    stats["ambiguous_seeds"] = sum(len(by_cell[p]) > 1 for p in seeds)
    stats["seeds"] = len(seeds)
    stats["placements"] = sum(len(by_cell[p]) for p in seeds)
    stats["solved_without_search"] = stats["branches"] == 0
    return solutions,stats


def plant(rng,height,width,target,placements):
    # Use a shuffled greedy packing to produce diverse silhouette boundaries.
    rng.shuffle(placements)
    occupied = set()
    tiles = []
    for piece in placements:
        if not (piece & occupied):
            occupied.update(piece)
            tiles.append(piece)
            if len(tiles) == target:
                break
    if len(tiles) < target:
        return None

    paint,masked = {},{}
    palette = [1+(i%4) for i in range(target)]
    rng.shuffle(palette)
    for tile,color in zip(tiles,palette):
        paint.update(dict.fromkeys(tile,color))
        masked.update(dict.fromkeys(tile,NEUTRAL))
        masked[rng.choice(sorted(tile))] = color
    return {"input":render(height,width,masked),"output":render(height,width,paint)}



def generate(height,width,count,seed,trials,minimum_branches):
    rng = random.Random(seed)
    placements = board_placements(height,width,TEMPLATES)
    best = None
    for _ in range(trials):
        case = plant(rng,height,width,count,placements)
        if case is None:
            continue
        solutions,stats = search(case["input"],TEMPLATES)
        if len(solutions) != 1 or solutions[0] != case["output"]:
            continue
        if stats["branches"] < minimum_branches:
            continue
        _, alternate = search(case["input"],TEMPLATES,seed_only=True)
        rank = (stats["branches"], alternate["branches"], stats["ambiguous_seeds"])
        if best is None or rank > best[0]:
            best = (rank,case,stats,alternate)
    if best is None:
        raise RuntimeError(f"No qualifying case for seed {seed}")
    _,case,stats,alternate = best
    return case,{"all_cell_search":stats,"seed_only_search":alternate,"unique_partition":True}


def save(path,value):
    path.write_text(json.dumps(value,separators=(",",":"))+"\n")


def demonstration(height, width, tiles):
    observed, painted = {}, {}
    for points, marker, color in tiles:
        assert marker in points and not (set(points) & observed.keys())
        painted.update(dict.fromkeys(points, color))
        observed.update(dict.fromkeys(points, NEUTRAL))
        observed[marker] = color
    return {"input": render(height, width, observed), "output": render(height, width, painted)}


def demonstrations():
    mixed = demonstration(5, 9, [
        ([(0,0),(0,1),(0,2),(1,0)],(0,0),2),
        ([(1,1),(1,2),(2,2),(2,3)],(1,2),2),
        ([(1,6),(2,6),(3,6),(3,7)],(2,6),4),
    ])
    skew = demonstration(6, 9, [
        ([(0,2),(0,3),(1,1),(1,2)],(1,1),1),
        ([(1,5),(2,5),(2,6),(3,6)],(3,6),3),
        ([(4,3),(4,4),(5,4),(5,5)],(4,4),2),
    ])
    return [mixed, skew]


def main():
    configurations = [
        (10,11,17,1609,175,1),(11,12,21,3057,210,1),(12,13,25,5709,240,1),
    ]
    items = [generate(*config) for config in configurations]
    demos = demonstrations()
    tests = [case for case,_ in items]
    hypotheses = {}
    for size in (1,2):
        for names in combinations(CATALOG,size):
            shapes = [CATALOG[name] for name in names]
            hypotheses["+".join(names)] = [
                bool(search(case["input"],shapes,expected=case["output"])[0]) for case in demos
            ]
    matching = [name for name,fits in hypotheses.items() if all(fits)]
    assert matching == ["L+S"]
    assert all(sum(fits[i] for fits in hypotheses.values()) > 1 for i in range(len(demos)))
    shapes = [CATALOG[name] for name in matching[0].split("+")]
    predictions = []
    for case in tests:
        found, _ = search(case["input"],shapes)
        assert found == [case["output"]]
        predictions.append(found[0])
    save(ROOT/"rule-audit.json",hypotheses)
    save(SOLVER/"task.json",{"train":demos,"test":[{"input":case["input"]} for case in tests]})
    save(ROOT/"answers.json",[case["output"] for case in tests])
    save(ROOT/"reference-predictions.json",predictions)
    save(ROOT/"search-audit.json",[stat for _,stat in items])
    print(json.dumps({"matching_catalog":matching,"tests":[stat for _,stat in items]},indent=2))


if __name__ == "__main__":
    main()
