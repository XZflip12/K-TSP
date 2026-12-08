import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple


Point = Sequence[float]


def euclidean_distance(first: Point, second: Point) -> float:
    """Return the Euclidean distance between two coordinate sequences."""
    return math.hypot(first[0] - second[0], first[1] - second[1])


class _SpatialGrid:
    def __init__(self, points: Sequence[Point]) -> None:
        self.points = points
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        self.cell_size = max(math.sqrt(width * height / max(len(points), 1)), 1.0)
        self.cells: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        self.point_cells = []

        for index, point in enumerate(points):
            cell = (
                math.floor(point[0] / self.cell_size),
                math.floor(point[1] / self.cell_size),
            )
            self.point_cells.append(cell)
            self.cells[cell].append(index)

        self.min_x = min(cell[0] for cell in self.cells)
        self.max_x = max(cell[0] for cell in self.cells)
        self.min_y = min(cell[1] for cell in self.cells)
        self.max_y = max(cell[1] for cell in self.cells)

    def nearest_neighbors(self, count: int) -> List[List[int]]:
        result = []
        size = self.cell_size

        for index, point in enumerate(self.points):
            cell_x, cell_y = self.point_cells[index]
            candidates = []
            radius = 0

            while True:
                for x in range(max(self.min_x, cell_x - radius),
                               min(self.max_x, cell_x + radius) + 1):
                    for y in range(max(self.min_y, cell_y - radius),
                                   min(self.max_y, cell_y + radius) + 1):
                        if radius and max(abs(x - cell_x), abs(y - cell_y)) != radius:
                            continue
                        for other in self.cells.get((x, y), ()):
                            if other == index:
                                continue
                            dx = point[0] - self.points[other][0]
                            dy = point[1] - self.points[other][1]
                            candidates.append((dx * dx + dy * dy, other))

                candidates.sort()
                covered = (
                    cell_x - radius <= self.min_x
                    and cell_x + radius >= self.max_x
                    and cell_y - radius <= self.min_y
                    and cell_y + radius >= self.max_y
                )
                if covered or (
                    len(candidates) >= count
                    and candidates[count - 1][0]
                    <= min(
                        point[0] - (cell_x - radius) * size,
                        (cell_x + radius + 1) * size - point[0],
                        point[1] - (cell_y - radius) * size,
                        (cell_y + radius + 1) * size - point[1],
                    ) ** 2
                ):
                    break
                radius += 1

            result.append([other for _, other in candidates[:count]])

        return result

    def nearest_unvisited(self, origin: int, visited: bytearray) -> int:
        point = self.points[origin]
        cell_x, cell_y = self.point_cells[origin]
        size = self.cell_size
        radius = 0
        best_index = -1
        best_distance = math.inf

        while True:
            for x in range(max(self.min_x, cell_x - radius),
                           min(self.max_x, cell_x + radius) + 1):
                for y in range(max(self.min_y, cell_y - radius),
                               min(self.max_y, cell_y + radius) + 1):
                    if radius and max(abs(x - cell_x), abs(y - cell_y)) != radius:
                        continue
                    for other in self.cells.get((x, y), ()):
                        if visited[other]:
                            continue
                        dx = point[0] - self.points[other][0]
                        dy = point[1] - self.points[other][1]
                        distance = dx * dx + dy * dy
                        if distance < best_distance:
                            best_distance = distance
                            best_index = other

            covered = (
                cell_x - radius <= self.min_x
                and cell_x + radius >= self.max_x
                and cell_y - radius <= self.min_y
                and cell_y + radius >= self.max_y
            )
            boundary_distance = min(
                point[0] - (cell_x - radius) * size,
                (cell_x + radius + 1) * size - point[0],
                point[1] - (cell_y - radius) * size,
                (cell_y + radius + 1) * size - point[1],
            )
            if covered or best_distance <= boundary_distance * boundary_distance:
                return best_index
            radius += 1


def _hilbert_index(x: int, y: int, bits: int = 16) -> int:
    index = 0
    scale = 1 << (bits - 1)
    while scale:
        rx = 1 if x & scale else 0
        ry = 1 if y & scale else 0
        index += scale * scale * ((3 * rx) ^ ry)
        if ry == 0:
            if rx:
                limit = (1 << bits) - 1
                x = limit - x
                y = limit - y
            x, y = y, x
        scale >>= 1
    return index


def _hilbert_tour(
    points: Sequence[Point], start: int, closed: bool
) -> List[int]:
    min_x = min(point[0] for point in points)
    max_x = max(point[0] for point in points)
    min_y = min(point[1] for point in points)
    max_y = max(point[1] for point in points)
    width = max_x - min_x
    height = max_y - min_y
    scale = (1 << 16) - 1

    def key(index: int) -> int:
        x = round((points[index][0] - min_x) / width * scale) if width else 0
        y = round((points[index][1] - min_y) / height * scale) if height else 0
        return _hilbert_index(x, y)

    ordered = sorted(range(len(points)), key=key)
    start_position = ordered.index(start)
    forward = ordered[start_position:] + ordered[:start_position]
    backward = [start] + list(reversed(ordered[:start_position])) + list(
        reversed(ordered[start_position + 1:])
    )
    forward[0] = start
    return min((forward, backward), key=lambda route: _route_length(
        points, route, closed
    ))


def _nearest_neighbor_tour(
    points: Sequence[Point], start: int, grid: _SpatialGrid
) -> List[int]:
    visited = bytearray(len(points))
    visited[start] = 1
    route = [start]

    while len(route) < len(points):
        next_index = grid.nearest_unvisited(route[-1], visited)
        if next_index < 0:
            raise RuntimeError("Could not find an unvisited point")
        route.append(next_index)
        visited[next_index] = 1

    return route


def _two_opt(
    points: Sequence[Point],
    route: List[int],
    neighbors: Sequence[Sequence[int]],
    closed: bool,
) -> List[int]:
    route = route.copy()
    positions = [0] * len(route)
    for position, city in enumerate(route):
        positions[city] = position

    left = 0
    while left < len(route) - 2:
        first = route[left]
        second = route[left + 1]
        removed = euclidean_distance(points[first], points[second])
        improved = False

        for third in neighbors[first]:
            right = positions[third]
            if right <= left + 1:
                continue
            if closed and left == 0 and right == len(route) - 1:
                continue
            if not closed and right == len(route) - 1:
                if euclidean_distance(points[first], points[third]) + 1e-9 >= removed:
                    continue
            else:
                fourth = route[(right + 1) % len(route)]
                added = (
                    euclidean_distance(points[first], points[third])
                    + euclidean_distance(points[second], points[fourth])
                )
                if added + 1e-9 >= removed + euclidean_distance(
                    points[third], points[fourth]
                ):
                    continue

            route[left + 1:right + 1] = reversed(route[left + 1:right + 1])
            for position in range(left + 1, right + 1):
                positions[route[position]] = position
            improved = True
            break

        left = max(0, left - 1) if improved else left + 1

    return route


def _relocate(
    points: Sequence[Point],
    route: List[int],
    neighbors: Sequence[Sequence[int]],
    segment_size: int = 1,
    closed: bool = True,
) -> List[int]:
    if segment_size < 1:
        raise ValueError("segment_size must be positive")
    route = route.copy()
    positions = [0] * len(route)
    for position, city in enumerate(route):
        positions[city] = position

    left = 1
    while left + segment_size <= len(route):
        segment = route[left:left + segment_size]
        first = segment[0]
        last = segment[-1]
        previous = route[left - 1]
        removed = euclidean_distance(points[previous], points[first])
        if closed or left + segment_size < len(route):
            following = route[(left + segment_size) % len(route)]
            removed += euclidean_distance(points[last], points[following])
            removed -= euclidean_distance(points[previous], points[following])

        improved = False
        for after in neighbors[first] + neighbors[last]:
            insertion = positions[after]
            if left - 1 <= insertion < left + segment_size:
                continue
            orientations = (segment, segment[::-1]) if segment_size > 1 else (segment,)
            for moved_segment in orientations:
                first, last = moved_segment[0], moved_segment[-1]
                if not closed and insertion == len(route) - 1:
                    added = euclidean_distance(points[after], points[first])
                else:
                    following = route[(insertion + 1) % len(route)]
                    added = (
                        euclidean_distance(points[after], points[first])
                        + euclidean_distance(points[last], points[following])
                        - euclidean_distance(points[after], points[following])
                    )
                if added + 1e-9 >= removed:
                    continue

                del route[left:left + segment_size]
                if insertion > left:
                    insertion -= segment_size
                route[insertion + 1:insertion + 1] = moved_segment
                low = min(left, insertion + 1)
                high = max(left + segment_size - 1, insertion + segment_size)
                for position in range(low, high + 1):
                    positions[route[position]] = position
                improved = True
                break
            if improved:
                break

        left = max(1, left - 1) if improved else left + 1

    return route


def _route_length(
    points: Sequence[Point], route: Sequence[int], closed: bool = True
) -> float:
    length = sum(
        euclidean_distance(points[first], points[second])
        for first, second in zip(route, route[1:])
    )
    if closed and len(route) > 1:
        length += euclidean_distance(points[route[-1]], points[route[0]])
    return length


def _refine(
    points: Sequence[Point],
    route: List[int],
    neighbors: Sequence[Sequence[int]],
    closed: bool,
) -> List[int]:
    route = _two_opt(points, route, neighbors, closed)
    while True:
        previous_length = _route_length(points, route, closed)
        segment_sizes = (1, 2, 3, 4, 8, 16, 32, 64, 128) if closed else (1, 2)
        for segment_size in segment_sizes:
            route = _relocate(
                points, route, neighbors, segment_size=segment_size, closed=closed
            )
        route = _two_opt(points, route, neighbors, closed)
        if _route_length(points, route, closed) >= previous_length - 1e-9:
            return route


def _iterated_refine(
    points: Sequence[Point],
    route: List[int],
    neighbors: Sequence[Sequence[int]],
    target_length: Optional[float],
    max_perturbations: int,
    closed: bool,
) -> List[int]:
    best = route
    best_length = _route_length(points, best, closed)
    if len(best) < 6 or max_perturbations == 0:
        return best
    if target_length is not None and best_length < target_length:
        return best
    randomizer = random.Random(44)

    for _ in range(max_perturbations):
        cuts = sorted(randomizer.sample(range(1, len(best) - 1), 4))
        first, second, third, fourth = cuts
        candidate = (
            best[:first]
            + best[third:fourth]
            + best[second:third]
            + best[first:second]
            + best[fourth:]
        )
        candidate = _refine(points, candidate, neighbors, closed)
        candidate_length = _route_length(points, candidate, closed)
        if candidate_length < best_length:
            best = candidate
            best_length = candidate_length
        if target_length is not None and best_length < target_length:
            break

    return best


def solve_tsp(
    points: Sequence[Point],
    start: int = 0,
    candidate_count: int = 512,
    target_length: Optional[float] = None,
    max_perturbations: int = 40,
    closed: bool = True,
    initial_route: Optional[Sequence[int]] = None,
) -> List[int]:
    """Build a short Euclidean TSP tour, starting at ``start``."""
    if not points:
        return []
    if not 0 <= start < len(points):
        raise ValueError("start must be a valid point index")
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive")
    if max_perturbations < 0:
        raise ValueError("max_perturbations cannot be negative")
    if any(len(point) < 2 for point in points):
        raise ValueError("each point must contain at least two coordinates")
    if any(
        not math.isfinite(point[0]) or not math.isfinite(point[1])
        for point in points
    ):
        raise ValueError("point coordinates must be finite")
    if initial_route is not None and (
        len(initial_route) != len(points)
        or initial_route[0] != start
        or set(initial_route) != set(range(len(points)))
    ):
        raise ValueError("initial_route must visit every point once and start at start")
    if len(points) == 1:
        return [start]

    grid = _SpatialGrid(points)
    neighbors = grid.nearest_neighbors(min(candidate_count, len(points) - 1))
    initial_routes = (
        [list(initial_route)]
        if initial_route is not None
        else [
            _hilbert_tour(points, start, closed),
            _nearest_neighbor_tour(points, start, grid),
        ]
    )
    improved_routes = [
        _refine(points, route, neighbors, closed) for route in initial_routes
    ]
    best = min(
        improved_routes, key=lambda route: _route_length(points, route, closed)
    )
    return _iterated_refine(
        points, best, neighbors, target_length, max_perturbations, closed
    )