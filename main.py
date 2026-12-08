import csv
import json
from pathlib import Path
from typing import List, Tuple

from module import euclidean_distance, solve_tsp


def read_points(path: Path) -> Tuple[List[Tuple[int, int]], List[str], int]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        first_line = source.readline()
        delimiter = ";" if ";" in first_line else ","
        source.seek(0)
        rows = csv.DictReader(source, delimiter=delimiter)
        points = []
        labels = []
        start = None

        for index, row in enumerate(rows):
            points.append((int(row["latitude_dd"]), int(row["longitude_dd"])))
            labels.append(row["settlement"])
            if int(row["id"]) == 3753:
                start = index

    if not points:
        raise ValueError("The input file contains no points")
    if start is None:
        raise ValueError("The required starting point with id 3753 was not found")
    return points, labels, start


def write_solution(
    path: Path, points: List[Tuple[int, int]], route: List[int]
) -> float:
    total_distance = 0.0
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter=";")
        cycle = route[1:] + route[:1]
        for step, (first, second) in enumerate(zip(route, cycle)):
            distance = euclidean_distance(points[first], points[second]) / 100
            total_distance += distance
            writer.writerow((step, distance))
    return total_distance


def read_route_order(path: Path) -> List[int]:
    with path.open(encoding="utf-8", newline="") as source:
        return [int(row[0]) for row in csv.reader(source) if row]


def write_route_order(path: Path, route: List[int]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        csv.writer(output).writerows((index,) for index in route)


def route_score(points: List[Tuple[int, int]], route: List[int]) -> float:
    cycle = route[1:] + route[:1]
    return sum(
        euclidean_distance(points[first], points[second]) / 100
        for first, second in zip(route, cycle)
    )


def write_route_map(
    path: Path,
    points: List[Tuple[int, int]],
    labels: List[str],
    route: List[int],
    score: float,
) -> None:
    route_coordinates = [
        [points[index][0] / 100, points[index][1] / 100] for index in route
    ]
    coordinates_json = json.dumps(route_coordinates, separators=(",", ":"))
    labels_json = json.dumps(
        [labels[index] for index in route], ensure_ascii=True, separators=(",", ":")
    ).replace("<", "\\u003c")
    html = """<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Маршрут по Сибири</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
  <style>
    html, body, #map { height: 100%; margin: 0; }
    #controls {
      position: absolute; z-index: 1000; top: 12px; left: 60px; right: 12px;
      max-width: 720px; padding: 10px 14px; border-radius: 6px;
      background: white; box-shadow: 0 1px 6px #777; font: 14px sans-serif;
    }
    #progress { width: 100%; }
  </style>
</head>
<body>
  <div id="map"></div>
  <div id="controls">
    <button id="play">▶ Показать маршрут</button>
    <span id="status"></span>
    <input id="progress" type="range" min="0" value="0">
    <div>Полная длина: __SCORE__</div>
  </div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script>
    const route = __ROUTE__;
    const labels = __LABELS__;
    const tour = route.concat([route[0]]);
    const map = L.map("map", {preferCanvas: true}).setView([64.09, 101.60], 3);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "&copy; OpenStreetMap contributors"
    }).addTo(map);

    const allPoints = L.layerGroup();
    route.forEach((point, index) => {
      const marker = L.circleMarker(point, {
        radius: 2, color: "#555", weight: 1, fillOpacity: 0.65
      });
      const popup = document.createElement("span");
      popup.textContent = labels[index] + " — шаг " + (index + 1);
      marker.bindPopup(popup).addTo(allPoints);
    });
    allPoints.addTo(map);

    L.polyline(tour, {color: "#2563eb", weight: 2, opacity: 0.25}).addTo(map);
    const traveled = L.polyline([tour[0]], {
      color: "#f97316", weight: 4, opacity: 0.95
    }).addTo(map);
    L.circleMarker(tour[0], {
      radius: 7, color: "#15803d", fillOpacity: 1
    }).bindPopup("Старт и финиш: Красноярск").addTo(map);
    map.fitBounds(L.latLngBounds(tour), {padding: [20, 20]});

    const slider = document.getElementById("progress");
    const status = document.getElementById("status");
    const play = document.getElementById("play");
    slider.max = tour.length - 1;
    function update() {
      const step = Number(slider.value);
      traveled.setLatLngs(tour.slice(0, step + 1));
      status.textContent = "Шаг: " + step + " / " + (tour.length - 1);
    }
    slider.addEventListener("input", update);
    update();

    let timer = null;
    play.addEventListener("click", () => {
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
        play.textContent = "▶ Продолжить";
        return;
      }
      if (Number(slider.value) >= tour.length - 1) slider.value = 0;
      play.textContent = "⏸ Пауза";
      const increment = Math.max(1, Math.ceil((tour.length - 1) / 500));
      timer = setInterval(() => {
        slider.value = Math.min(tour.length - 1, Number(slider.value) + increment);
        update();
        if (Number(slider.value) >= tour.length - 1) {
          clearInterval(timer);
          timer = null;
          play.textContent = "↻ Сначала";
        }
      }, 30);
    });
  </script>
</body>
</html>
"""
    html = html.replace("__ROUTE__", coordinates_json)
    html = html.replace("__LABELS__", labels_json)
    html = html.replace("__SCORE__", f"{score:.2f}")
    path.write_text(html, encoding="utf-8")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    points, labels, start = read_points(base_dir / "data.csv")
    order_path = base_dir / "tour_order.csv"
    initial_route = read_route_order(order_path) if order_path.exists() else None
    route = solve_tsp(
        points,
        start,
        candidate_count=24,
        target_length=885 * 100,
        max_perturbations=0,
        initial_route=initial_route,
    )
    score = route_score(points, route)
    if score >= 885:
        raise RuntimeError(f"Route score must be below 885; got {score:.6f}")
    write_route_order(order_path, route)
    write_solution(base_dir / "solution.csv", points, route)
    map_path = base_dir / "route_map.html"
    write_route_map(map_path, points, labels, route, score)
    print("Населенных пунктов:", len(points))
    print("Длин маршрута:", len(route))
    print("Общая длина маршрута:", score)
    print("Карта маршрута:", map_path)


if __name__ == "__main__":
    main()