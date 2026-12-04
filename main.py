#!/usr/bin/env python3
import json
import math
import statistics
import sys
from pathlib import Path

VISIT_LIMIT = 25_000
MAX_RESULTS = 10
SCORE_GAP = 1.5
DRIFT_GATE = 0.97


def number(value, default=0.0):
    if isinstance(value, bool):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def nonnegative(value):
    return max(0.0, number(value))


def first(mapping, names, default=None):
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return default


def daily_values(game):
    raw = game.get("daily_visits", [])
    if isinstance(raw, dict):
        raw = [raw[key] for key in sorted(raw)]
    if not isinstance(raw, list):
        return []

    result = []
    for item in raw:
        if isinstance(item, dict):
            item = first(item, ("visits", "count", "value"), 0)
        result.append(nonnegative(item))
    return result


def identifier_key(identifier):
    if isinstance(identifier, int):
        return (0, identifier, "")
    if isinstance(identifier, str):
        stripped = identifier.strip()
        digits = stripped.lstrip("+-")
        if digits and digits.isascii() and digits.isdigit():
            try:
                return (0, int(stripped), identifier)
            except ValueError:
                pass
        return (1, identifier, "")
    return (2, str(identifier), "")


def extract_games(snapshot):
    if isinstance(snapshot, list):
        raw = snapshot
    elif isinstance(snapshot, dict):
        raw = first(snapshot, ("games", "experiences", "items"), [])
    else:
        return []

    if isinstance(raw, dict):
        games = []
        for identifier, game in raw.items():
            if isinstance(game, dict):
                game = dict(game)
                if first(game, ("id", "game_id", "universe_id")) is None:
                    game["id"] = identifier
                games.append(game)
        return games

    if isinstance(raw, list):
        return [game for game in raw if isinstance(game, dict)]
    return []


def theil_sen(daily):
    active = [
        (day, math.log1p(visits))
        for day, visits in enumerate(daily)
        if visits > 0.0
    ]
    if len(active) < 2:
        return 0.0

    slopes = []
    for right in range(1, len(active)):
        x_right, y_right = active[right]
        for left in range(right):
            x_left, y_left = active[left]
            slopes.append((y_right - y_left) / (x_right - x_left))
    return statistics.median(slopes)


def drift_factor(records):
    reference = [
        daily for _, visits, daily, _ in records
        if visits >= VISIT_LIMIT
    ]
    if not reference or any(len(daily) < 14 for daily in reference):
        return 1.0

    previous = math.fsum(
        value for daily in reference for value in daily[-14:-7]
    )
    if previous == 0.0:
        return 1.0

    latest = math.fsum(
        value for daily in reference for value in daily[-7:]
    )
    return latest / previous


def rank_games(snapshot):
    records = []
    for game in extract_games(snapshot):
        identifier = first(game, ("id", "game_id", "universe_id"))
        if isinstance(identifier, bool) or not isinstance(identifier, (int, str)):
            continue
        if isinstance(identifier, str) and not identifier:
            continue

        raw_visits = first(game, ("visits", "total_visits"))
        visits = number(raw_visits, -1.0)
        if visits < 0.0:
            continue

        records.append((identifier, visits, daily_values(game), game))

    records.sort(key=lambda record: identifier_key(record[0]))

    if drift_factor(records) < DRIFT_GATE:
        return {"ranked": []}

    candidates = []
    seen = set()

    for identifier, visits, daily, game in records:
        identity = identifier_key(identifier)[:2]
        if identity in seen:
            continue
        seen.add(identity)

        if visits >= VISIT_LIMIT:
            continue

        positive = [value for value in daily if value > 0.0]
        spike = (
            max(positive) / statistics.median(positive)
            if positive else 0.0
        )
        if spike > 6.0:
            continue

        recent = daily[-7:]
        if len(recent) < 7:
            recent = [0.0] * (7 - len(recent)) + recent

        median_visits = statistics.median(recent)
        slope = max(0.0, min(theil_sen(daily), 0.3))
        favorites = nonnegative(first(
            game, ("favorites", "favourites", "favorite_count"), 0
        ))
        session_minutes = nonnegative(first(
            game,
            (
                "avg_session_min",
                "session_minutes",
                "avg_session_minutes",
                "average_session_minutes",
                "average_session_duration_minutes",
            ),
            0,
        ))
        favorite_ratio = favorites / visits if visits > 0.0 else 0.0

        score = (
            math.log1p(median_visits)
            + 15.0 * slope
            + 6.0 * favorite_ratio
            + 0.04 * session_minutes
        )
        if math.isfinite(score):
            candidates.append((score, identifier))

    candidates.sort(
        key=lambda item: (-item[0], identifier_key(item[1]))
    )
    if not candidates:
        return {"ranked": []}

    threshold = candidates[0][0] - SCORE_GAP
    ranked = [
        identifier
        for score, identifier in candidates
        if score >= threshold
    ][:MAX_RESULTS]
    return {"ranked": ranked}


def read_snapshot(arguments):
    if arguments:
        if arguments[0] == "-":
            return json.load(sys.stdin), None
        return json.loads(
            Path(arguments[0]).read_text(encoding="utf-8-sig")
        ), None

    directory = Path("/input")
    files = sorted(directory.glob("*.in")) if directory.is_dir() else []
    if len(files) == 1:
        source = files[0]
        snapshot = json.loads(source.read_text(encoding="utf-8-sig"))
        return snapshot, Path("/output") / (source.stem + ".out")

    return json.load(sys.stdin), None


def write_result(result, destination):
    text = json.dumps(
        result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ) + "\n"
    if destination is None or str(destination) == "-":
        sys.stdout.write(text)
    else:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")


def main():
    arguments = sys.argv[1:]
    if len(arguments) > 2:
        sys.stderr.write("Usage: main.py [input.json|-] [output.json|-]\n")
        return 2

    try:
        snapshot, automatic_output = read_snapshot(arguments)
        destination = arguments[1] if len(arguments) == 2 else automatic_output
        write_result(rank_games(snapshot), destination)
        return 0
    except (OSError, ValueError, TypeError, OverflowError) as error:
        sys.stderr.write(f"Undervisited Radar: {error}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
