"""Date windows and local calculations for historical settlement questions."""

from datetime import date, timedelta

from src import market_tools


def week_to_date(as_of: str) -> tuple[str, str]:
    end = date.fromisoformat(as_of)
    return (end - timedelta(days=end.weekday())).isoformat(), end.isoformat()


def history_window(
    arguments: dict, latest: str, reference_date: str | None, previous: tuple[str, str] | None,
) -> tuple[str, str]:
    start, end = arguments.get("start_date"), arguments.get("end_date")
    days_ago = arguments.get("days_ago")
    if days_ago is not None and (start is not None or end is not None or type(days_ago) is not int or days_ago < 0):
        raise ValueError("Give a date range or a nonnegative number of days to shift the previous range.")
    try:
        if start is None and end is None:
            start, end = previous or week_to_date(reference_date or latest)
        else:
            end = latest if end is None else date.fromisoformat(end).isoformat()
            start = week_to_date(end)[0] if start is None else date.fromisoformat(start).isoformat()
        if days_ago is not None:
            shift = timedelta(days=days_ago)
            start = (date.fromisoformat(start) - shift).isoformat()
            end = (date.fromisoformat(end) - shift).isoformat()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Please give a valid historical range using YYYY-MM-DD dates.") from exc
    if start > end:
        raise ValueError("The historical start date must be on or before the end date.")
    return start, end


def settlements(product_code: str, window: tuple[str, str]) -> list[dict]:
    start, end = window
    rows = market_tools.get_price_history(product_code, start, end)
    # The upstream API can snap a weekend start back to the preceding Friday.
    return [row for row in rows if start <= row["date"] <= end]


def price_move(product: dict, window: tuple[str, str]) -> tuple[str, str]:
    rows = settlements(product["code"], window)
    if len(rows) < 2:
        raise ValueError(f"A move needs two settlements between {window[0]} and {window[1]}.")
    first, last = rows[0], rows[-1]
    change = last["price"] - first["price"]
    direction = "unchanged" if change == 0 else ("up" if change > 0 else "down")
    percent = f"{100 * change / first['price']:+.2f}%" if first["price"] else "percentage undefined from zero"
    answer = (
        f"{product['name']} was {direction} from {first['price']:.2f} to {last['price']:.2f} {last['unit']} "
        f"between {first['date']} and {last['date']} ({change:+.2f} {last['unit']}, {percent})."
    )
    return answer, last["date"]
