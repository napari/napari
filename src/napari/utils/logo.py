from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal

from napari_resources import logo_path, logo_variants

# Manually maintained festival dates for 2027-2036. Extend these tables before
# 2037 and recheck future dates when updating them. Unlisted years do not
# activate these two logos; the other seasonal rules still apply.
# Holi: Rangwali Holi in India (regional observance can differ).
# https://www.timeanddate.com/holidays/india/holi
# For later years, use /holidays/india/<year> on the same site.
_HOLI_DATES = {
    2027: (3, 22),
    2028: (3, 11),
    2029: (3, 1),
    2030: (3, 20),
    2031: (3, 9),
    2032: (3, 27),
    2033: (3, 16),
    2034: (3, 5),
    2035: (3, 24),
    2036: (3, 12),
}

# First day of the first lunar month, Hong Kong Observatory conversion tables:
# https://www.hko.gov.hk/en/gts/time/conversion1_text.htm
_CHINESE_NEW_YEAR_DATES = {
    2027: (2, 6),
    2028: (1, 26),
    2029: (2, 13),
    2030: (2, 3),
    2031: (1, 23),
    2032: (2, 11),
    2033: (1, 31),
    2034: (2, 19),
    2035: (2, 8),
    2036: (1, 28),
}


@lru_cache
def available_logos() -> list[str]:
    return ['auto'] + sorted(logo_variants())


def _select_seasonal_logo(
    today: date, windows: list[tuple[date, date, str]]
) -> str:
    """Select an active logo, splitting overlapping windows at their midpoint."""
    active = sorted(
        window for window in windows if window[0] <= today <= window[1]
    )
    if not active:
        return 'gradient'

    start, end, name = active[0]
    for next_start, next_end, next_name in active[1:]:
        overlap_start = max(start, next_start)
        overlap_end = min(end, next_end)
        # With inclusive dates, the later festival receives the extra day of
        # an odd-length overlap, including a one-day overlap.
        handoff = overlap_start + timedelta(
            days=((overlap_end - overlap_start).days + 1) // 2
        )
        if today >= handoff:
            start, end, name = next_start, next_end, next_name

    return name


def _get_seasonal_logo(today: date | None = None, theme: str = 'dark') -> str:
    today = today or date.today()

    # date ranges, adding some buffer around single-day stuff
    ranges = {
        'halloween': ((10, 25), (11, 2)),
        'christmas': ((12, 1), (1, 6)),
        'maythefourth': ((5, 1), (5, 10)),
        'pride': ((6, 21), (7, 4)),  # international pride day 28 june
    }

    theme_variants = {'maythefourth': {'dark': 'sith', 'light': 'jedi'}}

    windows = []
    for name, ((m1, d1), (m2, d2)) in ranges.items():
        start = date(today.year, m1, d1)
        end = date(today.year, m2, d2)

        if end < start:
            # Keep a single continuous Christmas window across New Year.
            if today <= end:
                start = (
                    start.replace(year=today.year - 1)
                    if today.year > date.min.year
                    else date.min
                )
            else:
                end = (
                    end.replace(year=today.year + 1)
                    if today.year < date.max.year
                    else date.max
                )
        windows.append((start, end, name))

    # Keep older napari-resources installations working until they include
    # the new variants. Only activate logos available in the installed package.
    installed_logos = available_logos()
    buffer = timedelta(days=3)
    for name, dates in (
        ('holi', _HOLI_DATES),
        ('chinese-new-year', _CHINESE_NEW_YEAR_DATES),
    ):
        if name in installed_logos and (month_day := dates.get(today.year)):
            festival = date(today.year, *month_day)
            windows.append((festival - buffer, festival + buffer, name))

    if 'thanksgiving' in installed_logos:
        # US Thanksgiving is the fourth Thursday in November, not a fixed date.
        # https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/
        november = date(today.year, 11, 1)
        thanksgiving = november + timedelta(
            days=(3 - november.weekday()) % 7 + 21
        )
        windows.append(
            (thanksgiving - buffer, thanksgiving + buffer, 'thanksgiving')
        )

    name = _select_seasonal_logo(today, windows)

    if name in theme_variants and theme in theme_variants[name]:
        name = theme_variants[name][theme]

    return name


def get_logo_path(
    logo: str,
    template: str,
    theme_type: Literal['dark', 'light'],
    today: date | None = None,
) -> Path:
    if template not in {'plain', 'padded'}:
        raise ValueError('template must be either "plain" or "padded"')

    if logo == 'auto':
        logo = _get_seasonal_logo(today=today, theme=theme_type)

    return logo_path(logo, template, theme_type)
