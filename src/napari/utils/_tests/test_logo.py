from datetime import date, timedelta

import pytest

from napari.utils import logo


@pytest.fixture(autouse=True)
def installed_festival_logos(monkeypatch):
    monkeypatch.setattr(
        logo,
        'available_logos',
        lambda: [
            'auto',
            'gradient',
            'holi',
            'chinese-new-year',
            'thanksgiving',
        ],
    )


@pytest.mark.parametrize('year', range(2027, 2037))
@pytest.mark.parametrize(
    ('name', 'dates'),
    [
        ('holi', logo._HOLI_DATES),
        ('chinese-new-year', logo._CHINESE_NEW_YEAR_DATES),
    ],
)
def test_moving_festival_windows(year, name, dates):
    festival = date(year, *dates[year])
    for offset in range(-4, 5):
        today = festival + timedelta(days=offset)
        expected = name if -3 <= offset <= 3 else 'gradient'
        assert logo._get_seasonal_logo(today) == expected


@pytest.mark.parametrize('year', [2026, 2037])
@pytest.mark.parametrize('month_day', [(1, 26), (2, 6), (3, 22)])
def test_unmapped_year_does_not_reuse_a_festival_date(year, month_day):
    assert logo._get_seasonal_logo(date(year, *month_day)) == 'gradient'


@pytest.mark.parametrize(
    'thanksgiving',
    [
        date(2027, 11, 25),
        date(2028, 11, 23),
        date(2029, 11, 22),
        date(2030, 11, 28),
        date(2031, 11, 27),
        date(2032, 11, 25),
        date(2033, 11, 24),
        date(2034, 11, 23),
        date(2035, 11, 22),
        date(2036, 11, 27),
        date(2040, 11, 22),
    ],
)
def test_thanksgiving_fourth_thursday(thanksgiving):
    assert logo._get_seasonal_logo(thanksgiving) == 'thanksgiving'
    assert (
        logo._get_seasonal_logo(thanksgiving - timedelta(days=3))
        == 'thanksgiving'
    )
    assert (
        logo._get_seasonal_logo(thanksgiving - timedelta(days=4)) == 'gradient'
    )


@pytest.mark.parametrize(
    ('overlap_start_day', 'handoff_day'), [(17, 19), (18, 19), (20, 20)]
)
def test_overlap_midpoint(overlap_start_day, handoff_day):
    windows = [
        (date(2027, 1, overlap_start_day), date(2027, 1, 27), 'later'),
        (date(2027, 1, 10), date(2027, 1, 20), 'earlier'),
    ]
    for day in range(10, 28):
        expected = 'earlier' if day < handoff_day else 'later'
        assert (
            logo._select_seasonal_logo(date(2027, 1, day), windows) == expected
        )


def test_overlap_midpoint_across_new_year():
    windows = [
        (date(2027, 12, 28), date(2028, 1, 3), 'earlier'),
        (date(2028, 1, 1), date(2028, 1, 8), 'later'),
    ]
    assert logo._select_seasonal_logo(date(2028, 1, 1), windows) == 'earlier'
    assert logo._select_seasonal_logo(date(2028, 1, 2), windows) == 'later'


def test_thanksgiving_christmas_handoff():
    # In 2030, Thanksgiving's seven-day window ends on December 1.
    # The one-day overlap belongs to the later festival, Christmas.
    assert logo._get_seasonal_logo(date(2030, 11, 30)) == 'thanksgiving'
    assert logo._get_seasonal_logo(date(2030, 12, 1)) == 'christmas'
    assert logo._get_seasonal_logo(date(2030, 12, 2)) == 'christmas'
    assert logo._get_seasonal_logo(date(2031, 1, 6)) == 'christmas'
    assert logo._get_seasonal_logo(date(2031, 1, 7)) == 'gradient'


@pytest.mark.parametrize('year', [2027, 2028, 2036, 2037])
@pytest.mark.parametrize('theme', ['light', 'dark'])
@pytest.mark.parametrize(
    ('month_day', 'expected'),
    [
        ((1, 1), 'christmas'),
        ((1, 6), 'christmas'),
        ((1, 7), 'gradient'),
        ((4, 30), 'gradient'),
        ((5, 1), 'maythefourth'),
        ((5, 10), 'maythefourth'),
        ((5, 11), 'gradient'),
        ((6, 20), 'gradient'),
        ((6, 21), 'pride'),
        ((7, 4), 'pride'),
        ((7, 5), 'gradient'),
        ((10, 24), 'gradient'),
        ((10, 25), 'halloween'),
        ((11, 2), 'halloween'),
        ((11, 3), 'gradient'),
        ((12, 1), 'christmas'),
        ((12, 31), 'christmas'),
    ],
)
def test_existing_seasonal_boundaries(year, theme, month_day, expected):
    if expected == 'maythefourth':
        expected = 'jedi' if theme == 'light' else 'sith'
    assert logo._get_seasonal_logo(date(year, *month_day), theme) == expected


@pytest.mark.parametrize(
    'today', [date(2027, 2, 6), date(2027, 3, 22), date(2027, 11, 25)]
)
def test_older_resources_package_keeps_working(monkeypatch, today):
    monkeypatch.setattr(logo, 'available_logos', lambda: ['auto', 'gradient'])
    assert logo._get_seasonal_logo(today) == 'gradient'


@pytest.mark.parametrize('today', [date.min, date.max])
def test_christmas_at_date_limits(today):
    assert logo._get_seasonal_logo(today) == 'christmas'


def test_only_installed_new_variants_are_selected(monkeypatch):
    monkeypatch.setattr(logo, 'available_logos', lambda: ['auto', 'holi'])
    assert logo._get_seasonal_logo(date(2027, 3, 22)) == 'holi'
    assert logo._get_seasonal_logo(date(2027, 2, 6)) == 'gradient'
    assert logo._get_seasonal_logo(date(2027, 11, 25)) == 'gradient'


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_auto_and_explicit_logo_selection(monkeypatch, theme):
    monkeypatch.setattr(logo, 'logo_path', lambda *args: args)
    today = date(2027, 3, 22)
    assert logo.get_logo_path('auto', 'padded', theme, today) == (
        'holi',
        'padded',
        theme,
    )
    assert logo.get_logo_path('flat', 'plain', theme, today) == (
        'flat',
        'plain',
        theme,
    )
