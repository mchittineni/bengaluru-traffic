"""Analysis and forecast, end to end on synthetic data with known, planted bottlenecks."""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import analyze
import config
import demo_data
import fetch_weather
import forecast
from providers import CSV_FIELDS
from traffic_calendar import is_holiday, is_workday


def make_demo(tmp_path, monkeypatch, days):
    path = tmp_path / f"demo_{days}.csv"
    monkeypatch.setattr(sys, "argv", ["demo_data.py", "--days", str(days), "--out", str(path)])
    demo_data.main()
    return path


def test_karnataka_holiday_is_excluded_from_workday_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path))
    rows = []
    for day, duration in (("2026-10-21", 100), ("2026-10-22", 30)):
        for time in pd.date_range(f"{day} 09:00", periods=3, freq="15min", tz=config.TIMEZONE):
            for order, seconds in enumerate((duration, 30), 1):
                rows.append({"timestamp": time.tz_convert("UTC"), "direction": "N", "seg_order": order,
                             "segment": f"Segment {order}", "distance_m": 300, "duration_s": seconds})
    source = tmp_path / "holiday.csv"
    pd.DataFrame(rows).to_csv(source, index=False)

    samples = analyze.mark_heads(analyze.load(source))
    holiday = samples[samples.date.astype(str) == "2026-10-21"]
    assert not holiday.weekday.any()
    assert analyze.ranking(samples).empty
    assert analyze.ranking(holiday).empty
    assert set(analyze.heatmaps(holiday)) == {"daily_N"}
    report = Path(analyze.report(samples, analyze.ranking(samples), {})).read_text(encoding="utf-8")
    assert "Holidays and local closures in the data: 2026-10-21" in report


@pytest.mark.parametrize("day, workday", [
    ("2027-03-23", True),
    ("2027-04-15", True),
    ("2027-04-19", True),
    ("2027-05-20", True),
    ("2027-08-25", True),
    ("2027-09-29", False),
    ("2027-10-15", False),
    ("2027-10-28", False),
    ("2027-10-29", True),
    ("2027-11-16", False),
])
def test_karnataka_2027_workdays(day, workday):
    assert is_workday(date.fromisoformat(day)) is workday


def test_karnataka_2027_includes_holidays_on_weekends():
    assert is_holiday(date(2027, 4, 18))  # Mahaveer Jayanthi, listed in Note 1.


def test_daily_heatmaps_keep_missing_segments_and_times_in_place(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path))
    days = [pd.Timestamp("2026-10-24"), pd.Timestamp("2026-10-25")]
    rows = [{"direction": "N", "date": day, "weekday": False, "seg_order": order,
             "segment": f"Segment {order}", "bin": time, "speed_kmph": order * 10 + minute}
            for day in days for order in (4, 2, 3)
            for minute, time in enumerate(("08:45", "09:00", "09:15"))
            if day == days[0] or (order != 3 and time != "09:00")]

    panels = []
    monkeypatch.setattr(analyze, "plot_heatmap", lambda ax, pivot, names, title: panels.append(pivot))
    analyze.heatmaps(pd.DataFrame(rows))

    full, partial = panels
    assert list(partial.index) == list(full.index) == [2, 3, 4]
    assert list(partial.columns) == list(full.columns) == ["08:45", "09:00", "09:15"]
    assert partial.loc[3].isna().all()
    assert partial["09:00"].isna().all()
    assert partial.loc[4, "09:15"] == full.loc[4, "09:15"] == 42


def test_forecast_uses_the_same_workdays_for_target_features_and_profile(monkeypatch):
    monkeypatch.setitem(config.WORKDAY_OVERRIDES, "2026-10-23", False)
    dates = ["2026-10-21", "2026-10-22", "2026-10-23", "2026-10-24"]
    times = pd.DatetimeIndex([f"{day} {time}" for day in dates for time in ("09:00", "09:15")])
    wide = pd.DataFrame({("N", 1): [10, 11, 40, 41, 20, 21, 30, 31]}, index=times)
    profile = forecast.profile_table(wide)
    rain = pd.DataFrame({"precip_mm": 0.0}, index=times)

    features = forecast.build(wide, profile, 1, rain, provider=None)

    assert features.weekday.tolist() == [0, 1, 0, 0]
    assert features.prof_target.tolist() == [21, 41, 21, 21]


def test_demo_can_start_on_a_karnataka_holiday(tmp_path, monkeypatch):
    output = tmp_path / "holiday-demo.csv"
    workdays = []

    def capture_day(rng, weekday, rain):
        workdays.append(weekday)
        return []

    monkeypatch.setattr(demo_data, "day_events", capture_day)
    monkeypatch.setattr(sys, "argv", [
        "demo_data.py", "--days", "2", "--start-date", "2026-10-21", "--out", str(output),
    ])

    demo_data.main()

    assert workdays == [False, True]
    assert pd.read_csv(output).timestamp.str.slice(0, 10).unique().tolist() == ["2026-10-21", "2026-10-22"]


def test_analyze_rejects_header_without_samples_before_creating_output(tmp_path, monkeypatch):
    path = tmp_path / "empty.csv"
    path.write_text(",".join(CSV_FIELDS) + "\n")

    output = tmp_path / "out"
    monkeypatch.setattr(config, "OUTPUT_DIR", str(output))
    monkeypatch.setattr(sys, "argv", ["analyze.py", str(path)])

    with pytest.raises(SystemExit) as exc:
        analyze.main()
    assert str(exc.value) == f"No samples in {path}. Run collector.py or demo_data.py first."
    assert not output.exists()


def test_mark_heads_finds_where_the_queue_starts():
    # Travel order 1 -> 4: segments 2 and 3 congested, 4 flowing, so 3 is the head of a
    # 2-segment queue; segment 2 is spillback, not a separate cause.
    ts = pd.Timestamp("2026-11-02 09:00+05:30")
    df = pd.DataFrame({"direction": "N", "date": ts.date(), "bin": "09:00", "timestamp": ts,
                       "seg_order": [1, 2, 3, 4], "congested": [False, True, True, False]})
    out = analyze.mark_heads(df).set_index("seg_order")
    assert out.is_head.tolist() == [False, False, True, False]
    assert out.loc[3, "queue_segments"] == 2


def test_ranking_filters_flickers_and_keeps_morning_and_evening_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "MIN_EPISODE_SAMPLES", 3, raising=False)
    times = pd.date_range("2026-11-02 06:00", "2026-11-02 22:45", freq="15min")
    bins = times.strftime("%H:%M")
    sustained_heads = {"09:00", "09:15", "09:45", "18:00", "18:15", "18:30", "18:45"}
    frame = pd.DataFrame({"timestamp": times, "date": times.date, "bin": bins, "weekday": True,
                          "direction": "N", "seg_order": 2, "segment": "Example head",
                          "is_head": bins.isin(sustained_heads | {"07:00", "17:00"}),
                          "queue_segments": 1, "delay_s": 30})
    ranked = analyze.ranking(frame)
    periods = ranked.set_index("period")
    assert periods.loc["Morning", ["typical_onset", "typical_clearance"]].tolist() == ["09:00", "09:45"]
    assert periods.loc["Afternoon/evening", ["typical_onset", "typical_clearance"]].tolist() == ["18:00", "18:45"]
    assert periods.head_min_per_day.to_dict() == {"Morning": 45.0, "Afternoon/evening": 60.0}
    report = Path(analyze.report(frame, ranked, {})).read_text(encoding="utf-8")
    assert "3 head samples" in report
    assert "median of the largest delay in each episode" in report


def test_peak_delay_ignores_days_without_a_queue():
    rows = []
    for i, day in enumerate(pd.bdate_range("2026-11-02", periods=18)):
        times = pd.date_range(day + pd.Timedelta(hours=9), periods=3, freq="15min")
        delays = [180, 540, 240] if i == 0 else [12, 0, 6]
        for time, delay in zip(times, delays):
            rows.append({"timestamp": time, "date": day.date(), "bin": time.strftime("%H:%M"),
                         "weekday": True, "direction": "N", "seg_order": 2, "segment": "Rare queue",
                         "is_head": i == 0, "queue_segments": int(i == 0), "delay_s": delay})

    row = analyze.ranking(pd.DataFrame(rows)).iloc[0]
    assert row.days_active == "1/18"
    assert row.peak_delay_min == 9
    assert row.peak_at == "09:15"


def test_peak_delay_takes_one_maximum_per_episode():
    times = pd.date_range("2026-11-02 08:00", periods=9, freq="15min")
    frame = pd.DataFrame({"timestamp": times, "date": times.date, "bin": times.strftime("%H:%M"),
                          "weekday": True, "direction": "N", "seg_order": 2, "segment": "Two queues",
                          "is_head": [True] * 3 + [False] * 2 + [True] * 4,
                          "queue_segments": 1, "delay_s": [60, 240, 120, 0, 0, 120, 480, 90, 60]})

    row = analyze.ranking(frame).iloc[0]
    assert row.peak_delay_min == 6


def test_ranking_keeps_an_episode_that_crosses_noon(monkeypatch):
    monkeypatch.setattr(config, "COLLECT_START_HOUR", 11)
    monkeypatch.setattr(config, "COLLECT_END_HOUR", 13)
    monkeypatch.setattr(config, "MIN_EPISODE_SAMPLES", 3)
    times = pd.date_range("2026-11-02 11:00", "2026-11-02 12:45", freq="15min")
    bins = times.strftime("%H:%M")
    frame = pd.DataFrame({"timestamp": times, "date": times.date, "bin": bins, "weekday": True,
                          "direction": "N", "seg_order": 2, "segment": "Example head",
                          "is_head": [None, False, True, True, True, True, False, False],
                          "queue_segments": 1, "delay_s": [0, 0, 30, 40, 60, 50, 0, 0]})

    rank = analyze.ranking(frame)
    assert rank.period.tolist() == ["Morning"]
    assert rank.iloc[0][["typical_onset", "typical_clearance", "peak_at"]].tolist() == ["11:30", "12:15", "12:00"]
    assert rank.iloc[0].head_min_per_day == pytest.approx(4 / 7 * 120)


def test_ranking_prioritizes_planted_heads_in_demo_data(tmp_path, monkeypatch):
    src = make_demo(tmp_path, monkeypatch, days=56)
    ranked = analyze.ranking(analyze.mark_heads(analyze.load(src)))
    expected = {("N", "4. Kadubeesanahalli -> Marathahalli Bridge"), ("N", "7. Mahadevapura -> KR Puram"),
                ("S", "7. Agara Jn (HSR) -> Silk Board Jn")}
    assert set(zip(ranked.direction.head(3), ranked.segment.head(3))) == expected
    n3 = ranked[(ranked.direction == "N") & ranked.segment.str.startswith("3.")]
    assert all(int(active.split("/")[0]) < 5 for active in n3.days_active)


def test_gaps_near_a_queue_do_not_create_heads_or_shorten_estimates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "COLLECT_START_HOUR", 8)
    monkeypatch.setattr(config, "COLLECT_END_HOUR", 9)
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path))
    rows = []
    for i, seconds in enumerate(([100, 100, 100, 30], [100, None, 100, 30],
                                 [100, 100, None, 30], [100, 100, 100, 30])):
        time = pd.Timestamp("2026-11-02 08:00+05:30") + pd.Timedelta(minutes=i * 15)
        for order, duration in enumerate(seconds, 1):
            if duration is not None:
                rows.append({"timestamp": time, "direction": "N", "seg_order": order,
                             "segment": f"Segment {order}", "distance_m": 300, "duration_s": duration})
    src = tmp_path / "gaps.csv"
    pd.DataFrame(rows).to_csv(src, index=False)
    marked = analyze.mark_heads(analyze.load(src))
    by_slot = marked.set_index(["bin", "seg_order"])
    assert pd.isna(by_slot.loc[("08:15", 1), "is_head"])
    assert pd.isna(by_slot.loc[("08:30", 2), "is_head"])
    assert by_slot.loc[("08:15", 3), "queue_segments"] == 1
    assert by_slot.loc[("08:00", 3), "queue_segments"] == 3

    rank = analyze.ranking(marked)
    assert list(rank.segment) == ["3. Segment 3"]
    assert rank.iloc[0].head_min_per_day == 60  # Every classifiable bin placed the head on segment 3.
    report = Path(analyze.report(marked, rank, {})).read_text(encoding="utf-8")
    assert "| N | 3. Segment 3 | 3 | 4 | 75.0% |" in report


def test_analyze_ranks_the_planted_evening_bottleneck_first(tmp_path, monkeypatch):
    src = make_demo(tmp_path, monkeypatch, days=7)
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(sys, "argv", ["analyze.py", str(src)])
    analyze.main()
    report = (tmp_path / "out" / "bottleneck_report.md").read_text()
    first = next(line for line in report.splitlines() if line.startswith("| 1 |"))
    assert "4. Kadubeesanahalli -> Marathahalli Bridge" in first
    assert (tmp_path / "out" / "heatmap_N.png").exists()


def rain_sample(day, time, seconds, precip, direction="N", order=1, name="Example"):
    timestamp = pd.Timestamp(f"{day} {time}")
    return {
        "timestamp": timestamp, "date": timestamp.date(), "weekday": is_workday(timestamp.date()),
        "bin": timestamp.floor(f"{config.INTERVAL_MINUTES}min").strftime("%H:%M"),
        "direction": direction, "seg_order": order, "segment": name,
        "distance_m": 300, "duration_s": seconds, "precip_mm": precip,
    }


def test_rain_comparison_matches_time_day_type_and_segment_then_reports_known_delay(tmp_path, monkeypatch):
    rows = []
    for day, morning, evening in [("2026-11-02", 60, 240), ("2026-11-03", 180, 480)]:
        rows += [rain_sample(day, "09:00", morning, 0), rain_sample(day, "18:00", evening, 0)]
        rows += [rain_sample(day, time, 240, 0, "S") for time in ("09:00", "18:00")]
    # Same wet delay over two very different dry profiles; the per-sample
    # percent is 100% in the morning and 33.3% in the evening.
    for day in ("2026-11-04", "2026-11-05", "2026-11-06"):
        rows.append(rain_sample(day, "09:00", 240, 1))
        if day != "2026-11-06":
            rows.append(rain_sample(day, "18:00", 480, 1))
        rows += [rain_sample(day, time, 180, 1, "S") for time in ("09:00", "18:00")]
    rows += [
        rain_sample("2026-11-07", "09:00", 900, 0),  # Non-workday.
        rain_sample("2026-11-02", "10:00", 900, 0),  # Another time bin.
        rain_sample("2026-11-02", "09:00", 900, 0, order=2),  # Another segment.
        rain_sample("2026-11-09", "09:00", 900, 0, name="Other name"),
        rain_sample("2026-11-06", "04:00", 900, 1),  # Outside the collection window.
        rain_sample("2026-11-04", "09:01", 240, 1),  # Duplicate slot.
    ]
    source = tmp_path / "rain.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    df = analyze.load(source)
    ranked, counts = analyze.rain_comparison(df)
    assert ranked.direction.tolist() == ["N", "S"]
    assert ranked.extra_min.tolist() == [2, -1]
    assert ranked.extra_pct.tolist() == pytest.approx([100, -25])
    assert ranked.wet_days.tolist() == [3, 3]
    assert ranked.wet_samples.tolist() == [5, 6]
    assert counts["wet"] == 11
    assert counts["omitted_segments"] == 2

    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path))
    report = Path(analyze.report(df, pd.DataFrame(), {})).read_text()
    assert "## Rain" in report
    assert "| Silk Board -> KR Puram | 1. Example | 2.0 min | 100.0% | 3 | 5 |" in report
    assert "| KR Puram -> Silk Board | 1. Example | -1.0 min | -25.0% | 3 | 6 |" in report
    assert "rain is not necessarily the only cause" in report


def test_rain_comparison_requires_matched_days_and_samples_and_excludes_invalid_values():
    rows = []
    days = ("2026-11-04", "2026-11-05", "2026-11-06")
    times = ("09:00", "09:15", "09:30")
    for order in (1, 2, 3):
        rows += [rain_sample("2026-11-02", time, 120, 0, order=order) for time in times]
    for day in days:
        rows += [rain_sample(day, time, 180, 1, order=1) for time in times[:2]]
    # Six samples but only two days; four samples but three days.
    for day in days[:2]:
        rows += [rain_sample(day, time, 180, 1, order=2) for time in times]
    for day in days:
        rows.append(rain_sample(day, "09:00", 180, 1, order=3))
    rows.append(rain_sample(days[0], "09:15", 180, 1, order=3))
    rows += [
        rain_sample(days[0], "11:00", 180, 1),  # No dry observation at 11:00.
        rain_sample("2026-11-07", "09:00", 180, 1),  # No non-workday dry observation.
        rain_sample("2026-11-02", "09:00", 999, 0, order=4),
        rain_sample(days[0], "10:00", 180, 1, order=4),
        rain_sample("2026-11-03", "09:00", 999, None),
        rain_sample("2026-11-03", "09:15", 999, -1),
        rain_sample("2026-11-03", "09:30", 999, float("inf")),
        rain_sample("2026-11-03", "09:45", 999, "unknown"),
        rain_sample("2026-11-03", "10:00", 0, 0),
        rain_sample("2026-11-03", "10:15", -1, 1),
        rain_sample("2026-11-03", "10:30", float("inf"), 1),
        rain_sample("2026-11-03", "10:45", float("nan"), 0),
    ]
    # A forecast must never be used as observed rain.
    frame = pd.DataFrame(rows).assign(precip_fc_30_mm=0)
    before = frame.copy(deep=True)
    ranked, counts = analyze.rain_comparison(frame)
    assert ranked.seg_order.tolist() == [1]
    assert ranked.wet_samples.tolist() == [6]
    assert ranked.wet_days.tolist() == [3]
    assert ranked.extra_min.tolist() == [1]
    assert ranked.extra_pct.tolist() == [50]
    assert counts["missing_rain"] == 4
    assert counts["invalid_duration"] == 4
    assert counts["wet"] == 19
    assert counts["unmatched_wet"] == 3
    assert counts["omitted_segments"] == 3
    pd.testing.assert_frame_equal(frame, before)
    report = "\n".join(analyze.rain_report(frame))
    assert "3 direction/segment groups omitted" in report
    assert "4 had missing or invalid rain" in report
    assert "3 of 19 valid wet samples had no matching dry observation" in report


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_rain_comparison_counts_nullable_missing_values(dtype):
    frame = pd.DataFrame([
        rain_sample("2026-11-02", "09:00", 120, pd.NA),
        rain_sample("2026-11-02", "09:15", pd.NA, 0),
        rain_sample("2026-11-02", "09:30", pd.NA, 1),
        rain_sample("2026-11-03", "09:00", 180, 1),
    ]).astype({"precip_mm": dtype, "duration_s": dtype})
    ranked, counts = analyze.rain_comparison(frame)
    assert ranked.empty
    assert counts["missing_rain"] == 1
    assert counts["invalid_duration"] == 2
    assert counts["wet"] == 1
    assert counts["unmatched_wet"] == 1

    frame["precip_mm"] = pd.Series(pd.NA, index=frame.index, dtype=dtype)
    ranked, counts = analyze.rain_comparison(frame)
    assert ranked.empty
    assert counts["missing_rain"] == 4
    assert "4 missing or invalid" in "\n".join(analyze.rain_report(frame))


@pytest.mark.parametrize("rain", [None, 0])
def test_rain_comparison_has_a_short_note_without_wet_data(rain):
    frame = pd.DataFrame([rain_sample("2026-11-02", "09:00", 120, rain)])
    for df in (frame, frame.drop(columns="precip_mm")):
        ranked, _ = analyze.rain_comparison(df)
        assert ranked.empty
        report = "\n".join(analyze.rain_report(df))
        assert "## Rain" in report
        assert "No valid observed rain values" in report or "No segments met the minimum" in report
        assert "| Direction |" not in report


def test_load_rain_fills_weather_gaps_without_replacing_logged_values(tmp_path, monkeypatch):
    times = pd.date_range("2026-11-02 09:00", periods=4, freq="15min", tz="Asia/Kolkata")
    samples = pd.DataFrame({
        "timestamp": [*times, times[0]],
        "precip_mm": [0.0, None, None, 4.0, 0.0],
        "precip_fc_30_mm": [0.5, 1.0, 2.0, None, 0.5],
    })
    weather = tmp_path / "weather.csv"
    extra = times[0] - pd.Timedelta(minutes=15)
    pd.DataFrame({
        "timestamp": [times[0], times[1], times[1], times[2], extra],
        "precip_mm": [9.0, 1.0, 2.0, None, 3.0],
    }).to_csv(weather, index=False)

    rain, source = forecast.load_rain(samples, weather)

    assert rain.loc[times[0], "precip_mm"] == 0.0
    assert rain.loc[times[1], "precip_mm"] == 1.5
    assert pd.isna(rain.loc[times[2], "precip_mm"])
    assert rain.loc[times[3], "precip_mm"] == 4.0
    assert rain.loc[extra, "precip_mm"] == 3.0
    assert rain.loc[times[1], "precip_fc_30_mm"] == 1.0

    monkeypatch.setattr(forecast, "OUT", str(tmp_path))
    forecast.write_report(pd.DataFrame(columns=["method"]), 4, 1, "synthetic.csv", source, {30: 0.5}, (4, 8))
    report = (tmp_path / "report.md").read_text()
    assert "2/4 timestamps logged" in report
    assert "1/4 backfilled" in report
    assert "1/4 missing" in report
    assert "observed rain stands in for the forecast" in report


def test_load_rain_preserves_logged_forecasts_without_observations(tmp_path):
    times = pd.date_range("2026-11-02 09:00", periods=2, freq="15min", tz="Asia/Kolkata")
    samples = pd.DataFrame({"timestamp": times, "precip_fc_30_mm": [0.0, 1.0]})
    weather = tmp_path / "weather.csv"
    pd.DataFrame({"timestamp": times, "precip_mm": [0.0, 2.0]}).to_csv(weather, index=False)

    rain, source = forecast.load_rain(samples, weather)
    assert rain["precip_mm"].tolist() == [0.0, 2.0]
    assert rain["precip_fc_30_mm"].tolist() == [0.0, 1.0]
    assert "2/2 backfilled" in source

    rain, source = forecast.load_rain(samples, None)
    assert rain["precip_mm"].isna().all()
    assert rain["precip_fc_30_mm"].tolist() == [0.0, 1.0]
    assert "2/2 missing" in source


@pytest.mark.parametrize(("traffic_tz", "weather_tz"), [(None, "UTC"), ("Asia/Kolkata", None)])
def test_load_rain_aligns_legacy_local_timestamps(tmp_path, traffic_tz, weather_tz):
    local = pd.date_range("2026-11-02 09:00", periods=2, freq="15min")
    traffic_times = local.tz_localize(traffic_tz) if traffic_tz else local
    weather_times = local.tz_localize(config.TIMEZONE).tz_convert(weather_tz) if weather_tz else local
    samples = pd.DataFrame({"timestamp": traffic_times, "precip_mm": [0.0, None]})
    weather = tmp_path / "weather.csv"
    pd.DataFrame({"timestamp": weather_times, "precip_mm": [9.0, 2.0]}).to_csv(weather, index=False)

    rain, source = forecast.load_rain(samples, weather)

    assert rain["precip_mm"].tolist() == [0.0, 2.0]
    pd.testing.assert_index_equal(rain.index, pd.DatetimeIndex(traffic_times, name="timestamp"), check_freq=False)
    assert "1/2 backfilled" in source


def test_load_rain_does_not_read_weather_for_complete_observations(tmp_path):
    times = pd.date_range("2026-11-02 09:00", periods=2, freq="15min")
    samples = pd.DataFrame({"timestamp": times, "precip_mm": [0.0, 1.0]})

    rain, source = forecast.load_rain(samples, tmp_path / "unused.csv")
    assert rain["precip_mm"].tolist() == [0.0, 1.0]
    assert "2/2 timestamps logged" in source
    assert "0/2 backfilled" in source


def test_analyze_reports_no_bottleneck_when_no_segment_is_congested(tmp_path, monkeypatch):
    src = make_demo(tmp_path, monkeypatch, days=1)
    quiet = pd.read_csv(src)
    # Make each observed speed safely above the configured congestion threshold.
    quiet["duration_s"] = quiet["distance_m"] * 3.6 / (2 * config.CONGESTED_KMPH)
    quiet.to_csv(src, index=False)
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(sys, "argv", ["analyze.py", str(src)])

    analyze.main()

    report = (tmp_path / "out" / "bottleneck_report.md").read_text()
    assert "No bottleneck episodes met the minimum sample count" in report
    assert (tmp_path / "out" / "heatmap_N.png").exists()


@pytest.mark.parametrize(("baseline", "model", "comparison"), [
    (4.0, 8.8, "peak-hour error 4.0% -> 8.8% (120% higher)"),
    (8.0, 6.0, "peak-hour error 8.0% -> 6.0% (25% lower)"),
    (4.0, 4.0, "peak-hour error 4.0% -> 4.0% (unchanged)"),
    (0.0, 2.0, "peak-hour error 0.0% -> 2.0% (higher)"),
    (float("nan"), float("nan"), "no peak-hour samples in the test days"),
])
def test_forecast_report_peak_error(tmp_path, monkeypatch, baseline, model, comparison):
    monkeypatch.setattr(forecast, "OUT", str(tmp_path))
    metrics = pd.DataFrame({
        "horizon_min": 30, "method": ["provider", "model"], "mae_s": 12, "mape": 6.5,
        "mape_peak": [baseline, model], "mape_congested": float("nan"), "mape_corridor": [5.0, 4.0],
    })

    forecast.write_report(metrics, 28, 2, "demo.csv", "synthetic", {}, (100, 100))

    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert f"**30 min ahead:** {comparison}; whole-corridor error 5.0% -> 4.0%." in report
    assert "| no data | 4.0% |" in report
    assert "nan" not in report.lower()


def test_forecast_horizons_follow_the_sample_interval(monkeypatch):
    assert forecast.horizons() == [15, 30, 60]
    monkeypatch.setattr(config, "INTERVAL_MINUTES", 30)
    assert forecast.horizons() == [30, 60]


def test_forecast_keeps_late_samples_on_the_collection_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "COLLECT_START_HOUR", 8)
    monkeypatch.setattr(config, "COLLECT_END_HOUR", 10)
    times = pd.date_range("2026-11-02 08:00", periods=7, freq="15min", tz=config.TIMEZONE)
    raw = pd.DataFrame({"timestamp": times, "direction": "N", "seg_order": 1, "segment": "Example",
                        "duration_s": range(100, 107), "precip_mm": range(7), "provider_eta_15_s": range(200, 207)})
    clean, late, weather = (tmp_path / f"{name}.csv" for name in ("clean", "late", "weather"))
    raw.to_csv(clean, index=False)
    raw.loc[[1, 3, 5], "timestamp"] += pd.Timedelta(minutes=1)
    raw.to_csv(late, index=False)
    raw[["timestamp", "precip_mm"]].to_csv(weather, index=False)

    wide, _, clean_samples = forecast.load_wide(clean)
    late_wide, _, late_samples = forecast.load_wide(late)
    pd.testing.assert_frame_equal(late_wide, wide)
    assert late_samples.timestamp.iloc[1].minute == 16

    clean_rain, _ = forecast.load_rain(clean_samples, None)
    late_rain, _ = forecast.load_rain(late_samples, None)
    backfill, _ = forecast.load_rain(late_samples.drop(columns="precip_mm"), weather)
    pd.testing.assert_frame_equal(late_rain, clean_rain)
    pd.testing.assert_frame_equal(backfill, clean_rain)
    clean_provider = forecast.load_provider(clean_samples, 15)
    late_provider = forecast.load_provider(late_samples, 15)
    pd.testing.assert_frame_equal(late_provider, clean_provider)
    profile = forecast.profile_table(wide)
    clean_features = forecast.build(wide, profile, 1, clean_rain, clean_provider)
    late_features = forecast.build(late_wide, profile, 1, late_rain, late_provider)
    pd.testing.assert_frame_equal(late_features, clean_features)
    assert len(late_features) == 6
    assert forecast.sample_coverage(wide) == (7, 8)


@pytest.mark.slow
@pytest.mark.parametrize("interval", [15, 30])
def test_forecast_model_beats_live_traffic_baseline(tmp_path, monkeypatch, interval):
    # 30 min is the README's cost-saving setting; it used to break the 15-minute horizon.
    monkeypatch.setattr(config, "INTERVAL_MINUTES", interval)
    monkeypatch.setattr(forecast, "STEP", pd.Timedelta(minutes=interval))
    src = make_demo(tmp_path, monkeypatch, days=35)
    monkeypatch.setattr(forecast, "OUT", str(tmp_path / "forecast"))
    monkeypatch.setattr(sys, "argv", ["forecast.py", str(src), "--test-days", "7"])
    forecast.main()
    m = pd.read_csv(tmp_path / "forecast" / "metrics.csv").set_index(["horizon_min", "method"])
    expected = [15, 30, 60] if interval == 15 else [30, 60]
    assert sorted(set(m.index.get_level_values("horizon_min"))) == expected
    # "now" can only be exact if the target were the present: a horizon of zero steps.
    assert (m.xs("now", level="method").mape > 0).all()
    for h in (30, 60):
        assert m.loc[(h, "model"), "mape_peak"] < m.loc[(h, "now"), "mape_peak"]
    assert (tmp_path / "forecast" / "example.png").exists()



def test_demo_data_writes_plain_filename_in_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["demo_data.py", "--days", "1", "--out", "demo.csv"])

    demo_data.main()

    assert Path("demo.csv").is_file()


def test_forecast_reports_missing_data_file(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "missing.csv"
    monkeypatch.setattr(sys, "argv", ["forecast.py", str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        forecast.main()

    assert exc_info.value.code == 2


def test_fetch_weather_reports_missing_data_file(tmp_path, monkeypatch):
    missing = tmp_path / "missing.csv"
    monkeypatch.setattr(sys, "argv", ["fetch_weather.py", str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        fetch_weather.main()

    assert exc_info.value.code == f"No data at {missing}. Run collector.py or demo_data.py first."
