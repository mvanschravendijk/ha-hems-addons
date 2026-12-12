"""SQLite data store in /data: raw energy statistics, weather, frozen
forecasts and small key/value metadata."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

HORIZONS_H = (1, 24, 48)
SLOT_S = 900


class Store:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS stats (
                stat_id TEXT, period TEXT, ts INTEGER, kwh REAL,
                PRIMARY KEY (stat_id, period, ts));
            CREATE TABLE IF NOT EXISTS weather (
                ts INTEGER PRIMARY KEY, temp REAL, rad REAL, wind REAL, cloud REAL);
            CREATE TABLE IF NOT EXISTS forecasts (
                issue INTEGER, component TEXT, target INTEGER,
                p10 REAL, p50 REAL, p90 REAL,
                PRIMARY KEY (issue, component, target));
            CREATE INDEX IF NOT EXISTS fc_comp_target ON forecasts (component, target);
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS presence (ts INTEGER PRIMARY KEY, n_home REAL);
            """
        )
        self.db.commit()

    # ---------- meta ----------
    def get_meta(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))
        self.db.commit()

    # ---------- statistics ----------
    def put_stats(self, period: str, data: dict):
        rows = [(sid, period, int(ts.timestamp()), kwh)
                for sid, items in data.items() for ts, kwh in items]
        self.db.executemany("INSERT OR REPLACE INTO stats VALUES (?,?,?,?)", rows)
        self.db.commit()
        return len(rows)

    def get_stats(self, stat_id: str, period: str, start_ts: int = 0) -> pd.Series:
        rows = self.db.execute(
            "SELECT ts, kwh FROM stats WHERE stat_id=? AND period=? AND ts>=? ORDER BY ts",
            (stat_id, period, start_ts)).fetchall()
        if not rows:
            return pd.Series(dtype=float)
        idx = pd.to_datetime([r[0] for r in rows], unit="s", utc=True)
        return pd.Series([r[1] for r in rows], index=idx, dtype=float)

    def prune_5min(self, before_ts: int):
        self.db.execute("DELETE FROM stats WHERE period='5minute' AND ts<?", (before_ts,))
        self.db.commit()

    # ---------- presence ----------
    def put_presence(self, s: pd.Series):
        rows = [(int(ts.timestamp()), float(v)) for ts, v in s.dropna().items()]
        self.db.executemany("INSERT OR REPLACE INTO presence VALUES (?,?)", rows)
        self.db.commit()

    def get_presence(self) -> pd.Series:
        rows = self.db.execute("SELECT ts, n_home FROM presence ORDER BY ts").fetchall()
        if not rows:
            return pd.Series(dtype=float)
        return pd.Series([r[1] for r in rows], index=pd.to_datetime([r[0] for r in rows], unit="s", utc=True))

    # ---------- weather ----------
    def put_weather(self, df: pd.DataFrame):
        rows = [(int(ts.timestamp()), r.temp, r.rad, r.wind, r.cloud) for ts, r in df.iterrows()]
        self.db.executemany("INSERT OR REPLACE INTO weather VALUES (?,?,?,?,?)", rows)
        self.db.commit()

    def get_weather(self) -> pd.DataFrame:
        df = pd.read_sql_query("SELECT * FROM weather ORDER BY ts", self.db)
        df.index = pd.to_datetime(df.pop("ts"), unit="s", utc=True)
        return df

    def weather_range(self):
        return self.db.execute("SELECT MIN(ts), MAX(ts) FROM weather").fetchone()

    # ---------- forecasts ----------
    def put_forecast(self, issue_ts: int, component: str, df: pd.DataFrame):
        rows = [(issue_ts, component, int(ts.timestamp()), float(r.p10), float(r.p50), float(r.p90))
                for ts, r in df.iterrows()]
        self.db.executemany("INSERT OR REPLACE INTO forecasts VALUES (?,?,?,?,?,?)", rows)
        self.db.commit()

    def horizon_series(self, component: str, start_ts: int, end_ts: int, horizon_h: int) -> pd.DataFrame:
        """Per target slot: the latest forecast issued at least `horizon_h`
        hours before the slot (runs are every 15 min, so lead in
        [H, H+15 min))."""
        lo = horizon_h * 3600
        rows = self.db.execute(
            """SELECT target, p10, p50, p90 FROM forecasts
               WHERE component=? AND target>=? AND target<?
                 AND target-issue>=? AND target-issue<?""",
            (component, start_ts, end_ts, lo, lo + SLOT_S)).fetchall()
        df = pd.DataFrame(rows, columns=["target", "p10", "p50", "p90"])
        if df.empty:
            return df
        df = df.groupby("target").last()
        df.index = pd.to_datetime(df.index, unit="s", utc=True)
        return df

    def prune_forecasts(self, now_ts: int, keep_full_days: int = 3, keep_days: int = 60):
        """Keep full forecasts for a few days (dashboard: current + recent),
        afterwards only the rows needed for the 1/24/48-h horizon series."""
        cond = " OR ".join(
            f"(target-issue>={h * 3600} AND target-issue<{h * 3600 + SLOT_S})" for h in HORIZONS_H)
        self.db.execute(f"DELETE FROM forecasts WHERE issue<? AND NOT ({cond})",
                        (now_ts - keep_full_days * 86400,))
        self.db.execute("DELETE FROM forecasts WHERE target<?", (now_ts - keep_days * 86400,))
        self.db.commit()
