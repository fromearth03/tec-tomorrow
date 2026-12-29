"""Forecast tomorrow's ionosphere delay for satellite navigation (GPS), with a close look at South Asia.

The ionosphere slows GPS signals. The delay depends on the total electron content (TEC): 1 TEC unit is 16 cm on the L1 signal.
Data: global TEC maps every 2 hours, made by UPC for the International GNSS Service, and solar activity from OMNI2.
Both come from NASA SPDF. The combined IGS map in the same files stops in early 2023, so the UPC map is used throughout.
Train 2003-2016, choose settings on 2017-2019, test 2020-2025.
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import re
import time
import urllib.request

import matplotlib
import numpy as np
import pandas as pd
import torch
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEC_URL = "https://gov-nasa-hdrl-data1.s3.amazonaws.com/"  # public copy of the NASA SPDF archive, made for bulk reading
TEC_FOLDER = "?list-type=2&prefix=spdf/cdaweb/data/gps/tec2hr_igs/{}/"
SPDF_URL = "https://spdf.gsfc.nasa.gov/pub/data/gps/tec2hr_igs/{}/"
OMNI_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{}.dat"
DATA, OUT = pathlib.Path("data"), pathlib.Path("results")
STEPS, LATS, LONS = 12, 71, 72  # 2-hour steps, 2.5 degrees of latitude, 5 degrees of longitude
PAST = 3  # days the model looks back
METRES = 0.162  # delay on GPS L1 for 1 TEC unit
LAT = 87.5 - 2.5 * np.arange(LATS)
LON = -180 + 5.0 * np.arange(LONS)
SOUTH_ASIA = (LAT >= 5) & (LAT <= 37.5), (LON >= 60) & (LON <= 95)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get(url, tries=6):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as reply:
                return reply.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def list_year(year):
    """Links to the daily files of one year. Days missing from the public copy come from the main archive."""
    copy = [TEC_URL + k for k in re.findall(r"<Key>([^<]+\.cdf)</Key>", get(TEC_URL + TEC_FOLDER.format(year)).decode())]
    if len(copy) > 355:
        return copy, []
    have = {link.rsplit("/", 1)[1] for link in copy}
    names = sorted(set(re.findall(r'href="([^"/?]+\.cdf)"', get(SPDF_URL.format(year)).decode())))
    return copy, [SPDF_URL.format(year) + n for n in names if n not in have]


def read_day(link):
    """One day of maps as (12, 71, 72). Longitude 180 repeats longitude -180, so it is dropped."""
    import cdflib
    when = pd.Timestamp(re.search(r"_(\d{8})_", link).group(1))
    try:
        path = DATA / link.rsplit("/", 1)[1]
        path.write_bytes(get(link))
        values = np.asarray(cdflib.CDF(path).varget("tecUPC"), np.float32)
        path.unlink()
    except Exception as error:
        print("skipped", link, error, flush=True)
        return when, None
    if values.shape != (STEPS, LATS, LONS + 1):
        return when, None
    values = values[:, :, :LONS]
    return when, values if ((values >= 0) & (values < 400)).all() else None


def load(years):
    DATA.mkdir(exist_ok=True)
    days = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31")
    maps = np.full((len(days), STEPS, LATS, LONS), np.nan, np.float32)
    with cf.ThreadPoolExecutor(6) as pool:
        lists = list(pool.map(list_year, years))
        sun = pd.concat(pool.map(omni_day, years)).reindex(days)
    copy, main = ([link for part in lists for link in part[i]] for i in (0, 1))
    print("files", len(copy), "from the public copy,", len(main), "from the main archive", flush=True)
    # The main archive slows down clients that ask for too much at once, so it gets only 3 workers.
    with cf.ProcessPoolExecutor(16) as fast, cf.ProcessPoolExecutor(3) as slow:
        for results in (fast.map(read_day, copy, chunksize=8), slow.map(read_day, main)):
            for when, values in results:
                if values is not None:
                    maps[(when - days[0]).days] = values
    return days, maps, sun


def omni_day(year):
    """Daily solar radio flux (F10.7) and geomagnetic activity (mean and highest ap)."""
    path = DATA / f"omni_{year}.dat"
    path.write_bytes(get(OMNI_URL.format(year)))
    raw = pd.read_csv(path, sep=r"\s+", header=None)
    frame = pd.DataFrame({"day": pd.to_datetime(raw[0].astype(str) + raw[1].astype(str).str.zfill(3), format="%Y%j"),
                          "f107": raw[50].where(raw[50] < 999), "ap": raw[49].where(raw[49] < 999)})
    out = frame.groupby("day").agg(f107=("f107", "mean"), ap=("ap", "mean"), ap_max=("ap", "max"))
    return out


def inputs(maps, sun, day):
    """Everything known at the end of the day before `day`: 3 days of maps, solar activity and the season."""
    past = maps[day - PAST:day].reshape(-1, LATS, LONS)
    known = sun[day - PAST:day].reshape(-1)
    return past, known


def usable(maps, sun):
    good = np.isfinite(maps).all((1, 2, 3)) & np.isfinite(sun).all(1)
    return np.array([d for d in range(PAST, len(maps)) if good[d - PAST:d].all() and good[d]])


class Wrap(nn.Module):
    """Convolution that joins longitude 180 to -180, because the map is a globe."""

    def __init__(self, a, b, stride=1):
        super().__init__()
        self.conv, self.norm = nn.Conv2d(a, b, 3, stride=stride), nn.GroupNorm(8, b)

    def forward(self, x):
        x = nn.functional.pad(x, (1, 1, 0, 0), mode="circular")
        return nn.functional.silu(self.norm(self.conv(nn.functional.pad(x, (0, 0, 1, 1), mode="replicate"))))


class TecNet(nn.Module):
    """Small U-Net. It predicts the change from the average of the last 3 days."""

    def __init__(self, extras, width=48):
        super().__init__()
        self.place = nn.Parameter(torch.zeros(8, LATS, LONS))  # learned map, for example of the magnetic equator
        self.solar = nn.Sequential(nn.Linear(extras, 64), nn.SiLU(), nn.Linear(64, 16))
        self.a = nn.Sequential(Wrap(PAST * STEPS + 8 + 16, width), Wrap(width, width))
        self.b = nn.Sequential(Wrap(width, width * 2, 2), Wrap(width * 2, width * 2))
        self.c = nn.Sequential(Wrap(width * 2, width * 4, 2), Wrap(width * 4, width * 4), nn.Dropout2d(0.1))
        self.d = nn.Sequential(Wrap(width * 6, width * 2), Wrap(width * 2, width * 2))
        self.e = nn.Sequential(Wrap(width * 3, width), Wrap(width, width))
        self.out = nn.Conv2d(width, STEPS, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, past, extras):
        n = len(past)
        solar = self.solar(extras)[:, :, None, None].expand(-1, -1, LATS, LONS)
        a = self.a(torch.cat([past, self.place.expand(n, -1, -1, -1), solar], 1))
        b = self.b(a)
        c = self.c(b)
        up = lambda x, like: nn.functional.interpolate(x, size=like.shape[2:], mode="bilinear", align_corners=False)
        d = self.d(torch.cat([up(c, b), b], 1))
        return self.out(self.e(torch.cat([up(d, a), a], 1)))


def simple_forecasts(maps, days):
    """Baselines: same as yesterday, and the average of the last 3 days at the same hour."""
    return {"same as yesterday": maps[days - 1], "average of 3 days": np.mean([maps[days - k] for k in range(1, PAST + 1)], 0)}


def rms(error, region=None):
    """Root mean square in TEC units. Cells near the poles are small, so they count for less."""
    weight = np.repeat(np.cos(np.radians(LAT))[:, None], LONS, 1)
    if region is not None:
        weight = weight * np.outer(*region)
    return float(np.sqrt((error ** 2 * weight).sum() / (weight.sum() * error.shape[0] * error.shape[1])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=2003)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    years = list(range(args.first, 2026))
    dates, maps, table = load(years)
    print("days with maps", int(np.isfinite(maps[:, 0, 0, 0]).sum()), "of", len(dates), flush=True)

    sun = table.to_numpy(np.float32)
    days = usable(maps, sun)
    year = dates.year.to_numpy()[days]
    split = {"train": days[year <= 2016], "val": days[(year >= 2017) & (year <= 2019)], "test": days[year >= 2020]}
    print({k: len(v) for k, v in split.items()}, flush=True)
    middle, spread = sun[split["train"]].mean(0), sun[split["train"]].std(0)
    sun = (sun - middle) / spread
    angle = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    season = np.stack([np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], 1).astype(np.float32)

    def batch(pick):
        past, known = zip(*(inputs(maps, sun, d) for d in pick))
        past = np.stack(past)
        base = past.reshape(len(pick), PAST, STEPS, LATS, LONS).mean(1)
        # Dividing by the day's own average level lets one network serve quiet and active years.
        level = base.mean((1, 2, 3), keepdims=True)
        extras = np.concatenate([np.stack(known), season[pick], np.log(level[:, :, 0, 0])], 1)
        return [torch.from_numpy(v.astype(np.float32)).to(DEVICE) for v in (past / level, extras, base, level)]

    area = torch.from_numpy(np.cos(np.radians(LAT)).astype(np.float32)).to(DEVICE)[:, None]
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def run(nets, pick):
        parts = []
        for s in range(0, len(pick), 64):
            past, extras, base, level = batch(pick[s:s + 64])
            parts.append((base + level * sum(n(past, extras) for n in nets) / len(nets)).clamp(min=0).cpu().numpy())
        return np.concatenate(parts)

    nets = []
    for seed in range(3):
        torch.manual_seed(seed)
        net = TecNet(PAST * 3 + 5).to(DEVICE)
        optim = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
        steps = len(split["train"]) // 32
        plan = torch.optim.lr_scheduler.OneCycleLR(optim, 1.5e-3, total_steps=args.epochs * steps)
        best, state = np.inf, None
        for epoch in range(args.epochs):
            net.train()
            for pick in rng.permutation(split["train"])[:steps * 32].reshape(steps, 32):
                past, extras, base, level = batch(pick)
                target = (torch.from_numpy(maps[pick]).to(DEVICE) - base) / level
                loss = (nn.functional.smooth_l1_loss(net(past, extras), target, reduction="none", beta=0.3) * area).mean()
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optim.step()
                plan.step()
            error = rms(run([net.eval()], split["val"]) - maps[split["val"]])
            if error < best:
                best, state = error, {k: v.detach().clone() for k, v in net.state_dict().items()}
            print(f"net {seed} epoch {epoch} val {error:.3f} TECU", flush=True)
        net.load_state_dict(state)
        nets.append(net.eval())
    torch.save([n.state_dict() for n in nets], OUT / "tecnet.pt")

    test = split["test"]
    truth = maps[test]
    forecast = simple_forecasts(maps, test) | {"network": run(nets, test)}
    stormy = table.ap_max.to_numpy()[test] >= 80  # at least one hour at Kp 6 or higher
    result = {"days": {k: len(v) for k, v in split.items()}, "storm_days_in_test": int(stormy.sum()), "rms_error": {}}
    for name, guess in forecast.items():
        error = guess - truth
        result["rms_error"][name] = {
            "world_tecu": round(rms(error), 2), "south_asia_tecu": round(rms(error, SOUTH_ASIA), 2),
            "south_asia_l1_delay_m": round(rms(error, SOUTH_ASIA) * METRES, 2),
            "south_asia_storm_days_tecu": round(rms(error[stormy], SOUTH_ASIA), 2) if stormy.any() else None,
            "south_asia_by_year": {int(y): round(rms(error[dates.year[test] == y], SOUTH_ASIA), 2) for y in sorted(set(dates.year[test]))}}
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    row, column = np.abs(LAT - 32.5).argmin(), np.abs(LON - 75).argmin()
    window = np.flatnonzero((dates[test] >= "2024-05-08") & (dates[test] < "2024-05-15"))
    hours = np.concatenate([dates[test[i]] + pd.to_timedelta(np.arange(STEPS) * 2, "h") for i in window]) if len(window) else []
    if len(window):
        for name, colour in (("measured", "k"), ("same as yesterday", "#9ecae1"), ("network", "#d94801")):
            source = truth if name == "measured" else forecast[name]
            axes[0].plot(hours, source[window][:, :, row, column].ravel() * METRES, color=colour, label=name)
        axes[0].set(title="Zenith delay near Islamabad (32.5 N, 75 E), May 2024 storm", ylabel="L1 delay (m)")
        axes[0].tick_params(axis="x", rotation=30)
        axes[0].legend(fontsize=8)
    gain = [np.sqrt(((forecast[n] - truth) ** 2).mean((0, 1))) for n in ("same as yesterday", "network")]
    picture = axes[1].imshow((gain[0] - gain[1]) * METRES, extent=(-180, 180, -88.75, 88.75), cmap="RdBu", vmin=-0.4, vmax=0.4, aspect="auto")
    axes[1].set(title="Error removed by the network, compared with yesterday's map (m)", xlabel="longitude", ylabel="latitude")
    figure.colorbar(picture, ax=axes[1])
    figure.tight_layout()
    figure.savefig(OUT / "tec.png", dpi=130)


if __name__ == "__main__":
    main()
