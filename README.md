# tec-tomorrow

![Measured ionosphere map with Islamabad marked](pictures/cover.webp)

How much will the ionosphere delay GPS signals tomorrow?

The upper atmosphere is full of free electrons that slow down satellite navigation signals. The error can pass 10 metres near the equator when the Sun is active, and correction systems (SBAS) exist to remove it. This project forecasts the next day's world map of that delay and looks closely at South Asia, which lies under one of the two bands where the delay is largest.

![Delay near Islamabad during the May 2024 storm, and where the network helps](results/tec.png)

## Result

Trained on 2003-2016, settings chosen on 2017-2019, tested on 2020-2025 (2,177 days). Average error (RMSE):

| Method | World (TEC units) | South Asia (TEC units) | South Asia (metres on GPS L1) | South Asia, 63 storm days (TEC units) |
|---|---|---|---|---|
| Same as yesterday | 4.77 | 5.03 | 0.82 | 9.01 |
| Average of the last 3 days | 4.29 | 4.52 | 0.73 | 8.53 |
| **Network** | **3.51** | **3.80** | **0.62** | **6.88** |

South Asia by year, in TEC units:

| Method | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| Same as yesterday | 1.64 | 2.44 | 4.50 | 6.12 | 6.43 | 6.60 |
| Average of the last 3 days | 1.50 | 2.27 | 4.09 | 5.36 | 5.90 | 5.85 |
| **Network** | **1.34** | **1.88** | **3.40** | **4.44** | **4.98** | **5.01** |

What this shows:

- Over the whole world, the network's error is 26% below yesterday's map and 18% below the 3 day average. Over South Asia it is ahead in every test year.
- Averaging 3 days already beats copying yesterday. A forecast that is only compared with yesterday looks better than it is.
- The gain is largest along two bands on either side of the magnetic equator (dark blue in the figure), where the delay is largest and changes most from day to day.
- Storms are still hard. On 11 May 2024 the delay near Islamabad fell to about half of the day before. The network saw part of the drop, yesterday's map saw none of it, and the true value was lower than both.
- Errors grow with solar activity for every method: about 4 times larger in 2025 than in the quiet year 2020.

## How it works

- Input: the last 3 days of world maps (one every 2 hours), solar radio flux (F10.7), geomagnetic activity (ap) and the time of year. Only what is known before the day starts.
- Output: the 12 maps of the next day. The network predicts the change from the average of the last 3 days, so it starts from a sensible guess.
- The model is a small U-Net whose convolutions wrap around the globe at 180 degrees longitude. The forecast is the average of 3 networks.
- Errors are weighted by area, because map cells near the poles are small.

## Data

Both from [NASA SPDF](https://spdf.gsfc.nasa.gov/):

- Global TEC maps every 2 hours on a 2.5 by 5 degree grid, made by UPC for the International GNSS Service
- OMNI2 hourly solar and geomagnetic indices

One TEC unit delays the GPS L1 signal by 16.2 cm when the satellite is straight overhead.

## Run it

```
pip install -r requirements.txt
pytest
python tec.py
```

It downloads about 23 years of daily files and trains 3 networks. Use a GPU.
The full run took 48 minutes on Kaggle with a T4 GPU.

## Limits

- The input maps are the final versions, which are published days later. A live system would have to use rapid maps, which are less exact, so its error would be larger.
- The maps are themselves estimates, built from ground stations. Over oceans and other places with few stations they are partly interpolation, and the network is scored against that.
- The delay is for a satellite straight overhead. For a satellite low in the sky it can be about 3 times larger.
- This is a forecast of the average state on a coarse grid. It says nothing about scintillation, the fast flicker that makes receivers lose the signal, and it is not a certified correction.
