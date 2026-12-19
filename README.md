# NBA Prop Model (points + rebounds)

This tool estimates the chance that a player goes over or under a points or rebounds line.

It updates itself on GitHub every day:

| When (Eastern) | What happens |
|---|---|
| **3 AM** | Downloads last night's box scores, grades last night's predictions, and builds first projections for tonight. |
| **6 PM** | Re-runs tonight's projections with the latest injury report and point spreads. |

The results go to a private-link website. On that site you type in the line you see on Underdog or ParlayPlay. It then shows you:
- the over and under probability;
- recent hit rates;
- whether the pick beats your entry's break-even;
- the true combined chance for a multi-pick entry, including picks from the same game.

---

## One-time setup (about 15 minutes of clicking, then ~30–60 minutes of waiting)

1. **Create a GitHub account** at github.com if you don't have one.
2. **Create a new repository.**
   - Click **+ → New repository** and name it something like `nba-props`.
   - Choose **Public**. Free GitHub Pages hosting needs a public repo; a private repo needs GitHub Pro.
   - Don't add a README.
3. **Upload the files.**
   - On the new repo's page, click **uploading an existing file**.
   - Drag in *everything inside* the unzipped `nba-props` folder, including the hidden `.github` folder. On a Mac, press **Cmd+Shift+.** in Finder to show hidden files.
   - Commit.
   - Check that `.github/workflows/daily.yml` shows up in the repo. If it doesn't, the schedule won't run.
4. **Turn on the website.** Go to **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**.
5. **Let the robot save data.** Go to **Settings → Actions → General → Workflow permissions** and choose **Read and write permissions**. Save.
6. **Run the one-time setup.**
   - Go to the **Actions** tab and click **One-time setup (download history + backtest)**.
   - Click **Run workflow** and keep the defaults.
   - This job:
     - checks that ESPN's data still reads correctly;
     - downloads about two seasons of box scores;
     - grades the model on the last 45 days of games it hasn't seen;
     - publishes the site.
7. **Open the site.** Your address is `https://<your-username>.github.io/nba-props/`. It's also shown on the finished run in the Actions tab.

After this, the daily schedule runs on its own. You can also trigger it any time from **Actions → Daily update → Run workflow**.

> GitHub pauses scheduled jobs in repos with no activity for 60 days. The daily data commits count as activity, so this only matters in the offseason.

---

## Using the site

1. **Set your entry payout** in the right-hand box.
   - Enter what the app is paying, for example 2 picks at 3×.
   - For a flex entry, also enter the payouts for 1 or 2 misses.
   - The box shows the **break-even per pick**. For example, a 2-pick 3× entry needs each pick to hit about **57.7%** of the time just to break even.
2. **Type the app's line** into the *Line* box for any player.
   - The box starts at the model's own 50/50 line.
   - Lines you type are remembered for the day.
3. **Edge** is the better side's probability minus your break-even. Green means it clears break-even.
4. **+O / +U** adds a pick to the entry builder.
   - The builder simulates all of your picks together.
   - Two picks from the same game, like a star's over and his teammate's over, are *not* independent. The "with correlation" number accounts for that.
   - It also shows **expected return per $1**.
5. **Click a player** to see:
   - the full simulated distribution;
   - his last 15 games against the line;
   - why the projection moved (teammates out, back-to-back, Vegas team total).
6. **"Is the model honest?"** shows calibration: when the model said 70%, how often did it hit? Trust the model more as live results pile up.

### Why it doesn't pull Underdog/ParlayPlay lines automatically
Those apps don't offer a public data feed, and scraping them breaks their terms of service. Paid odds services exist (roughly $30–$100+/month) if you ever want lines pulled automatically. Instead, the model works out the probability for *every* possible line, so you only need to type in the number you see.

---

## How the model works

1. **Minutes.**
   - Starts from recent minutes, with recent games weighted more.
   - A coach's-decision DNP counts as 0 minutes.
   - On the second night of a back-to-back, minutes are trimmed 3%.
   - Players ruled out are removed and their minutes are spread over the rest of the team, up to a cap.
2. **Per-minute rates.** Points and rebounds per minute over the last 40 games, recent games weighted more, and pulled slightly toward the player's longer-run rate.
3. **Matchup.**
   - **Points** use tonight's Vegas implied team total compared with the team's normal scoring. This covers pace, opponent defense and matchup in one number.
   - **Rebounds** use how many rebounds the opponent allows per minute.
4. **Teammates out (6 PM run).** For each rotation player ruled out, the model looks at how this player's per-minute rate changed in past games without him. Small samples get pulled toward "no change."
5. **Simulation (3,000 games per player).** Each simulated game draws:
   - a final margin from the spread (blowouts cut starters' minutes);
   - a pace shock shared by everyone in the game;
   - the player's minutes;
   - a points or rebounds count.

   The counts use a distribution with realistic extra variance. Its variance is estimated from the data rather than assumed to follow a bell curve.
6. **Grading.**
   - Every morning, last night's final predictions are compared with what actually happened (`data/eval.csv`).
   - The backtest replays past dates using only data from before each date (`data/backtest.csv`).

Settings you can change are all in `props/config.py`, for example how much recent games count or how much blowouts cut minutes.

## Running it on your own computer (optional)

```bash
pip install -r requirements.txt
python -m props.run demo          # fake league, no internet; writes site/data/
python -m http.server -d site     # then open http://localhost:8000
python -m props.run check         # is ESPN reachable and parsing?
python -m props.run backfill --start 2024-10-22
python -m props.run backtest --days 45
python -m props.run morning       # or: evening
```

## Things to know

- **Data source.**
  - The data comes from ESPN's public site feeds, which aren't officially documented.
  - If ESPN changes its format, the run fails loudly and GitHub emails you rather than publishing bad numbers.
  - The fix is usually a small change in `props/espn.py`.
- **Tip-off timing.** GitHub can start scheduled runs 5–30+ minutes late, and games that tip before 6 PM (weekend matinees) only get the 3 AM projection. For a late injury, re-run **Daily update** by hand with mode `evening`.
- **Questionable players** are projected as if they play, and marked with a yellow tag. Only players listed **Out** are removed.
- **No model is a sure thing.** Expect a well-calibrated 60% pick to lose 4 times out of 10. The calibration panel is there so you can see whether the edges are real before you size up.
