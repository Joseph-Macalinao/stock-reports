"""Stock briefing data: BUY / SELL / HOLD signals, S&P 500 scan, news, and pick tracking.

Run:  python3 morning.py            morning report (watchlist + S&P 500 scan + news + past pick results)
      python3 morning.py --evening  end-of-day report (today's moves + why, from headlines)
      python3 morning.py NVDA TSLA  morning report for custom tickers
      python3 morning.py --lookup DIS  one company for the app's Ask bar (writes site/lookups/DIS.json)
      python3 morning.py --test     self-check

Not financial advice. These are mechanical signals, not predictions.
"""
import csv
import datetime as dt
import io
import json
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
import pandas as pd
import yfinance as yf

# Edit this list to the companies you care about.
WATCHLIST = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "V",
             "UNH", "XOM", "COST", "WMT", "LLY", "AMD", "NFLX", "DIS", "KO", "SPY"]

FEEDS = {
    "WORLD": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "US": "https://news.google.com/rss/headlines/section/topic/NATION?hl=en-US&gl=US&ceid=US:en",
    "BUSINESS": "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en",
}
COMMENTARY_FEEDS = {  # market commentary for the "what the experts say" overview
    "CNBC Markets": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
}
SP500_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
HERE = os.path.dirname(os.path.abspath(__file__))
SP500_CACHE = os.path.join(HERE, "sp500.csv")
PICKS = os.path.join(HERE, "picks.csv")
SCAN_TOP = 8  # how many S&P 500 buys/sells to show
# Phone-app files. Locally they live in ./site; in the GitHub cloud refresh this script runs from the site repo itself.
SITE = os.path.join(HERE, "site") if os.path.isdir(os.path.join(HERE, "site")) else HERE
ANALYSIS = os.path.join(SITE, "analysis.json")  # the app's Self-analysis tab
CHARTS = os.path.join(SITE, "charts.json")      # 1y closes per ticker for the graphs
HOLDINGS = os.path.join(SITE, "holdings.json")  # tickers the user owns, edited from the phone app
SIGNALS = os.path.join(SITE, "signals.json")
NEWS = os.path.join(SITE, "news.json")          # top stories per ticker for the app's pop-out windows    # latest buy/sell/hold for the app's Live tab
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def load_holdings():
    """Tickers from holdings.json. It's written from the phone (untrusted): keep only valid-looking symbols."""
    try:
        with open(HOLDINGS) as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return []
    out = []
    for t in raw if isinstance(raw, list) else []:
        t = str(t).strip().upper().replace(".", "-")
        if TICKER_RE.match(t) and t not in out:
            out.append(t)
    return out[:50]


def rsi(closes, n=14):
    """Wilder's RSI of the last bar."""
    d = closes.diff().dropna()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    return 100.0 if loss == 0 else 100 - 100 / (1 + gain / loss)


def signal(price, sma50, sma200, r, leader=False, paused=False):
    """BUY = uptrend + 12-month momentum leader; SELL = bounce inside a downtrend.
    Chosen by a 5-year backtest (backtest.py): momentum leaders beat the average S&P 500 stock in every year tested,
    while buying dips had no edge and selling overheated (RSI > 75) stocks was wrong on average.
    paused: the market-weather filter (SPY below its 200-day average). Over 20 years it cut momentum's losses in
    crashes (2008: -0.8% -> +2.6%/month vs the market) and raised the years it beat the market from 12 to 14 of 21."""
    up = price > sma200 and sma50 > sma200
    down = price < sma200 and sma50 < sma200
    if up and leader:
        if paused:
            return "HOLD", "momentum leader, BUYs paused (market below its 200-day average)"
        return "BUY", "uptrend + 12-month momentum leader"
    if down and r > 55:
        return "SELL", "downtrend + bounce - exit into strength"
    if r > 75:
        return "HOLD", "running hot (RSI > 75) - hold, don't chase"
    if down:
        return "AVOID", "downtrend"
    if up and r < 40:
        return "HOLD", "uptrend, pulled back - fine to hold"
    return "HOLD", "no edge"


SHORT_DROP = -5.0  # %: a one-day drop this big inside an uptrend is a short-term BUY


def short_signal(c):
    """Short-term (about 1 week) swing signal for the app's Short-term view. Chosen by shortterm_backtest.py
    (S&P 500, 2016-2026, vs the average stock over the next week):
    BUY = 5%+ one-day drop inside an uptrend: +0.5%, right 53% of the time, 8 of 10 full years;
    SELL = sharp bounce (2-day RSI > 90) inside a downtrend: lagged by 0.26%, right 53%.
    Breakouts (20-day highs) lost money, so they're not used. No market-weather pause: both did better in weak markets.
    Thin edges: a slight tilt of the odds, not a sure thing."""
    if c is None or len(c) < 200:
        return None
    price, sma50, sma200 = c.iloc[-1], c.tail(50).mean(), c.tail(200).mean()
    day = (price / c.iloc[-2] - 1) * 100
    if price > sma200 and sma50 > sma200 and day <= SHORT_DROP:
        return "BUY", f"fell {day:.1f}% in a day inside an uptrend - sharp drops in healthy stocks tend to bounce a little within a week"
    if price < sma200 and sma50 < sma200 and rsi(c, 2) > 90:
        return "SELL", "sharp bounce inside a downtrend - these tend to fade within a week"
    return "HOLD", "no short-term setup"


SHORT_HOLD = 5  # trading days: the short-term view's ~1-week horizon


def short_review(data, days=20):
    """Replay short_signal over the last `days` trading days of every downloaded stock and score each setup over the
    next week (or to the latest close if a week hasn't passed yet). Nothing is logged: the signal uses only past closes."""
    spy = closes(data, "SPY")
    if spy is None or len(spy) < days + 2:
        return None
    rows = []
    for t in (data.columns.get_level_values(0).unique() if hasattr(data, "columns") else list(data)):
        c = closes(data, t)
        if t == "SPY" or c is None or len(c) < 201:
            continue
        sma200, day = c.rolling(200).mean(), c.pct_change() * 100
        for i in range(max(199, len(c) - days - 1), len(c) - 1):  # a setup at the latest close has no result yet
            if day.iloc[i] > SHORT_DROP and c.iloc[i] >= sma200.iloc[i]:
                continue  # can't be a setup; skip the slow check
            sig = short_signal(c.iloc[:i + 1])
            j = min(i + SHORT_HOLD, len(c) - 1)
            if not sig or sig[0] == "HOLD" or c.index[i] not in spy.index or c.index[j] not in spy.index:
                continue
            rows.append({"date": str(c.index[i].date()), "ticker": t, "action": sig[0], "days": j - i,
                         "ret": round(pick_return(sig[0], c.iloc[i], c.iloc[j]), 2),
                         "spy": round(pick_return(sig[0], spy[c.index[i]], spy[c.index[j]]), 2)})
    top = lambda key: [{x: r[x] for x in ("date", "ticker", "action", "ret")} for r in sorted(rows, key=key)[:3]]
    return {"since": str(spy.index[-days - 1].date()), "total": grade(rows),
            "buy": grade([r for r in rows if r["action"] == "BUY"]), "sell": grade([r for r in rows if r["action"] == "SELL"]),
            "open": sum(r["days"] < SHORT_HOLD for r in rows),
            "picks": [{x: r[x] for x in ("date", "ticker", "action", "ret", "spy", "days")} for r in rows],  # app's drill-down
            "best": top(lambda r: -r["ret"]), "worst": top(lambda r: r["ret"])}


def momentum(c):
    """12-1 momentum: return from 12 months ago to 1 month ago (skips the most recent month). None if too short."""
    return float(c.iloc[-22] / c.iloc[-253] - 1) if len(c) >= 253 else None


LEADER_PCT = 0.10  # watchlist/holdings: BUY if momentum is in the top 10% of uptrend S&P 500 stocks


def market_weather(data):
    """True if SPY is above its 200-day average (momentum BUYs on); None if SPY's prices are missing."""
    c = closes(data, "SPY")
    return None if c is None or len(c) < 200 else bool(c.iloc[-1] > c.tail(200).mean())


def momentum_leaders(data, names):
    """Rank uptrend S&P 500 stocks by 12-1 momentum.
    Returns ({ticker: momentum}, top-10% threshold, ranked list, BUYs paused?)."""
    scores = {}
    for t in names:
        c = closes(data, t)
        if c is None or len(c) < 253:
            continue
        if c.iloc[-1] > c.tail(200).mean() and c.tail(50).mean() > c.tail(200).mean():
            scores[t] = momentum(c)
    ranked = sorted(scores, key=scores.get, reverse=True)
    cut = scores[ranked[max(0, int(len(ranked) * LEADER_PCT) - 1)]] if ranked else float("inf")
    return scores, cut, ranked, market_weather(data) is False  # missing SPY data: keep BUYs on (noted in the report)


def print_weather(data):
    w = market_weather(data)
    c = closes(data, "SPY")
    if w is None:
        print("\n== MARKET WEATHER: unknown (SPY prices missing) - momentum BUYs left on ==")
    else:
        print(f"\n== MARKET WEATHER: SPY {c.iloc[-1]:.2f} vs 200-day average {c.tail(200).mean():.2f} -> "
              f"{'ABOVE: momentum BUYs on' if w else 'BELOW: momentum BUYs PAUSED (historically protects against momentum crashes)'} ==")


def sp500():
    """{ticker: (name, sector)}; falls back to the last saved copy if the download fails."""
    try:
        text = urllib.request.urlopen(SP500_URL, timeout=20).read().decode()
        with open(SP500_CACHE, "w") as f:
            f.write(text)
    except Exception:
        with open(SP500_CACHE) as f:
            text = f.read()
    return {r["Symbol"].replace(".", "-"): (r["Security"], r["GICS Sector"])
            for r in csv.DictReader(io.StringIO(text))}


def closes(data, t):
    try:
        c = data[t]["Close"].dropna()
        return c if len(c) else None
    except KeyError:
        return None


def analyze(data, tickers, leaders=None):
    """leaders: momentum_leaders() result; a ticker is a leader if its momentum reaches the top-10% cut."""
    rows = []
    for t in tickers:
        c = closes(data, t)
        if c is None or len(c) < 200:
            continue
        price, sma50, sma200, r = c.iloc[-1], c.tail(50).mean(), c.tail(200).mean(), rsi(c)
        mom = momentum(c)
        lead = bool(leaders) and mom is not None and mom >= leaders[1]
        action, why = signal(price, sma50, sma200, r, lead, paused=bool(leaders) and leaders[3])
        if mom is not None and action == "BUY":
            why += f" ({mom * 100:+.0f}% over the 12 months before last month)"
        rows.append((action, t, price, (price / c.iloc[-2] - 1) * 100, (price / c.iloc[-22] - 1) * 100, r, why))
    order = {"BUY": 0, "SELL": 1, "HOLD": 2, "AVOID": 3}
    return sorted(rows, key=lambda x: (order[x[0]], x[5]))


def print_table(rows, names=None):
    print(f"{'ACTION':6} {'TICKER':6} {'PRICE':>9} {'1D%':>6} {'1M%':>6} {'RSI':>5}  WHY")
    for a, t, p, d1, m1, r, why in rows:
        name = f" [{names[t][0]}, {names[t][1]}]" if names and t in names else ""
        print(f"{a:6} {t:6} {p:9.2f} {d1:6.1f} {m1:6.1f} {r:5.0f}  {why}{name}")


def headlines(url, n=5):
    """Top n titles from an RSS feed; a dead feed shouldn't kill the report."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        root = ET.fromstring(urllib.request.urlopen(req, timeout=15).read())
        return [i.findtext("title") for i in root.iter("item")][:n]
    except Exception as e:
        return [f"(feed unavailable: {e})"]


def news_links(t, n=3):
    """Latest stories on one stock from Yahoo Finance: title, https link, outlet, date. [] if none or the feed fails."""
    out = []
    try:
        for x in yf.Ticker(t).news[:n]:
            c = x["content"]
            url = ((c.get("canonicalUrl") or c.get("clickThroughUrl") or {}).get("url") or "")
            out.append({"title": c["title"], "url": url if url.startswith("https://") else "",
                        "source": (c.get("provider") or {}).get("displayName", ""), "date": (c.get("pubDate") or "")[:10]})
    except Exception:
        pass
    return out


def ticker_news(t, n=3):
    return [x["title"] for x in news_links(t, n)]


def save_news(tickers):
    """Top 3 stories per stock into news.json, for the app's pop-out windows (one entry per ticker, newest wins)."""
    try:
        with open(NEWS) as f:
            news = json.load(f)
    except (OSError, ValueError):
        news = {}
    for t in sorted(set(tickers)):
        items = news_links(t)
        if items:
            news[t] = items
    with open(NEWS, "w") as f:
        json.dump(news, f, separators=(",", ":"))


def print_news(tickers_with_label):
    for name, url in FEEDS.items():
        print(f"\n== {name} NEWS ==")
        for h in headlines(url):
            print(f"  - {h}")
    for t, label in tickers_with_label:
        print(f"\n== {t} ({label}) headlines ==")
        for h in ticker_news(t) or ["(none found)"]:
            print(f"  - {h}")


def analyst_view(t, days=30):
    """Wall Street analysts on one stock (from Yahoo Finance): rating counts, price targets, recent rating changes.
    Returns text lines, or [] for funds/ETFs and stocks without coverage."""
    tk, lines = yf.Ticker(t), []
    try:
        r = tk.recommendations_summary
        r = r[r["period"] == "0m"].iloc[0]
        buy, hold, sell = int(r["strongBuy"] + r["buy"]), int(r["hold"]), int(r["sell"] + r["strongSell"])
        if buy + hold + sell:
            lines.append(f"ratings: {buy} Buy / {hold} Hold / {sell} Sell ({buy + hold + sell} analysts)")
    except Exception:
        pass
    try:
        pt = tk.analyst_price_targets
        if pt and pt.get("mean") and pt.get("current"):
            lines.append(f"price targets: average ${pt['mean']:.2f} ({(pt['mean'] / pt['current'] - 1) * 100:+.0f}% vs ${pt['current']:.2f}), "
                         f"range ${pt['low']:.2f}-${pt['high']:.2f}")
    except Exception:
        pass
    try:
        ud = tk.upgrades_downgrades
        idx = ud.index.tz_localize(None) if getattr(ud.index, "tz", None) else ud.index
        recent = ud[idx >= pd.Timestamp.now() - pd.Timedelta(days=days)]
        moves = {"up": "UPGRADE", "down": "DOWNGRADE", "init": "new coverage"}
        key = recent[recent["Action"].isin(moves)]  # real rating changes first, then target changes
        rows = pd.concat([key, recent[~recent["Action"].isin(moves)]]).head(4)
        for d, x in rows.iterrows():
            what = moves.get(x["Action"], f"{x.get('priceTargetAction', '') or 'kept'} target")
            tgt = f", target ${x['currentPriceTarget']:.0f}" if x.get("currentPriceTarget") else ""
            lines.append(f"{d:%b %-d}: {x['Firm']} {what} -> {x['ToGrade']}{tgt}")
        if len(recent) > len(rows):
            ups, downs = (recent["Action"] == "up").sum(), (recent["Action"] == "down").sum()
            lines.append(f"(last {days} days: {len(recent)} analyst actions, {ups} upgrades, {downs} downgrades)")
    except Exception:
        pass
    return lines


def print_experts(tickers_with_label):
    """'What the experts say' inputs for the user's stocks and the day's standouts."""
    print("\n== WHAT THE ANALYSTS SAY (Yahoo Finance consensus; funds have none) ==")
    seen = set()
    for t, label in tickers_with_label:
        if t in seen:
            continue
        seen.add(t)
        lines = analyst_view(t)
        print(f"  {t} ({label}): " + ("; ".join(lines) if lines else "no analyst coverage"))


def print_commentary(n=8):
    """Market commentary headlines with summaries, for the morning's expert overview."""
    for name, url in COMMENTARY_FEEDS.items():
        print(f"\n== MARKET COMMENTARY: {name} ==")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            for i in list(ET.fromstring(urllib.request.urlopen(req, timeout=15).read()).iter("item"))[:n]:
                desc = re.sub(r"<[^>]+>", "", i.findtext("description") or "").strip()
                print(f"  - {i.findtext('title')}" + (f" :: {desc[:200]}" if desc else ""))
        except Exception as e:
            print(f"  (feed unavailable: {e})")


def load_picks():
    if not os.path.exists(PICKS):
        return []
    with open(PICKS) as f:
        return list(csv.DictReader(f))


def save_picks(today, picks):
    """Replace today's rows so re-running the same day doesn't double-count."""
    rows = [r for r in load_picks() if r["date"] != today]
    rows += [{"date": today, "ticker": t, "action": a, "price": f"{p:.2f}"} for a, t, p in picks]
    with open(PICKS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "ticker", "action", "price"])
        w.writeheader()
        w.writerows(rows)


def pick_return(action, then, now):
    """% gained by following the pick: a SELL 'wins' when the price falls."""
    change = (now / then - 1) * 100
    return change if action == "BUY" else -change


def print_track_record(data, today, days=30):
    cutoff = (dt.date.fromisoformat(today) - dt.timedelta(days=days)).isoformat()
    past = [r for r in load_picks() if cutoff <= r["date"] < today]
    print(f"\n== PAST PICKS (last {days} days, before today) ==")
    if not past:
        print("  (no history yet - results appear from tomorrow on)")
        return
    results = []
    for r in past:
        c = closes(data, r["ticker"])
        if c is None:
            continue
        ret = pick_return(r["action"], float(r["price"]), c.iloc[-1])
        results.append(ret)
        print(f"  {r['date']} {r['action']:4} {r['ticker']:6} at {float(r['price']):9.2f} -> now {c.iloc[-1]:9.2f}  "
              f"result {ret:+.1f}%")
    if results:
        wins = sum(x > 0 for x in results)
        print(f"  SUMMARY: {wins}/{len(results)} picks right ({wins / len(results):.0%}), "
              f"average result {sum(results) / len(results):+.1f}%")


def grade(rows):
    """Scored picks -> {n, hit (% right), avg (% result), vs_spy (avg % better than the same bet on SPY)}."""
    if not rows:
        return None
    n = len(rows)
    return {"n": n, "hit": round(sum(r["ret"] > 0 for r in rows) / n * 100), "avg": round(sum(r["ret"] for r in rows) / n, 2),
            "vs_spy": round(sum(r["ret"] - r["spy"] for r in rows) / n, 2)}


def lessons(scored):
    """Rule-of-thumb read of this month's results: what to change in the approach. Mechanical; the evening report adds Claude's own."""
    g = grade(scored)
    if not g:
        return ["No picks scored yet this month."]
    out = []
    if g["n"] < 30:
        out.append(f"Only {g['n']} picks scored so far: too few to trust a pattern. Keep the rules as they are and judge again at 30+.")
    for a in ("BUY", "SELL"):
        x = grade([r for r in scored if r["action"] == a])
        if x and x["n"] >= 5 and x["hit"] < 45:
            out.append(f"{a} picks are right only {x['hit']}% of the time ({x['n']} picks, average {x['avg']:+.1f}%): "
                       f"make the {a} rules stricter or show fewer {a}s.")
        elif x and x["n"] >= 5 and x["hit"] >= 60:
            out.append(f"{a} picks are working ({x['hit']}% right, average {x['avg']:+.1f}%): keep them.")
    if g["n"] >= 10 and g["vs_spy"] < -0.5:
        out.append(f"Picks trail the same bet on the whole S&P 500 by {-g['vs_spy']:.1f}% on average: the signals add nothing "
                   "over the market right now. Weight the market-weather filter more.")
    elif g["n"] >= 10 and g["vs_spy"] > 0.5:
        out.append(f"Picks beat the same bet on the S&P 500 by {g['vs_spy']:.1f}% on average: the stock choice is adding value.")
    days = sorted({r["date"] for r in scored})
    if len(days) >= 6:  # recent days vs earlier: is it getting better or worse?
        old, new = grade([r for r in scored if r["date"] < days[-3]]), grade([r for r in scored if r["date"] >= days[-3]])
        if new["hit"] <= old["hit"] - 15:
            out.append(f"Getting worse: {new['hit']}% right in the last 3 pick days vs {old['hit']}% before. Check what changed in the market.")
        elif new["hit"] >= old["hit"] + 15:
            out.append(f"Getting better: {new['hit']}% right in the last 3 pick days vs {old['hit']}% before.")
    repeats = {}
    for r in sorted(scored, key=lambda r: r["date"]):
        repeats.setdefault((r["ticker"], r["action"]), []).append(r)
    for (t, a), rs in sorted(repeats.items()):
        if len(rs) >= 2 and rs[-1]["ret"] < 0:
            out.append(f"{a} {t} was picked on {len(rs)} days and is going the wrong way ({rs[-1]['ret']:+.1f}% since the latest): "
                       "don't keep re-picking a stock that's moving against the signal.")
    return out


def self_analysis(data, today):
    """Score every pick since the 1st of the month against the latest close, by day, by week and for the month.
    Writes analysis.json for the app and returns it."""
    month, spy = today[:8] + "01", closes(data, "SPY")
    scored = []
    for r in load_picks():
        c = closes(data, r["ticker"])
        if r["date"] < month or c is None or spy is None:
            continue
        before = spy[spy.index.date < dt.date.fromisoformat(r["date"])]  # pick price is the prior close: same for SPY
        if len(before):
            scored.append({**r, "ret": round(pick_return(r["action"], float(r["price"]), c.iloc[-1]), 2),
                           "spy": round(pick_return(r["action"], float(before.iloc[-1]), float(spy.iloc[-1])), 2)})
    by = lambda key: [{"label": k, **grade(rs), "picks": [{x: r[x] for x in ("date", "ticker", "action", "ret", "spy")} for r in rs]}
                      for k, rs in sorted(group(scored, key).items())]
    out = {"updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "month": month[:7],
           "as_of": str(spy.index[-1].date()) if spy is not None else today,
           "total": grade(scored), "buy": grade([r for r in scored if r["action"] == "BUY"]),
           "sell": grade([r for r in scored if r["action"] == "SELL"]),
           "days": by(lambda r: r["date"]),
           "weeks": by(lambda r: (dt.date.fromisoformat(r["date"]) - dt.timedelta(days=dt.date.fromisoformat(r["date"]).weekday())).isoformat()),
           "best": sorted(scored, key=lambda r: -r["ret"])[:3], "worst": sorted(scored, key=lambda r: r["ret"])[:3],
           "lessons": lessons(scored), "short": short_review(data)}
    with open(ANALYSIS, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    return out


def group(rows, key):
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def print_self_analysis(a):
    pct = lambda g: f"{g['hit']}% right of {g['n']}, average {g['avg']:+.1f}%, vs same bet on SPY {g['vs_spy']:+.1f}%" if g else "none"
    print(f"\n== SELF ANALYSIS (picks since {a['month']}-01, scored to the {a['as_of']} close) ==")
    print(f"  MONTH: {pct(a['total'])}\n  BUYS:  {pct(a['buy'])}\n  SELLS: {pct(a['sell'])}")
    for w in a["weeks"]:
        print(f"  week of {w['label']}: {pct(w)}")
    for d in a["days"]:
        print(f"  {d['label']}: {pct(d)}")
    st = a.get("short")
    if st:
        print(f"  SHORT-TERM SETUPS (app's Short-term view, replayed: every S&P 500 setup since {st['since']}, "
              f"each scored over the next {SHORT_HOLD} trading days; {st['open']} still inside their week, scored to the latest close)")
        print(f"    ALL:   {pct(st['total'])}\n    BUYS:  {pct(st['buy'])}\n    SELLS: {pct(st['sell'])}")
        print("    backtest expectation: BUY +0.5% vs the market, right 53%; SELL lags the market 0.26%, right 53%")
        for k in ("best", "worst"):
            print(f"    {k}: " + ", ".join(f"{r['action']} {r['ticker']} {r['date']} {r['ret']:+.1f}%" for r in st[k]))
    print("  RULE-OF-THUMB LESSONS:")
    for x in a["lessons"]:
        print(f"   - {x}")


def chart_series(data, tickers):
    """{ticker: graph data}: last year of daily closes, the past week hourly, the latest day in 5-minute steps."""
    charts, tickers = {}, sorted(set(tickers))
    try:  # hourly prices so the 1-week chart is smooth; charts still work without them
        hourly = yf.download(tickers, period="5d", interval="1h", auto_adjust=True, progress=False, group_by="ticker")
    except Exception:
        hourly = {}
    try:  # 5-minute prices for the latest trading day: the 1-day chart
        intraday = yf.download(tickers, period="1d", interval="5m", auto_adjust=True, progress=False, group_by="ticker")
    except Exception:
        intraday = {}
    for t in tickers:
        c = closes(data, t)
        if c is not None and len(c) > 1:
            charts[t] = {"date": str(c.index[-1].date()), "close": [round(float(x), 2) for x in c.tail(252)],
                         "dates": [str(x.date()) for x in c.tail(252).index]}  # for the hover date on 1W/3M/1Y
            w = closes(hourly, t)
            if w is not None and len(w) > 1:
                charts[t]["week"] = [round(float(x), 2) for x in w]
                charts[t]["week_t"] = [x.strftime("%Y-%m-%d %H:%M") for x in w.index]  # exchange-local time
            d = closes(intraday, t)
            prev = c[c.index.date < d.index[-1].date()] if d is not None and len(d) > 1 else []
            if len(prev):  # 1-day change is measured from the previous session's close, like a broker app
                charts[t]["day"] = [round(float(x), 2) for x in d]
                charts[t]["day_prev"] = round(float(prev.iloc[-1]), 2)
    return charts


def save_charts(data, tickers):
    """Merge each ticker's graph data into charts.json (one entry per ticker, newest wins)."""
    try:
        with open(CHARTS) as f:
            charts = json.load(f)
    except (OSError, ValueError):
        charts = {}
    charts.update(chart_series(data, tickers))
    os.makedirs(os.path.dirname(CHARTS), exist_ok=True)
    with open(CHARTS, "w") as f:
        json.dump(charts, f, separators=(",", ":"))


ALERT_PCT = 7.0         # any pick in the last 30 days this far up/down since picked
ALERT_RECENT_PCT = 4.0  # yesterday's picks: lower bar, catches sharp moves early


def pick_alerts(picks, price_now, today, days=30):
    """Picks that went extremely right or wrong. One entry per (ticker, action), judged from its first pick.

    picks: rows from picks.csv; price_now: {ticker: latest price}. Returns [(row, result%, reason)].
    """
    cutoff = (dt.date.fromisoformat(today) - dt.timedelta(days=days)).isoformat()
    first = {}
    for r in sorted(picks, key=lambda r: r["date"]):
        if cutoff <= r["date"] < today and r["ticker"] in price_now:
            first.setdefault((r["ticker"], r["action"]), r)
    last_day = max((r["date"] for r in first.values()), default=None)  # most recent earlier pick day
    out = []
    for r in first.values():
        ret = pick_return(r["action"], float(r["price"]), price_now[r["ticker"]])
        if abs(ret) >= ALERT_PCT:
            out.append((r, ret, f"{ret:+.1f}% since picked on {r['date']}"))
        elif r["date"] == last_day and abs(ret) >= ALERT_RECENT_PCT:
            out.append((r, ret, f"{ret:+.1f}% since yesterday's pick"))
    return sorted(out, key=lambda x: -abs(x[1]))


def print_alerts(data, today, include_today=False):
    picks = load_picks()
    if include_today:  # evening: this morning's picks count as the most recent
        today = (dt.date.fromisoformat(today) + dt.timedelta(days=1)).isoformat()
    now = {}
    for t in {r["ticker"] for r in picks}:
        c = closes(data, t)
        if c is not None:
            now[t] = float(c.iloc[-1])
    alerts = pick_alerts(picks, now, today)
    print(f"\n== PICK ALERTS (picks up/down {ALERT_PCT:.0f}%+, or {ALERT_RECENT_PCT:.0f}%+ for the latest picks) ==")
    if not alerts:
        print("  (none - no extreme moves; do not invent alerts)")
    for r, ret, why in alerts:
        verdict = "BIG WIN" if ret > 0 else "BIG LOSS"
        print(f"  {verdict}: {r['action']} {r['ticker']} at {float(r['price']):.2f} -> {now[r['ticker']]:.2f}  ({why})")
    return alerts


def download(tickers, period):
    return yf.download(sorted(set(tickers)), period=period, auto_adjust=True, progress=False,
                       group_by="ticker", threads=True)


def scan_sp500(data, names, exclude, leaders):
    scan = [r for r in analyze(data, list(names), leaders) if r[1] not in exclude]
    rank = {t: i for i, t in enumerate(leaders[2])}
    buys = sorted([r for r in scan if r[0] == "BUY"], key=lambda r: rank.get(r[1], 1e9))[:SCAN_TOP]  # strongest first
    sells = sorted([r for r in scan if r[0] == "SELL"], key=lambda r: -r[5])[:SCAN_TOP]  # most overbought first
    return buys, sells, sum(r[0] == "BUY" for r in scan), sum(r[0] == "SELL" for r in scan)


def morning(watchlist):
    names = sp500()
    today = dt.date.today().isoformat()
    past = {r["ticker"] for r in load_picks()}
    holdings = load_holdings()
    data = download(list(names) + watchlist + holdings + list(past) + ["SPY"], "2y")  # 2y: momentum needs 13 months
    leaders = momentum_leaders(data, names)

    print_weather(data)
    print("\n== YOUR HOLDINGS (stocks the user owns: advise hold / add / trim / sell for each) ==")
    hold_rows = analyze(data, holdings, leaders)
    print_table(hold_rows, names) if hold_rows else print("  (none added yet)")
    for t in set(holdings) - {r[1] for r in hold_rows}:
        print(f"  {t}: not enough price history for signals (new listing or unknown ticker)")

    print("\n== YOUR WATCHLIST ==")
    watch_rows = analyze(data, watchlist, leaders)
    print_table(watch_rows, names)

    buys, sells, nb, ns = scan_sp500(data, names, watchlist, leaders)
    print(f"\n== S&P 500 SCAN (BUY = top {SCAN_TOP} 12-month momentum leaders in an uptrend; SELL = downtrend bounces; "
          f"outside your watchlist, {nb} BUY and {ns} SELL signals total) ==")
    print_table(buys + sells, names)

    picks = [r for r in watch_rows + buys + sells if r[0] in ("BUY", "SELL")]
    print_alerts(data, today)
    print_track_record(data, today)
    save_picks(today, [(a, t, p) for a, t, p, *_ in picks])
    save_charts(data, watchlist + holdings + [t for _, t, *_ in picks])
    save_news(watchlist + holdings + [t for _, t, *_ in picks])
    pick_set = {t for _, t, *_ in picks}
    print_news([(t, "HOLDING") for t in holdings if t not in pick_set] + [(t, a) for a, t, *_ in picks])
    print_experts([(t, "YOU OWN") for t in holdings] + [(t, a) for a, t, *_ in picks])
    print_commentary()
    print("\nSignals use the last close. Not financial advice - check news/earnings before acting.")


def evening(watchlist):
    names = sp500()
    today = dt.date.today().isoformat()
    holdings = load_holdings()
    data = download(list(names) + watchlist + holdings + [r["ticker"] for r in load_picks()] + ["SPY"], "2y")  # momentum + charts
    leaders = momentum_leaders(data, names)

    def day_moves(tickers):
        out = []
        for t in tickers:
            c = closes(data, t)
            if c is not None and len(c) >= 2:
                out.append((t, c.iloc[-1], (c.iloc[-1] / c.iloc[-2] - 1) * 100))
        return out

    last = closes(data, "SPY")
    print(f"== CLOSE OF {last.index[-1].date() if last is not None else today} ==")
    print("\n== YOUR HOLDINGS TODAY (stocks the user owns: how they did, why, and hold / add / trim / sell) ==")
    hold_moves = sorted(day_moves(holdings), key=lambda x: -abs(x[2]))
    for t, p, ch in hold_moves:
        sig = analyze(data, [t], leaders)
        print(f"  {t:6} {p:9.2f} {ch:+6.1f}%  signal {sig[0][0] + ' (' + sig[0][6] + ')' if sig else 'n/a'}  {names.get(t, ('',))[0]}")
    if not holdings:
        print("  (none added yet)")
    print("\n== YOUR WATCHLIST TODAY (biggest moves first) ==")
    watch = sorted(day_moves(watchlist), key=lambda x: -abs(x[2]))
    for t, p, ch in watch:
        print(f"  {t:6} {p:9.2f} {ch:+6.1f}%  {names.get(t, ('',))[0]}")
    sp = sorted(day_moves([t for t in names if t not in watchlist]), key=lambda x: x[2])
    print("\n== S&P 500 BIGGEST LOSERS ==")
    for t, p, ch in sp[:5]:
        print(f"  {t:6} {p:9.2f} {ch:+6.1f}%  {names[t][0]} ({names[t][1]})")
    print("\n== S&P 500 BIGGEST GAINERS ==")
    for t, p, ch in sp[::-1][:5]:
        print(f"  {t:6} {p:9.2f} {ch:+6.1f}%  {names[t][0]} ({names[t][1]})")

    print_alerts(data, today, include_today=True)
    print("\n== TODAY'S PICKS SO FAR ==")
    todays = [r for r in load_picks() if r["date"] == today]
    for r in todays:
        c = closes(data, r["ticker"])
        if c is not None:
            print(f"  {r['action']:4} {r['ticker']:6} picked at {float(r['price']):.2f} (prior close) -> "
                  f"{c.iloc[-1]:.2f}  result {pick_return(r['action'], float(r['price']), c.iloc[-1]):+.1f}%")
    if not todays:
        print("  (no picks logged this morning)")

    # Explain the movers: any watchlist stock moving 2%+, plus top 3 S&P losers and gainers.
    movers = [(t, f"{ch:+.1f}%") for t, _, ch in watch if abs(ch) >= 2][:6]
    movers += [(t, f"{ch:+.1f}%") for t, _, ch in sp[:3] + sp[::-1][:3]]
    ah = print_after_hours(names, set(watchlist) | set(holdings))
    save_charts(data, watchlist + holdings + [t for t, _, _ in sp[:5] + sp[::-1][:5]])
    save_news(watchlist + holdings + [t for t, _, _ in sp[:5] + sp[::-1][:5]])
    seen = {t for t, _ in movers}
    ah = [(t, label) for t, label in ah if t not in seen]
    seen |= {t for t, _ in ah}
    print_news([(t, f"HOLDING {ch:+.1f}%") for t, _, ch in hold_moves if t not in seen] + ah + movers)
    print_experts([(t, "YOU OWN") for t in holdings] + ah + movers)
    print_self_analysis(self_analysis(data, today))


AH_STEEP = 3.0       # S&P 500 after-hours move worth flagging
AH_STEEP_MINE = 2.0  # lower bar for the watchlist and holdings


def after_hours_moves(prices):
    """{ticker: (close, latest, pct)} for a 5-minute prepost series per ticker: latest after-hours vs 4pm close."""
    out = {}
    for t, s in prices.items():
        s = s.dropna()
        reg = s[[x.time() < dt.time(16) for x in s.index]]
        post = s[[x.time() >= dt.time(16) for x in s.index]]
        if len(reg) and len(post):
            close, last = float(reg.iloc[-1]), float(post.iloc[-1])
            out[t] = (close, last, (last / close - 1) * 100)
    return out


def print_after_hours(names, mine):
    """Steep after-hours moves (needs the run to be after 4pm ET). Returns [(ticker, label)] for news lookup."""
    tickers = sorted(set(names) | set(mine))
    try:
        d = yf.download(tickers, period="1d", interval="5m", prepost=True, progress=False, group_by="ticker", threads=True)
        moves = after_hours_moves({t: d[t]["Close"] for t in tickers if t in d.columns.get_level_values(0)})
    except Exception as e:
        print(f"\n== AFTER-HOURS MOVES ==\n  (after-hours data unavailable: {e})")
        return []
    steep = [(t, *v) for t, v in moves.items() if abs(v[2]) >= (AH_STEEP_MINE if t in mine else AH_STEEP)]
    ups = sorted([m for m in steep if m[3] > 0], key=lambda m: -m[3])[:5]
    downs = sorted([m for m in steep if m[3] < 0], key=lambda m: m[3])[:5]
    mine_steep = [m for m in steep if m[0] in mine and m not in ups + downs]
    print(f"\n== AFTER-HOURS MOVES (latest vs 4pm ET close; steep = {AH_STEEP:.0f}%+, or {AH_STEEP_MINE:.0f}%+ for "
          f"watchlist/holdings; checked {len(moves)} stocks) ==")
    if not steep:
        print("  (no steep after-hours moves)")
    for title, rows in [("STEEP INCREASES", ups), ("STEEP DROPS", downs), ("YOUR STOCKS / WATCHLIST", mine_steep)]:
        if rows:
            print(f"  {title}:")
            for t, close, last, pct in rows:
                tag = " [YOU OWN THIS]" if t in mine and t not in WATCHLIST else ""
                print(f"    {t:6} close {close:9.2f} -> after-hours {last:9.2f} {pct:+6.1f}%  {names.get(t, ('',))[0]}{tag}")
    return [(t, f"AFTER-HOURS {pct:+.1f}%") for t, _, _, pct in ups + downs + mine_steep]


# ---------------- Every-2-hours watch + pre-close (stocks the user owns) ----------------
# Only truly extreme moves (user asked: "only if something crazy is happening"). From 5 years of S&P 500 data:
# a 10%+ day happens about once every 2-3 years for a typical stock; SPY -5% days about once every 1-2 years.
WATCH_MOVE = 10.0    # % move since yesterday's close (incl. pre/after-hours) = critical
WATCH_FAST = 7.0     # % move within the last 2 hours = critical
WATCH_MARKET = 5.0   # S&P 500 (SPY) down this much today = critical for everything
WATCH_REPEAT = 5.0   # re-alert the same day only if the move grows by this many more points
WATCH_STATE = os.path.join(HERE, "watch_state.json")  # what was already emailed today (kept off the public site)
APP_URL = "https://joseph-macalinao.github.io/stock-reports/"
EASTERN = "America/New_York"  # not "ET": that name is xml.etree.ElementTree here


def now_et():
    return pd.Timestamp.now(tz=EASTERN)


def next_earnings(t):
    """Next earnings time (Eastern) or None. ETFs like SPY have none."""
    try:
        d = yf.Ticker(t).get_earnings_dates(limit=6)
        future = [i for i in d.index if i >= now_et() - pd.Timedelta(hours=12)]
        return min(future).tz_convert(EASTERN) if future else None
    except Exception:
        return None


def earnings_note(ts, now):
    """'after the close today' / 'before the open tomorrow' / None, for an earnings time `ts` (Eastern)."""
    if ts is None:
        return None
    today = now.normalize()
    nxt = today + pd.offsets.BDay(1)  # next weekday (ignores market holidays)
    when = "after the close" if ts.hour >= 16 else "before the open" if ts.hour < 10 else "during the day"
    if ts.normalize() == today and (ts > now or ts.hour >= 16):
        return f"earnings {when} today ({ts:%b %-d %-I:%M %p} ET)"
    if ts.normalize() == nxt.normalize() and ts.hour < 10:
        return f"earnings before the open tomorrow ({ts:%b %-d %-I:%M %p} ET)"
    return None


def live_moves(tickers, now):
    """{ticker: dict(prev_close, last, day %, 2-hour %, time)} using 5-minute prices incl. pre/after-hours."""
    tickers = sorted(set(tickers))
    daily = yf.download(tickers, period="10d", auto_adjust=True, progress=False, group_by="ticker")
    intr = yf.download(tickers, period="5d", interval="5m", prepost=True, auto_adjust=True, progress=False, group_by="ticker")
    out = {}
    for t in tickers:
        d, s = closes(daily, t), closes(intr, t)
        if d is None or s is None:
            continue
        prev = d[[x.date() < now.date() for x in d.index]]
        if not len(prev):
            continue
        s = s.tz_convert(EASTERN) if s.index.tz else s.tz_localize(EASTERN)
        last, prev_close = float(s.iloc[-1]), float(prev.iloc[-1])
        ago = s[s.index <= s.index[-1] - pd.Timedelta(hours=2)]
        out[t] = {"prev_close": prev_close, "last": last, "day": (last / prev_close - 1) * 100,
                  "fast": (last / float(ago.iloc[-1]) - 1) * 100 if len(ago) else 0.0, "time": s.index[-1]}
    return out


def watch_alerts(holdings, moves, earnings, sent, now):
    """Decide what to email. `sent` = {key: level already emailed today}; re-alert only if a move grows 5+ points.
    Returns (alerts, new_sent)."""
    alerts, new = [], dict(sent)
    def fire(key, level, **a):
        if key not in sent or level >= sent[key] + WATCH_REPEAT:
            alerts.append(a)
            new[key] = level
    spy = moves.get("SPY")
    if spy and spy["day"] <= -WATCH_MARKET:
        fire("MARKET:day", abs(spy["day"]), ticker="SPY", kind="drop",
             title=f"The whole market is down {spy['day']:+.1f}% today", detail="Broad selloffs hit almost every stock.")
    for t in holdings:
        m_ = moves.get(t)
        if m_ and abs(m_["day"]) >= WATCH_MOVE:
            fire(f"{t}:day", abs(m_["day"]), ticker=t, kind="drop" if m_["day"] < 0 else "jump",
                 title=f"{t} is {m_['day']:+.1f}% since yesterday's close",
                 detail=f"${m_['prev_close']:.2f} -> ${m_['last']:.2f} as of {m_['time']:%-I:%M %p} ET")
        elif m_ and abs(m_["fast"]) >= WATCH_FAST:
            fire(f"{t}:fast", abs(m_["fast"]), ticker=t, kind="drop" if m_["fast"] < 0 else "jump",
                 title=f"{t} moved {m_['fast']:+.1f}% in the last 2 hours",
                 detail=f"Now ${m_['last']:.2f} ({m_['day']:+.1f}% on the day) as of {m_['time']:%-I:%M %p} ET")
    return alerts, new  # earnings aren't "crazy" on their own: the 2pm pre-close report covers them


def alert_email(alerts, signals_by_ticker):
    """Subject line, then a small HTML email (inline styles; email clients drop <style>)."""
    esc = lambda x: str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    color = {"drop": "#dc2626", "jump": "#16a34a", "event": "#d97706"}
    first = alerts[0]
    subject = f"🚨 Action may be required: {first['title']}" + (f" (+{len(alerts) - 1} more)" if len(alerts) > 1 else "")
    cards = []
    for a in alerts:
        sig = signals_by_ticker.get(a["ticker"])
        news = "".join(f"<li>{esc(h)}</li>" for h in ticker_news(a["ticker"], 3)) or "<li>No recent headlines</li>"
        cards.append(f"""<div style="border:1px solid #e2e8f0;border-left:4px solid {color[a['kind']]};border-radius:8px;padding:14px 16px;margin:0 0 12px;">
<div style="font-size:16px;font-weight:700;color:#0f172a;">{esc(a['title'])}</div>
<div style="font-size:14px;color:#334155;margin-top:4px;">{esc(a['detail'])}</div>
<div style="font-size:14px;color:#334155;margin-top:6px;"><b>Current signal:</b> {esc(sig['action'] + ' - ' + sig['why']) if sig else 'n/a'}</div>
<ul style="font-size:13px;color:#475569;margin:8px 0 0;padding-left:18px;">{news}</ul>
<a href="https://finance.yahoo.com/quote/{esc(a['ticker'])}" style="font-size:13px;color:#2563eb;">{esc(a['ticker'])} on Yahoo Finance ↗</a></div>""")
    html = f"""<html><body style="margin:0;background:#f1f5f9;font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;">
<div style="max-width:600px;margin:0 auto;padding:20px 12px;"><div style="background:#fff;border-radius:12px;padding:20px;">
<div style="font-size:12px;letter-spacing:2px;color:#94a3b8;text-transform:uppercase;">Stock watch · {now_et():%a %b %-d, %-I:%M %p} ET</div>
<div style="font-size:20px;font-weight:700;color:#0f172a;margin:6px 0 14px;">Action may be required on your stocks</div>
{''.join(cards)}
<div style="font-size:13px;color:#64748b;margin-top:8px;">Open the <a href="{APP_URL}" style="color:#2563eb;">app</a> for charts, or ask Claude from the app's Ask box. Mechanical alerts, not financial advice.</div>
</div></div></body></html>"""
    return subject, html


def watch():
    """Every-2-hours check. Prints 'subject' + HTML email only when something is critical (nothing otherwise).
    Writes watch_state.pending.json; daily.sh-style wrapper commits it after the email is sent."""
    holdings = [t for t in load_holdings()]
    if not holdings:
        return
    now = now_et()
    try:
        with open(WATCH_STATE) as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    sent = st.get("sent", {}) if st.get("date") == str(now.date()) else {}
    moves = live_moves(holdings + ["SPY"], now)
    alerts, new = watch_alerts(holdings, moves, {}, sent, now)
    with open(WATCH_STATE.replace(".json", ".pending.json"), "w") as f:
        json.dump({"date": str(now.date()), "sent": new}, f)
    if alerts:
        try:
            with open(SIGNALS) as f:
                sig = {r["ticker"]: r for r in json.load(f).get("holdings", [])}
        except (OSError, ValueError):
            sig = {}
        subject, html = alert_email(alerts, sig)
        print(subject)
        print(html)


def preclose():
    """Data for the 2pm pre-close report: will the user's stocks make big after-hours moves?"""
    holdings = load_holdings()
    now = now_et()
    print(f"== PRE-CLOSE CHECK, {now:%a %b %-d %-I:%M %p} ET (regular trading ends 4:00 PM ET) ==")
    if not holdings:
        print("  (no stocks added yet - the user adds them in the app's Morning tab)")
        return
    moves = live_moves(holdings + ["SPY"], now)
    daily = yf.download(sorted(set(holdings)), period="2mo", auto_adjust=True, progress=False, group_by="ticker")
    try:
        with open(SIGNALS) as f:
            sj = json.load(f)
        sig = {r["ticker"]: r for r in sj.get("holdings", [])}
        print(f"Market weather: momentum BUYs {'PAUSED (SPY below its 200-day average)' if sj.get('buys_paused') else 'on'}")
    except (OSError, ValueError):
        sig = {}
    if "SPY" in moves:
        print(f"S&P 500 (SPY) today: {moves['SPY']['day']:+.1f}%")
    print("\n== YOUR STOCKS: after-hours risk inputs (rate each HIGH / MEDIUM / LOW and advise) ==")
    for t in holdings:
        m_ = moves.get(t, {})
        e = next_earnings(t)
        note = earnings_note(e, now)
        try:
            v = daily[t]["Volume"].dropna()
            vol = f"{v.iloc[-1] / v.iloc[-21:-1].mean():.1f}x its 20-day average" if len(v) > 21 and v.iloc[-21:-1].mean() > 0 else "n/a"
            h = daily[t][["High", "Low"]].dropna().iloc[-1]
            rng = f"{(h['High'] / h['Low'] - 1) * 100:.1f}%"
        except (KeyError, IndexError):
            vol, rng = "n/a", "n/a"
        s_ = sig.get(t)
        print(f"  {t:6} today {m_.get('day', float('nan')):+.1f}% | last 2h {m_.get('fast', float('nan')):+.1f}% | "
              f"day range {rng} | volume {vol} | signal {s_['action'] + ' (' + s_['why'] + ')' if s_ else 'n/a'}")
        print(f"         earnings: {note or (f'next on {e:%b %-d} ({(e.normalize() - now.normalize()).days} days)' if e is not None else 'none scheduled / not a company')}")
    print_news([(t, "HOLDING") for t in holdings])
    print_experts([(t, "YOU OWN") for t in holdings])


def signals_json(watchlist):
    """Fresh buy/sell/hold for the app's Live tab (no news). Run by the app's Refresh button in GitHub's cloud."""
    names = sp500()
    holdings = load_holdings()
    data = download(list(names) + watchlist + holdings + ["SPY"], "2y")
    leaders = momentum_leaders(data, names)
    buys, sells, _, _ = scan_sp500(data, names, watchlist + holdings, leaders)
    def row(r):
        st, st_why = short_signal(closes(data, r[1])) or ("HOLD", "not enough history")
        return {"ticker": r[1], "action": r[0], "price": round(float(r[2]), 2), "day": round(float(r[3]), 2),
                "month": round(float(r[4]), 2), "rsi": round(float(r[5])), "why": r[6],
                "name": names.get(r[1], ("",))[0], "st": st, "st_why": st_why}
    out = {"updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "buys_paused": leaders[3],
           "holdings": [row(r) for r in analyze(data, holdings, leaders)],
           "watchlist": [row(r) for r in analyze(data, watchlist, leaders)],
           "scan": [row(r) for r in buys + sells],
           "all": [row(r) for r in analyze(data, list(names), leaders)]}  # every S&P 500 stock: friends' lists, Short-term view
    with open(SIGNALS, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    try:  # fresh graphs for every stock already charted in the reports, plus the user's own
        shown = list(json.load(open(CHARTS)))
    except (OSError, ValueError):
        shown = []
    charted = [t for t in shown + holdings if closes(data, t) is not None]
    save_charts(data, charted)
    save_news(charted)
    self_analysis(data, dt.date.today().isoformat())
    with open(os.path.join(SITE, "tickers.json"), "w") as f:  # for the app's search box
        json.dump(sorted([t, n] for t, (n, _) in names.items()), f, separators=(",", ":"))
    print(f"wrote {SIGNALS}: {len(out['holdings'])} holdings, {len(out['watchlist'])} watchlist, {len(out['scan'])} scan")


def lookup(t):
    """One company on demand (the app's Ask bar): signal, Wall Street view, headlines -> lookups/<TICKER>.json.
    t comes from the phone (untrusted): only a valid-looking symbol reaches yfinance or a file name."""
    t = t.strip().upper().replace(".", "-")
    if not TICKER_RE.match(t):
        sys.exit(f"not a ticker: {t!r}")
    names = sp500()
    data = download(list(names) + [t, "SPY"], "2y")
    out = {"updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "ticker": t}
    rows = analyze(data, [t], momentum_leaders(data, names))
    if rows:
        a, _, p, d1, m1, r, why = rows[0]
        out.update(action=a, price=round(float(p), 2), day=round(float(d1), 2), month=round(float(m1), 2),
                   rsi=round(float(r)), why=why)
        out["st"], out["st_why"] = short_signal(closes(data, t)) or ("HOLD", "not enough history")
    elif closes(data, t) is None:
        out["error"] = "No price data found. Check the ticker."
    else:
        out["error"] = "Too new to rate: under 200 days of prices."
    name = names.get(t, ("",))[0]
    if not name and "error" not in out:
        try:
            name = yf.Ticker(t).info.get("shortName", "")
        except Exception:
            pass
    if "error" not in out:
        out.update(name=name, experts=analyst_view(t), news=news_links(t, 5), chart=chart_series(data, [t]).get(t))
    os.makedirs(os.path.join(SITE, "lookups"), exist_ok=True)
    path = os.path.join(SITE, "lookups", t + ".json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {path}: {out.get('action', out.get('error'))}")


def _test():
    import numpy as np
    import pandas as pd
    assert rsi(pd.Series(range(1, 50), dtype=float)) == 100  # only gains
    assert rsi(pd.Series(range(50, 1, -1), dtype=float)) < 1  # only losses
    assert signal(110, 105, 100, 30) == ("HOLD", "uptrend, pulled back - fine to hold")  # dips no longer BUY
    assert signal(110, 105, 100, 50, leader=True)[0] == "BUY"
    assert signal(90, 95, 100, 50, leader=True)[0] == "AVOID"  # momentum alone isn't enough in a downtrend
    assert signal(110, 105, 100, 50, leader=True, paused=True)[0] == "HOLD"  # weather filter pauses BUYs
    rising, falling = pd.Series(np.arange(100, 400, dtype=float)), pd.Series(np.arange(400, 100, -1, dtype=float))
    assert market_weather({"SPY": pd.DataFrame({"Close": rising})}) is True
    assert market_weather({"SPY": pd.DataFrame({"Close": falling})}) is False
    assert market_weather({}) is None
    c = pd.Series(np.arange(1, 301, dtype=float))  # 300 days, steady climb
    assert round(momentum(c), 6) == round(c.iloc[-22] / c.iloc[-253] - 1, 6) and momentum(c[:200]) is None
    up = pd.Series(np.arange(100, 400, dtype=float))
    assert short_signal(up)[0] == "HOLD" and short_signal(up[:150]) is None
    assert short_signal(pd.concat([up, pd.Series([up.iloc[-1] * 0.94])], ignore_index=True))[0] == "BUY"  # -6% in uptrend
    dn = pd.Series(np.arange(400, 100, -1, dtype=float))
    assert short_signal(pd.concat([dn, pd.Series([110.0, 125.0])], ignore_index=True))[0] == "SELL"  # hard bounce in downtrend
    assert signal(110, 105, 100, 80) == ("HOLD", "running hot (RSI > 75) - hold, don't chase")
    assert signal(90, 95, 100, 80)[0] == "SELL"  # downtrend + hard bounce is still a SELL
    assert signal(90, 95, 100, 60)[0] == "SELL"
    assert signal(90, 95, 100, 45)[0] == "AVOID"
    assert signal(110, 105, 100, 50)[0] == "HOLD"
    assert round(pick_return("BUY", 100, 110), 6) == 10 and round(pick_return("SELL", 100, 110), 6) == -10
    rows = [{"date": "2026-01-01", "ticker": "AAA", "action": "BUY", "price": "100"},   # first pick of AAA
            {"date": "2026-01-05", "ticker": "AAA", "action": "BUY", "price": "120"},   # repeat: ignored
            {"date": "2026-01-05", "ticker": "BBB", "action": "SELL", "price": "100"},  # yesterday, +5% for SELL
            {"date": "2026-01-01", "ticker": "CCC", "action": "BUY", "price": "100"},   # +3%: no alert
            {"date": "2026-01-06", "ticker": "DDD", "action": "BUY", "price": "100"}]   # today: excluded
    got = {r["ticker"]: round(ret, 1) for r, ret, _ in
           pick_alerts(rows, {"AAA": 110, "BBB": 95, "CCC": 103, "DDD": 50}, "2026-01-06")}
    assert got == {"AAA": 10.0, "BBB": 5.0}, got
    idx = pd.DatetimeIndex(["2026-01-05 15:50", "2026-01-05 15:55", "2026-01-05 16:05", "2026-01-05 16:30"])
    ah = after_hours_moves({"UP": pd.Series([99, 100, 104, 110], index=idx),        # close 100 -> 110 = +10%
                            "NOPOST": pd.Series([99, 100], index=idx[:2])})         # no after-hours bars: skipped
    assert list(ah) == ["UP"] and round(ah["UP"][2], 6) == 10, ah
    assert hasattr(ET, "fromstring")  # the news-feed parser alias must not be shadowed
    now = pd.Timestamp("2026-01-06 10:00", tz=EASTERN)  # a Tuesday
    mv = lambda day, fast=0.0: {"prev_close": 100, "last": 100 + day, "day": day, "fast": fast, "time": now}
    ern = {"AAA": pd.Timestamp("2026-01-06 16:05", tz=EASTERN), "BBB": pd.Timestamp("2026-01-07 07:00", tz=EASTERN),
           "CCC": pd.Timestamp("2026-01-20 16:00", tz=EASTERN)}
    al, new = watch_alerts(["AAA", "BBB", "CCC", "DDD"],
                           {"AAA": mv(-12), "BBB": mv(1, fast=7.5), "CCC": mv(8, fast=4), "DDD": mv(0.5), "SPY": mv(-5.5)}, ern, {}, now)
    got = sorted(a["ticker"] + ":" + a["kind"] for a in al)
    assert got == ["AAA:drop", "BBB:jump", "SPY:drop"], got  # CCC +8% isn't crazy; earnings alone never alert
    quiet, _ = watch_alerts(["AAA"], {"AAA": mv(-6.5), "SPY": mv(-3.2)}, ern, {}, now)
    assert not quiet  # today's JKHY-style -6.5% and a -3% market no longer email
    al2, _ = watch_alerts(["AAA"], {"AAA": mv(-15)}, {}, new, now)    # -15 after -12 already sent: not 5 points worse
    al3, _ = watch_alerts(["AAA"], {"AAA": mv(-17.5)}, {}, new, now)  # 5+ points worse: alert again
    assert not al2 and len(al3) == 1
    assert earnings_note(pd.Timestamp("2026-01-06 08:00", tz=EASTERN), now) is None  # this morning's report already happened
    global HOLDINGS
    HOLDINGS, real_h = os.path.join(HERE, "_test_holdings.json"), HOLDINGS
    try:
        with open(HOLDINGS, "w") as f:
            json.dump(["aapl", "brk.b", "AAPL", "<script>", "", 5, "TOOLONGTICKER1"], f)
        assert load_holdings() == ["AAPL", "BRK-B"], load_holdings()
    finally:
        os.remove(HOLDINGS)
        HOLDINGS = real_h
    global PICKS
    PICKS, real = os.path.join(HERE, "_test_picks.csv"), PICKS
    try:
        save_picks("2026-01-01", [("BUY", "AAA", 1.0)])
        save_picks("2026-01-01", [("SELL", "BBB", 2.0)])  # same day replaces
        save_picks("2026-01-02", [("BUY", "CCC", 3.0)])
        assert [r["ticker"] for r in load_picks()] == ["BBB", "CCC"]
    finally:
        os.remove(PICKS)
        PICKS = real
    rows = [{"date": f"2026-01-0{d}", "ticker": t, "action": a, "ret": x, "spy": 0.0}
            for d, t, a, x in [(1, "AAA", "SELL", 1), (1, "BBB", "SELL", -2), (2, "AAA", "SELL", -3), (2, "CCC", "BUY", 4)]]
    assert grade(rows) == {"n": 4, "hit": 50, "avg": 0.0, "vs_spy": 0.0}
    assert any("SELL AAA was picked on 2 days" in x for x in lessons(rows)) and "too few" in lessons(rows)[0]
    assert lessons([]) == ["No picks scored yet this month."]
    up_c = pd.Series(np.concatenate([np.arange(100, 400, dtype=float), [376.0] + [380.0] * 5]),
                     index=pd.bdate_range("2025-01-01", periods=306))  # -6% day in an uptrend, then +1.1%
    rv = short_review({"AAA": pd.DataFrame({"Close": up_c}), "SPY": pd.DataFrame({"Close": up_c * 0 + 100})})
    assert rv["buy"]["n"] == 1 and rv["sell"] is None and rv["buy"]["avg"] == 1.06 and rv["open"] == 0, rv
    print("ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--test"]:
        _test()
    elif args == ["--evening"]:
        evening(WATCHLIST)
    elif args == ["--json"]:
        signals_json(WATCHLIST)
    elif len(args) == 2 and args[0] == "--lookup":
        lookup(args[1])
    elif args == ["--watch"]:
        watch()
    elif args == ["--preclose"]:
        preclose()
    else:
        morning([a.upper() for a in args] or WATCHLIST)
