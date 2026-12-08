"""
Masovni test tehničkih signala (long entry) na ETF-ovima — forward return nakon signala.

Instalacija:  pip install yfinance pandas numpy
Pokretanje:   python backtesting/indicators/indicators_backtest.py
              python backtesting/indicators/indicators_backtest.py 5m
              python backtesting/indicators/indicators_backtest.py 5m SPY QQQ

Metodologija testa:
  - Na svakom baru se računa pozicija 0/1 (signali kao prije).
  - "Pojava signala" = prelaz 0 → 1 (novi ulaz / buy), ne svaki dan dok je uvjet istinit.
  - Za svaki ulaz: forward povrat (dnevno: 5 trgovačkih dana; 5m: sljedećih 6 barova)
    = Close[t+h] / Close[t] - 1 (ulaz na close bara ulaza; bez intraday izvršenja).
  - Po svakom (family, strategy) agregira se prosjek, medijan, postotak točnih ulaza, broj signala,
    odvojeno unutar uzorka (do SPLIT) i izvan uzorka (nakon).

Vidi module docstring za opis pojedinih indikatora.
"""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

DEFAULT_TICKERS = [
    "SPY", "QQQ", "IWM", "EFA", "EEM",
    "TLT", "IEF", "LQD",
    "GLD",
    "XLE", "XLF", "XLK", "XLV", "XLU",
]
_cli = list(sys.argv[1:])
TIMEFRAME = "1d"
OUT_TAG = ""
if _cli and _cli[0].lower() in ("5m", "5min"):
    TIMEFRAME = "5m"
    OUT_TAG = "_5m"
    _cli = _cli[1:]
TICKERS = _cli or DEFAULT_TICKERS

START = "2005-01-01"
YF_5M_PERIOD = "60d"  # Yahoo Finance: 5m samo unutar zadnjih ~60 dana
SPLIT = pd.Timestamp("2016-01-01")
SPLIT_OPIS = (
    f"Razlika uzorka: unutar_uzoroka = ulazi prije {SPLIT.date()}; "
    f"izvan_uzoroka = ulazi od {SPLIT.date()} nadalje."
)
COST_BPS = 5
WARMUP = 300 if TIMEFRAME == "5m" else 250
FWD_BARS = 5
FWD_BARS_5M = 6
TOP_N = 20


def forward_horizon_bars() -> int:
    """Broj barova unaprijed: dnevno 5 dana; 5m = sljedećih 6 petominutnih barova."""
    return FWD_BARS_5M if TIMEFRAME == "5m" else FWD_BARS


def fwd_horizon_stem() -> str:
    """Sufiks u nazivima stupaca CSV (nakon_5_dana | nakon_6_barova)."""
    return "nakon_6_barova" if TIMEFRAME == "5m" else "nakon_5_dana"


def fwd_horizon_opis() -> str:
    if TIMEFRAME == "5m":
        return f"sljedećih {FWD_BARS_5M} petominutnih barova (close ulaza naspram close +{FWD_BARS_5M} bar)"
    return f"{FWD_BARS} trgovačkih dana (close istog broja kalendarskih sesija unaprijed)"
MIN_POSTOTAK_TOCNOSTI = 0.60
CACHE = os.path.join(
    os.path.dirname(__file__),
    "prices_5m.pkl" if TIMEFRAME == "5m" else "prices.pkl",
)


def configure_split(split_ts: pd.Timestamp) -> None:
    """Ažurira globalni SPLIT / SPLIT_OPIS (dnevno 2016-01-01; 5m = sredina dostupne povijesti)."""
    global SPLIT, SPLIT_OPIS
    SPLIT = split_ts
    SPLIT_OPIS = (
        f"Razlika uzorka: unutar_uzoroka = ulazi prije {SPLIT}; "
        f"izvan_uzoroka = ulazi od {SPLIT} nadalje."
    )

# Interni ključevi razdoblja (samo u kodu); u CSV-u su puni nazivi.
PERIOD_UNUTAR = "unutar_uzoroka"
PERIOD_IZVAN = "izvan_uzoroka"

RAZDOBLJE_ZA_DATUM = {
    True: PERIOD_UNUTAR,
    False: PERIOD_IZVAN,
}


def _sufix_razdoblja(period_key: str) -> str:
    return PERIOD_UNUTAR if period_key == PERIOD_UNUTAR else PERIOD_IZVAN


def wide_metric_label(metric_key: str, period_key: str) -> str:
    """Puno ime stupca u širokom izvještaju po strategiji."""
    suf = _sufix_razdoblja(period_key)
    stem = fwd_horizon_stem()
    labels = {
        "mean_5d": f"prosjek_povrata_{stem}",
        "median_5d": f"medijan_povrata_{stem}",
        "std_5d": f"rasprsnost_povrata_{stem}",
        "win_rate": "postotak_tocnih_ulaza",
        "n_signals": "broj_ulaza",
        "baseline_mean_all_signals": "referenca_prosjek_povrata_svih_signala",
        "edge_vs_pool": "prednost_nad_referencom_svih_signala",
    }
    base = labels[metric_key]
    return f"{base}_{suf}"


def export_column_names() -> dict[str, str]:
    stem = fwd_horizon_stem()
    return {
        "mean_5d": f"prosjek_povrata_{stem}",
        "median_5d": f"medijan_povrata_{stem}",
        "std_5d": f"rasprsnost_povrata_{stem}",
        "fwd_ret_5d": f"povrat_{stem}_nakon_troska",
    }


def opis_stupca(naziv: str) -> str:
    """Drugi red CSV-a: što mjeri, što pokazuje, zašto je bitno."""
    stem = fwd_horizon_stem()
    hz = fwd_horizon_opis()
    unutar = (
        f"unutar uzorka (ulazi prije {SPLIT.date()}) — procjena na povijesnim podacima "
        "na kojima su parametri bile vidljive"
    )
    izvan = (
        f"izvan uzorka (ulazi od {SPLIT.date()}) — provjera drži li se signal "
        "na novijim podacima"
    )
    common = {
        "obitelj_signala": (
            "Mjeri: skupinu srodnih pravila (npr. povrat prema srednjoj kod Bollingera). "
            "Pokazuje: kojoj klasi pripada strategija. "
            "Bitno: usporedba obitelji bez miješanja različitih logika."
        ),
        "naziv_strategije": (
            "Mjeri: konkretnu varijantu parametara unutar obitelji. "
            "Pokazuje: točno koje pragove i periode koristi signal. "
            "Bitno: ista obitelj može imati jako različitu točnost po parametrima."
        ),
        "simbol_etf": (
            "Mjeri: na kojem instrumentu se dogodio ulaz. "
            "Pokazuje: doprinos pojedinačnog tržišta prosjeku strategije. "
            "Bitno: signal može raditi na jednom indeksu a biti slab na drugom."
        ),
        "datum_ulaza": (
            "Mjeri: dan zatvaranja na koji je pozicija prešla iz neranjivosti u dugi ulaz. "
            "Pokazuje: kada je pravilo aktiviralo kupnju. "
            "Bitno: svaki red je jedan stvarni događaj, ne svaki dan dok je uvjet aktivan."
        ),
        "razdoblje_testa": (
            f"Mjeri: kojem dijelu vremenske podjele pripada ulaz. {SPLIT_OPIS} "
            "Pokazuje: je li rezultat iz razvoja ili provjere. "
            "Bitno: visoka točnost samo unutar uzorka može značiti preprilagođavanje."
        ),
        f"povrat_{stem}_nakon_troska": (
            f"Mjeri: relativnu promjenu cijene za horizont {hz}, "
            f"umanjenu za približni trošak ulaza ({COST_BPS} baznih bodova). "
            "Pokazuje: je li kratkoročno išlo u korist signala. "
            "Bitno: osnovna ovisna varijabla za prosjek, medijan i postotak točnosti."
        ),
        "postotak_tocnih_ulaza_cijele_strategije_u_razdoblju": (
            f"Mjeri: udio ulaza te strategije u istom razdoblju s pozitivnim "
            f"povratom na horizontu ({hz}). "
            "Pokazuje: koliko je često strategija bila u pravu u tom razdoblju. "
            "Bitno: po ovom stupcu su poredani pojedinačni ulazi u datoteci signala."
        ),
        "rang_po_postotku_tocnosti": (
            "Mjeri: mjesto u ljestvici kada se sortira po postotku točnih ulaza "
            "(veći postotak = bolji rang, 1 = najbolji) unutar istog razdoblja_testa. "
            "Pokazuje: relativnu kvalitetu unutar istog razdoblja. "
            "Bitno: brza usporedba strategija ili obitelji bez ručnog sortiranja."
        ),
        f"prosjek_povrata_{stem}": (
            f"Mjeri: aritmetički prosjek povrata ({hz}) "
            "za strategiju u razdoblju iz stupca razdoblje_testa. "
            "Pokazuje: očekivani kratkoročni ishod po signalu. "
            "Bitno: usporedba strategija; uz mali broj_ulaza prosjek je nepouzdan."
        ),
        f"medijan_povrata_{stem}": (
            f"Mjeri: središnji povrat ({hz}) za strategiju u tom razdoblju_testa. "
            "Pokazuje: tipičan ishod bez utjecaja ekstremnih outliera. "
            "Bitno: ako je medijan puno ispod prosjeka, rijetki veliki dobici vuku prosjek."
        ),
        f"rasprsnost_povrata_{stem}": (
            f"Mjeri: rasprsnost (standardna devijacija) povrata ({hz}) u tom razdoblju. "
            "Pokazuje: koliko se ishodi signala razbacuju. "
            "Bitno: visoka rasprsnost znači nepredvidiv rezultat po ulazu."
        ),
        "postotak_tocnih_ulaza": (
            f"Mjeri: udio ulaza s pozitivnim povratom na horizontu ({hz}), "
            "vrijednost 0–1 (npr. 0,64 = 64%) "
            "za strategiju u razdoblju iz stupca razdoblje_testa. "
            "Pokazuje: koliko često strategija pogodi smjer u kratkom roku. "
            "Bitno: primarni kriterij rangiranja u svim izvještajima."
        ),
        "broj_ulaza": (
            "Mjeri: koliko je puta strategija generirala novi ulaz u tom razdoblju_testa. "
            "Pokazuje: veličinu statističkog uzorka. "
            "Bitno: premalo ulaza čini postotak točnosti i prosjek vrlo nestabilnima."
        ),
        "referenca_prosjek_povrata_svih_signala": (
            f"Mjeri: prosjek povrata ({hz}) preko svih strategija i ETF-ova u istom razdoblju_testa. "
            "Pokazuje: grubu pozadinsku referencu bez odabira pravila. "
            "Bitno: kontekst — je li strategija bolja od nasumičnog uzimanja bilo kojeg signala."
        ),
        "prednost_nad_referencom_svih_signala": (
            f"Mjeri: prosjek_povrata_{stem} strategije minus referenca svih signala u istom razdoblju. "
            "Pokazuje: koliko strategija nadmašuje zajednički bazen. "
            "Bitno: pozitivna vrijednost = prednost nad prosjekom cijelog testa."
        ),
    }
    if naziv in common:
        return common[naziv]

    def razdoblje_tekst(suf: str) -> str:
        return unutar if suf == PERIOD_UNUTAR else izvan

    if naziv.endswith(f"_{PERIOD_UNUTAR}"):
        suf, stem = PERIOD_UNUTAR, naziv[: -len(PERIOD_UNUTAR) - 1]
    elif naziv.endswith(f"_{PERIOD_IZVAN}"):
        suf, stem = PERIOD_IZVAN, naziv[: -len(PERIOD_IZVAN) - 1]
    else:
        return "Vrijednost u ovom stupcu; vidi metrike_legenda.csv za detalje."

    rz = razdoblje_tekst(suf)
    templates = {
        f"prosjek_povrata_{stem}": (
            f"Mjeri: aritmetički prosjek povrata ({hz}) po svim ulazima strategije ({rz}). "
            "Pokazuje: očekivani kratkoročni ishod po signalu. "
            "Bitno: usporedba strategija; uz mali broj ulaza prosjek je nepouzdan."
        ),
        f"medijan_povrata_{stem}": (
            f"Mjeri: središnji povrat ({hz}) ({rz}). "
            "Pokazuje: tipičan ishod bez utjecaja ekstremnih outliera. "
            "Bitno: ako je medijan puno ispod prosjeka, rijetki veliki dobici vuku prosjek."
        ),
        f"rasprsnost_povrata_{stem}": (
            f"Mjeri: rasprsnost (standardna devijacija) povrata ({hz}) ({rz}). "
            "Pokazuje: koliko se ishodi signala razbacuju. "
            "Bitno: visoka rasprsnost znači nepredvidiv rezultat po ulazu."
        ),
        "postotak_tocnih_ulaza": (
            f"Mjeri: udio ulaza s pozitivnim povratom na horizontu ({hz}) ({rz}), "
            "vrijednost 0–1 (npr. 0,64 = 64%). "
            "Pokazuje: koliko često strategija pogodi smjer u kratkom roku. "
            "Bitno: primarni kriterij rangiranja u svim izvještajima."
        ),
        "broj_ulaza": (
            f"Mjeri: koliko je puta strategija generirala novi ulaz ({rz}). "
            "Pokazuje: veličinu statističkog uzorka. "
            "Bitno: premalo ulaza (< ~20) čini postotak točnosti i prosjek vrlo nestabilnima."
        ),
        "referenca_prosjek_povrata_svih_signala": (
            f"Mjeri: prosjek povrata ({hz}) preko svih strategija i svih ETF-ova ({rz}). "
            "Pokazuje: grubu pozadinsku referencu bez odabira pravila. "
            "Bitno: kontekst — je li strategija bolja od nasumičnog uzimanja bilo kojeg signala."
        ),
        "prednost_nad_referencom_svih_signala": (
            f"Mjeri: prosjek povrata strategije minus referenca svih signala ({rz}). "
            "Pokazuje: koliko strategija nadmašuje zajednički bazen. "
            "Bitno: pozitivna vrijednost = prednost nad prosjekom cijelog testa."
        ),
        "rang_po_postotku_tocnosti": (
            f"Mjeri: rang po postotku točnih ulaza ({rz}); 1 = najviša točnost. "
            "Pokazuje: mjesto strategije među svima u tom razdoblju. "
            "Bitno: pri izjednačenoj točnosti poredak koristi prosjek povrata kao drugi kriterij."
        ),
    }
    return templates.get(stem, common.get("naziv_strategije", ""))


def export_csv_s_objasnjenjem_stupaca(df: pd.DataFrame, path: str) -> None:
    """Zaglavlje + red objašnjenja ispod svakog stupca + podaci."""
    cols = list(df.columns)
    opisi = [opis_stupca(c).replace("\n", " ") for c in cols]

    def esc(s: str) -> str:
        s = str(s)
        if "," in s or '"' in s or "\n" in s:
            return '"' + s.replace('"', '""') + '"'
        return s

    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(esc(c) for c in cols) + "\n")
        f.write(",".join(esc(o) for o in opisi) + "\n")
        df.to_csv(f, index=False, header=False)


def metric_legend_rows() -> list[dict]:
    """Pregled svih stupaca: naziv, datoteka, što mjeri, zašto je bitno."""
    stem = fwd_horizon_stem()
    rows = [
        {
            "naziv_stupca": f"povrat_{stem}_nakon_troska",
            "datoteka": f"rezultati_signali_5d{OUT_TAG}.csv",
            "jedinica": "decimal (0,01 = 1%)",
            "sto_mjeri": f"Povrat ({fwd_horizon_opis()}) nakon ulaza minus trošak ({COST_BPS} baznih bodova).",
            "sto_pokazuje": "Kratkoročni financijski ishod tog jednog ulaza.",
            "zasto_je_bitno": "Od ovoga se računaju prosjek, medijan i postotak točnosti.",
        },
        {
            "naziv_stupca": "simbol_etf",
            "datoteka": "rezultati_signali_5d.csv",
            "jedinica": "tekst",
            "sto_mjeri": "Simbol ETF-a.",
            "sto_pokazuje": "Gdje je signal nastao.",
            "zasto_je_bitno": "Različiti instrumenti mogu dati različit rezultat istog pravila.",
        },
        {
            "naziv_stupca": "obitelj_signala / naziv_strategije",
            "datoteka": "sve izvještaje",
            "jedinica": "tekst",
            "sto_mjeri": "Grupu i točnu varijantu pravila.",
            "sto_pokazuje": "Koje tehničko pravilo je testirano.",
            "zasto_je_bitno": "Rangiranje ima smisla samo unutar usporedivih strategija.",
        },
        {
            "naziv_stupca": "razdoblje_testa",
            "datoteka": "sve izvještaje",
            "jedinica": f"{PERIOD_UNUTAR} | {PERIOD_IZVAN}",
            "sto_mjeri": "Kojem dijelu vremenske podjele pripada ulaz.",
            "sto_pokazuje": SPLIT_OPIS,
            "zasto_je_bitno": "Visoka točnost samo unutar uzorka zahtijeva provjeru izvan uzorka.",
        },
        {
            "naziv_stupca": f"prosjek_povrata_{stem}",
            "datoteka": "rezultati_prosjek_*",
            "jedinica": "decimal",
            "sto_mjeri": f"Aritmetički prosjek povrata ({fwd_horizon_opis()}) po ulazima.",
            "sto_pokazuje": "Očekivani kratkoročni povrat po signalu.",
            "zasto_je_bitno": "Visok prosjek uz visok postotak točnosti i dovoljan broj ulaza je jači signal.",
        },
        {
            "naziv_stupca": "postotak_tocnih_ulaza",
            "datoteka": "sve agregate",
            "jedinica": "0–1 (ili ×100 u terminalu)",
            "sto_mjeri": f"Udio ulaza s pozitivnim povratom ({fwd_horizon_opis()}).",
            "sto_pokazuje": "Koliko često strategija pogodi smjer.",
            "zasto_je_bitno": "Glavni kriterij sortiranja i rangiranja u svim reportima.",
        },
        {
            "naziv_stupca": "broj_ulaza",
            "datoteka": "sve agregate",
            "jedinica": "cijeli broj",
            "sto_mjeri": "Broj pojava novog ulaza (prelaz nula u jedan).",
            "sto_pokazuje": "Veličinu uzorka.",
            "zasto_je_bitno": "Mali uzorak = nestabilan postotak točnosti i prosjek.",
        },
        {
            "naziv_stupca": "prednost_nad_referencom_svih_signala",
            "datoteka": "rezultati_prosjek_5d.csv",
            "jedinica": "decimal",
            "sto_mjeri": "Prosjek strategije minus prosjek svih signala u istom razdoblju.",
            "sto_pokazuje": "Je li pravilo bolje od zajedničke pozadine.",
            "zasto_je_bitno": "Odvaja stvarnu prednost od općeg tržišnog pomaka.",
        },
        {
            "naziv_stupca": "red_objasnjenja_u_csv",
            "datoteka": "svi rezultati_*.csv",
            "jedinica": "—",
            "sto_mjeri": "Drugi red ispod zaglavlja u svakoj datoteci.",
            "sto_pokazuje": "Za svaki stupac: što mjeri, što pokazuje, zašto je bitno.",
            "zasto_je_bitno": "Objašnjenje je uz podatke, bez traženja u drugom dokumentu.",
        },
    ]
    return rows


def print_metric_legend():
    print("=" * 72)
    print(f"LEGENDA STUPACA (forward horizont: {fwd_horizon_opis()})")
    print("=" * 72)
    for row in metric_legend_rows():
        print(f"  {row['naziv_stupca']}")
        print(f"    Što mjeri: {row['sto_mjeri']}")
        print(f"    Što pokazuje: {row['sto_pokazuje']}")
        print(f"    Zašto je bitno: {row['zasto_je_bitno']}")
        if row.get("datoteka"):
            print(f"    Datoteka: {row['datoteka']}  |  Jedinica: {row['jedinica']}")
        print()
    print(f"  Svaki CSV ima drugi red s objašnjenjem ispod svakog stupca.")
    print("=" * 72)


def write_metric_legend_csv(out_dir: str, tag: str = ""):
    path = os.path.join(out_dir, f"metrike_legenda{tag}.csv")
    pd.DataFrame(metric_legend_rows()).to_csv(path, index=False)
    return path


def _ensure_naive_index(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    return df


def load_data():
    if os.path.exists(CACHE):
        data = pd.read_pickle(CACHE)
        if TIMEFRAME == "5m":
            for t, df in data.items():
                print(f"{t}: {len(df)} barova (5m), {df.index.min()} — {df.index.max()}")
        return data
    data = {}
    if TIMEFRAME == "5m":
        for t in TICKERS:
            df = yf.Ticker(t).history(
                interval="5m",
                period=YF_5M_PERIOD,
                prepost=True,
                auto_adjust=True,
            )
            if df is None or df.empty:
                print(f"{t}: nema 5m podataka — preskočeno")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = _ensure_naive_index(df)
            data[t] = df[["High", "Low", "Close"]].dropna()
            print(
                f"{t}: {len(data[t])} barova (5m), "
                f"{data[t].index.min()} — {data[t].index.max()}"
            )
    else:
        for t in TICKERS:
            df = yf.download(
                t, start=START, auto_adjust=True, progress=False, multi_level_index=False,
            )
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            data[t] = df[["High", "Low", "Close"]].dropna()
            print(f"{t}: {len(data[t])} dana")
    if not data:
        raise RuntimeError("Nema učitanih podataka — provjeri tikere ili Yahoo ograničenja.")
    pd.to_pickle(data, CACHE)
    return data


def compute_split_timestamp(data: dict[str, pd.DataFrame]) -> pd.Timestamp:
    if TIMEFRAME != "5m":
        return pd.Timestamp("2016-01-01")
    mins, maxs = [], []
    for df in data.values():
        mins.append(df.index.min())
        maxs.append(df.index.max())
    t0, t1 = min(mins), max(maxs)
    return pd.Timestamp(t0 + (t1 - t0) / 2)


def sma(x, n):
    return x.rolling(n).mean()


def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def stateful(entry, exit_):
    s = pd.Series(np.nan, index=entry.index)
    s[entry] = 1.0
    s[exit_] = 0.0
    return s.ffill().fillna(0.0)


def signals(df):
    c, h, l = df["Close"], df["High"], df["Low"]

    for f, s in itertools.product([5, 10, 20, 30, 50], [20, 50, 100, 150, 200]):
        if f < s:
            yield "SMA crossover", f"SMA {f}/{s}", (sma(c, f) > sma(c, s)).astype(float)
            yield "EMA crossover", f"EMA {f}/{s}", (ema(c, f) > ema(c, s)).astype(float)

    for n in [10, 20, 30, 50, 100, 150, 200]:
        yield "Cijena > SMA", f"Close > SMA {n}", (c > sma(c, n)).astype(float)

    for n in [20, 50, 100, 200]:
        m = max(n // 2, 5)
        up = h.rolling(n).max().shift(1)
        dn = l.rolling(m).min().shift(1)
        yield "Donchian breakout", f"Donchian {n}/{m}", stateful(c > up, c < dn)

    for n in [21, 63, 126, 189, 252]:
        yield "Momentum (ROC)", f"ROC {n}d > 0", (c.pct_change(n) > 0).astype(float)

    for n, lo, ex in itertools.product([2, 3, 5, 10, 14], [10, 20, 30], [50, 60, 70]):
        r = rsi(c, n)
        yield "RSI mean-reversion", f"RSI({n}) buy<{lo} exit>{ex}", stateful(r < lo, r > ex)

    for n in [10, 14, 21, 30]:
        yield "RSI trend", f"RSI({n}) > 50", (rsi(c, n) > 50).astype(float)

    for f, s in itertools.product([5, 7, 9, 14, 21], [14, 21, 28, 50, 100]):
        if f < s:
            rf, rs = rsi(c, f), rsi(c, s)
            yield "RSI crossover", f"RSI brzi {f} iznad sporog {s}", (rf > rs).astype(float)

    for n, sig in itertools.product([7, 9, 14, 21, 28], [5, 9, 14, 21]):
        if sig < n:
            r = rsi(c, n)
            yield "RSI crossover", f"RSI({n}) iznad EMA signala {sig}", (r > ema(r, sig)).astype(float)

    for f, s, g in [(12, 26, 9), (8, 17, 9), (5, 35, 5), (19, 39, 9), (24, 52, 18)]:
        macd = ema(c, f) - ema(c, s)
        yield "MACD", f"MACD({f},{s},{g})", (macd > ema(macd, g)).astype(float)

    for n, lo, hi in itertools.product([5, 14, 21], [10, 20], [70, 80]):
        ll, hh = l.rolling(n).min(), h.rolling(n).max()
        span = (hh - ll).replace(0, np.nan)
        k = (100 * (c - ll) / span).rolling(3).mean()
        yield "Stochastic MR", f"Stoch({n}) buy<{lo} exit>{hi}", stateful(k < lo, k > hi)

    for n, k in itertools.product([10, 20, 30, 50], [1.5, 2.0, 2.5]):
        m, sd = sma(c, n), c.rolling(n).std()
        yield "Bollinger MR", f"BB({n},{k}) mean-rev", stateful(c < m - k * sd, c > m)
        yield "Bollinger breakout", f"BB({n},{k}) breakout", stateful(c > m + k * sd, c < m)


def entry_events(pos: pd.Series) -> pd.Series:
    """True samo na danu kada signal "pukne" (prelaz u long)."""
    prev = pos.shift(1).fillna(0.0)
    return (pos >= 1.0) & (prev < 1.0)


def forward_return(close: pd.Series, bars: int) -> pd.Series:
    """Dnevni test: bars kasnije na istom vremenskom okviru (1 bar = 1 dan)."""
    return close.shift(-bars) / close - 1.0


def rank_wide_by_win_rate(wide: pd.DataFrame) -> pd.DataFrame:
    """Rang 1 = najveći postotak točnih ulaza; poredak po unutar_uzoroka."""
    out = wide.copy()
    col_wr_unutar = f"postotak_tocnih_ulaza_{PERIOD_UNUTAR}"
    col_wr_izvan = f"postotak_tocnih_ulaza_{PERIOD_IZVAN}"
    col_mean_unutar = f"prosjek_povrata_{fwd_horizon_stem()}_{PERIOD_UNUTAR}"
    col_rank_unutar = f"rang_po_postotku_tocnosti_{PERIOD_UNUTAR}"
    col_rank_izvan = f"rang_po_postotku_tocnosti_{PERIOD_IZVAN}"

    if col_wr_unutar in out.columns:
        out = out.sort_values(
            [col_wr_unutar, col_mean_unutar], ascending=[False, False], na_position="last",
        )
        out[col_rank_unutar] = np.arange(1, len(out) + 1)
    if col_wr_izvan in out.columns:
        out[col_rank_izvan] = (
            out[col_wr_izvan]
            .rank(method="first", ascending=False, na_option="bottom")
            .astype("Int64")
        )
    rank_cols = [c for c in (col_rank_unutar, col_rank_izvan) if c in out.columns]
    rest = [c for c in out.columns if c not in rank_cols]
    return out[rank_cols + rest]


def sort_events_by_strategy_accuracy(events: pd.DataFrame, agg: pd.DataFrame) -> pd.DataFrame:
    wr = agg[["family", "strategy", "period", "win_rate"]].rename(
        columns={"win_rate": "postotak_tocnih_ulaza_strategije"},
    )
    out = events.merge(wr, on=["family", "strategy", "period"], how="left")
    out = out.sort_values(
        ["period", "postotak_tocnih_ulaza_strategije", "family", "strategy", "date"],
        ascending=[True, False, True, True, True],
    )
    return out


def rename_long_aggregate(agg: pd.DataFrame) -> pd.DataFrame:
    names = export_column_names()
    return agg.rename(
        columns={
            "family": "obitelj_signala",
            "strategy": "naziv_strategije",
            "period": "razdoblje_testa",
            "mean_5d": names["mean_5d"],
            "median_5d": names["median_5d"],
            "std_5d": names["std_5d"],
            "win_rate": "postotak_tocnih_ulaza",
            "n_signals": "broj_ulaza",
            "baseline_mean_all_signals": "referenca_prosjek_povrata_svih_signala",
            "edge_vs_pool": "prednost_nad_referencom_svih_signala",
            "rank_tocnost": "rang_po_postotku_tocnosti",
        },
    )


def rename_events_for_export(events: pd.DataFrame) -> pd.DataFrame:
    names = export_column_names()
    return events.rename(
        columns={
            "ticker": "simbol_etf",
            "family": "obitelj_signala",
            "strategy": "naziv_strategije",
            "date": "datum_ulaza",
            "period": "razdoblje_testa",
            "fwd_ret_5d": names["fwd_ret_5d"],
        },
    )


def pivot_to_display_wide(agg: pd.DataFrame) -> pd.DataFrame:
    """Iz long agregata napravi široku tablicu s punim nazivima stupaca."""
    wide = agg.pivot(index=["family", "strategy"], columns="period")
    wide.columns = [
        wide_metric_label(m, p if p in (PERIOD_UNUTAR, PERIOD_IZVAN) else p)
        for m, p in wide.columns
    ]
    wide = wide.reset_index().rename(
        columns={"family": "obitelj_signala", "strategy": "naziv_strategije"},
    )
    return wide


def filter_by_min_accuracy(
    events: pd.DataFrame,
    agg: pd.DataFrame,
    min_wr: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Zadrži samo strategiju-razdoblje s postotkom točnih ulaza >= min_wr.
    Široki izvještaj: samo strategije koje unutar uzorka imaju >= min_wr.
    """
    agg_f = agg[agg["win_rate"] >= min_wr].copy()
    keys_period = set(map(tuple, agg_f[["family", "strategy", "period"]].to_numpy()))

    events_f = events[
        events.apply(
            lambda r: (r["family"], r["strategy"], r["period"]) in keys_period,
            axis=1,
        )
    ].copy()

    unutar_ok = agg_f.loc[
        agg_f["period"] == PERIOD_UNUTAR, ["family", "strategy"]
    ].drop_duplicates()
    agg_wide = agg_f.merge(unutar_ok, on=["family", "strategy"], how="inner")

    baseline = (
        events_f.groupby("period")["fwd_ret_5d"]
        .mean()
        .reset_index(name="baseline_mean_all_signals")
    )
    agg_f = agg_f.drop(columns=["baseline_mean_all_signals", "edge_vs_pool"], errors="ignore")
    agg_f = agg_f.merge(baseline, on="period", how="left")
    agg_f["edge_vs_pool"] = agg_f["mean_5d"] - agg_f["baseline_mean_all_signals"]
    agg_wide = agg_wide.drop(columns=["baseline_mean_all_signals", "edge_vs_pool"], errors="ignore")
    agg_wide = agg_wide.merge(baseline, on="period", how="left")
    agg_wide["edge_vs_pool"] = agg_wide["mean_5d"] - agg_wide["baseline_mean_all_signals"]

    return events_f, agg_f, agg_wide


def collect_signal_returns(
    df: pd.DataFrame,
    pos: pd.Series,
    cost: float,
    fwd_bars: int,
) -> pd.Series:
    close = df["Close"]
    pos = pos.reindex(close.index).fillna(0.0)
    entry = entry_events(pos)
    fwd = forward_return(close, fwd_bars)
    min_len = WARMUP + fwd_bars
    if len(close) <= min_len:
        return pd.Series(dtype=float)
    warmup_cut = close.index[WARMUP]
    valid = entry & fwd.notna() & (close.index >= warmup_cut)
    if not valid.any():
        return pd.Series(dtype=float)
    return fwd[valid] - cost


def main():
    data = load_data()
    configure_split(compute_split_timestamp(data))
    cost = COST_BPS / 1e4
    out_dir = os.path.dirname(__file__)
    rows = []
    fwd_steps = forward_horizon_bars()
    if TIMEFRAME == "5m":
        print(
            f"\n=== 5-minutni test (Yahoo max period={YF_5M_PERIOD}) ===\n"
            f"Signali na 5m barovima; forward = {fwd_horizon_opis()}. "
            f"Podjela uzorka: sredina dostupnog raspona.\n"
        )

    for ticker, df in data.items():
        for fam, name, pos in signals(df):
            rets = collect_signal_returns(df, pos, cost, fwd_steps)
            for dt, r in rets.items():
                rows.append({
                    "ticker": ticker,
                    "family": fam,
                    "strategy": name,
                    "date": dt,
                    "period": PERIOD_UNUTAR if dt < SPLIT else PERIOD_IZVAN,
                    "fwd_ret_5d": float(r),
                })
        print(f"gotovo: {ticker}")

    events = pd.DataFrame(rows)
    if events.empty:
        print("Nema događaja — provjeri podatke ili WARMUP.")
        return

    legend_path = write_metric_legend_csv(out_dir, tag=OUT_TAG)
    print_metric_legend()

    agg = (
        events.groupby(["family", "strategy", "period"], as_index=False)
        .agg(
            mean_5d=("fwd_ret_5d", "mean"),
            median_5d=("fwd_ret_5d", "median"),
            std_5d=("fwd_ret_5d", "std"),
            win_rate=("fwd_ret_5d", lambda x: float((x > 0).mean())),
            n_signals=("fwd_ret_5d", "count"),
        )
    )

    baseline = (
        events.groupby("period")["fwd_ret_5d"]
        .mean()
        .reset_index(name="baseline_mean_all_signals")
    )
    agg = agg.merge(baseline, on="period", how="left")
    agg["edge_vs_pool"] = agg["mean_5d"] - agg["baseline_mean_all_signals"]

    n_prije = events.groupby(["family", "strategy"]).ngroups
    events, agg, agg_wide = filter_by_min_accuracy(events, agg, MIN_POSTOTAK_TOCNOSTI)
    n_poslije = events.groupby(["family", "strategy"]).ngroups
    print(
        f"\nFiltar točnosti: zadržano strategija s postotkom točnih ulaza "
        f">= {MIN_POSTOTAK_TOCNOSTI:.0%} po razdoblju; unutar uzorka za široki izvještaj. "
        f"Strategija: {n_poslije} / {n_prije} (s ulazima u filtriranim skupinama)."
    )
    if events.empty:
        print("Nakon filtra nema signala — snizi prag ili proširi univerzum.")
        return

    agg_ranked = agg.sort_values(["period", "win_rate", "mean_5d"], ascending=[True, False, False])
    agg_ranked["rank_tocnost"] = (
        agg_ranked.groupby("period")["win_rate"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    export_csv_s_objasnjenjem_stupaca(
        rename_long_aggregate(agg_ranked),
        os.path.join(out_dir, f"rezultati_prosjek_5d_po_periodu{OUT_TAG}.csv"),
    )

    events_sorted = sort_events_by_strategy_accuracy(events, agg)
    events_export = rename_events_for_export(events_sorted)
    events_export = events_export.rename(
        columns={"postotak_tocnih_ulaza_strategije": "postotak_tocnih_ulaza_cijele_strategije_u_razdoblju"},
    )
    export_csv_s_objasnjenjem_stupaca(
        events_export,
        os.path.join(out_dir, f"rezultati_signali_5d{OUT_TAG}.csv"),
    )

    wide = pivot_to_display_wide(agg_wide)
    wide = rank_wide_by_win_rate(wide)
    export_csv_s_objasnjenjem_stupaca(
        wide,
        os.path.join(out_dir, f"rezultati_prosjek_5d{OUT_TAG}.csv"),
    )

    by_family = events.groupby(["family", "period"], as_index=False).agg(
        mean_5d=("fwd_ret_5d", "mean"),
        median_5d=("fwd_ret_5d", "median"),
        win_rate=("fwd_ret_5d", lambda x: float((x > 0).mean())),
        n_signals=("fwd_ret_5d", "count"),
    )
    by_family["rank_tocnost"] = by_family.groupby("period")["win_rate"].rank(
        method="first", ascending=False,
    ).astype(int)
    by_family = by_family.sort_values(["period", "win_rate", "mean_5d"], ascending=[True, False, False])
    export_csv_s_objasnjenjem_stupaca(
        rename_long_aggregate(by_family),
        os.path.join(out_dir, f"rezultati_prosjek_obitelj_5d{OUT_TAG}.csv"),
    )

    pd.set_option("display.width", 220)
    tf_label = "5-minutni bar" if TIMEFRAME == "5m" else "dnevni bar"
    print(
        f"\nTest ({tf_label}): forward {fwd_horizon_opis()} od novog ulaza "
        f"(prelaz pozicije nula → jedan). Trošak ulaza: {COST_BPS} baznih bodova."
    )
    print(f"Ukupno ulaza: {len(events):,}  |  Različitih strategija: {events.groupby(['family','strategy']).ngroups}")
    print(f"{SPLIT_OPIS}\n")

    col_rank_unutar = f"rang_po_postotku_tocnosti_{PERIOD_UNUTAR}"
    col_wr_unutar = f"postotak_tocnih_ulaza_{PERIOD_UNUTAR}"
    col_mean_unutar = f"prosjek_povrata_{fwd_horizon_stem()}_{PERIOD_UNUTAR}"
    col_n_unutar = f"broj_ulaza_{PERIOD_UNUTAR}"
    col_rank_izvan = f"rang_po_postotku_tocnosti_{PERIOD_IZVAN}"
    col_wr_izvan = f"postotak_tocnih_ulaza_{PERIOD_IZVAN}"
    col_mean_izvan = f"prosjek_povrata_{fwd_horizon_stem()}_{PERIOD_IZVAN}"
    col_n_izvan = f"broj_ulaza_{PERIOD_IZVAN}"

    cols = [c for c in [
        col_rank_unutar, col_wr_unutar, col_mean_unutar, col_n_unutar,
        col_rank_izvan, col_wr_izvan, col_mean_izvan, col_n_izvan,
    ] if c in wide.columns]
    show = wide[cols].head(TOP_N).copy()
    for c in [x for x in show.columns if "postotak_tocnih_ulaza" in x or "prosjek_povrata_" in x]:
        show[c] = show[c] * 100
    print(f"=== Prvih {TOP_N} strategija po postotku točnih ulaza (unutar uzorka) ===")
    print(show.round(2).astype(str).replace("nan", "—").to_string())

    print(f"\n=== Obitelji signala — postotak točnih ulaza (×100) ===")
    fam_show = (
        by_family.pivot(index="family", columns="period", values="win_rate")
        .rename(columns={PERIOD_UNUTAR: PERIOD_UNUTAR, PERIOD_IZVAN: PERIOD_IZVAN})
        * 100
    )
    fam_show.index.name = "obitelj_signala"
    print(fam_show.round(1).to_string())

    if col_wr_unutar in wide.columns and col_wr_izvan in wide.columns:
        rho = wide[col_wr_unutar].corr(wide[col_wr_izvan], method="spearman")
        print(
            f"\nSpearmanova korelacija rangova (postotak točnih ulaza unutar vs izvan uzorka): {rho:.2f}"
        )

    print(
        f"\nCSV (red 2 = objašnjenje ispod svakog stupca): "
        f"{out_dir}/rezultati_signali_5d{OUT_TAG}.csv, "
        f"{out_dir}/rezultati_prosjek_5d{OUT_TAG}.csv, "
        f"{out_dir}/rezultati_prosjek_obitelj_5d{OUT_TAG}.csv, "
        f"{out_dir}/rezultati_prosjek_5d_po_periodu{OUT_TAG}.csv, "
        f"{legend_path}"
    )
    print(
        "\nRangiranje: postotak točnih ulaza (veći = bolje); pri izjednačenosti — prosjek povrata."
    )
    print("U terminal tablici postotak točnosti i prosjek povrata prikazani su ×100.")


if __name__ == "__main__":
    main()