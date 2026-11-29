
import json
import os
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import requests

API_KEY = os.environ["UM_API_KEY"]
URL = "https://dane.um.warszawa.pl/api/action/get_bgk_rcn"
HEADERS = {"Authorization": API_KEY, "Content-Type": "application/json; charset=utf-8"}

BASE = Path(__file__).parent
OUT_DIR = BASE / "parts"
OUT_DIR.mkdir(exist_ok=True)


def ascii_name(s):
    s = s.replace("ł", "l").replace("Ł", "L")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return s.replace("-", "").replace(" ", "")


DISTRICTS = [ascii_name(d) for d in [
    "Bemowo", "Białołęka", "Bielany", "Mokotów", "Ochota",
    "Praga-Południe", "Praga-Północ", "Rembertów", "Targówek", "Ursus",
    "Ursynów", "Wawer", "Wesoła", "Wilanów", "Włochy",
    "Śródmieście", "Wola", "Żoliborz",
]]
MARKETS = ["rynekPierwotny", "rynekWtorny"]
YEARS = range(2016, 2027)


def fetch(district, market, year, retries=3):
    payload = {
        "dzielnica": district,
        "rodzajNieruchomosci": "nieruchomoscLokalowa",
        "rodzajRynku": market,
        "rok": year,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for attempt in range(retries):
        try:
            r = requests.post(URL, headers=HEADERS, data=body, timeout=180)
        except requests.RequestException as e:
            print(f"  network error ({e}), retry {attempt + 1}")
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                print(f"  NOT JSON {district}/{market}/{year}: {r.text[:100]!r}")
                return None
        if r.status_code in (429, 500, 502, 503, 504):
            print(f"  HTTP {r.status_code}, retry {attempt + 1}")
            time.sleep(2 * (attempt + 1))
            continue
        print(f"  HTTP {r.status_code} {district}/{market}/{year}: {r.text[:100]}")
        return None
    return None


def find_features(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get("features"), list):
            return obj["features"]
        for v in obj.values():
            found = find_features(v)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = find_features(v)
            if found:
                return found
    return None


COLUMNS = ["dzielnica", "rok", "rynek", "id_transakcji", "id_lokalu", "data",
           "ulica", "numer", "funkcja", "izby", "pietro", "powierzchnia_m2",
           "cena_brutto", "cena_za_m2", "sprzedajacy", "kupujacy"]


def job(district, market, year):
    out = OUT_DIR / f"{district}_{market}_{year}.csv"
    if out.exists():
        return f"SKIP    {district} {market} {year}"
    data = fetch(district, market, year)
    if data is None:
        return f"FAILED  {district} {market} {year}"

    rows = []
    for ft in find_features(data) or []:
        p = ft["properties"]
        if "idLokalu" not in p:
            continue
        t = p["nieruchomosc"]["transakcja"]
        addr = (p.get("adresBudynkuZLokalem") or [{}])[0]
        area, price = p.get("powUzytkowaLokalu"), p.get("cenaLokaluBrutto")
        rows.append({
            "dzielnica": district, "rok": year, "rynek": t["rodzajRynku"],
            "id_transakcji": t["oznaczenieTransakcji"], "id_lokalu": p["idLokalu"],
            "data": t["dokument"]["dataSporzadzeniaDokumentu"],
            "ulica": addr.get("ulica"), "numer": addr.get("numerPorzadkowy"),
            "funkcja": p.get("funkcjaLokalu"), "izby": p.get("liczbaIzb"),
            "pietro": p.get("nrKondygnacji"), "powierzchnia_m2": area,
            "cena_brutto": price,
            "cena_za_m2": round(price / area, 2) if price and area else None,
            "sprzedajacy": t["stronaSprzedajaca"], "kupujacy": t["stronaKupujaca"],
        })
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out, index=False, encoding="utf-8-sig")
    return f"{'OK     ' if rows else 'EMPTY  '} {district} {market} {year} ({len(rows)} units)"


if __name__ == "__main__":
    tasks = [(d, m, y) for d in DISTRICTS for m in MARKETS for y in YEARS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(job, *t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(tasks)}] {fut.result()}")

    files = list(OUT_DIR.glob("*.csv"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df = df.drop_duplicates(subset=["id_transakcji", "id_lokalu"])
    df.to_csv(BASE / "transakcje_all.csv", index=False, encoding="utf-8-sig")
    print("Total rows:", len(df))

