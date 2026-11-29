"""
Prepare the dashboard dataset.

Reads the raw CSV produced by the ingestion script,
cleans it, translates every Polish category label to English and writes a

"""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "data" / "transactions.csv.gz"

MIN_AREA, MAX_AREA = 10, 300  # m2, obvious data errors outside this range are dropped

# ---------------------------------------------------------------- translations
# Keys are the ASCII names used by the ingestion script. District names are
# proper nouns, so they keep their official spelling; only the ones that have a
# standard English form are translated. Edit freely.
DISTRICT_EN = {
    "Bemowo": "Bemowo",
    "Bialoleka": "Białołęka",
    "Bielany": "Bielany",
    "Mokotow": "Mokotów",
    "Ochota": "Ochota",
    "PragaPoludnie": "Praga South",
    "PragaPolnoc": "Praga North",
    "Rembertow": "Rembertów",
    "Targowek": "Targówek",
    "Ursus": "Ursus",
    "Ursynow": "Ursynów",
    "Wawer": "Wawer",
    "Wesola": "Wesoła",
    "Wilanow": "Wilanów",
    "Wlochy": "Włochy",
    "Srodmiescie": "Śródmieście (City Centre)",
    "Wola": "Wola",
    "Zoliborz": "Żoliborz",
}

MARKET_EN = {
    "rynekPierwotny": "Primary market",
    "rynekWtorny": "Secondary market",
}

# Seller / buyer types. Anything not listed here is reported when you run the
# script, so you can add it.
PARTY_EN = {
    "osobaFizyczna": "Individual",
    "osobaPrawna": "Legal entity",
    "skarbPanstwa": "State Treasury",
    "jednostkaSamorzaduTerytorialnego": "Local government",
}


def camel_to_words(value):
    """Fallback for unknown codes: 'someCodeName' -> 'Some code name'."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", str(value)).capitalize()


def translate(series, mapping, what):
    unknown = sorted(set(series.dropna().unique()) - set(mapping))
    if unknown:
        print(f"WARNING - untranslated {what} values (add them to the dictionary "
              f"in prepare_data.py): {unknown}")
    return series.map(
        lambda v: "Unknown" if pd.isna(v) else mapping.get(v, camel_to_words(v)))


def find_source():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for p in (HERE / "transakcje_all.csv", HERE.parent / "transakcje_all.csv"):
        if p.exists():
            return p
    sys.exit("transakcje_all.csv not found. Pass its path: "
             'python prepare_data.py "path/to/transakcje_all.csv"')


def main():
    src = find_source()
    df = pd.read_csv(src)
    print(f"Read {len(df):,} rows from {src}")

    # id_lokalu is empty in ~10% of rows, so it cannot be a dedup key on its own:
    # dedupe by id where there is one, by exact row match where there is not.
    has_id = df["id_lokalu"].notna()
    df = pd.concat([
        df[has_id].drop_duplicates(subset=["id_transakcji", "id_lokalu"]),
        df[~has_id].drop_duplicates(),
    ], ignore_index=True)
    print(f"After removing duplicates: {len(df):,}")

    df = df[df["funkcja"] == "mieszkalna"]          # residential units (apartments)
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df = df.dropna(subset=["data"])
    df = df[df["powierzchnia_m2"].between(MIN_AREA, MAX_AREA)]
    print(f"Residential units with valid date and area: {len(df):,}")

    rooms = pd.to_numeric(df["izby"], errors="coerce")
    out = pd.DataFrame({
        "district": translate(df["dzielnica"], DISTRICT_EN, "district"),
        "date": df["data"].dt.strftime("%Y-%m-%d"),
        "year": df["data"].dt.year,
        "market": translate(df["rynek"], MARKET_EN, "market"),
        # 0 rooms in a residential unit means "unknown", not a real value
        "rooms": rooms.where(rooms > 0).round().astype("Int64"),
        "floor": pd.to_numeric(df["pietro"], errors="coerce").round().astype("Int64"),
        "area_m2": df["powierzchnia_m2"].round(1),
        "price_pln": df["cena_brutto"].round(0),
        "price_per_m2": df["cena_za_m2"].round(0),
        "seller_type": translate(df["sprzedajacy"], PARTY_EN, "seller type"),
        "buyer_type": translate(df["kupujacy"], PARTY_EN, "buyer type"),
    }).reset_index(drop=True)

    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False)                     # .gz extension -> gzip

    print(f"\nSaved {len(out):,} rows to {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB)")
    print("\nMissing values:")
    print(out.isna().sum().to_string())
    print("\nRows per year:")
    print(out["year"].value_counts().sort_index().to_string())
    for col in ["market", "buyer_type", "seller_type"]:
        print(f"\n{col} values:")
        print(out[col].value_counts().to_string())


if __name__ == "__main__":
    main()
