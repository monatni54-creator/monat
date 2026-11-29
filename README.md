# Warsaw apartment prices: Streamlit dashboard

Interactive dashboard (Streamlit + Plotly) built on apartment transactions from the
Warsaw Real Estate Price Register (RCN), with an optional AI assistant (OpenAI).

## Project layout

| File | Purpose |
|---|---|
| `prepare_data.py` | Cleans the raw CSV, translates Polish labels to English, writes `data/transactions.csv.gz` |
| `analysis.py` | Calculations (growth, windows, AI context). No UI code |
| `app.py` | The dashboard |
| `data/transactions.csv.gz` | The dataset the dashboard loads (created by `prepare_data.py`) |
| `requirements.txt` | Python packages |
| `.streamlit/secrets.toml.example` | Template for the OpenAI key |

The dashboard never calls the Warsaw API. Your API key and the slow download stay in the
ingestion script. The app only reads the prepared file.

## Run locally (Windows PowerShell)

```powershell
cd path\to\warsaw_dashboard
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. build the dashboard dataset from your raw CSV
python prepare_data.py "C:\Users\Haniye\Desktop\API key\transakcje_all.csv"

# 2. start the app
streamlit run app.py
```

`prepare_data.py` prints a warning for any Polish category value it does not know how to
translate. Add it to the dictionaries at the top of the file and run it again.

### Enable the AI assistant locally (optional)

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put your key in it.
That file is git-ignored. Without a key, the AI tab shows a short "switched off" notice
and the rest of the dashboard works normally.

## Deploy on Streamlit Community Cloud (free)

1. Create a GitHub repository and commit: `app.py`, `analysis.py`, `prepare_data.py`,
   `requirements.txt`, `README.md`, `.gitignore`, `.streamlit/secrets.toml.example` and
   `data/transactions.csv.gz`.
   Do **not** commit the raw `transakcje_all.csv`, the `parts` folder, or
   `.streamlit/secrets.toml` (the `.gitignore` already excludes them).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose your repository and branch, and set the main file to `app.py`.
4. Open **Advanced settings → Secrets** and paste:
   ```toml
   OPENAI_API_KEY = "sk-your-key"
   ```
5. Click **Deploy**. You get a public `*.streamlit.app` link.

To update the data later: re-run `prepare_data.py`, commit the new
`data/transactions.csv.gz`, and push. The app redeploys itself.

## AI assistant: how it works and how to keep it cheap and safe

- It does **not** see individual transactions. At start-up the app builds a compact text summary
  (district statistics, yearly medians, growth table, buyer shares), and the model answers
  only from that summary.
- Each visitor session is limited to 15 questions (`MAX_QUESTIONS_PER_SESSION`), and only the last
  few messages are sent each time.
- Set a monthly spending limit in your OpenAI account. This is the real protection if the link
  is shared widely.
- The key lives only in Streamlit secrets. Never put it in the code or the repository.
- `OPENAI_MODEL` defaults to `gpt-4o-mini`. If your account uses a different model, set the
  name in secrets.

## Data source and terms

Data: Capital City of Warsaw (Urząd m.st. Warszawy), Real Estate Price Register (RCN),
https://dane.um.warszawa.pl. The portal's re-use conditions ask you to credit the source (the
dashboard footer does this). Check the current conditions on the portal before publishing.

## Troubleshooting

- **"Data file not found"**: run `prepare_data.py` first.
- **Chart or deprecation warnings after a Streamlit upgrade**: they are harmless. The app tries the
  new `width="stretch"` option first and falls back to `use_container_width=True`.
- **The AI tab says it could not answer**: check the key, the model name, and your OpenAI
  usage limits.
