# analytics-cup-basketball

Progetto per l'[Analytics Cup 2.0](https://pysport.org/analytics-cup/editions/analytics-cup2) (PySport x SkillCorner), track Basketball, sul dataset [SkillCorner opendata-basketball](https://github.com/SkillCorner/opendata-basketball) (Liga ACB 2025/26). Scadenza submission: 18 dicembre 2026.

> README di lavoro: verrà sostituito dal README di submission (max 1000 parole, in inglese).

## Setup

Prerequisiti: [git](https://git-scm.com), [git-lfs](https://git-lfs.com), [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mattiacoltro/analytics-cup-basketball.git
cd analytics-cup-basketball
uv sync
uv run nbstripout --install --attributes .gitattributes
uv run python scripts/fetch_data.py 
```

- `uv sync` crea `.venv` con le versioni esatte di `uv.lock` (scarica anche Python 3.12 se manca).
- `nbstripout` toglie gli output dai notebook prima di ogni commit (va attivato una volta per clone).
- Con `uv run` non serve attivare il venv.

## Dati

```bash
uv run python scripts/fetch_data.py                        # tutto (~400 MB)
uv run python scripts/fetch_data.py --games 114086 114099  # tracking solo di alcune partite
uv run python scripts/fetch_data.py --check-updates        # controlla nuove versioni, non scarica
```

I dati finiscono in `data/raw/opendata-basketball/` (esclusa da git) alla versione fissata da `PINNED_COMMIT` in [scripts/fetch_data.py](scripts/fetch_data.py). Lo script si può rilanciare: scarica solo ciò che manca.

Per aggiornare la versione: `--check-updates`, sostituire `PINNED_COMMIT`, rilanciare lo script, committare spiegando cosa cambia.

Documentazione dello schema: `data/raw/opendata-basketball/docs/` (Primer e data dictionary).

## Struttura

```
scripts/     script eseguibili (fetch dei dati)
src/         codice riutilizzabile, importabile da notebook e test
notebooks/   EDA e analisi, nominati 01_..., 02_...
data/        dati locali, mai committati
```

## Convenzioni

- Dipendenze solo con `uv add <pacchetto>` (`uv add --dev` per strumenti di sviluppo); `uv.lock` va committato.
- Prima del commit: `uv run ruff check .` e `uv run ruff format .`
- Lavoro su branch e merge su `main` tramite pull request.

## Licenza

Codice: [MIT](LICENSE). Dati: SkillCorner, secondo le condizioni del repository [opendata-basketball](https://github.com/SkillCorner/opendata-basketball) e del regolamento della challenge.
