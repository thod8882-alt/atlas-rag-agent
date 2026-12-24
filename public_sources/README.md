# Atlas public reference collection

This release contains **7,125 public reference entries**. They share a search index and retain their own publication terms. The four game guides are packaged separately from [these Markdown files](../game_guides/) and [Emberfall](../examples/emberfall.md).

| Collection | Count | What the record contains | Attribution and reuse |
| --- | ---: | --- | --- |
| [Wikidata](wikidata.jsonl) | 6,937 | One English description and its item label. Each QID links to its item page. | Wikidata contributors · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) · [Data access](https://www.wikidata.org/wiki/Wikidata:Data_access) |
| [English Wikipedia](wikipedia.jsonl) | 188 | An introductory passage from an identified article revision. Markup was removed and whitespace normalized. | English Wikipedia contributors · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Copyright and attribution](https://en.wikipedia.org/wiki/Wikipedia:Copyrights) |

There are **zero full articles** in this reference collection. The public sources include some overlapping subjects. A distinct ID represents a source record, and different entities can share the same description. Search hits, translations, index chunks and generated questions never increase the record count. The collection covers selected topics and has gaps.

Each JSONL row carries its source title, item ID, topic, evidence text, canonical item or revision URL, contributor credit, license name and URL, retrieval date and SHA-256 of the text. Article rows carry the revision number. For each Wikipedia excerpt, follow its URL to the article revision and history for contributor attribution. Excerpts retain the linked CC BY-SA 4.0 license. Preserve that credit, the article link, license and notice of changes when redistributing them. The licenses cover the identified data and excerpts only.

## How to check a quotation

1. In [Atlas](https://atlas-rag-play.vercel.app), try **What is machine learning?** Open the citation, follow [the source revision](https://en.wikipedia.org/w/index.php?oldid=1392544201) and compare the introduction.
2. Ask **Q319** for the [short description of Jupiter](https://www.wikidata.org/wiki/Q319), or **What is Jupiter?** for the [longer introductory passage](https://en.wikipedia.org/w/index.php?oldid=1392275269).
3. In personal Atlas, use **My files** and prefix these questions with `/reference`. This bypasses private documents and external models.

The December 24, 2026 snapshot passed structural and provenance checks. On collection, 16 sampled Wikidata titles and descriptions matched their live item pages, and 15 sampled Wikipedia passages matched their linked revisions. These comparisons check that quotations match the sources. The underlying claims have not all been independently fact-checked. Wikidata item pages can change after import. The snapshot hash identifies the text used at retrieval time.

## How the collection is built

[Wikidata ingestion](../rag_agent/ingestion/wikidata.py) queries only the [public seed IDs](seed-topics.json) and selected item classes. Within a class, the query prioritizes heavily linked items, so coverage favors subjects with more Wikimedia links. The importer skips missing English evidence, generic categories, unsafe text and duplicates. A class with no results stays empty.

[Wikipedia ingestion](../rag_agent/ingestion/wikipedia.py) considered [228 titles](article-topics.json). It accepted 188 excerpts and excluded 40 candidates. It checks for usable source text, revision consistency, a recognized citation template on the page and quality warnings in the lead. An article bibliography does not guarantee a footnote for every sentence. The importer keeps text only.

[Snapshot validation](../rag_agent/ingestion/store.py) rejects invalid field sets, IDs, hashes, attribution, URLs and license metadata before packaging. [The public builder](../deploy/public_bundle.py) includes exactly the two listed JSONL sources as a compressed text file and retrieves the four game guides from Git. It excludes the user's data folder, SQLite library, PC index, credentials, training artifacts and raw import checkpoints.

## Reproduce the checks

Run these offline commands from the repository root after [setup](../README.md#start-on-windows).

```powershell
.\.venv\Scripts\python.exe -m rag_agent.ingestion.wikidata check
.\.venv\Scripts\python.exe -m unittest tests.web.test_references tests.assistant.test_wikipedia_ingestion -q
.\.venv\Scripts\python.exe -m deploy.public_bundle
```

The last command prepares `output/public-atlas/` locally. Deployment is a separate action. To compare a small sample to current Wikidata pages, use `python -m rag_agent.ingestion.verify` in the project environment. This step needs an internet connection.

For a new snapshot, use a separate clean working copy and keep the previous snapshot available. The sequential fetch commands below contact Wikimedia. Checkpoints in `output/public-import/` let interrupted jobs resume. Use a fresh checkpoint directory for a new collection date. The Wikipedia importer requires an empty destination. Review any changed counts, source terms and rejected pages before releasing an update.

```powershell
.\.venv\Scripts\python.exe -m rag_agent.ingestion.wikidata collect
.\.venv\Scripts\python.exe -m rag_agent.ingestion.wikidata build --limit 9696
.\.venv\Scripts\python.exe -m rag_agent.ingestion.wikipedia
```

The combined build accepts up to 9,996 reference entries alongside the four guides. A smaller release is expected when the source evidence is insufficient.
