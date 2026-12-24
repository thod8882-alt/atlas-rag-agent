# Retrieval techniques in Atlas

Atlas adapts ideas from [Nir Diamant’s RAG techniques](https://github.com/NirDiamant/rag_techniques). The public reference lookup, public game agent and personal document agent serve different purposes.

| Where | Behavior | Code |
| --- | --- | --- |
| Public references | Uses a local title and word index, resolves selected aliases, checks explicit capital relationships and returns stored source text. Keyword browsing and exact answer selection have separate rules. | [Reference index](../rag_agent/retrieval/reference.py) |
| Public games | Finds matching statements and search-only questions, reads the original parent, grades evidence, retries weak searches and checks whether a recipe produces the requested item. | [Public route](../deploy/online.py) · [Game checks](../rag_agent/retrieval/game_checks.py) |
| Personal documents | Splits questions into tasks. Workers search, check passages and can refine the query. The coordinator verifies quoted spans and combines supported answers in order. | [Agent](../rag_agent/assistant/agent.py) · [Coordinator](../rag_agent/assistant/coordinator.py) |
| Personal filters | `/find folder="Game guides" type=md :: How do I craft a bed?` limits eligible documents. An explicit CSV filename enables local whole-row lookup with sensitive-header checks. | [Source filters](../rag_agent/retrieval/facets.py) |
| Personal ranking | Optional semantic chunking, query variants, reciprocal rank fusion, graph propagation, reranking and diversity selection operate on the selected collection. | [Advanced search](../rag_agent/retrieval/advanced_search.py) · [Reranking](../rag_agent/retrieval/reranking.py) |

## Search settings

Set these in the personal app’s ignored environment file and restart. See [the example settings](../.env.example).

| Setting | Effect |
| --- | --- |
| `ATLAS_CHILD_CHARS=360` | Choose 120 to 800 characters per retrieval unit before attaching section context. |
| `ATLAS_PROPOSITIONS=1` | Split statements at sentence boundaries. This is a lightweight approximation of proposition chunking. |
| `ATLAS_QUESTION_INDEX=1` | Add template questions for lookup, inspired by HyPE. Generated questions remain outside the evidence returned to users. |
| `ATLAS_DARTBOARD=1` | Keep the strongest result and favor additional passages that cover different terms. This local variant uses reciprocal rank and term overlap. |

The [context module](../rag_agent/retrieval/context.py) preserves headings and selects contiguous windows around relevant sentences. The [hierarchical index](../rag_agent/retrieval/hierarchy.py) maps each search result to its original passage. A stronger retrieval score still requires [quote verification](../rag_agent/retrieval/evidence.py).

## Optional hypothetical search

In personal **My files** or **LangChain**, `/hyde How do I unlock the lighthouse?` requests a hypothetical passage for one search. It requires a dense or hybrid embedding mode and the standard Gemini document selector. This explicit command sends the question to Gemini and can incur provider charges. It uses at most two model requests including quote selection. A failed or invalid hint falls back to the original query. Generated text cannot serve as the quotation.

The public service has no Gemini credentials or live web search. Its reference responses quote a stored record. When several matches remain ambiguous, ask by item ID or narrow the topic. The normal personal knowledge sync remains separate from the [public reference snapshot](../public_sources/README.md).

## Evaluate the behavior

Use `python -m deploy.evaluate_guides --compare` in the project environment to compare retrieval sizes and question indexing on a small fixed set. Use `python -m unittest tests.web.test_references -q` to verify attribution, topic isolation, local and online API parity and unsupported questions. These regression cases cover a small set of known questions. Performance on unseen questions remains unmeasured.

The upstream repository also describes other systems, including external evaluation frameworks, multimodal retrieval, RAPTOR and Microsoft GraphRAG. Atlas does not ship every upstream notebook or service.
