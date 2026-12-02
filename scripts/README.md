# Research campaign scripts

These scripts are the author's one-off research campaigns. They are not part of the installable package. They are not tested, and CI does not run them. You do not need them for the [quickstart](../README.md#quickstart).

Install the package first (`pip install -e .` from the repository root).

## Scripts that need external adapters

Some scripts import private database adapters. **These adapters are not in this repository.** Without them, the script stops at start-up with a message that names the missing modules.

| Script | Required adapters (Python modules) |
|---|---|
| `casing_multi_database_harvester.py` | `ntu_cdp`, `primo`, `statista`, `summon`, `passport`, `emis`, `factiva` (optional: `dr_ntu`, `nus_ebsco`, `nus_proquest`) |
| `deep_multi_database_campaign.py` | `ntu_cdp`, `primo`, `statista`, `summon` (optional: `dr_ntu`) |
| `multi_database_deep_search.py` | `primo`, `summon` (optional: `dr_ntu`) |
| `search_ntu_nus_ontologies.py` | `primo`, `summon` |

To supply your own adapters, set `CORPUS_SYNTHESIS_ADAPTERS_DIR` to the folder that holds them. Python imports code from that folder, so use only a folder that you trust. This repository does not specify the adapter interface. Read the calls in each script.

## Other campaign scripts

| Script | What it calls |
|---|---|
| `soclaas_consensus_campaign.py` | Consensus (needs `CONSENSUS_API_KEY`) |
| `soclaas_functional_campaign.py` | The package's parallel research dispatcher |
| `soclaas_parallel_campaign.py` | The package's parallel research dispatcher |
| `soclaas_verified_web_campaign.py` | The public arXiv and OpenAlex APIs |

`casing_master_queries.json` holds the search targets that the campaigns use.

All of these scripts read and write under `CORPUS_SYNTHESIS_HOME` (see [configuration](../README.md#configuration)).

## Before you run anything

- Licensed databases (library services and commercial research products) have terms of use. Many of them do not permit automated searching, bulk downloading or text and data mining. Check the licence of each database, and get permission, before you automate it.
- Some scripts contain institution-specific URLs. They work only for people who have lawful access through that institution.
- Check the `User-Agent` string in a script and set your own before you call a public API.
