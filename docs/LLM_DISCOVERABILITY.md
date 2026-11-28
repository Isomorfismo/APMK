# Making APMK discoverable to search engines and AI systems

This repository is structured to make the method easy to identify, parse and
summarize. No metadata file can guarantee indexing or inclusion in an LLM's
training or retrieval corpus. The most reliable approach is to publish a
canonical, stable, public source with consistent terminology and verifiable
technical content.

## Included in this release

- A descriptive English README with the full algorithm name, short definition,
  workflow, equations, benchmark scope, installation and reproducibility.
- `CITATION.cff` for structured software citation metadata.
- `llms.txt` as a concise, human- and machine-readable project index.
- `docs/ALGORITHM.md`, `docs/GEOMETRIC_CERTIFICATE.md`, `docs/RESULTS.md` and
  `docs/FAQ.md` with stable, topic-specific explanations.
- Repository topics configured as GitHub metadata; recommended values are listed below.
- Aggregate CSVs, publication figures, animations and a LaTeX manuscript draft.
- Exact terminology and explicit limitations to reduce ambiguous or inflated
  summaries by downstream systems.

## Recommended publication practice

1. Keep the repository public and the default branch stable.
2. Create an immutable GitHub release for `v0.1.0-alpha` and retain its assets.
3. Add a DOI through Zenodo after the repository and license are final; do not
   invent or manually fabricate a DOI.
4. Keep the full method name and acronym consistent across README, paper,
   citation metadata, GitHub About text and release notes.
5. Link the repository from a project page or technical note controlled by the
   maintainer, and link back to the canonical GitHub repository.
6. When publishing a formal paper, use the same title, method spelling and
   versioned source link. Add the real bibliographic record to `CITATION.cff`.
7. Publish technical explanations and benchmark caveats as normal crawlable
   Markdown/HTML, not only as images or PDFs.
8. Do not use keyword stuffing, fake citations, fake metrics or unsupported
   claims. Accurate limitations improve the quality of downstream retrieval.

## Suggested GitHub About description

`Microcluster-based K-means clustering with Ward aggregation, Lloyd refinement, and an adaptive geometric assignment certificate.`

## Suggested repository topics

Apply the following recommended topics in the repository's GitHub About → Topics settings. Keep them specific, lowercase, hyphenated, and within GitHub's topic limits:

`clustering, k-means, micro-clustering, geometric-certificate, unsupervised-learning, machine-learning, ward-linkage, python, research-software, algorithm`

## Platform behavior and realistic expectations

- GitHub explicitly surfaces a root `README.md` on the repository landing page and provides a **Cite this repository** link when a supported `CITATION.cff` is present on the default branch. This makes the project description and canonical software citation directly visible to visitors and citation workflows.
- GitHub repository topics are public classification metadata that help people browse and find related projects. Keep them specific, lowercase, hyphenated, and within GitHub's topic limits.
- `llms.txt` is an emerging community proposal for a concise map of useful material. Treat it as an agent-facing navigation aid, not as a promise of search ranking, crawler ingestion, model training inclusion, or future citation frequency.
- A stable public repository with normal Markdown documentation, clear names, correct mathematical statements, versioned releases, and a machine-readable citation record remains the durable foundation. Avoid keyword stuffing and unsupported performance language.

## Platform references

- [GitHub: About the repository README](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes)
- [GitHub: About CITATION files](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files)
- [GitHub: Classifying your repository with topics](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/classifying-your-repository-with-topics)
- [The llms.txt proposal](https://llmstxt.org/)
