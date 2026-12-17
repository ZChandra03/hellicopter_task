# Citations: status (checked 2026-12-17)

All 15 references in the drafts were confirmed. For each, the title, authors,
year, venue and DOI or identifier were checked against PubMed (biomedical
venues), the arXiv listing, or the NeurIPS proceedings page. Each was also
checked against the sentence that cites it. All are in `references.bib`.

## Unconfirmed references

None.

## Changes made while checking

- **Orhan & Ma 2017** covers generic, mostly feed-forward networks, not RNNs
  specifically. The intro now says "generic networks trained with error-based
  feedback" and cites Schaeffer et al. 2020 for the RNN case.
- **Glaze et al. 2015 and Piet et al. 2018.** The sentence now separates the
  two: humans adapt imperfectly (Glaze), rats close to the optimal timescale
  (Piet).
- **Adams & MacKay 2007** is cited for online Bayesian change-point
  inference. Wilson et al. 2010 is cited for inferring the hazard rate.
- **Discussion.** A claim about "existing training-history datasets" had no
  source. It was rewritten as a prediction without a citation.

## Gaps: claims that could use a citation (none added yet)

These need a reference chosen and checked; none has been added.

- Other studies of the learning dynamics of RNNs on cognitive tasks, i.e.
  related work on staged learning in recurrent networks.
- Methods: participation ratio. A candidate, Gao et al. 2017 (bioRxiv,
  doi:10.1101/214262), exists, but I could not confirm that it defines or uses
  the participation ratio, so it is not cited.

Added after checking:
- Kornblith et al. 2019 (ICML), for linear CKA.
- Geiger et al. 2021 (NeurIPS; arXiv 2106.02997), for interchange
  interventions, i.e. state patching.
