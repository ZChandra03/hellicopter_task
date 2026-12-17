# Literature notes and candidate new directions

Source: the 13 PDFs in the owner's `Downloads\papers` folder, read from their text
(pdftotext), plus a short web search for closely related recent work. Citations are
copied from the PDFs' title pages. Papers found only online are marked
**[web; verify before citing]**.

Our results in one line each, for reference:
- **Stages:** hazard-blind integration (last evidence / fixed leak) → incubation (hazard
  signal in low-variance directions) → promotion (hazard becomes a leading axis with a
  slow mode) → gating (hazard controls retention).
- **Causal tests:** state patching and imposing a decoded hazard set retention.
- **High noise:** at σ = 3 networks under-gate and look like a sign-flip-count observer.
- **Hazard-only plateau:** the hazard readout is contaminated by the signed belief, and
  the second step removes that.

Training cost on the GTX 1070: one 30-epoch run takes about 35–65 s (`done.json`). The
cost of a new condition is therefore dominated by analysis, not training. A 30-run cell
(3 architectures × 10 seeds) trains in about 30 min; the state-space pass adds about
1–2 h.

---

## Papers in the folder

### 1. Sussillo & Barak 2013 — "Opening the black box: low-dimensional dynamics in high-dimensional recurrent neural networks", *Neural Computation* 25:626–649, doi:10.1162/NECO_a_00409 (already cited)
- **Summary:** Finds fixed points and slow points of trained RNNs by minimising the speed
  q(x) = ½|F(x) − x|², then linearises around them to reverse-engineer the mechanism
  (flip-flop, sine generator, moving average).
- **Relation to us:** we linearise at sampled states (slow modes, `dynamics/`) but never
  locate fixed or slow points.
- **Gap:** a fixed-point portrait per stage would turn "stage 1 is a line, final is a
  hazard arc" from a PCA statement into a dynamical one. Under zero input, is the final
  network a 2-D manifold of slow points (belief × hazard), and stage 1 a 1-D line or a
  single point?

### 2. Barak 2017 — "Recurrent neural networks as versatile tools of neuroscience research", *Curr. Opin. Neurobiol.* 46:1–6, doi:10.1016/j.conb.2017.06.003
- **Summary:** Review of the train-then-reverse-engineer workflow. Open questions it lists:
  how invariant are solutions across networks; how do they depend on architecture and
  learning rule; and "reverse engineering during the training phase can provide links to
  learning".
- **Relation to us:** our paper answers that last call directly: reverse engineering
  across dense training checkpoints. Our invariance results (same stages in GRU, LSTM and
  RNN; different geometry) address its "space of solutions" question. Good framing
  citation for the Introduction.

### 3. Rivkind & Barak 2017 — "Local dynamics in trained recurrent neural networks", *Phys. Rev. Lett.* 118:258101, doi:10.1103/PhysRevLett.118.258101
- **Summary:** Mean-field theory for reservoir networks trained to hold M fixed points. The
  output dynamics near each attractor obey a low-order (M-th order) linear ODE, so only M
  eigenvalues move when the loop closes; the rest of the spectrum is unobservable. The
  output timescale stays finite even when internal timescales diverge.
- **Relation to us:** this is the theory behind our "slow modes". Training adds exactly one
  task-relevant outlier eigenvalue per memory variable, and the bulk stays. Our promotion
  step, "the network gains one eigenvalue near 1 aligned with hazard", is the trained-RNN
  analogue.
- **Gap:** track the full Jacobian spectrum at each checkpoint (bulk radius plus outliers).
  Test whether exactly one new outlier leaves the bulk at promotion, and whether the
  output-relevant timescale stays fixed while the bulk changes.

### 4. Mastrogiuseppe & Ostojic 2018 — "Linking connectivity, dynamics, and computations in low-rank recurrent neural networks", *Neuron* 99:609–623, doi:10.1016/j.neuron.2018.07.003 (already cited)
- **Summary:** In networks with connectivity J = random + low-rank structure, dynamics live
  in the span of the low-rank vectors plus the inputs. Computations (e.g. context-dependent
  integration) follow from the overlaps between connectivity vectors.
- **Relation to us:** our latent-circuit and top-k results ("GRU report needs 3–4 units")
  are informal low-rank statements.
- **Gap:** measure the rank of the learned connectivity, not of the activity (see 6).

### 5. Beiran, Dubreuil, Valente, Mastrogiuseppe & Ostojic 2021 — "Shaping dynamics with multiple populations in low-rank recurrent networks", *Neural Computation* 33:1572–1615, doi:10.1162/neco_a_01381
- **Summary:** In low-rank RNNs whose connectivity vectors form a Gaussian mixture, the rank
  sets the dimensionality and the number of populations sets which dynamics can be
  realised. With one population the dynamics are very restricted. With enough
  populations, a rank-R network can approximate any R-dimensional dynamical system.
- **Relation to us:** gating is a multiplicative interaction (hazard changes the sign of
  the belief update). In that framework this needs more than one population, i.e.
  gain-modulating subpopulations.
- **Gap:** a minimal-model test. Train rank-constrained vanilla RNNs (rank 1, 2, 3) and ask
  whether rank 1 can only reach the hazard-blind stage, and which rank and population
  structure is the minimum for gating.

### 6. Schuessler, Mastrogiuseppe, Dubreuil, Ostojic & Barak 2020 — "The interplay between randomness and structure during learning in RNNs", *NeurIPS 2020*
- **Summary:** Gradient-descent training of full-rank RNNs on neuroscience tasks changes
  the recurrent weights only by a low-rank ΔW = W − W₀. In a linear RNN this follows from
  the low-dimensional task, and the random W₀ speeds up learning.
- **Relation to us:** we have dense checkpoints including step 0, so ΔW(t) is free to
  compute.
- **Most direct new analysis:** does the singular-value spectrum of ΔW gain a second
  component exactly at the hazard transition (rank 1 → 2)? Does the new left/right
  singular vector align with the decoded hazard axis? This would tie the behavioural
  stages to a connectivity event, the "dimensionality expansion" in weights.

### 7. Recanatesi, Farrell, Lajoie, Deneve, Rigotti & Shea-Brown 2021 — "Predictive learning as a network mechanism for extracting low-dimensional latent space representations", *Nat. Commun.* 12:1417, doi:10.1038/s41467-021-21696-1
- **Summary:** RNNs trained only to predict the next observation develop low-dimensional
  (non-linearly transformed) representations of the latent variables of the environment.
  The authors quantify this with intrinsic dimensionality and linear decodability.
- **Relation to us:** our hazard is a latent variable that the networks learn from labels
  (joint and hazard objectives). Our controls show that report-only networks partly gate
  without hazard labels.
- **Gap:** a self-supervised objective, predicting the next evidence sample, with no hazard
  or state labels.
  - The optimal next-sample prediction requires the predictive belief (which depends on
    hazard), so a perfect predictor must gate.
  - Do hazard representation and gating emerge, and with the same stages?
  - This would show the stage sequence is a property of the inference problem, not of our
    supervision.

### 8. Molano-Mazón, Shao, Duque, Yang, Ostojic & de la Rocha 2023 — "Recurrent networks endowed with structural priors explain suboptimal animal behavior", *Curr. Biol.* 33:622–638, doi:10.1016/j.cub.2022.12.044
- **Summary:** Rats in a 2AFC task with serial correlations use across-trial evidence after
  correct trials but "reset" after errors, which is suboptimal. RNNs trained directly on the
  task do not reset. RNNs pre-trained on a more naturalistic multi-choice task do. In the
  pre-trained networks the across-trial evidence is still represented, but after errors it
  is "gated off" by a change in dynamics that decouples it from the decision.
- **Relation to us:** the closest mechanism in the folder. Their gating is a latent
  variable (outcome) controlling how accumulated evidence reaches the decision, as our
  hazard does.
- **Gaps:**
  1. Pre-training and curriculum (structural priors). Pre-train on a fixed-low-hazard
     task (pure integration) or a last-evidence task, then switch to the full task. Does a
     hazard-blind prior delay or prevent gating, like our `lastev_joint` networks which
     never gate? This turns the hazard-blind stage into a manipulable prior.
  2. Their "information is represented but not used" result matches our incubation and
     `lastev_joint` findings. Cite it in the Discussion.

### 9. Rajalingham, Piccato & Jazayeri 2022 — "Recurrent neural networks with explicit representation of dynamic latent variables can mimic behavioral patterns in a physical inference task", *Nat. Commun.* 13:5865, doi:10.1038/s41467-022-33581-6
- **Summary:** Many RNNs were trained on ball interception, with or without an auxiliary loss
  that forces explicit tracking of the latent ball position. Human and monkey behaviour was
  best matched by RNNs with that explicit dynamic latent representation.
- **Relation to us:** an exact analogue of our joint (latent hazard supervised) vs
  report-only comparison. They used it to adjudicate between models against primate
  behaviour.
- **Gap:** compare network behaviour to human or rat change-point behaviour, e.g. retention
  by hazard or effective learning rate vs change-point probability. Glaze et al. 2015 and
  Piet et al. 2018 are already cited. Which training regime and stage best matches people?
  Needs public datasets (a download, so your permission).

### 10. Remington, Narain, Hosseini & Jazayeri 2018 — "Flexible sensorimotor computations through rapid reconfiguration of cortical dynamics", *Neuron* 98:1005–1019, doi:10.1016/j.neuron.2018.05.020 (file named remington21)
- **Summary:** In a ready-set-go timing task, frontal-cortex trajectories are controlled by
  inputs (gain-like context) and by initial conditions set before the timed epoch. RNNs
  confirm these two control principles.
- **Relation to us:** hazard acts like their context input. It sets the state from which
  the next sample is integrated, i.e. an initial condition for the belief update. Our
  patching experiment is literally an initial-condition swap.
- **Gap:** test whether hazard works as an input-like gain or as an initial-condition
  offset. Does the hazard coordinate change the *speed or direction* of the belief
  flow (a gain) or only its *starting point*? Analysis of existing states.

### 11. Wang, Narain, Hosseini & Jazayeri 2018 — "Flexible timing by temporal scaling of cortical responses", *Nat. Neurosci.* 21:102, doi:10.1038/s41593-017-0028-6
- **Summary:** Medial frontal cortex responses scale in time with the produced interval. In
  RNNs, the scaling comes from nonlinear units and is controlled by the strength of a tonic
  input.
- **Relation to us:** analogy only: one latent variable (hazard) rescales another process
  (belief persistence).
- **Gap:** check whether belief decay across null steps is *temporally scaled* by
  hazard: the same trajectory shape, run faster at high hazard. Cheap analysis.

### 12. Yang, Joglekar, Song, Newsome & Wang 2019 — "Task representations in neural networks trained to perform many cognitive tasks", *Nat. Neurosci.* 22:297, doi:10.1038/s41593-018-0310-2
- **Summary:** One RNN trained on 20 tasks develops functional clusters of units by task
  variance, and compositional task representations.
- **Relation to us:** we work at population level only.
- **Gap:** single-unit task-variance analysis. Are there distinct unit clusters for belief
  vs hazard, and does a hazard cluster appear at promotion? This could link to the GRU/LSTM
  gate units: does the GRU's update gate z_t carry the hazard? That is a direct mechanism
  for the architecture difference. Cheap.

### 13. Chinoy, Tanwar & Buonomano 2022 — "A recurrent neural network model accounts for both timing and working memory components of an interval discrimination task", *Timing & Time Perception*, doi:10.1163/22134468-bja10058
- **Summary:** One RNN performs both the timing and the working-memory parts of interval
  discrimination with mixed selectivity. Memory is categorical (short/long) rather than
  parametric.
- **Relation to us:** weak. A possible link: our σ = 3 networks hold a coarse
  (categorical-like) hazard trace rather than a graded one.
- **Recommendation:** no new analysis.

## Closely related work found online (not in the folder)

- **Foucault & Meyniel 2021**, "Gated recurrence enables simple and accurate sequence
  prediction in stochastic, changing, and structured environments", *eLife* 10:e71801
  **[web; verify before citing]**.
  - Small gated RNNs trained on change-point sequence prediction come close to optimal and
    adapt their effective learning rate to volatility without weight changes. The authors
    credit gating, lateral connections and trained recurrent weights.
  - This is the **closest prior work** and must be cited and positioned against. It studies
    final networks; we study the learning trajectory, the hazard-blind stage, and causal
    tests.
  - A reviewer noted that large vanilla RNNs can match gated ones with more training. That
    fits our vanilla-RNN result (late but complete gating at σ = 1).
- **Meta-RL account of adaptation to volatility in RNNs** (bioRxiv 2024,
  doi:10.1101/2024.05.09.593363) **[web; verify before citing]**. LSTM agents adjust
  learning rate and exploration to volatility. This is related but uses an RL setting.
- **Pellegrino, Cayco-Gajic & Chadwick 2023**, "Low tensor rank learning of neural
  dynamics", NeurIPS 2023 **[web; verify before citing]**. Weights evolve within a fixed
  low-dimensional subspace over learning. This is a method for analysis 6 across
  checkpoints.

---

## Candidate new analyses and experiments, ranked by merit per cost

| # | What | Source | Adds | Cost on GTX 1070 |
|---|---|---|---|---|
| **A** | **Connectivity-change rank across training.** SVD of ΔW(t) = W_hh(t) − W_hh(0) (and of the GRU/LSTM gate blocks) at all 208 checkpoints. Find when a 2nd singular value emerges, and whether its singular vectors align with the decoded hazard axis and the slow mode. | Schuessler 20, Mastrogiuseppe 18, Rivkind 17 | Ties the behavioural stages to a **weight-space event**: "promotion = rank-1 → rank-2 connectivity change". A mechanistic level the paper now lacks. | Weights only, no training: **< 1 h** |
| **B** | **Self-supervised objective: predict the next evidence sample**, with no state or hazard labels; 3 archs × 10 seeds, σ = 1 (and σ = 2). Run the full pipeline. | Recanatesi 21 | Shows whether hazard-blind → gated staging is a property of the **inference problem itself**, not of our supervision. Strongest generality claim available. | Training ~30 min per σ; analysis ~2 h |
| **C** | **Minimal low-rank RNNs**: rank-1/2/3 (optionally 2-population) vanilla RNNs on the joint task. What rank is needed to gate? Does rank 1 stop at the hazard-blind stage? | Beiran 21, Mastrogiuseppe 18, Dubreuil 22 | A **minimal mechanistic model** with an analysable effective circuit, replacing the latent-circuit fits that work poorly for RNNs. | ~1 h training (new model class, small code change); analysis ~2 h |
| D | **Fixed- and slow-point portraits per stage** (Sussillo-Barak q-minimisation, zero input), across checkpoints. | Sussillo & Barak 13 | Turns the geometry claims (line → hazard arc) into dynamical objects; a familiar figure for reviewers. | ~1–2 h GPU |
| E | **Jacobian spectrum through training**: bulk radius and outlier eigenvalues at each checkpoint. | Rivkind & Barak 17 | Tests "exactly one new outlier at promotion"; links to theory. | < 1 h |
| F | **Structural prior / curriculum**: pre-train on last-evidence or fixed-low-hazard integration, then switch to the full task; vary pre-training length. | Molano-Mazón 23 | Makes the hazard-blind stage a **manipulable prior**: does a longer hazard-blind phase delay or block gating? A predicted animal-learning effect. | ~1–2 h |
| G | **Gate-unit mechanism**: do the GRU update gate z_t / LSTM forget gate carry the hazard? Single-unit task-variance clusters for belief vs hazard. | Yang 19, Foucault & Meyniel 21 | Explains **why gated architectures** have a cleaner hazard axis than vanilla RNNs (the architecture difference we report but do not explain). | < 1 h |
| H | **Gain vs initial condition; temporal scaling** of belief flow by hazard. | Remington 18, Wang 18 | Links hazard gating to known cortical control principles. | < 1 h |
| I | **Comparison with human/rat behaviour** (effective learning rate vs change-point probability and uncertainty; retention by hazard) per training stage. | Rajalingham 22 | Biological relevance; which stage looks like people? | Needs a public dataset download (**your permission**) |
| J | **Out-of-distribution generalisation**: longer trials (K = 40), unseen noise level, hazard distributions skewed to low/high. | (general) | Shows the networks learned an algorithm rather than a lookup; cheap robustness. | < 30 min |

## Writing items that need no experiments
- Cite and position against **Foucault & Meyniel 2021** (after verification), the closest
  prior work.
- Add Barak 2017 ("reverse engineering during training") to the Introduction framing.
- Add Molano-Mazón 2023 to the Discussion: represented-but-gated-off latent information.
- Add Rivkind & Barak 2017 and Schuessler 2020 where we discuss slow modes and
  dimensionality.

## My recommendation
1. Do **A + G + E** first. They need no training, take about half a day together, and add
   a mechanistic (weights and gates) level.
2. Then do **B**. It is the single experiment most likely to raise the paper's merit.
3. Then **C or F**, depending on whether you prefer the minimal-model or the
   animal-learning angle.
