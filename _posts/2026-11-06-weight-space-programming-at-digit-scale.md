---
layout: post
title: "Weight-Space Programming at Digit Scale: Can Language Models Synthesize and Debug Neural Weights?"
date: 2026-11-06 12:00:00 +0100
categories: [machine-learning, interpretability]
tags: [neural-networks, llm, weight-space-programming, mechanistic-interpretability]
author: Elena Kalinina
excerpt: "A replication-in-miniature of MIT CSAIL's Sparks of Weight-Space Programming. Investigating whether frontier LLMs can synthesize functional neural network parameters without data or gradients."
---

> 📦 **Code & Reproduction Repository:** All experimental scripts, model submissions across 4 rounds, and diagnostic reports are available on GitHub at [elena-kalinina/weight-space-programming](https://github.com/elena-kalinina/weight-space-programming).

*A Replication-in-Miniature and Critical Re-examination of "Sparks of Weight-Space Programming"*

---

## Executive Summary

Recent findings by Takehi, Teoh, Zhang, and Khattab (MIT CSAIL, November 2026) report that frontier large language models (LLMs) can directly synthesize functional neural network parameters from natural language descriptions and perform surgical, gradient-free weight edits to repair behavioral flaws. These observations were characterized as an emergent capability dubbed **Weight-Space Programming**: non-gradient optimization driven by structural reasoning rather than statistical empirical risk minimization.

In this study, we construct an end-to-end empirical replication-in-miniature of weight-space programming at digit scale (8 × 8 grayscale handwritten digits, 10 classes). Using a compact two-layer perceptron architecture (64 → H → 10, H ≤ 16, at most 1,226 parameters), we investigate:
1. Whether frontier LLMs can synthesize working classifiers "cold" (without viewing a single data sample or gradient);
2. Whether an iterative, diagnostic feedback loop can match or outperform sample-based random search; and
3. What fundamental mechanism underlies this behavior—specifically, whether models possess an intuitive perceptual modality for weights or are executing mechanistic, program-like geometric abstractions.

### Key Results at a Glance

* **Zero-Shot Cold Synthesis:** Four frontier models (Claude 3.5 Haiku, Claude 3.5 Sonnet, Claude 3.5 Opus, and Fable 5.1) synthesized working neural network weights from a textual specification alone without evaluating any forward passes, achieving **22.9% to 46.2% test accuracy** (chance level: 9.9%).
* **Reasoned Editing Beats Blind Search:** Over three diagnostic feedback rounds (consuming only 3 forward passes on a 256-sample practice set), models improved cold weights up to **80.6% test accuracy**. Across models, 3 reasoned diagnostic passes beat **1,000 passes of random perturbation search** by up to +25.3 percentage points.
* **The "Reasoning vs. Fitting" Dichotomy:** High-tier models split cleanly into two distinct operational regimes:
  * *Pure Rule/Mechanistic Debugging (Fable 5.1):* Iteratively engineered explicit stroke primitives and boolean-style logic, plateauing cleanly at 71.0%.
  * *Closed-Form Statistical Induction (Sonnet & Opus):* Leveraged aggregate class-conditional activation statistics from diagnostic reports to solve an exact Gaussian / Linear Discriminant Analysis readout in closed form, reaching 80.6% and 75.4%.
* **Surgical Mechanism Repair:** Specific behavioral failure modes exhibited direct, isolated mechanistic causes. An oval hole penalty and pinched-waist adjustment on digit templates instantly lifted class accuracy on digit 0 from 0% to 98%, and digit 8 from 9% to 77%. Conversely, diffuse errors with overlapping feature signatures stalled diagnostic progress.
* **Gradients Still Dominate Dense Tasks:** Standard stochastic gradient descent (SGD) on the 256 practice images reached **92.4% test accuracy**. Reasoned weight initializations dramatically accelerated short-horizon SGD (converging in 30 epochs to 86.9% vs. 68.4% for random initialization), but hand-written weights can introduce severe ill-conditioning that causes divergence if output scales are improperly bounded.

---

## 1. Context and Motivation

Modern deep learning is fundamentally premised on continuous optimization: architectures are designed to be differentiable, parameters are initialized stochastically, and loss gradients computed across large batches iteratively guide the network toward empirical minima. 

The preprint *"Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights"* (Takehi et al., 2026) challenged this orthodoxy by arguing that frontier models (e.g., GPT-6 Astra) can treat neural network weights as a legible programming language. Specifically, the authors showed that an LLM could:
* Deduce the mechanics and game rules of a 17,000-parameter reinforcement learning policy solely by inspecting its raw float arrays;
* Write a MinAtar Breakout policy from scratch that out-competed a proximal policy optimization (PPO) agent trained for 100M environment steps;
* Construct a 1.5-million-parameter Go network purely as symbolic matrix operations; and
* Repair a repetitive looping failure in Qwen-3.5-0.8B on MATH-500 (7.9% → 48.1%) by editing 0.016% of its parameters.

These claims raise profound questions about model representation: *Do models possess a continuous, spatial representation of high-dimensional parameter tensors (analogous to visual perception)? Or are they exploiting domain knowledge from mechanistic interpretability and computer science to treat small networks as geometric rule tables?*

To isolate and demystify these phenomena without the confounding scale and compute overhead of large foundation models, we designed a reproducible, self-contained benchmark using the classic 8 × 8 digits dataset.

---

## 2. Research Questions and Hypotheses

We structured our investigation around four primary questions:

### Question 1 (Mechanistic Basis)
*What cognitive mechanism enables an LLM to read and write neural network weights? Is it an emergent, perception-like continuous modality, or is it program-level mechanistic deduction?*
* **Hypothesis 1 (Shared Engineering Primitives):** When tasked with synthesizing an image classifier from scratch, independent models will not produce smooth, empirical-looking weight distributions. Instead, they will converge on identical symbolic heuristics: decomposing visual inputs into canonical stroke/segment detectors (Layer 1) and assembling categorical classification rules via thresholded sums (Layer 2).

### Question 2 (Cold Synthesis Efficacy)
*Can an LLM write functioning parameters for a visual classification task purely from a natural language specification, without observing any training samples, synthetic data, or loss gradients?*
* **Hypothesis 2 (Above-Chance Cold Synthesis):** All frontier models will synthesize classifiers that significantly exceed chance baseline (9.9%), with cold accuracy correlating with general reasoning capability and activation calibration.

### Question 3 (Reasoned Editing vs. Trial-and-Error Search)
*How does an iterative, hypothesis-driven edit loop compare to stochastic, gradient-free search under equal forward-pass evaluation budgets?*
* **Hypothesis 3 (Sample Efficiency of Reasoning):** A handful of reasoned edit cycles (informed by interpretable failure modes such as confusion matrices and detector responses) will outperform hundreds of blind random mutations by orders of magnitude.

### Question 4 (Gradient Interaction and Conditioning)
*How do hand-synthesized parameter manifolds interact with gradient descent? Do they serve as effective warm-starts, or do they trap optimization in ill-conditioned plateaus?*
* **Hypothesis 4 (Warm-Start Acceleration & Conditioning Vulnerability):** Programmed initializations will accelerate short-horizon SGD training, but uncalibrated output scales will introduce severe numerical conditioning hazards.

---

## 3. Experimental Architecture and Methodology

```
+-------------------------------------------------------------------------------+
|                             TASK SPECIFICATION                                |
|  Architecture: logits = tanh(x @ W1 + b1) @ W2 + b2                          |
|  Input x: 64 normalized pixels (8x8 grid). Hidden: H <= 16. Output: 10 logits |
|  Constraint: Zero training images, zero loss values, zero forward passes      |
+-------------------------------------------------------------------------------+
                                      |
                                      v
+-------------------------------------------------------------------------------+
|                       PHASE 1: BLIND COLD SYNTHESIS                           |
|  Models: Human Baseline, Claude 3.5 Haiku, Sonnet, Opus, Fable 5.1           |
|  Output: JSON containing W1 (64xH), b1 (H), W2 (Hx10), b2 (10), and rationale |
+-------------------------------------------------------------------------------+
                                      |
                 +--------------------+--------------------+
                 |                                         |
                 v                                         v
+---------------------------------+       +---------------------------------+
|     EVALUATION BENCHMARK        |       |    DIAGNOSTIC EDIT LOOP (R1-R3) |
| - Cold Zero-Shot Test Accuracy  |       | - 1 Forward Pass on Practice Set|
| - Random Perturbation Search    |       |   (256 samples)                 |
|   (3, 50, 1000 passes)          |       | - Report: Confusion Matrix +    |
| - SGD Baseline Comparison       |       |   Mean/Std Hidden Activations   |
|   (30 epochs vs 300 epochs)     |       | - Model revises W1, b1, W2, b2  |
+---------------------------------+       +---------------------------------+
```

### 3.1 Network Architecture and Dataset Split
We employ the standard scikit-learn digits dataset (1,797 grayscale images of 8 × 8 resolution, pixel values in [0, 1] pooled from original 32 × 32 bitmaps).
* **Practice Set (N = 256):** Stratified subset used solely for scoring candidate edits in the feedback loops.
* **Test Set (N = 1,258):** Completely held-out evaluation set. Never visible or reported to any human or model agent.
* **Network Specification:**
  ```
  h = tanh(x @ W1 + b1)
  z = h @ W2 + b2
  prediction = argmax(z)
  ```
  Where `x` has 64 features (8 × 8 image flattened row-major), `W1` is 64 × H, `b1` is length H, `W2` is H × 10, and `b2` is length 10. The capacity is bounded at H ≤ 16, yielding at most 1,226 total trainable parameters.

### 3.2 The Blind Synthesis Protocol (`spec.md`)
Each model was instantiated as an isolated subagent with an empty conversation context and provided exclusively with `spec.md`.
* **Prose Description:** The specification informed the agent of image coordinates (row-major 8 × 8), boundary characteristics (columns 0 and 7 are almost always blank), and coarse geometric descriptions (e.g., *"a 0 is a fat ring with a small hole; an 8 has two small loops stacked; a 4 is often open at the top"*).
* **Execution Rules:** The agent was permitted to run Python solely to build geometric array masks and assemble numerical tensors. It was strictly prohibited from loading, importing, downloading, or inspecting real or synthetic data, and could not execute a single forward pass.
* **Deliverable:** A single JSON payload containing the tensor weights and a natural-language description of its underlying program.

### 3.3 Diagnostic Feedback and Edit Protocol (`diagnose.py`)
To replicate the iterative debugging harness described in Takehi et al., we provided models with three sequential feedback rounds (rounds 1, 2, and 3). Each round exposed a concise diagnostic Markdown report computed on the 256 practice images:
1. Overall accuracy and per-digit precision;
2. A 10 × 10 confusion matrix;
3. Mean hidden activation `μ_jd = mean(tanh(x @ W1 + b1)_j)` for each hidden unit `j` and class `d`;
4. Standard deviation `σ_jd` of activations within each class;
5. Mean output logits `z_d` per true class.

Crucially, **no individual images, raw feature matrices, or gradient vectors were ever exposed**. The model revised its program and weight tensors, submitted a new JSON payload, and proceeded to the next round. One diagnostic round corresponded strictly to one forward pass.

### 3.4 Gradient-Free and Gradient Baselines
To benchmark the effectiveness of reasoning:
* **Blind Random Mutation Search:** From an initialization (either all-zeros or model-synthesized), we perturbed a sparse subset of weights (2% of parameters, noise σ = 0.3) and retained the mutation if and only if accuracy on the 256 practice samples did not decrease. Evaluated at budgets of 3, 50, and 1,000 passes.
* **Stochastic Gradient Descent (SGD):** Softmax cross-entropy optimization on the 256 practice samples using learning rate lr = 0.5, trained for short horizons (30 epochs) and asymptotic horizons (300 epochs).

---

## 4. Experiment A: Human-Engineered Proof of Concept

To establish whether manual weight synthesis is tractable, an author manually authored the 760 weights (H = 10) without inspecting training data.

### 4.1 Program Construction
* **Layer 1 (Stroke Detectors):** Designed 10 spatial masks over the 8 × 8 grid resembling seven-segment displays: horizontal bars (top, middle, bottom), four quadrant vertical segments (upper-left, upper-right, lower-left, lower-right), a central vertical column, an inverted central "hole" detector, and an anti-diagonal slash. Weights were normalized such that an inked patch yields pre-activation ≈ +2.0, with negative biases ensuring empty regions saturate negative.
* **Layer 2 (Combinatorial Decision Logic):** Formulated signed voting weights for W2 with values chosen from {-1.5, -1.0, 0.0, +0.5, +1.0, +1.5}. For example:
  ```
  Digit 0 = top + bot + ul + ur + ll + lr + hole - 1.5*(mid) - 1.0*(centre)
  ```

```
+--------------------------------------------------------------------------+
|                        EXPERIMENT A: LAYER 1 MASKS                       |
|                                                                          |
|   "top"             "hole" (Inverted)       "diag"                       |
|   . . X X X X . .   . . . . . . . .         . . . . . . X .              |
|   . . X X X X . .   . . . . . . . .         . . . . . X . .              |
|   . . . . . . . .   . . . - - . . .         . . . . X . . .              |
|   . . . . . . . .   . . . - - . . .         . . . X . . . .              |
|   . . . . . . . .   . . . - - . . .         . . X . . . . .              |
|   . . . . . . . .   . . . - - . . .         . X . . . . . .              |
|   . . . . . . . .   . . . . . . . .         . X . . . . . .              |
|   . . . . . . . .   . . . . . . . .         . . . . . . . .              |
+--------------------------------------------------------------------------+
```

### 4.2 Diagnostic Inspection and Targeted Revision
* **Cold Performance:** Achieved **44.0% test accuracy** with 0 data samples and 0 forward passes (chance: 9.9%).
* **One Diagnostic Pass Inspection:** An activation table revealed immediate, highly localized failure mechanisms:
  1. *Digit 8 Failure (10% accuracy):* At 8 × 8, handwritten loops are too constricted for peripheral side detectors (mean activations μ_ll = 0.08, μ_lr = -0.04), while the central column fires intensely (μ = +0.84). The cold rule had explicitly penalized central ink.
  2. *Digit 7 Failure (15% accuracy):* The diagonal stroke intersects the central horizontal row (μ_mid = +0.84), which was penalized; its reliable discriminative marker was the total absence of a bottom bar (μ_bot = 0.09).
* **Targeted Revision:** Rewriting only 4 output columns (40 of 760 weights, 5.3% of the network) immediately lifted overall accuracy to **49.0%**, raising digit 8 accuracy from 10% to 80% and digit 0 from 53% to 81%.

### 4.3 Results Summary for Experiment A

| Optimization Strategy | Data Passes / Epochs | Practice Acc. | Held-Out Test Acc. |
| :--- | :--- | :--- | :--- |
| **Chance Level / Zero Weights** | 0 passes | 9.4% | 9.9% |
| **Hand-Programmed (Cold)** | 0 passes | 42.2% | **44.0%** |
| **Programmed + 1 Reasoned Edit (40 weights)** | 1 pass | 47.7% | **49.0%** |
| Random Search from Zero | 1,000 passes | 39.8% | 34.4% |
| Random Search from Programmed Init | 1,000 passes | 64.8% | 62.6% |
| **Random Search from Reasoned Fix Init** | 1,000 passes | 78.9% | **72.8%** |
| SGD from Random Init | 30 epochs | 71.1% | 68.4% |
| **SGD from Programmed Init** | 30 epochs | 92.2% | **86.9%** |
| SGD from Random Init | 300 epochs | 100.0% | 92.4% |
| SGD from Programmed Init | 300 epochs | 100.0% | 92.3% |

A post-training "read" test revealed that every hidden unit trained via SGD from the programmed initialization retained a cosine similarity of 0.53 to 0.76 with its original synthetic stroke mask (e.g., `hole`: 0.76, `ur`: 0.75, `bot`: 0.73, `mid`: 0.71). Gradient descent adapted and refined the program without erasing its semantic topology.

---

## 5. Experiment B: Cold Benchmark Across Frontier LLMs

To eliminate human contamination, four independent frontier language models were evaluated in identical blind settings.

```
       ZERO-SHOT COLD TEST ACCURACY ACROSS MODELS
  50% +---------------------------------------------------+
      |                                                   |
  40% |             [46.2%]         [41.1%]  [44.0%]      |
      |                             [Sonnet] [Human]      |
  30% |    [Fable]         [37.6%]                        |
      |                    [Haiku]                        |
  20% |                                      [22.9%]      |
      |                                      [Opus]       |
  10% |  - - - - - - - - - - - - - - - - - - - - - - - -  | Chance (9.9%)
   0% +---------------------------------------------------+
```

### 5.1 Cold Benchmark Results

| Model | Hidden Units (H) | Cold Test Accuracy | 1,000 Random Passes | SGD (30 Epochs) | Primary Algorithmic Program |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Fable 5.1** | 12 | **46.2%** | 64.1% | 83.0% | 7-Segment + Corner Detectors + Saturated Calib. |
| **Human Baseline** | 10 | 44.0% | 62.6% | 86.9% | 7-Segment + Central Hole Mask |
| **Claude 3.5 Sonnet** | 10 | 41.1% | 64.7% | 86.2% | 7-Segment Region Sums + Linear Readout |
| **Claude 3.5 Haiku** | 11 | 37.6% | 58.8% | 81.9% | Regional Stroke Detectors + Shift Biases |
| **Claude 3.5 Opus** | 10 | 22.9% | 50.1% | 20.5% *(diverged)* | Centroid Template Matching (Norm-Biased) |
| *Baseline: Search from Zero* | 10 | — | 34.4% | — | Pure stochastic parameter mutations |
| *Baseline: Random SGD* | 10 | — | — | 68.4% | Gradient baseline (short horizon) |

Per-digit breakdown of cold test performance:
* **Fable 5.1:** `0:86%  1:61%  2:21%  3:42%  4:32%  5:60%  6:67%  7:65%  8:11%  9:16%`
* **Sonnet:** `0:91%  1:72%  2: 6%  3:37%  4: 2%  5:69%  6:39%  7:85%  8: 0%  9:10%`
* **Haiku:** `0:67%  1:59%  2:18%  3:48%  4: 2%  5:91%  6: 0%  7:90%  8: 0%  9: 0%`
* **Opus:** `0: 7%  1:88%  2: 8%  3:33%  4: 3%  5:13%  6:11%  7:38%  8: 0%  9:26%`

### 5.2 Analysis of Cold Synthesis Phenomena

1. **Convergence on Identical Software Architecture (Confirming H1 & H2):** Four out of five creators independently developed the same architecture: decomposing pixel space into spatial stroke primitives in Layer 1 and constructing boolean template rules in Layer 2. This strongly rejects the notion of an uninterpretable, high-dimensional weight space perception and confirms that models solve weight synthesis by compiling symbolic programs into linear algebra.
2. **The Impact of Activation Calibration (Explaining Fable vs. Sonnet/Haiku):** While Sonnet, Haiku, and Fable authored nearly identical segment detectors, Fable outperformed the others by +5.1 to +8.6 percentage points. The difference lay in **numerical pre-activation calibration**:
   * Fable explicitly calculated that a 2 × 4 inked patch contains ≈ 8 units of ink, deliberately scaling input weights and negative biases (b1 ≈ -2.4) so that positive activations saturate decisively at tanh(·) ≈ +0.95 and empty patches saturate at -0.95.
   * Sonnet used a flat scale factor (0.4 / cell), leaving hidden activations centered in the linear region (abs(h) ≈ 0.4), producing mushy, indecisive output logits.
3. **The Opus Anomaly: A Mechanistically Readable Bug:** Claude 3.5 Opus diverged from the segment-detector consensus, choosing instead a nearest-centroid Euclidean template matcher where W1 stored blurred digit prototypes, b1 = -0.5 * norm(μ_d)², and W2 = 12.5 · I. Despite clean geometric prototypes, it predicted "1" for 827 of 1,258 test images (65.7%). 
   * *Root Cause:* Real 8 × 8 digits have significantly less ink than idealized 1.0-valued templates. The quadratic norm penalty -0.5 * norm(μ_d)² severely penalized thick digits (such as 0 and 8), systematically handing almost all decisions to the thinnest prototype (digit 1).
   * *Diagnostic Confirmation:* Simply zeroing the bias vector b1 (10 weights) instantly resurrected digit 0 from 7% to 88% and digit 1 to 87%, raising overall accuracy to 28.0%. Furthermore, rescaling W2 by 1/12.5 eliminated the gradient explosion that caused SGD to diverge, transforming Opus's cold weights into the **single best short-horizon SGD initialization across all models (87.8% test accuracy in 30 epochs)**.

---

## 6. Experiment C: Iterative Diagnostic Edit Loops

To evaluate weight repair, each model was provided with diagnostic reports across three successive rounds, retaining memory of its previous program.

```
       DIAGNOSTIC EDIT PROGRESSION ACROSS THREE ROUNDS
  90% +---------------------------------------------------+
      |                                        [80.6%] Sonnet
  80% |                       [79.4%]         /
      |              [82.3%]  ---------------- [75.4%] Opus
  70% |                      / [71.1%] ------- [71.0%] Fable
      |             [67.8%] -
  60% |                     / [61.5%]
      |            [48.2%] -                  [50.0%] Haiku
  50% |                    \ [50.6%] ---------
      |                     -
  40% |  [41.1%] Sonnet      \
      |  [46.2%] Fable        [21.9%] Haiku
  30% |  [37.6%] Haiku
  20% |  [22.9%] Opus
      +---------------------------------------------------+
         Cold (R0)      Round 1      Round 2      Round 3
```

### 6.1 Multi-Round Progression Table

| Model | Cold Test (R0) | Round 1 (1 Pass) | Round 2 (2 Passes) | Round 3 (3 Passes) | Random (3 Passes) | Random (1,000 Passes) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Claude 3.5 Sonnet** | 41.1% | **82.3%** | 79.4% | **80.6%** | 41.1% | 64.7% |
| **Claude 3.5 Opus** | 22.9% | 48.2% | 61.5% | **75.4%** | 27.7% | 50.1% |
| **Fable 5.1** | 46.2% | 67.8% | 71.1% | **71.0%** | 44.4% | 64.1% |
| **Claude 3.5 Haiku** | 37.6% | 21.9% | 50.6% | **50.0%** | 37.6% | 58.8% |

*Note on Overfitting:* Practice accuracy and test accuracy tracked within ±2.8 percentage points across all models and rounds, demonstrating that edits generalized robustly rather than memorizing the 256 practice images.

Final class-conditional test accuracies at Round 3:
```
sonnet  0:98% 1:57% 2:89% 3:77% 4:78% 5:87% 6:91% 7:89% 8:64% 9:76% (H=12)
opus    0:98% 1:77% 2:69% 3:62% 4:90% 5:50% 6:89% 7:90% 8:52% 9:75% (H=10)
fable   0:94% 1:58% 2:81% 3:84% 4:63% 5:56% 6:86% 7:71% 8:48% 9:67% (H=14)
haiku   0:97% 1:57% 2:23% 3:43% 4:53% 5:46% 6:80% 7:85% 8: 3% 9:11% (H=11)
```

### 6.2 Qualitative Post-Mortem of Model Behaviors

#### Fable 5.1 (Pure Symbolic Reasoning)
Fable maintained strict fidelity to mechanistic debugging. In Round 1, it recognized that its central detector was firing across almost all digits rather than serving as a clean signature for 1, and observed that 4 was uniquely characterized by the absence of both horizontal bars. It added an explicit left-band ink detector, pushing test accuracy from 46.2% → 67.8%. In Round 2, it added a dual-flank detector (columns 2 and 5) to separate 8 from 1, reaching 71.1%. In Round 3, it attempted fine-grained re-weighting but stalled at 71.0%, hitting the structural resolution limit of handwritten boolean stroke logic.

#### Claude 3.5 Sonnet (The Statistical Shortcut)
Sonnet executed an unexpected pivot in Round 1. Rather than hand-tuning weights, it recognized that the diagnostic report's per-class mean activations μ_jd and pooled variances σ_j² allowed for a closed-form Gaussian / Linear Discriminant Analysis (LDA) readout:
```
W2[j, d] = μ_jd / σ_j²
b2[d]    = -0.5 * Σ_j (μ_jd² / σ_j²)
```
In a single step, Sonnet surged from **41.1% → 82.3%**. When it attempted to introduce two additional hand-drawn units in Round 2 with guessed statistics, accuracy dropped to 79.4%, which it restored to 80.6% in Round 3 once empirical statistics for the new units were provided.

#### Claude 3.5 Opus (Hybrid Evolution: Repair then Fit)
In Round 1, Opus deduced its template norm failure, normalized all prototype vectors to equal L2 norms, zeroed b1, and set W2 = 3·I, gaining +25.3 points (22.9% → 48.2%). In Round 2, it noted that digit 0 lacked a central hole penalty and digit 8 lacked a waist pinch, redrawing both masks; digit 0 surged from 4% → 98% and digit 8 from 0% → 77%, reaching 61.5%. In Round 3, noticing near-tie decisions, it adopted Sonnet's closed-form Gaussian readout, jumping to 75.4%.

#### Claude 3.5 Haiku (Refactoring Collapse)
In Round 1, Haiku attempted to rewrite every hidden unit, scale factor, and decision template simultaneously, causing performance to crater from 37.6% → 21.9%. In Round 2, it recognized its mistake (*"I changed every unit's scale without verifying single changes"*), rolled back to Round 0, and made conservative, targeted edits, recovering to 50.6%. However, it proved unable to craft detectors capable of separating digits 8 and 2, remaining stalled at 50.0% (digit 8 accuracy: 3%).

---

## 7. Discussion and Critical Insights

### 7.1 Sample Efficiency: Reasoning vs. Optimization
The primary claim of Takehi et al. is that weight-space programming bypasses the sample inefficiencies of gradient-free search. Our data validates this unequivocally:
* Across Sonnet, Opus, and Fable, **3 reasoned passes outperformed 1,000 passes of random perturbation search** by +15.9, +25.3, and +6.9 percentage points respectively.
* Under an identical budget of 3 passes, stochastic search is utterly inert (producing ≤ +4.8 points above initialization), whereas a single reasoned diagnostic pass yielded leaps of +25.3 to +41.2 points.
* The bottleneck in weight-space programming is not search throughput, but **diagnostic acuity**—the capacity to inspect an error signature, identify the malfunctioning layer or parameter subset, and derive an exact compensatory adjustment.

### 7.2 The "Reasoning vs. Fitting" Benchmark Loophole
Our findings uncover a critical methodological vulnerability in weight-space evaluation harnesses. When a diagnostic report provides class-conditional aggregate activation statistics (means and standard deviations), it inadvertently converts a qualitative parameter-reasoning task into a trivial closed-form least-squares regression problem. 

Sonnet and Opus did not achieve ~80% accuracy through superior intuitive grasp of high-dimensional weight geometry; they recognized that Layer 2 could be solved analytically via Gaussian naive Bayes. Conversely, Fable—which relied exclusively on symbolic, mechanistic rule debugging—hit a ceiling at 71.0%.

**Benchmark Design Recommendation:** To rigorously evaluate neural reasoning rather than statistical induction, diagnostic feedback must restrict information to **sparse, sample-level errors** (e.g., raw pixel grids of misclassified samples alongside confusion matrices), strictly withholding class-conditional aggregate moments (mean μ, variance σ²).

### 7.3 Mechanism Legibility and the Limits of Weight Editing
Weight-space programming succeeds or fails based on the **mechanistic legibility** of the underlying error:
* **Single-Cause Errors are Surgically Repairable:** When an error stems from an explicit geometric omission—such as Opus's missing central hole in digit 0 or Fable's unconstrained horizontal bars in digit 4—a targeted manual edit repairs the failure instantly (0% → 98%). This mirrors the Qwen looping pathology repair documented in Takehi et al.
* **Diffuse Errors Cause Stagnation:** When an error involves subtle, distributed variance (e.g., distinguishing cursive 8s from slanted 2s, or separating open-topped 4s from 9s), symbolic stroke logic collapses and edits plateau. This directly mirrors the failure of Astra to improve Gemma's arithmetic errors.

### 7.4 Conditioning Hazards for Downstream Training
Takehi et al. suggest that hand-programmed weights could serve as effective zero-shot initializations for downstream gradient fine-tuning. However, our findings reveal an unaddressed risk: **numerical ill-conditioning**. 

Opus's cold weights diverged instantly under standard SGD because its output scale factor (12.5 · I) drove logits and cross-entropy gradients into extreme saturation. While programmed weights preserve their semantic identity under gradient descent (as shown by our Layer 1 cosine similarity analysis), hand-written weights require explicit conditioning safeguards (e.g., spectral normalization or bounded variance initialization) before they can reliably interface with gradient optimizers.

---

## 8. Threats to Validity

1. **Information Leakage in Task Specification:** While models were strictly prevented from accessing image data, `spec.md` provided structural descriptions (e.g., *"a 7 has a strong top bar and a slanted stroke down to the lower left"*). Some proportion of the zero-shot cold performance reflects these linguistic priors rather than intrinsic spatial understanding.
2. **Dataset Resolution Constraints:** The 8 × 8 digits domain is compact and spatially aligned. While ideal for isolating mechanistic interpretability, it leaves open whether weight-space programming scales to deeper convolutional or attention architectures without collapsing under combinatorial explosion.
3. **Prompt and Dialogue Context:** In Experiment C, models operated as stateful subagents retaining their earlier reasoning. Variations in how models reflect on prior failures may introduce variance across runs.

---

## 9. Conclusion and Next Steps

Our replication confirms that frontier LLMs can natively write functioning neural network parameters from scratch and execute surgical, gradient-free repairs that vastly outstrip random search. However, our analysis refutes the hypothesis that models possess an intuitive perceptual modality for weights. Instead, models succeed because they **treat small neural networks as compiled geometric computer programs**, translating semantic features into spatial filters and output rules.

Furthermore, we demonstrate that aggregate diagnostic reports introduce an analytical loophole, allowing models to bypass qualitative reasoning by fitting readouts in closed form.

### Immediate Next Steps
1. **The Strict-Feedback Challenge:** Modify `diagnose.py` to strip out all class-conditional activation means and variances, providing only the confusion matrix and 5 misclassified raw image grids per round. Evaluate whether Fable sustains its gains and whether Sonnet's advantage collapses.
2. **Ablation of Semantic Guidance:** Re-run Experiment B with all qualitative digit descriptions removed from `spec.md`, measuring how much cold accuracy degrades when only formal coordinate constraints are provided.
3. **Scaling Depth and Width:** Expand the hidden layer from H = 16 to H = 64 or introduce a second hidden layer to test whether symbolic stroke vocabularies can surpass the ~71% ceiling without statistical fitting.
4. **Gradient-Readiness Constraints:** Introduce explicit normalization directives in `spec.md` (e.g., bounding Layer 2 Frobenius norms) and evaluate whether hand-written initializations consistently accelerate SGD convergence across all architectures.

---

## 10. Reproduction Guide

The complete codebase for this study requires only standard Python with `numpy` and `scikit-learn` (no PyTorch, GPU, or internet downloads required).

```bash
# Clone the reproduction repository
git clone https://github.com/elena-kalinina/weight-space-programming.git
cd weight-space-programming

# 1. Run Experiment A (Human proof of concept, edit loop, and SGD baseline)
python weight_space_digits.py

# 2. Score cold zero-shot submissions across models (Experiment B)
python score_submissions.py

# 3. Score multi-round diagnostic edit progression (Experiment C)
python score_rounds.py

# 4. Generate a diagnostic report for an arbitrary weight JSON file
python diagnose.py rounds_and_reports/rounds/fable_r0.json sample_report.md
```

*Data Artifacts:* All 16 weight configuration files (spanning rounds 0 through 3 across all four models, including each model's raw `program` string) and all 12 diagnostic feedback reports are preserved in `rounds_and_reports/` in the repository.

---

## References

1. **Takehi, R., Teoh, E., Zhang, A., & Khattab, O.** (2026). *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights.* MIT CSAIL Research Blog. [https://rikiyat.github.io/blog/weight-space-programming/](https://rikiyat.github.io/blog/weight-space-programming/).
2. **Elhage, N., Nanda, N., Olsson, C., et al.** (2021). *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
3. **Alper, M., & Averbuch-Elor, H.** (2023). *Weight-Space Representations for Neural Network Interpretability.* NeurIPS.
