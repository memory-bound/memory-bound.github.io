---
layout: post
title: "Interpretable Machine Learning: Motivation, Goals, Taxonomy, and Feature Relationships"
date: 2026-12-01
description: "Notes from Lecture 1 on Interpretable Machine Learning: motivation, interpretation goals, methodological dimensions, correlation vs. dependence, and feature interactions."
---

Modern machine learning models achieve remarkable predictive accuracy, powering automated and semi-automated decision systems across science and industry. Yet top-performing model families, like gradient boosting, RBF support vector machines and deep neural networks, typically behave as black boxes. We struggle to explain both their global structure and individual predictions.

This post serves as notes for Lecture 1 of [Interpretable Machine Learning (IML)](https://youtube.com/playlist?list=PLGViarxWrOJfV9o8PoJf_oULIlg9sqtKn&si) course from LMU Munich, covering why interpretability is needed, what goals it serves, the core dimensions along which IML methods are organized, and the mathematical foundations separating correlation, dependence, and feature interactions.

---

## 1. Why Interpretability?

Black-box opacity stems from two compounding factors:

1. **High-dimensional feature spaces:** Models are routinely trained on hundreds, thousands, or millions of features. At high dimensionality, even linear models or decision trees become hard to interpret unless constrained via regularization and sparsity.
2. **Model structure and local flexibility:** High-performing models are often massive ensembles (eg 1000 shallow trees in random forests or gradient boosting) or flexible "local" estimators capable of carving arbitrarily complex decision surfaces. Many are universal approximators able to fit nearly any function given enough data, at the cost of human comprehensibility.

### Two Paradigms: "Learn to Predict" vs. "Learn to Understand"

* **Learn to predict:** Minimizing prediction error is the primary goal (eg engineering pipelines where empirical accuracy suffices and a black box may be acceptable).
* **Learn to understand:** The goal is extracting relationships, discovering insights, or validating scientific hypotheses (eg social sciences, medicine). While these domains historically relied on simple, directly explainable models (eg linear regression, shallow trees), today's datasets are larger, noisier, and higher-dimensional. Because drawing inferences from a poorly fitting model is meaningless, insight-driven fields are increasingly adopting complex models paired with interpretability tools.

### The Performance-Interpretability Trade-off

When deploying ML systems, lacking explanations hurts **trust** and creates adoption **barriers**, keeping trust-sensitive fields anchored to simpler, lower-performing models. Conceptually, common models sit along an interpretability-performance trade-off curve:

<p align="center"><img src="/assets/images/2026-12-01-intro-to-interpretable-machine-learning/Performance–Interpretability%20Trade-off.png" alt="Performance-Interpretability Trade-off" width="580"/></p>

> **Important caveat:** This curve is a simplification. Actual interpretability depends on hyperparameters, sparsity, and architecture.

### High-Stakes Decisions, Law, and Ethics

Explainability becomes non-negotiable when ML affects human lives:

* **Credit scoring & insurance:** Explaining loan rejections or justifying insurance fraud flags.
* **Medicine:** Disease identification, diagnostics, and treatment recommendations, such as clinical deferral systems that route uncertain patient X-rays from an ML classifier to an expert radiologist.
* **Legal mandates:** Under the EU General Data Protection Regulation (GDPR), automated decision-making carries requirements toward a "Right to Explanation".
* **Ethical standards:** The Ethics Guidelines for Trustworthy AI (European Commission) frame explainability and trustworthiness as core user rights.

## 2. Four Interpretation Goals

Interpretability serves four distinct, overlapping goals:

### 1. Discover and Gain Global Insights
Understand the model as a whole across the input space, revealing structure in the data, the model, and the underlying data-generating process (DGP).

* **Bike Sharing Dataset:** Predicting daily bike rentals from features such as `yr`, `temp`, `mnth`, `season`, `hum`, `weathersit`, `windspeed`, `weekday`, `workingday`, and `holiday`.

  <p align="center"><img src="/assets/images/2026-12-01-intro-to-interpretable-machine-learning/Bike%20Sharing%20Dataset%20Permutation%20Feature%20Importance.png" alt="Bike Sharing Dataset Permutation Feature Importance" width="540"/></p>

  Permutation feature importance (measuring MAE loss degradation) reveals `yr` and `temp` as the strongest drivers, while `holiday` adds negligible predictive value, directly informing feature selection.

### 2. Improve, Debug, and Audit Models
Identify and fix flaws in either the **data** or the **model**.

* **Thomas G. Dietterich:** In an insect-recognition project spanning 54 classes, specimens were stored in alcohol vials sorted into boxes by class and photographed one box per day. The classifier achieved surprisingly strong accuracy until a **saliency map** revealed it was reading daily bubble patterns in the alcohol while ignoring the insects.

### 3. Understand and Control Individual Predictions
Explain specific decisions to affected users to prevent unwanted actions, satisfy legal transparency requirements, or provide actionable recourse.

* **Credit Risk:** A customer (`Age: 52`, `Gender: m`, `Job: unskilled`, `Amount: 10000`, `Duration: 24m`, `Purpose: TV`) is rejected by a black box. Rather than stopping at the label, a **counterfactual explanation** answers *what must change*:
  > *"If the person was more skilled and the credit amount had been reduced to 8000, the credit would have been granted."*

### 4. Justification and Fairness
Investigate whether and why biased, unexpected, or discriminatory predictions occur.

---

## 3. Dimensions of Interpretability

IML methods can be organized along four key dimensions:

### 1. Intrinsic vs. Model-Specific vs. Model-Agnostic

* **Intrinsically interpretable models:** Simple structures (weighted sums in GLMs/linear models, shallow decision trees, decision rules) makes the model intrinsically interpretable. Additional IML tools are not strictly needed if kept low-dimensional and sparse, though limited expressiveness can reduce accuracy.
* **Model-specific methods:** Tailored to exploit a single model family's internal structure, such as **Gini importance** in tree ensembles or **Layer-wise Relevance Propagation (LRP)** in neural networks but restricted to that class.
* **Model-agnostic methods:** Applied **post-hoc** after training to *any* model. This course focuses primarily on model-agnostic tools for two reasons:
  1. Model-fitting and interpretation libraries can be built, maintained, and applied independently.
  2. ML practitioners tune and compare across many model families without knowing in advance which will be deployed.

### 2. Types of Explanations

* **Feature-Based Explanations (Feature Attribution):** Vary or permute feature values and observe changes in predictions, variance, or error. Divided into three subtypes:
  1. **Feature Importance:** Quantifies a feature's relevance to prediction, predictive performance, or variance.
  2. **Feature Effects:** Captures direction and magnitude of prediction changes across feature values.
  3. **Feature Interactions:** Quantifies how feature combinations jointly affect predictions.
* **Data Attribution:** Identifies which *training instances* most influenced a test prediction by measuring how perturbing training data affects predictions or loss.
* **Counterfactual Explanations (Contrastive Explanations):** Identifies the smallest **feasible and actionable** feature perturbation ("what-if" recourse) needed to cross the decision boundary to a desired prediction while staying near the data manifold.

### 3. Local, Global, and Regional Scope

* **Local explanations:** Explain single predictions. Essential when interactions cause features to behave differently across instances.
* **Global explanations:** Explain behavior over the entire input space, often by aggregating local effects. Easier to communicate, but risk oversimplification and hide heterogeneity.
* **Regional explanations:** Explain subspaces or groups, balancing detail and clarity.

### 4. Fixed Model vs. Refits

Global explanation methods take `(model, data)` as inputs and act as statistical estimators. Ideally, we train a final model on *all* available data and then interpret it, leaving **no unseen test data**. However, **loss-based IML methods** yield over-optimistic, biased estimates on training data due to overfitting.

The alternative is to explain the **inducer (learning algorithm)** rather than a fixed model using **resampling/refits**, paralleling unbiased generalization estimation at higher computational cost.

---

## 4. Correlation and Dependencies

Before interpreting models, we need precise tools to quantify how features relate to one another and to targets in the data.

### Pearson's Correlation Coefficient ($\rho$)

Pearson's $\rho$ measures **linear** relationships between two variables $X_1$ and $X_2$:

$$\rho(X_1, X_2) = \frac{\sum_{i=1}^n (x_1^{(i)} - \bar{x}_1)(x_2^{(i)} - \bar{x}_2)}{\sqrt{\sum_{i=1}^n (x_1^{(i)} - \bar{x}_1)^2 \sum_{i=1}^n (x_2^{(i)} - \bar{x}_2)^2}} \in [-1, 1]$$

<p align="center"><img src="/assets/images/2026-12-01-intro-to-interpretable-machine-learning/Pearson's%20Correlation.png" alt="Geometric Interpretation of Pearson's Correlation Coefficient" width="580"/></p>

**Geometric interpretation:** Each numerator term is the **signed area of a rectangle** with a corner at the means $(\bar{x}_1, \bar{x}_2)$, width $(x_1^{(i)} - \bar{x}_1)$ and height $(x_2^{(i)} - \bar{x}_2)$. Points in the upper-right and lower-left quadrants contribute positive areas; points in the upper-left and lower-right quadrants contribute negative areas. The denominator scales this sum to $[-1, 1]$:
  * $\rho > 0$: positive areas dominate (**$X_1, X_2$ are positive correlated**).
  * $\rho < 0$: negative areas dominate (**$X_1, X_2$ are negative correlated**).
  * $\rho = 0$: positive and negative areas cancel out (**$X_1, X_2$ are linearly uncorrelated**).

### Coefficient of Determination ($R^2$)

Another linear dependency measure fits a simple linear regression line:

$$\hat{x}_2 = \hat{f}_{LM}(x_1) = \theta_0 + \theta_1 x_1$$

Using the raw slope $\theta_1$ directly is flawed because **unit rescaling alters $\theta_1$** without changing the relationship.

To make the score scale-invariant, $R^2$ compares the linear model's sum of squared errors against a constant-mean baseline $\hat{f}_c = \bar{x}_2$:

$$\text{SSE}_{LM} = \sum_{i=1}^n \left(x_2^{(i)} - \hat{f}_{LM}(x_1^{(i)})\right)^2, \qquad \text{SSE}_c = \sum_{i=1}^n \left(x_2^{(i)} - \bar{x}_2\right)^2$$

$$R^2 = 1 - \frac{\text{SSE}_{LM}}{\text{SSE}_c} \in [0, 1]$$

<p align="center"><img src="/assets/images/2026-12-01-intro-to-interpretable-machine-learning/R_squared.png" alt="Visualization of R_squared" width="480"/></p>

When the linear fit reduces no error beyond the constant baseline ($\text{SSE}$ ratio $= 1$), we obtain $R^2 = 0$, indicating no linear dependence. For simple 1D linear regression, $|\rho(X_1, X_2)| = R$.

### Distributions, Independence, and Non-Linear Dependence

Consider two random variables $X_1$ and $X_2$, discrete distributions use probability mass functions (PMFs, $p$) while continuous distributions use probability density functions (PDFs, $f$).

| Distribution | Discrete (PMF) | Continuous (PDF) |
| :--- | :--- | :--- |
| **Joint** | $p(x_1, x_2) = \mathbb{P}(X_1 = x_1, X_2 = x_2)$ | $\mathbb{P}((X_1, X_2) \in A) = \iint_A f(x_1, x_2)\,dx_1\,dx_2$ |
| **Marginal** | $p(x_1) = \sum_{x_2 \in \mathcal{X}_2} p(x_1, x_2)$ | $f(x_1) = \int_{-\infty}^{\infty} f(x_1, x_2)\,dx_2$ |
| **Conditional** | $p(x_1 \mid x_2) = \frac{p(x_1, x_2)}{p(x_2)}$ | $f(x_1 \mid x_2) = \frac{f(x_1, x_2)}{f(x_2)}$ |

**Key notes:**
- **Domain:** Conditional distributions are defined only where the marginal denominator ($p(x_2)$ or $f(x_2)$) is strictly positive.
- **Mass vs. density:** A PMF returns exact probabilities, whereas $f(x_1, x_2)$ is a density (it can exceed $1$), probabilities require integration, and any single point has zero probability in the continuous case.
- **Factorization:** In both settings, the joint splits via the product rule $p(x_1, x_2) = p(x_1 \mid x_2)p(x_2)$ (analogously for $f$), reducing to $p(x_1)p(x_2)$ when $X_1$ and $X_2$ are independent.

Two variables $X_j, X_k$ are **independent** if and only if their joint distribution factors into the product of marginals, equivalently, knowing one conveys zero information about the other:

$$\mathbb{P}(X_j, X_k) = \mathbb{P}(X_j)\mathbb{P}(X_k) \iff \mathbb{P}(X_j \mid X_k) = \mathbb{P}(X_j) \text{ and } \mathbb{P}(X_k \mid X_j) = \mathbb{P}(X_k)$$

To capture relationships beyond linearity, alternatives include:
* **Spearman correlation:** Applies Pearson correlation to ranks, capturing monotonic dependencies.
* **Mutual Information (MI):** Information-theoretic dependence measure.
* **Hilbert-Schmidt Independence Criterion (HSIC):** Kernel-based dependence measure.

> **Correlation $\neq$ Independence:** Independence always implies $\rho(X_j, X_k) = 0$, **but $\rho(X_j, X_k) = 0$ does not imply independence** (equivalence holds only for **jointly normal** distributions). Non-linear patterns such as W-shaped, U-shaped, or X-shaped distributions yield $\rho \approx 0$ despite strong structural dependence.

### Mutual Information (MI)

Mutual information measures how strongly a joint distribution diverges from independence:

$$MI(X_1, X_2) = \mathbb{E}_{p(x_1, x_2)} \left[ \log \left( \frac{p(x_1, x_2)}{p(x_1)p(x_2)} \right) \right]$$

* $MI(X_j, X_k) = 0$ **if and only if** $X_j$ and $X_k$ are independent, since $p(x_1, x_2) = p(x_1)p(x_2)$ yields $\log(1) = 0$.
* Unlike Pearson correlation, MI works for **both continuous and categorical** features and cleanly detects non-linear dependence.

---

## 5. Feature Interactions

Feature **dependencies** and feature **interactions** are frequently confused, yet they describe fundamentally different objects:

* **Feature dependencies** are a property of the **data distribution** (joint distribution of inputs $X$).
* **Feature interactions** are a property of the **functional structure** of a trained model $\hat{f}(X)$ or the true **DGP** $Y = f(X)$. However, dependencies in data often induce a model to learn interactions.

Because multi-way interactions (2-way, 3-way, etc.) grow **exponentially** with the number of features, isolating important interactions is challenging, especially when features are dependent.

### Intuition

An interaction exists when **a feature's effect on the prediction depends on the value of other features** (eg $\hat{f}(x) = x_1 x_2$).

### Mathematical Definition

A function $f(\mathbf{x})$ contains an interaction between $x_j$ and $x_k$ if the change in $f(\mathbf{x})$ from varying $x_j$ depends on $x_k$:

$$\mathbb{E} \left[ \frac{\partial^2 f(\mathbf{x})}{\partial x_j \partial x_k} \right]^2 > 0$$

Equivalently, if $x_j$ and $x_k$ do **not** interact, $f(\mathbf{x})$ is **additively separable** into two functions, each excluding one of the two features:

$$f(\mathbf{x}) = f_{-j}(x_1, \dots, x_{j-1}, x_{j+1}, \dots, x_p) + f_{-k}(x_1, \dots, x_{k-1}, x_{k+1}, \dots, x_p)$$

### Non-Separable vs. Separable Examples

**Interaction present (non-separable):** For $f(\mathbf{x}) = x_1 + x_2 + x_1 x_2$, the mixed partial derivative gives:

$$\mathbb{E}\left[\frac{\partial^2 (x_1 + x_2 + x_1 x_2)}{\partial x_1 \partial x_2}\right]^2 = \mathbb{E}\left[\frac{\partial(1 + x_2)}{\partial x_2}\right]^2 = 1 > 0$$

<p align="center"><img src="/assets/images/2026-12-01-intro-to-interpretable-machine-learning/Example%20With%20Interactions.png" alt="Visualization of Presence of Feature Interactions" width="680"/></p>

Fixing $x_2$ at slices $2, 5, 9$ produces lines with **different slopes**, the effect of $x_1$ varies with $x_2$ (and vice versa).

**No interaction (separable):** For $f(\mathbf{x}) = x_1 + x_2 + \log(x_1 x_2)$, logarithm rules separate the function into:

$$f(\mathbf{x}) = \underbrace{(x_1 + \log x_1)}_{f_1(x_1)} + \underbrace{(x_2 + \log x_2)}_{f_2(x_2)}$$

<p align="center"><img src="/assets/images/2026-12-01-intro-to-interpretable-machine-learning/Example%20Without%20Interactions.png" alt="Visualization of Absence of Feature Interactions" width="680"/></p>

Here $\mathbb{E}\left[\frac{\partial^2 f(\mathbf{x})}{\partial x_1 \partial x_2}\right]^2 = 0$. Fixing $x_2$ (or $x_1$) at slices $2, 5, 9$ yields **parallel curves**, pure vertical shifts with identical slopes at every position.
