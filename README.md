<div align="center">

# WaiterMind Agents

### Intelligent Restaurant Recommendation & Menu Optimization System

**Genetic Algorithms · Fuzzy Logic · Multi-Criteria Decision Making**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Genetic Algorithm](https://img.shields.io/badge/Genetic_Algorithm-Optimization-2563EB?style=for-the-badge)
![Fuzzy Logic](https://img.shields.io/badge/Fuzzy_Logic-Adaptive_Scoring-7C3AED?style=for-the-badge)
![AI](https://img.shields.io/badge/AI-Recommendation-059669?style=for-the-badge)
![ML](https://img.shields.io/badge/Machine_Learning-Experimental-orange?style=for-the-badge)

*Personalized food recommendations through adaptive scoring and intelligent search.*

[Architecture](#system-architecture) · [Algorithms](#optimization-algorithms) · [Fitness Function](#adaptive-fitness-function) · [Quick Start](#quick-start) · [Team](#development-team)

</div>

---

## Overview

WaiterMind Agents is an AI-powered restaurant recommendation system that generates personalized single-item recommendations or structured menu combinations based on user preferences, nutritional goals, dietary restrictions and restaurant constraints.

The primary approach combines **Genetic Algorithms (GA)**, **fuzzy adaptive weighting**, and a centralized **multi-criteria fitness function**. Machine learning is included as an experimental auxiliary module rather than the primary recommendation mechanism.

| Recommendation modes | Base scoring criteria | Combination scenarios | Search algorithms |
| :---: | :---: | :---: | :---: |
| **2** | **8** | **4** | **10 mode-specific options** |

## Core Capabilities

- Personalized recommendations based on user profiles.
- Pre-filtering for allergies, stock availability and dietary restrictions.
- Automatic menu structure analysis and scenario selection.
- Category-aware menu combination optimization.
- Fuzzy adaptation of recommendation criteria weights.
- A shared scoring function for consistent algorithm evaluation.
- Recommendation explanations and interactive demonstration.

## System Architecture

```mermaid
flowchart TD
    U[User Questionnaire] --> P[User Profile]
    M[Restaurant Menu] --> F[Constraint Pre-filtering]
    P --> F
    F --> A[Menu Type Analysis]
    A --> S[Scenario Selection]
    S --> D{Recommendation Mode}
    D -->|Single item| SI[Single-item Search]
    D -->|Combination| CO[Combination Optimization]
    P --> W[Fuzzy Adaptive Weights]
    SI --> C[Central Fitness Function]
    CO --> C
    W --> C
    C --> R[Recommendation and Explanation]
    classDef input fill:#1d4ed8,stroke:#60a5fa,color:#fff;
    classDef compute fill:#6d28d9,stroke:#a78bfa,color:#fff;
    classDef output fill:#047857,stroke:#34d399,color:#fff;
    class U,M,P input;
    class SI,CO,W,C compute;
    class R output;
```

The system separates feasibility constraints from preference-based optimization. Candidate items are filtered before being evaluated using the adaptive scoring function.

## Optimization Algorithms

| Algorithm | Single-item | Combination | Approach |
| :--- | :---: | :---: | :--- |
| Genetic Algorithm (GA) | — | Yes | Evolutionary optimization |
| A* | — | Yes | Heuristic search |
| Greedy Combo | — | Yes | Greedy construction |
| Brute Force | — | Yes | Exhaustive search |
| Greedy | Yes | — | Greedy selection |
| Hill Climbing | Yes | — | Local search |
| Particle Swarm Optimization (PSO) | Yes | — | Swarm intelligence |
| Tabu Search | Yes | — | Memory-based search |
| Simulated Annealing (SA) | Yes | — | Stochastic optimization |
| Bee | Yes | — | Bee-inspired optimization |

**Demo default:** Greedy for single-item recommendations. The comparison scripts evaluate the corresponding algorithm families using the shared scoring function.

### Recommendation Modes

| Mode | Selection condition | Example |
| :--- | :--- | :--- |
| Combination | A valid menu combination template can be resolved | Main course + drink + dessert |
| Single-item | Single-category menu or user requests one item | Beverage recommendation |

## Genetic Algorithm & Chromosome Representation

The combination scenario determines the category slots and chromosome length. Each gene represents an item from the corresponding menu category.

```mermaid
flowchart LR
    C[Full Meal Chromosome] --> G1[Gene 1: Main]
    C --> G2[Gene 2: Drink]
    C --> G3[Gene 3: Dessert]
    G1 --> F[Shared Fitness Evaluation]
    G2 --> F
    G3 --> F
    classDef gene fill:#1d4ed8,stroke:#93c5fd,color:#fff;
    class G1,G2,G3 gene;
```

| Scenario ID | Chromosome template | Length | Description |
| :--- | :--- | :---: | :--- |
| `full_meal` | `[main, drink, dessert]` | 3 | Complete meal |
| `main_drink` | `[main, drink]` | 2 | Main course and beverage |
| `main_dessert` | `[main, dessert]` | 2 | Main course and dessert |
| `main_side` | `[main, side]` | 2 | Main course and side dish / soup |

See [Combination Scenarios](docs/combination_scenarios.md) for implementation details.

## Adaptive Fitness Function

All recommendation algorithms use the same centralized function, `calculate_recommendation_score()`, to evaluate candidates.

$$
F(x,u)=100\sum_{i=1}^{8}w_i(u)\,s_i(x,u)
$$

Where:

- $x$ is a candidate item or menu combination.
- $u$ is the user profile.
- $w_i(u)$ is the criterion weight adapted to the user profile.
- $s_i(x,u)$ is the corresponding criterion sub-score.

### Base Weight Distribution

| Criterion | Base weight | Relative magnitude |
| :--- | ---: | :--- |
| Taste / preference | 30% | ██████████████████████████████ |
| Calories | 20% | ████████████████████ |
| Macronutrients | 12% | ████████████ |
| Health goals | 10% | ██████████ |
| Dietary type | 8% | ████████ |
| Stock availability | 8% | ████████ |
| Price | 7% | ███████ |
| Preparation time | 5% | █████ |
| **Total** | **100%** | |

```mermaid
pie showData
    title Base Fitness Criteria Weights (%)
    "Taste / preference" : 30
    "Calories" : 20
    "Macronutrients" : 12
    "Health goals" : 10
    "Dietary type" : 8
    "Stock availability" : 8
    "Price" : 7
    "Preparation time" : 5
```

> These are base configuration weights, not measured feature importance or experimental performance results.

### Fuzzy Weight Adaptation

```mermaid
flowchart LR
    P[User Profile] --> A[Fuzzy Weight Adaptation]
    B[Base Criteria Weights] --> A
    A --> W[Dynamic Weights]
    W --> F[Central Fitness Score]
    S[Candidate Sub-scores] --> F
    F --> R[Recommendation]
```

The fuzzy adaptation module adjusts the base weights according to the user profile. This allows the scoring mechanism to reflect different preferences and goals without requiring a separate scoring function for each search algorithm.

| Component | Implementation |
| :--- | :--- |
| Base configuration | `core/recommendation_config.py` |
| Fuzzy weight adaptation | `core/fuzzy_weights.py` |
| Central scoring | `core/recommendation_score.py` |
| Recommendation pipeline | `core/pipeline.py` |

## Experimental Evaluation

| Experiment | Entry point | Scope |
| :--- | :--- | :--- |
| Full presentation package | `experiments.run_presentation_results` | Integrated presentation experiments |
| Combination comparison | `experiments.run_algorithm_comparison` | Combination optimization algorithms |
| Single-item comparison | `experiments.run_single_item_comparison` | 400-user experiment |
| Experimental ML comparison | `ml.run_model_comparison` | Auxiliary model evaluation |

The common fitness function provides a consistent scoring basis for comparing different search strategies. Numerical algorithm rankings, runtime measurements and convergence results are not stated here because verified experiment outputs were not supplied.

### Experimental Machine Learning

| Evaluation setup | Reported F1 | Interpretation |
| :--- | :---: | :--- |
| GroupKFold + raw features | ~0.80 | Primary experimental ML result |
| Leakage-affected engineered features | Excluded | Not a valid performance claim |

The engineered-feature experiment was identified as containing target leakage and is excluded from valid performance reporting. Machine learning remains an auxiliary research module; the primary system relies on adaptive fitness scoring and optimization algorithms.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/zhrespar/waitermind_agents.git
cd waitermind_agents
```

### 2. Install dependencies

```bash
py -3 -m pip install -r requirements.txt
```

The commands use the Windows Python launcher. On Linux or macOS, replace `py -3` with the appropriate `python3` command.

### 3. Run unit tests

```bash
py -3 -m unittest discover -s tests -v
```

### 4. Run the complete presentation package

```bash
py -3 -m experiments.run_presentation_results
```

### 5. Launch the interactive demo

```bash
py -3 main.py
```

## Web Demo

```bash
py -3 demo/app.py
```

Open **http://127.0.0.1:5050** in your browser.

The web demo provides an interactive entry point to the recommendation system.

## Additional Commands

```bash
# Combination algorithm comparison
py -3 -m experiments.run_algorithm_comparison

# Single-item comparison (400 users)
py -3 -m experiments.run_single_item_comparison

# Experimental ML comparison
py -3 -m ml.run_model_comparison
```

## Project Structure

```text
waitermind_agents/
├── main.py
├── core/
│   ├── pipeline.py
│   ├── combination_template.py
│   ├── recommendation_config.py
│   ├── recommendation_score.py
│   ├── fuzzy_weights.py
│   ├── menu_analysis.py
│   └── user_profile.py
├── algorithms/
│   ├── Single_Items/
│   └── Combination_Items/
│       ├── ga/
│       └── ...
├── demo/
│   └── app.py
├── docs/
├── tests/
├── experiments/
├── ml/
├── data/
├── results/
└── requirements.txt
```

## Technology & Methodology

| Domain | Technologies / methods |
| :--- | :--- |
| Programming | Python |
| Artificial intelligence | Heuristic search, adaptive recommendation |
| Evolutionary computation | Genetic Algorithms |
| Computational intelligence | Fuzzy Logic, swarm-inspired optimization |
| Decision support | Multi-Criteria Decision Making |
| Experimental ML | GroupKFold-based evaluation |
| Software verification | Python unittest |

## Limitations & Future Directions

The system depends on the completeness and accuracy of menu metadata and user-provided preferences. Dietary and allergen filtering cannot guarantee food safety when the underlying information is incomplete.

Potential future research directions include:

- Runtime and convergence benchmarking across menu sizes.
- Sensitivity analysis of fuzzy weights and scoring criteria.
- Evaluation with real-world user feedback.
- Integration with live restaurant inventory and menu services.
- Further leakage-controlled machine learning experiments.

## Development Team

| Author | Project role |
| :--- | :--- |
| **Zahra Esparghami** | Co-developer |
| **Nardin Fardidasl** | Co-developer |
| **MohammadParsa Malek** | Co-developer |

---

<div align="center">

**WaiterMind Agents**

*Adaptive decision-making. Intelligent search. Personalized recommendations.*

</div>
