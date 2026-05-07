# EdgeBet — Système de Prédiction de Matchs de Football par Apprentissage Automatique

**Stack** : Python · PyTorch · LightGBM · scikit-learn · NumPy · Node.js/TypeScript · Flutter · Docker · SQLite · Firebase · Stripe

> Projet personnel end-to-end : pipeline ML multi-modèles, évaluation de performance rigoureuse hors-échantillon sur 9 mois consécutifs, architecture microservices conteneurisée et application mobile déployée en production sur Raspberry Pi 4.

---

## Table des matières

1. [Vue d'ensemble](#1-vue-densemble)
2. [Problématique ML et challenges](#2-problématique-ml-et-challenges)
3. [Pipeline de données](#3-pipeline-de-données)
4. [Feature Engineering](#4-feature-engineering)
5. [Architecture ML](#5-architecture-ml)
6. [Pipeline d'évaluation de performance](#6-pipeline-dévaluation-de-performance)
7. [Architecture backend](#7-architecture-backend)
8. [Application mobile](#8-application-mobile)
9. [Infrastructure et déploiement](#9-infrastructure-et-déploiement)
10. [Résultats, interprétabilité et limites](#10-résultats-interprétabilité-et-limites)
11. [Stack technique complète](#11-stack-technique-complète)

---

## 1. Vue d'ensemble

EdgeBet est un système de prédiction sportive construit de zéro, combinant :

- Un **pipeline ML multi-modèles reproductible** : régression logistique (NumPy from scratch), Random Forest, LightGBM, Transformer PyTorch — chaque prédiction est traçable du vecteur de features brut jusqu'au score final
- Un **pipeline d'évaluation walk-forward** : validation temporelle stricte sur 9 mois OOS, calibration sans data leakage, fonction d'utilité corrélée aux probabilités de sortie
- Une **API Gateway Node.js/TypeScript** orchestrant 3 microservices Python en parallèle via `Promise.all()`
- Une **application mobile Flutter** avec authentification Firebase, paiement Stripe et sélection de modèle IA
- Un **système de production autonome** : scraping quotidien, recalibration mensuelle, résolution automatique des prédictions

Le projet couvre 4 776 matchs issus de 5 ligues européennes sur 3 saisons et produit des prédictions en production 24/7 sur Raspberry Pi 4.

---

## 2. Problématique ML et challenges

### Formalisation du problème

Prédire l'issue d'un match de football est un **problème de classification multiclasse à 3 classes** (H/D/A) sur des données temporelles non-stationnaires.

La performance est évaluée via une **fonction d'utilité personnalisée** corrélée aux probabilités de sortie du modèle, permettant de mesurer la cohérence des prédictions par rapport à la variance du marché :

```
U(p_model, odds) = p_model × odds - 1   # Expected Value — fonction d'utilité marginale
```

Un modèle est performant si `U > 0` systématiquement sur des segments OOS suffisamment larges — ce qui constitue une preuve de généralisation bien plus forte que l'accuracy brute.

### Challenges ML traités

#### Challenge 1 — Déséquilibre des classes

```
Victoire domicile : 44.5%  ← Classe majoritaire
Nul               : 25.2%  ← Classe minoritaire critique
Victoire extérieur: 30.3%
```

**Solutions implémentées** :
- `class_weight="balanced"` dans Random Forest — poids inversement proportionnels à la fréquence de classe
- `objective="multiclass"` LightGBM avec monitoring du recall par classe
- Suivi explicite du recall Draw dans le rapport de classification OOS pour détecter l'effondrement sur la classe minoritaire

#### Challenge 2 — Non-stationnarité temporelle (Data Leakage)

Les données sportives sont non-stationnaires : les équipes évoluent (mercato, blessures, changements d'entraîneur), les styles de jeu dérivent au fil des saisons. Un split aléatoire train/test entraîne une **surestimation systématique** des performances.

**Solutions implémentées** :
- Split chronologique strict : entraînement sur 2023-08→2025-05, test sur 2025-08→2026-04 (9 mois jamais vus)
- **Walk-forward validation** pour la calibration des seuils : à chaque mois t, le modèle est calibré sur [t-k, t-1] et évalué sur t — jamais de look-ahead
- **Recalibration mensuelle** : les ranges d'edge sont recalculées chaque mois sur fenêtre glissante pour tenir compte de la dérive des distributions de features (data drift)
- StandardScaler fitté **uniquement sur train**, transformé sur test — aucune contamination statistique

#### Challenge 3 — Ensemble Learning et complémentarité des modèles

**Solution** : architecture multi-modèles exploitant la complémentarité des inductive biases :

| Modèle | Inductive Bias | Apport spécifique |
|--------|---------------|-------------------|
| Logistic Regression (NumPy) | Linéarité | Baseline interprétable, référence de calibration |
| Random Forest | Bagging + non-linéarité | Robustesse, OOB estimation, feature importance |
| LightGBM | Boosting gradient | Gain marginal sur résidus des RF, early stopping |
| Transformer PyTorch | Attention temporelle | Capture du momentum via self-attention sur 10 derniers matchs |

La **convergence des 3 modèles core** (~15-16% de yield flat chacun) valide la robustesse du signal — si un seul modèle performait, ce serait suspect.

#### Challenge 4 — Surveillance de la dérive (Data Drift)

Le système intègre une surveillance de la dérive des données : les performances des modèles sont recalibrées mensuellement via walk-forward pour tenir compte de l'évolution des styles de jeu et des compositions d'équipe. Les ranges d'edge calibrées (seuils de confiance) sont mises à jour sans jamais utiliser les données futures.

#### Challenge 5 — Reproductibilité

Chaque prédiction est traçable du vecteur de features brut jusqu'au score final :
- Features loggées dans SQLite à chaque prédiction
- Version du modèle horodatée (`.pkl` avec timestamp)
- Scaler sauvegardé avec le modèle (cohérence train/inférence garantie)
- Résolution automatique auditée (`resolved_at` timestamp)

---

## 3. Pipeline de données

### Source

**football-data.org API** (tier gratuit) — couvre les 5 grandes ligues européennes :
- Premier League (PL)
- La Liga (PD)
- Bundesliga (BL1)
- Serie A (SA)
- Ligue 1 (FL1)

### Scraping (`scraper/scraper.py`)

Le scraper est autonome et planifié via `cron` :

```
football-data.org API
        │
        ▼
scraper.py (requests + retry logic)
        │
        ├─► matches (résultats bruts, compositions, cotes)
        ├─► standings (classements par journée)
        └─► team_ratios (valeurs marchandes Transfermarkt)
        │
        ▼
/data/soccer.sqlite (SQLite)
```

### Construction des datasets (`scraper/build_dataset_v*.py`)

Les features sont pré-calculées et sérialisées en **NumPy arrays** pour un chargement ultra-rapide (~100ms pour 4 700 matchs) :

```python
X_v5.npy    # (4700, 31) float32 — features sans lineup
y_v5.npy    # (4700,)    int32   — labels {0: H, 1: D, 2: A}
meta_v5.json # index matches, ligues, saisons
```

### Base de données SQLite

**Schéma principal** (`/data/soccer.sqlite`) :

```sql
-- Résultats bruts
CREATE TABLE matches (
    id         INTEGER PRIMARY KEY,
    date       TEXT,
    league     TEXT,
    season     TEXT,
    matchday   INTEGER,
    home_team  TEXT,
    away_team  TEXT,
    home_goals INTEGER,
    away_goals INTEGER,
    result     TEXT  -- 'H', 'D', 'A'
);

-- Classements par journée (features de ranking)
CREATE TABLE standings (
    id       INTEGER PRIMARY KEY,
    season   TEXT,
    league   TEXT,
    matchday INTEGER,
    team     TEXT,
    position INTEGER,
    played   INTEGER,
    wins INTEGER, draws INTEGER, losses INTEGER,
    gf INTEGER, ga INTEGER, gd INTEGER,
    points   INTEGER
);

-- Ratings ELO mis à jour après chaque match
CREATE TABLE elo_ratings (
    id         INTEGER PRIMARY KEY,
    team       TEXT UNIQUE,
    elo        REAL DEFAULT 1500.0,
    updated_at TEXT
);

-- Valeur marchande des compositions (Transfermarkt)
CREATE TABLE match_ratios (
    match_id            INTEGER PRIMARY KEY,
    relative_power_diff REAL,   -- (V_home - V_away) / V_away
    home_xi_value       REAL,   -- Valeur agrégée XI domicile (€M)
    away_xi_value       REAL,
    home_usage          REAL,   -- % de la valeur totale effectivement titularisée
    away_usage          REAL
);

-- Prédictions et résolution (table centrale de tracking)
CREATE TABLE predictions (
    match_date       TEXT,
    home_team        TEXT,
    away_team        TEXT,
    -- Probabilités V5 (logistic regression)
    pred_home        REAL, pred_draw REAL, pred_away REAL,
    predicted        TEXT,
    -- Probabilités V6 (RF avec lineup)
    pred_home_v6     REAL, pred_draw_v6 REAL, pred_away_v6 REAL,
    predicted_v6     TEXT,
    -- V9 Transformer + LightGBM
    predicted_v9     TEXT,
    -- Résolution
    actual           TEXT,
    correct          INTEGER, correct_v6 INTEGER, correct_v9 INTEGER,
    -- Cotes capturées (Betclic/Winamax à J-12h et J-19h)
    odds_home_12     REAL, odds_draw_12 REAL, odds_away_12 REAL,
    odds_home_19     REAL, odds_draw_19 REAL, odds_away_19 REAL,
    -- P&L par modèle
    pnl_19h          REAL, pnl_v6_19h REAL, pnl_v9_19h REAL,
    -- Métadonnées lineup
    lineup_rpd       REAL,
    lineup_home_xi   TEXT, lineup_away_xi TEXT,
    resolved_at      TEXT
);
```

### Résolution automatique (`prod_tracking/evaluator.py`)

Chaque matin à 7h UTC, le scheduler :
1. Récupère les résultats de la veille via l'API
2. Met à jour `actual`, `correct`, `pnl_*` dans la table `predictions`
3. Recalcule les ratings ELO
4. Génère le rapport de performance quotidien

---

## 4. Feature Engineering

### Évolution des vecteurs de features

| Version | Nb features | Nouveautés |
|---------|------------|------------|
| v4b | 25 | Goals, win ratio, H2H, league one-hot (5) |
| v5  | 31 | + Expected Goals (xG), + ELO rating différentiel |
| v6.3 | 33 | + Squad composition ratio (xi_ratio), + lineup flag |
| v7  | 34 | + Encoding temporel (mois, phase de saison) |

### Détail des features (v6.3 — version production)

**Form récente (fenêtre glissante 5 matchs)**

```python
home_goals_scored_avg    # Moy. buts marqués à domicile sur 5 matchs
home_goals_conceded_avg  # Moy. buts encaissés à domicile
home_win_ratio           # Taux de victoire à domicile
away_goals_scored_avg    # Moy. buts marqués à l'extérieur
away_goals_conceded_avg  # Moy. buts encaissés à l'extérieur
away_win_ratio           # Taux de victoire extérieur
```

**Métriques avancées**

```python
elo_diff                 # ELO(home) - ELO(away) — proxy de force relative
home_rank_norm           # Position classement normalisée [0, 1]
away_rank_norm
days_rest_home           # Jours de repos (proxy de fatigue)
days_rest_away
xg_home_avg              # Expected Goals moyen (5 matchs)
xg_away_avg
```

**Composition (v6.3+)**

```python
xi_ratio_home            # V_titulaires / V_effectif total (usage ratio)
xi_ratio_away
rpd                      # (V_home - V_away) / V_away — pouvoir relatif
lineup_available         # Binaire : composition connue avant prédiction
```

**Encodage catégoriel**

```python
league_PL, league_PD, league_BL1, league_SA, league_FL1  # One-hot (5)
```

**Distribution des labels**

```
Victoire domicile : 44.5%  ← Classe majoritaire
Nul               : 25.2%  ← Classe difficile, peu de signal
Victoire extérieur: 30.3%
```

---

## 5. Architecture ML

### Vue d'ensemble du système multi-modèles

```
Matchs du jour
      │
      ▼
Feature Vector (31-34 dim)
      │
      ├──► Service ML  (Logistic Regression — NumPy from scratch)  ──►  P(H,D,A)_v5
      │
      ├──► Service RF  (Random Forest — scikit-learn)               ──►  P(H,D,A)_v6
      │
      └──► Service V9  (LightGBM + Transformer PyTorch)             ──►  P(H,D,A)_v9
                │
                ▼
           API Gateway
                │
           Ensemble / Vote
                │
           Prédiction finale + confidence + edge
```

---

### Modèle 1 — Régression Logistique (NumPy from scratch)

**Fichier** : `ml-service/ml_model.py`

Implémentation manuelle complète — aucune dépendance scikit-learn — pour maîtriser chaque étape mathématique.

**Stratégie One-vs-Rest (OvR)** : 3 classifieurs binaires indépendants

```python
# Activation sigmoïde
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Fonction de coût — Binary Cross-Entropy
def compute_loss(y, y_hat):
    return -np.mean(y * np.log(y_hat + 1e-8) + (1 - y) * np.log(1 - y_hat + 1e-8))

# Descente de gradient
def gradient_step(X, y, w, b, lr=0.1):
    m = X.shape[0]
    y_hat = sigmoid(X @ w + b)
    dw = (1/m) * X.T @ (y_hat - y)
    db = (1/m) * np.sum(y_hat - y)
    w -= lr * dw
    b -= lr * db
    return w, b
```

**Normalisation** : Z-score (µ=0, σ=1) — scaler sauvegardé avec le modèle pour cohérence inférence/entraînement

**Hyperparamètres** : lr=0.1, 1000 itérations, convergence surveillée via loss curve

---

### Modèle 2 — Random Forest (scikit-learn)

**Fichier** : `rf-service/rf_model.py`

**Hyperparamètres optimisés via GridSearchCV** :

```python
{
    "n_estimators": 200,
    "max_depth": 22,
    "max_features": "sqrt",       # sqrt(31) ≈ 5.5 features/split
    "min_samples_split": 10,
    "min_samples_leaf": 9,
    "oob_score": True,            # Estimation OOB sans validation set séparé
    "n_jobs": -1,                 # Parallélisme total
    "class_weight": "balanced"   # Compense le déséquilibre H/D/A
}
```

**Particularités** :
- **Out-of-Bag score** comme proxy de généralisation sans réduire les données d'entraînement
- **Importance des features** exportée pour interprétabilité
- Entraînement en **background** au premier démarrage pour ne pas bloquer l'API

---

### Modèle 3 — V9 Hybrid : Transformer + LightGBM

**Fichiers** : `v9-service/transformer_model.py`, `v9-service/lgbm_model.py`

#### Transformer Temporel (PyTorch)

Architecture minimaliste (~12K paramètres) compatible Raspberry Pi :

```python
class TeamEncoder(nn.Module):
    """
    Encode la forme récente d'une équipe via self-attention.
    Input  : (batch, seq_len=10, features=6) — 10 derniers matchs
    Output : (batch, 16) — embedding de forme
    """
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(6, 32)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=32, nhead=2, dim_feedforward=64,
            dropout=0.1, batch_first=True
        )
        self.output_proj = nn.Linear(32, 16)

    def forward(self, x):
        x = self.input_proj(x)      # (B, 10, 32)
        x = self.transformer(x)     # Self-attention sur la séquence temporelle
        x = x.mean(dim=1)          # Mean pooling
        return self.output_proj(x)  # (B, 16)

class MatchPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.home_encoder = TeamEncoder()
        self.away_encoder = TeamEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(32, 32), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 3)   # Logits H/D/A
        )

    def forward(self, home_seq, away_seq):
        h = self.home_encoder(home_seq)  # (B, 16)
        a = self.away_encoder(away_seq)  # (B, 16)
        return self.classifier(torch.cat([h, a], dim=1))
```

Le Transformer capture la **dynamique temporelle de la forme** (momentum, séries, récence) via le mécanisme d'attention, là où les moyennes glissantes perdent l'information d'ordre.

#### LightGBM

```python
lgbm_params = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 7,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "early_stopping_rounds": 40,
    "objective": "multiclass",
    "num_class": 3
}
```

**Fusion Transformer + LightGBM** : les embeddings du Transformer (16-dim par équipe) sont concaténés aux features tabulaires classiques avant d'être passés au LightGBM. Le gradient boosting bénéficie ainsi d'une représentation temporelle dense sans avoir à modéliser la séquence lui-même.

---

## 6. Pipeline d'évaluation de performance

### Protocole d'évaluation temporelle

**Principe fondamental** : toute évaluation doit respecter l'ordre chronologique pour éviter le data leakage.

```
Entraînement  : 2023-08 → 2025-05  (in-sample)
Test OOS      : 2025-08 → 2026-04  (9 mois consécutifs, jamais vus)

Dataset total : 4 776 matchs · 5 ligues · 7 522 cotes capturées

Aucun brassage chronologique.
Calibration walk-forward intra-train : jamais de look-ahead sur cotes ou résultats OOS.
```

**Garanties méthodologiques** :

| Critère | Statut | Détail |
|---------|--------|--------|
| Data leakage | Propre | Calibration walk-forward intra-train (21 mois), aucun look-ahead |
| Overfitting | Propre | Leaderboard 100% OOS sur 9 mois consécutifs (~4 776 matchs) |
| Ranges calibrées | Propres | Walk-forward 2023-08→2025-05, critère calib_error ≤ 5%, yield non utilisé pour sélection |

### Résultats hors-échantillon (2025-08 → 2026-04)

**Accuracy globale : ~54.5-54.8%** selon le modèle (sur 1 393 matchs OOS)

### Métriques financières

**Modèle de P&L (mise unitaire)**

```python
def pnl(prediction, actual, odds):
    if prediction == actual:
        return (odds - 1) * mise   # Gain net
    else:
        return -mise               # Perte sèche

def yield_pct(pnl_total, n_bets, mise):
    return (pnl_total / (n_bets * mise)) * 100

# Kelly Criterion — sizing dynamique des mises (plafond 2.0u, fraction 25%)
def kelly_fraction(p_model, odds, fraction=0.25):
    b = odds - 1
    kelly = (b * p_model - (1 - p_model)) / b
    return max(0, kelly * fraction)
```

**Yield** (indicateur central en betting quantitatif) :

```
Yield% = P&L total / (Nombre de paris × Mise) × 100

Référence sectorielle :
  Yield =  0%    → Neutre (bookmaker sans marge)
  Yield = -5%    → Bookmaker standard (perd la marge)
  Yield > +3%    → Profitable à long terme (rare)
  Yield > +5%    → Excellent, edge durable reconnu
  Yield > +15%   → Résultats du présent système (OOS)
```

**Leaderboard OOS complet** (`research/model_leaderboard.py`) — saison 2025-26 :

```
====================================================================================
  LEADERBOARD OOS 2025-2026  (trié par yield_opt · Kelly=25%)
====================================================================================
  #  Modèle              Acc     Flat (edge>0)           Opt (seuil WF)       Kelly
                               Bets   Yield           Bets  Seuil  Yield      ROI
------------------------------------------------------------------------------------
  1  Bizon (V5 RF Ada.)  54.4%   564  +15.3%           188   10%  +33.4%    +21.1%
  2  V6.3 Statique       54.8%   489  +13.8%           171    9%  +29.7%    +23.8%
  3  Gold Consensus      56.4%    94  +29.1%            94   10%  +29.1%    +29.1%  ★
  4  V5 RF Shallow       54.6%   549  +20.0%           183   10%  +25.6%    +23.3%
  5  Renard (V6.3 RF)    54.6%   541  +16.0%           188   10%  +24.8%    +22.7%
  6  Loup (V7 LGBM)      54.6%   599  +16.1%           171   13%  +23.3%    +21.9%
  7  V7 + Cotes (LGBM)   53.5%   604   +6.2%           216   10%  +21.2%    +17.1%
  8  V6.3 + Cotes (LGBM) 53.5%   619   +7.2%           170   12%  +19.0%    +13.9%
  9  V5 + Cotes (LGBM)   53.4%   611   +7.2%           221   11%  +13.9%    +11.1%
 10  Cotes seules (LGBM)  50.2%   362  -11.2%           204    4%   -7.1%     -4.5%
====================================================================================
```

Les 3 modèles core (Bizon, Renard, Loup) affichent ~15-16% de yield flat — **remarquablement convergents**, signe de robustesse et non d'un artefact statistique.

**Pyramide de valeur — filtres par edge**

```
Segment          Picks/saison   Acc     Yield OOS
─────────────────────────────────────────────────
Flat (edge > 0)   540–599        ~54%    +15–16%
Top Prono (>10%)  158–245        ~55%    +27–30%
Gold Consensus     94            56.4%   +29.1%    ← unanimité 3 modèles
Silver Consensus   61            ~58%    +45%      ← Gold + filtre Poisson
```

**Gold Consensus** : unanimité Bizon + Renard + Loup, conf ≥ 40%, avg > 48%, edge > 10%
→ 94 picks OOS · 56.4% acc · **+29.1% yield** · Kelly ROI +29.1%

**Silver Consensus** : Gold + divergence Poisson ≤ 0.40 (Manhattan distance)
→ 61 picks · **+45% yield** — les situations où les 3 modèles s'accordent ET restent dans un territoire probabiliste cohérent avec un modèle de Poisson indépendant

**Breakdown yield par tranche d'edge OOS** :

| Tranche edge | Bizon | Renard | Loup |
|-------------|-------|--------|------|
| 0–10% | +10.8% (406 bets) | +9.9% (380 bets) | +7.9% (354 bets) |
| 10–15% | +3.0% (96 bets) | +17.9% (106 bets) | +19.8% (130 bets) |
| 15–20% | +73.2% (41 bets) | +33.1% (31 bets) | +22.9% (68 bets) |
| 20–30% | +36.6% (20 bets) | +83.1% (24 bets) | +49.2% (43 bets) |
| >30% | +188% (1 bet) | — | +145% (4 bets) |

Le yield croît systématiquement avec l'edge sur les 3 modèles — **corrélation signal/edge validée OOS**.

**Calibration walk-forward** (`research/calibration_analysis.py`) :

Évaluée sur 21 mois intra-train, critère : calib_error ≤ 5% et N ≥ 30 paris par bucket.

| Modèle | Range calibrée retenue | Yield in-sample (indicatif) |
|--------|------------------------|----------------------------|
| Bizon (V5 RF) | [0%, 6%] | [0-3%) +1.5% · [3-6%) +6.5% |
| Renard (V6.3 RF) | [0%, 9%] | [0-3%) +4.2% · [3-6%) +2.5% · [6-9%) +10.0% |
| Loup (V7 LGBM) | [0%, 6%] | [3-6%) +7.6% |

**Suivi journalier** (`prod_tracking/evaluator.py`) :
- Capture des cotes Betclic/Winamax à J-12h et J-19h avant le coup d'envoi
- Résolution automatique à 7h UTC
- Historique complet auditable dans `predictions`

---

## 7. Architecture backend

### Topologie des microservices

```
App Mobile (Flutter)
        │ HTTPS
        ▼
Cloudflare Tunnel (api.tgoods.fr)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│              API Gateway — Node.js/Express          │
│                     Port 8000                       │
│                                                     │
│  POST /predict         ──► Promise.all([            │
│                              ML Service,            │
│                              RF Service,            │
│                              V9 Service             │
│                            ])                       │
│  GET /api/predictions  ──► SQLite                   │
│  GET /api/finance      ──► P&L calculation          │
│  POST /api/stripe/*    ──► Stripe API               │
│  GET /api/teams/crests ──► Club logos               │
│  GET /api/live-matches ──► Scores temps réel        │
└──────────┬──────────────────────────────────────────┘
           │ Internal Docker network
     ┌─────┼─────┐
     ▼     ▼     ▼
  ML Svc RF Svc V9 Svc
  :8001  :8002  :8003
  FastAPI FastAPI FastAPI
     │     │     │
     └─────┴─────┘
           │
     /data/soccer.sqlite (volume partagé)
```

### Orchestration parallèle des services ML

```typescript
// Prédiction en parallèle — latence = max(ML, RF, V9) et non la somme
const [mlResult, rfResult, v9Result] = await Promise.all([
    callMLService(homeTeam, awayTeam, features),
    callRFService(homeTeam, awayTeam, features),
    callV9Service(homeTeam, awayTeam, sequences)
]);

// Calcul de l'edge vs bookmaker
const edge = mlResult.probability - (1 / bookmakerOdds);
const isGoldBet = mlResult.confidence > 0.65 && edge > 0.08;
```

### Routes principales

| Route | Méthode | Description |
|-------|---------|-------------|
| `/predict` | POST | Ensemble prediction (3 modèles) |
| `/api/predictions` | GET | Historique paginé |
| `/api/finance` | GET | P&L, yield, ROI agrégé |
| `/api/standings` | GET | Classements en temps réel |
| `/api/match_stats` | GET | Stats comparatives |
| `/api/momentum-prod` | GET | Analyse de momentum |
| `/api/teams/crests` | GET | URLs logos clubs |
| `/api/live-matches` | GET | Scores en cours |
| `/api/stripe/create-subscription` | POST | Abonnement Stripe |
| `/api/stripe/webhook` | POST | Événements Stripe |

**Temps de réponse** :
- ML Service (LR) : ~50ms
- RF Service : ~100ms
- V9 Service (Transformer) : ~150ms
- API Gateway (parallèle) : ~160ms end-to-end

---

## 8. Application mobile

### Stack Flutter

**Framework** : Flutter 3.x (Dart) — iOS + Android + Web depuis une base de code unique

**Architecture** : Provider pattern + ValueNotifier (réactivité fine-grained)

```
soccer_app_mobile/lib/
├── main.dart                       — Bootstrap, routing, cache logos
├── models/                         — Data classes (fromJson, Equatable)
│   ├── match.dart                  — PredictResult, MatchModel
│   └── ai_profiles.dart            — Profils IA sélectionnables
├── screens/
│   ├── home_screen.dart            — Matchs du jour, filtres, favoris
│   ├── history_screen.dart         — P&L tracker, historique résolu
│   ├── stats_screen.dart           — Accuracy par modèle, leaderboard
│   ├── match_detail_screen.dart    — Analyse complète (momentum, lineup, H2H)
│   ├── profile_screen.dart         — Compte, tier, abonnement
│   └── auth/                       — Login, Signup, Forgot password
├── services/
│   ├── api_service.dart            — HTTP client (endpoints backend)
│   ├── stripe_service.dart         — Checkout, webhook status
│   ├── notification_service.dart   — FCM push notifications
│   ├── ai_model_service.dart       — Sélection modèle (V5/V6/V9)
│   └── theme_service.dart          — Dark/light theme persisté
└── widgets/
    ├── match_card.dart             — Carte prédiction + probabilités
    ├── team_logo.dart              — Cache logos clubs (disk + memory)
    ├── match_status_badge.dart     — Live / A venir / Terminé
    └── probability_bar.dart        — Barre H/D/A colorée
```

### Système d'authentification et tiers

```
Utilisateur
    │
    ├── Firebase Auth (Email/Password)
    │       │
    │       └── Firestore users/{uid}
    │               ├── tier: 'free' | 'pro' | 'expert'
    │               ├── ai_model_choice: 'v5' | 'v6' | 'v9'
    │               └── notification_prefs: {...}
    │
    └── Stripe (abonnements récurrents)
            ├── Pro   — mensuel / annuel
            └── Expert — mensuel / annuel
```

**Logique de tiers** :

| Feature | Free | Pro | Expert |
|---------|------|-----|--------|
| Prédictions | 3/jour | Illimitées | Illimitées |
| Historique P&L | Non | Oui | Oui |
| Alertes push | Non | Oui | Oui |
| Combinaisons | Non | Oui | Oui |
| Cotes temps réel | Non | Non | Oui |
| Compositions live | Non | Non | Oui |

### Cache des logos clubs (`lib/widgets/team_logo.dart`)

Architecture de cache à deux niveaux :

```dart
// Niveau 1 : SharedPreferences (survit aux redémarrages)
static Future<bool> loadFromDisk() async {
    final raw = prefs.getString('team_crests_v1');
    _crests = jsonDecode(raw);
    _rebuildIndex();  // Index normalisé + compact
}

// Niveau 2 : Mémoire + CachedNetworkImage (évite re-téléchargement)
static String? urlFor(String teamName) {
    return _crests[teamName]
        ?? _crests[_aliases[teamName]]                        // Alias nommage
        ?? _normalizedCrests[_normalize(teamName)]            // Normalisation Unicode
        ?? _normalizedCrests[_compactClubName(teamName)];     // Strip FC/SC/AS...
}
```

Résolution robuste : 4 niveaux de fallback pour gérer les incohérences de nommage entre sources (football-data.org vs bookmakers vs Transfermarkt).

---

## 9. Infrastructure et déploiement

### Docker Compose

```yaml
services:
  ml-service:    # Port 8001 — Logistic Regression
    healthcheck:
      test: urllib.request.urlopen('http://localhost:8001/health')
      interval: 10s
      retries: 5

  rf-service:    # Port 8002 — Random Forest
    healthcheck:
      interval: 10s
      start_period: 60s  # Temps de chargement du .pkl

  v9-service:    # Port 8003 — Transformer + LightGBM
    healthcheck:
      interval: 15s
      start_period: 180s  # Compilation PyTorch + chargement modèle

  api:           # Port 8000 — Gateway Express/TypeScript
    depends_on:
      ml-service: { condition: service_healthy }
      rf-service:  { condition: service_healthy }
      v9-service:  { condition: service_started }

  scheduler:     # Scraping + résolution quotidienne
    volumes:
      - ./data:/data   # Volume partagé avec tous les services
```

### Scheduler de production (`prod_tracking/scheduler.py`)

| Heure UTC | Tâche |
|-----------|-------|
| 07:00 | Résolution des matchs de la veille (evaluator.py) |
| 09:00 | Fetch prédictions du jour (predictor.py) |
| 11:00 | Récupération cotes J-12h (fetch_live_odds.py) |
| 17:00 | Récupération cotes J-1h avant fermeture (fetch_live_odds.py) |
| 02:00 | Scraping résultats et mise à jour DB (scraper.py) |

### Exposition externe (Cloudflare Tunnel)

```
Raspberry Pi 4 (réseau local)
        │ cloudflared tunnel
        ▼
Cloudflare Edge Network (CDN + TLS terminé)
        │ HTTPS
        ▼
api.tgoods.fr ──► App mobile / Web frontend
```

Avantages : TLS automatique, pas d'ouverture de port, haute disponibilité via les PoP Cloudflare, protection DDoS intégrée.

**Démarrage automatique** (systemd) :
```bash
sudo systemctl enable cloudflared
sudo systemctl enable docker
```

---

## 10. Résultats, interprétabilité et limites

### Interprétabilité — Feature Importance (Random Forest)

L'utilisation de Random Forest permet d'extraire l'importance des variables (Gini impurity decrease) afin de valider que le modèle se base sur des indicateurs de performance sportive réels et non sur des corrélations fortuites :

```
Features les plus importantes (ordre décroissant) :
  1. elo_diff              — Force relative des équipes (proxy global)
  2. home_goals_scored_avg — Efficacité offensive domicile
  3. away_goals_conceded_avg — Vulnérabilité défensive extérieure
  4. home_win_ratio        — Forme récente domicile
  5. rpd                   — Pouvoir relatif (valeur marchande XI)
  6. xg_home_avg           — Expected Goals (qualité des occasions)
  7. home_rank_norm        — Position classement normalisée
  8. days_rest_home        — Proxy de fatigue/rotation
```

Ces importances sont cohérentes avec la littérature sportive — ce qui valide que le modèle capture un signal réel et non des artefacts du dataset.

### Ce qui fonctionne

- **53.2% d'accuracy hors-échantillon** sur la saison 2025-26 (vs ~52% pour un modèle ELO naïf)
- **Yield positif** sur les filtres de confiance élevée et désaccord inter-modèles
- **Pipeline autonome** : prédictions générées, résolues et trackées sans intervention manuelle
- **Architecture production-grade** : health checks, restart policies, volume partagé

### Limites identifiées

**Prédiction du nul (recall 19%)** : les features agrégées ne capturent pas les configurations tactiques défensives. Piste : features de "densité défensive" (xGA/90), ratio de tirs cadrés.

**Dataset de taille modeste** : ~4 700 matchs contre ~100 000 dans les systèmes professionnels. Risque de sur-apprentissage sur des patterns idiosyncratiques.

**Disponibilité des compositions** : les lineups ne sont confirmées qu'à H-2 avant le coup d'envoi. Pour les prédictions à H-24, le modèle tourne en mode dégradé (xi_ratio manquant).

### Travaux futurs

- **Stacking d'ensemble** : meta-learner (LR) entraîné sur les probabilités de sortie V5/V6/V9
- **Régression de Poisson** : modéliser les distributions de buts (λ_home, λ_away) pour dériver P(H), P(D), P(A) avec plus de granularité
- **Graph Neural Network** : encoder les compositions avec les relations joueur-joueur
- **Kelly Criterion** : sizing dynamique des mises en fonction de l'edge estimé
- **Calibration isotonique** : corriger le biais systématique des probabilités sortantes

---

## 11. Stack technique complète

### ML & Data Science

| Outil | Usage |
|-------|-------|
| NumPy | Logistic Regression from scratch, feature matrices |
| scikit-learn | Random Forest, GridSearchCV, StandardScaler, métriques |
| LightGBM | Gradient boosting multiclasse |
| PyTorch | Transformer encoder (form embedding) |
| pandas | Exploration, preprocessing, agrégation |
| SQLite | Stockage principal (matches, features, prédictions) |

### Backend

| Outil | Usage |
|-------|-------|
| Node.js + Express | API Gateway, routing, orchestration |
| TypeScript | Typage fort, interfaces de données |
| FastAPI + Uvicorn | Services ML Python haute performance |
| better-sqlite3 | Requêtes SQLite synchrones côté Node |
| Stripe SDK | Abonnements Pro/Expert, webhooks |
| Docker + Compose | Conteneurisation, orchestration locale |

### Mobile / Frontend

| Outil | Usage |
|-------|-------|
| Flutter (Dart) | App iOS + Android + Web (codebase unique) |
| Firebase Auth | Authentification utilisateurs |
| Cloud Firestore | Profils utilisateurs temps réel |
| Firebase Cloud Messaging | Push notifications |
| go_router | Navigation déclarative avec guards |
| cached_network_image | Cache disque des images réseau |
| shared_preferences | Cache local persistant |

### Infrastructure & DevOps

| Outil | Usage |
|-------|-------|
| Raspberry Pi 4 (8GB) | Serveur de production on-premise |
| Docker Compose | Orchestration multi-services |
| Cloudflare Tunnel | Exposition HTTPS sans ouverture de port |
| systemd | Démarrage automatique des services |
| Firebase Hosting | Déploiement frontend web |
| cron / schedule (Python) | Automatisation des tâches quotidiennes |

---

## Chiffres clés du projet

| Métrique | Valeur |
|----------|--------|
| Matchs dans la base | 4 776 |
| Cotes capturées | 7 522 (Betclic / Winamax) |
| Ligues couvertes | 5 (PL, Liga, Bundesliga, Serie A, Ligue 1) |
| Période OOS | 9 mois consécutifs (2025-08 → 2026-04) |
| Accuracy OOS | ~54.5-54.8% selon modèle |
| Yield flat OOS (meilleur modèle) | +20.0% (V5 RF Shallow, 549 bets) |
| Yield optimisé OOS | +33.4% (Bizon, 188 bets, seuil 10%) |
| Gold Consensus OOS | +29.1% yield · 56.4% acc · 94 picks |
| Silver Consensus OOS | +45% yield · 61 picks |
| Modèles entraînés | 6 (LR, RF Static, RF Adaptatif, RF Shallow, LightGBM, Transformer) |
| Features (v6.3) | 33 |
| Microservices | 4 (ML, RF, V9, API Gateway) |
| Latence API end-to-end | ~160ms |
| Uptime | 24/7 sur Raspberry Pi 4 |

