# Steam Game Recommender

Recommending PC games to Steam users from 1M+ user reviews, and comparing how different recommender approaches cope with **extreme sparsity (99.99%)**, **cold start** and **heavy class imbalance**.

## Problem

Steam has 100,000+ games, and most users review only one or two of them. That makes the user–game matrix almost empty, so classic recommenders struggle to find overlapping users or games. The project asks:

> How can a recommender stay useful when interactions are this sparse, for new users (cold start) and for established users with niche tastes?

## Data

- **Source:** [Steam Dataset 2025: Multi-Modal Gaming Analytics](https://www.kaggle.com/datasets/crainbramp/steam-dataset-2025-multi-modal-gaming-analytics) (Kaggle): `reviews.csv` and `applications.csv`
- **Size:** 1M+ reviews from 701,884 users on 117,311 games
- **Target:** `voted_up` (whether the user recommended the game)
- **Key features:** playtime, games owned, review helpfulness score, language, timestamps

Key EDA findings:
- **590,409 users wrote only one review**, which creates a severe cold-start problem
- **Long-tail popularity:** a small set of games gets most of the reviews
- **Mostly positive reviews:** users who recommend a game tend to have played it for longer

The data files are not included in this repo because of their size. Download them from Kaggle and place them in the same folder as the notebooks.

## Approaches

| # | Approach | How it works | Notebook |
|---|---|---|---|
| 1 | **Item-based collaborative filtering** | Baseline predictor (global mean + user bias + item bias), cosine similarity between games, k-nearest-neighbour prediction (implemented from scratch) | `Anshuman_CMP49412_project.ipynb` |
| 2 | **User-based collaborative filtering** | Mean-centred Pearson correlation between users (minimum 3 shared games), similarity-weighted rating prediction (implemented from scratch) | `Anshuman_CMP49412_project.ipynb` |
| 3 | **SVD matrix factorization + Wilson score** | Truncated SVD (20 latent factors) on the user-centred rating matrix for personalised picks; Wilson lower bound (95%) ranks "trending" games for new users | `IRS_Project_Sanjana.ipynb` |
| 4 | **Hybrid** | 60% Bayesian-averaged game quality + 40% personalised probability from a logistic regression on playtime and library size (with polynomial features) | `Aaditya_project_code (1).ipynb` |

Both the Wilson score and Bayesian averaging stop games with only a handful of perfect reviews from jumping to the top, and both give new users sensible defaults.

## Results

| Approach | Result |
|---|---|
| Item-based CF | Predictions cluster near 1.0 for almost every user: the data is too sparse and too positive to separate tastes |
| User-based CF | No recommendations: too few users share 3+ games in the sample |
| SVD + Wilson | Precision@5 = 2.0%, Recall@5 = 6.6% on held-out games |
| Hybrid (classification of upvotes) | Precision 0.76, recall 0.99, PR-AUC 0.84; recall for downvotes only 2% |

### What the results mean

- **Sparsity breaks neighbourhood methods.** With most users reviewing a single game, there are almost no overlapping users or items to compute similarities from.
- **The hybrid model's scores should be read against the baseline.** About 76% of reviews are upvotes, so always predicting "upvote" already gives about 0.76 precision. The model mostly learns that majority class, which shows how strongly class imbalance shapes the results.
- **The approaches are evaluated differently.** SVD is evaluated as a *ranking* task (Precision@k), while the hybrid model is evaluated as a *classification* task, so their numbers are not directly comparable.

## Limitations and next steps

- The collaborative-filtering notebooks run on a 5,000-review random sample to fit in memory, which makes sparsity even worse. Applying k-core filtering *before* sampling would give them a fairer test.
- Evaluate every model with the same ranking metrics (Precision@k, Recall@k, NDCG) on the same held-out split.
- Handle class imbalance with class weights or by tuning the decision threshold.
- Use **ALS (implicit feedback)** or sparse matrix libraries to scale to the full dataset without dense pivot tables.
- Add content features (genres, tags, review text) so new games can be recommended too.

## Team

Course project for CMP 494 Intelligent Recommendation Systems, American University of Sharjah.

- **Anshuman Lawhale:** item-based and user-based collaborative filtering
- **Sanjana Sara:** SVD matrix factorization and Wilson-score recommendations
- **Aaditya Agarwal:** exploratory data analysis and the hybrid model
