"""Contextual Thompson sampling bandit for adaptive content."""
import numpy as np
import sqlite3
from pathlib import Path
from datetime import datetime

class ThompsonBandit:
    def __init__(self, creative_ids, db_path, alpha_prior=1.0, beta_prior=1.0, seed=None):
        self.rng = np.random.default_rng(seed)
        self.creative_ids = creative_ids
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior

        # Posteriors: (creative, context) -> (alpha, beta)
        self.posteriors = {}

        self._init_db()
        self._load_posteriors()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""CREATE TABLE IF NOT EXISTS bandit_state (
            creative_id TEXT,
            context TEXT,
            alpha REAL,
            beta REAL,
            PRIMARY KEY (creative_id, context)
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS bandit_history (
            timestamp TEXT,
            creative_id TEXT,
            context TEXT,
            reward INTEGER
        )""")
        conn.commit()
        conn.close()

    def _load_posteriors(self):
        """Load posteriors from DB."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.execute("SELECT creative_id, context, alpha, beta FROM bandit_state")
        for cid, ctx, alpha, beta in cur.fetchall():
            self.posteriors[(cid, ctx)] = (alpha, beta)
        conn.close()

    def _save_posterior(self, creative_id, context, alpha, beta):
        """Save posterior to DB."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""INSERT OR REPLACE INTO bandit_state VALUES (?, ?, ?, ?)""",
                    (creative_id, context, alpha, beta))
        conn.commit()
        conn.close()

    def _get_context(self, crowd_count, hour):
        """Bucket context: crowd (0, 1-2, 3+) x time (morning, afternoon, evening, night)."""
        if crowd_count == 0:
            crowd = "0"
        elif crowd_count <= 2:
            crowd = "1-2"
        else:
            crowd = "3+"

        if 6 <= hour < 12:
            time_bucket = "morning"
        elif 12 <= hour < 18:
            time_bucket = "afternoon"
        elif 18 <= hour < 22:
            time_bucket = "evening"
        else:
            time_bucket = "night"

        return f"{crowd}_{time_bucket}"

    def select(self, crowd_count=0, hour=12):
        """Select creative using Thompson sampling."""
        context = self._get_context(crowd_count, hour)

        # Sample theta from Beta(alpha, beta) for each creative
        samples = {}
        for cid in self.creative_ids:
            key = (cid, context)
            alpha, beta = self.posteriors.get(key, (self.alpha_prior, self.beta_prior))
            samples[cid] = self.rng.beta(alpha, beta)

        # Pick creative with highest sample
        selected = max(samples, key=samples.get)
        return selected, context

    def update(self, creative_id, context, reward):
        """Update posterior with reward (1 = impression, 0 = no impression)."""
        key = (creative_id, context)
        alpha, beta = self.posteriors.get(key, (self.alpha_prior, self.beta_prior))

        # Bayesian (Beta-Bernoulli) update; reward is clipped to {0, 1}
        if reward > 0:
            alpha += 1
        else:
            beta += 1

        self.posteriors[key] = (alpha, beta)
        self._save_posterior(creative_id, context, alpha, beta)

        # Log history
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT INTO bandit_history VALUES (?, ?, ?, ?)",
                    (datetime.now().isoformat(), creative_id, context, reward))
        conn.commit()
        conn.close()

    def get_selection_shares(self):
        """Get selection share per creative (from history)."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.execute("SELECT creative_id, COUNT(*) FROM bandit_history GROUP BY creative_id")
        shares = dict(cur.fetchall())
        conn.close()
        total = sum(shares.values())
        return {k: v/total if total > 0 else 0 for k, v in shares.items()}

    def posterior_means(self, context):
        """Expected attention probability per creative for a context (for dashboards)."""
        out = {}
        for cid in self.creative_ids:
            a, b = self.posteriors.get((cid, context), (self.alpha_prior, self.beta_prior))
            out[cid] = a / (a + b)
        return out
