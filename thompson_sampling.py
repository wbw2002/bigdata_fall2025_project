from typing import Any
import numpy as np
from scipy.stats import beta
import pandas as pd


class ThompsonSampler:
    """
    Thompson Sampling over clusters (“bandits”).

    - Each bandit corresponds to one label_cluster.
    - wins / losses store the (decayed) evidence that a bandit is good/bad.
    - By default, the reward is based on how many positives we discover in a batch
      (reward_mode="positive_rate"), which makes the framework suitable for rare-class
      discovery (e.g., 'surprise' in the emotions dataset).
    """

    def __init__(
        self,
        n_bandits: int,
        alpha: float = 0.5,
        beta_: float = 0.5,
        decay: float = 0.99,
        reward_mode: str = "positive_rate",
    ):
        self.n_bandits = n_bandits

        # Thompson Sampling parameters for the Beta prior p(θ_k)
        self.alpha = alpha   # prior "success" pseudo-count
        self.beta = beta_    # prior "failure" pseudo-count
        self.decay = decay   # exponential decay factor for old evidence

        # Reward interpretation mode (currently only "positive_rate")
        self.reward_mode = reward_mode

        # Per-bandit success / failure statistics
        self.wins = np.zeros(n_bandits, dtype=float)
        self.losses = np.zeros(n_bandits, dtype=float)

        # Keep track of which example IDs have already been used
        try:
            # loadtxt may return a scalar or 1D array; always cast to str
            loaded_ids = np.loadtxt("selected_ids.txt", dtype=str)
            if loaded_ids.ndim == 0:
                loaded_ids = [loaded_ids.item()]
            self.selected_ids = set(map(str, loaded_ids))
        except (IOError, OSError, ValueError):
            self.selected_ids = set()

        # Optionally restore previous wins / losses from disk
        try:
            loaded_wins = np.loadtxt("wins.txt", dtype=float)
            loaded_losses = np.loadtxt("losses.txt", dtype=float)

            # If shapes match, reuse them; otherwise start from zeros
            if loaded_wins.shape == (n_bandits,) and loaded_losses.shape == (n_bandits,):
                self.wins = loaded_wins
                self.losses = loaded_losses
        except (IOError, OSError, ValueError):
            # No previous state found; keep zeros
            self.wins = np.zeros(n_bandits, dtype=float)
            self.losses = np.zeros(n_bandits, dtype=float)

    def choose_bandit(self) -> int:
        """
        Sample a θ_k ~ Beta(wins_k + α, losses_k + β) for each bandit
        and return the index of the bandit with the highest sampled value.
        """
        betas = beta(self.wins + self.alpha, self.losses + self.beta)
        sampled_rewards = betas.rvs(size=self.n_bandits)
        return int(np.argmax(sampled_rewards))

    def update(self, chosen_bandit: int, reward_info: dict) -> None:
        """
        Update wins / losses for a bandit based on the observed reward.

        Parameters
        ----------
        chosen_bandit : int
            Index of the bandit that was used to draw the current batch.
        reward_info : dict
            Information needed to compute the reward. For the default
            reward_mode="positive_rate", it should contain:
                {
                    "n_pos": int,  # number of positive examples in this batch
                    "n_neg": int,  # number of negative examples in this batch
                }
        """
        if self.reward_mode == "positive_rate":
            n_pos = float(reward_info.get("n_pos", 0))
            n_neg = float(reward_info.get("n_neg", 0))

            # Treat each positive as a "success" and each negative as a "failure"
            wins = n_pos
            losses = n_neg
        else:
            # If you add other reward modes (e.g., f1_improvement), handle them here.
            raise ValueError(f"Unknown reward_mode: {self.reward_mode}")

        # Exponentially decay all historical evidence
        self.wins *= self.decay
        self.losses *= self.decay

        # Add the new evidence for the chosen bandit
        self.wins[chosen_bandit] += wins
        self.losses[chosen_bandit] += losses

        # Persist statistics so a later run can resume from the same state
        np.savetxt("wins.txt", self.wins)
        np.savetxt("losses.txt", self.losses)

    def get_sample_data(self, df: pd.DataFrame, sample_size: int,
                        filter_label: bool, trainer: Any):
        """
        Sample a batch from one bandit (cluster), optionally using model
        predictions to up-weight likely positives.

        - First removes any rows whose 'id' has been used before.
        - Chooses a bandit index via Thompson Sampling.
        - If filter_label=True and a classifier is available, it runs inference
          inside that bandit and constructs a batch with ~50% predicted positives.
        - Otherwise, it simply samples uniformly within the chosen bandit.
        """

        def select_data(df_bandit: pd.DataFrame, chosen_bandit: int, size: int):
            # Sample up to `size` rows from the given bandit's subset
            bandit_rows = df_bandit[df_bandit["label_cluster"] == chosen_bandit]
            return bandit_rows.sample(min(size, len(bandit_rows)))

        # 1) Remove already used examples
        df = df[~df["id"].isin(self.selected_ids)]

        data = pd.DataFrame()
        while data.empty:
            # 2) Choose a bandit according to Thompson Sampling
            chosen_bandit = self.choose_bandit()
            print(f"Chosen bandit {chosen_bandit}")

            bandit_df = df[df["label_cluster"] == chosen_bandit]
            print(f"length of bendit {len(bandit_df)}")

            if bandit_df.empty:
                # If this bandit has no remaining data, loop again
                continue

            if filter_label:
                # Only run inference if a classifier has already been trained
                if trainer.get_clf():
                    bandit_df = bandit_df.copy()  # avoid SettingWithCopyWarning
                    bandit_df["predicted_label"] = trainer.get_inference(bandit_df)
                    print("inference results")
                    print(bandit_df["predicted_label"].value_counts())

                if "predicted_label" in bandit_df.columns:
                    print("inference results")
                    print(bandit_df["predicted_label"].value_counts())

                    # Split by predicted label (1 = positive / interesting class)
                    pos = bandit_df[bandit_df["predicted_label"] == 1]
                    neg = bandit_df[bandit_df["predicted_label"] == 0]

                    if pos.empty:
                        # No predicted positives in this bandit
                        print("no positive data available")
                        data = pos  # stays empty -> loop will pick another bandit
                    else:
                        # Aim for ~50% positives in the batch
                        n_sample = sample_size / 2
                        data = select_data(pos, chosen_bandit, int(n_sample))
                        neg_data = select_data(
                            neg, chosen_bandit, int(sample_size - len(data))
                        )
                        data = pd.concat([data, neg_data]).sample(frac=1)
                else:
                    # No prediction column available, fall back to random sampling
                    data = select_data(bandit_df, chosen_bandit, sample_size)
            else:
                # No label-based filtering: pure random sampling within the bandit
                data = select_data(bandit_df, chosen_bandit, sample_size)

        # 3) Mark sampled IDs as used and persist them
        self.selected_ids.update(map(str, data["id"]))
        with open("selected_ids.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(self.selected_ids))

        return data, chosen_bandit

