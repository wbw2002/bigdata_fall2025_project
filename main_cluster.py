import argparse
import pandas as pd
import numpy as np
from labeling import Labeling
from random_sampling import RandomSampler
from preprocessing import TextPreprocessor
from fine_tune import BertFineTuner
from thompson_sampling import ThompsonSampler
import nltk
import json
nltk.download('punkt')

import os
from LDA import LDATopicModel

def main():
    parser = argparse.ArgumentParser(prog="Sampling fine-tuning", description='Perform Sampling and fine tune')
    # parser.add_argument('-cluster', type=str, required=False,
    #                     help="Name of cluster type")
    parser.add_argument('-sampling', type=str, required=False,
                        help="Name of sampling method")
    parser.add_argument('-sample_size', type=int, required=False,
                        help="sample size")
    parser.add_argument('-filter_label', type=bool, required=False,
                        help="use model clf results to filter data")
    parser.add_argument('-balance', type=bool, required=False,
                        help="balance positive and neg sample")
    parser.add_argument('-model_finetune', type=str, required=False,
                        help="model base for fine tune")
    parser.add_argument('-labeling', type=str, required=False,
                        help="Model to be used for labeling or file if label already on file")
    parser.add_argument('-baseline', type=float, required=False,
                        help="The initial baseline metric")
    parser.add_argument('-filename', type=str, required=False,
                        help="The initial file to be used")
    parser.add_argument('-model', type=str, required=False,
                        help="The type of model to be finetune")
    parser.add_argument('-metric', type=str, required=False,
                        help="The type of metric to be used for baseline")
    parser.add_argument('-val_path', type=str, required=False,
                        help="path to validation")
    parser.add_argument('-cluster_size', type=str, required=False,
                        help="path to validation")


    args = parser.parse_args()

    # cluster = args.cluster
    sampling = args.sampling
    sample_size = args.sample_size
    filter_label = args.filter_label
    balance = args.balance
    model_finetune = args.model_finetune
    labeling = args.labeling
    baseline = args.baseline
    filename = args.filename
    model = args.model
    metric = args.metric
    validation_path = args.val_path
    cluster_size = args.cluster_size


    preprocessor = TextPreprocessor()


    validation = pd.read_csv(validation_path)
    validation["training_text"] = validation["title"]

    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("log", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    try:
        data = pd.read_csv(filename+"_lda.csv")
        n_cluster = data['label_cluster'].value_counts().count()
        print("using data saved on disk")
        # print(sample.head(1))
    except Exception:
        print("Creating LDA")
        data = pd.read_csv(filename+".csv")
        data = preprocessor.preprocess_df(data)
        lda_topic_model = LDATopicModel(num_topics=cluster_size)
        topics = lda_topic_model.fit_transform(data['clean_title'].to_list())
        data["label_cluster"] = topics
        n_cluster = data['label_cluster'].value_counts().count()
        print(n_cluster)
        data.to_csv(filename + "_lda.csv", index=False)
        print("LDA created")


    baseline = baseline

    if model == "text":
        trainer = BertFineTuner(model_finetune, None, validation)
    else:
        raise ValueError("Currently only text model is supported")

    labeler = Labeling(label_model=labeling)
    labeler.set_model()

    if sampling == "thompson":
        ## thompson sampler
        sampler = ThompsonSampler(n_cluster)
    elif sampling == "random":
        sampler = RandomSampler(n_cluster)
    else:
        raise ValueError("Choose one of thompson or random")


    labeler = Labeling(label_model=labeling)
    labeler.set_model()

    for i in range(5):
        # 1) Active-learning sampler chooses a bandit / cluster and returns a batch
        sample_data, chosen_bandit = sampler.get_sample_data(
            data, sample_size, filter_label, trainer
        )

        # 2) Generate labels for the new batch
        if labeling != "file":
            # Use LLM (e.g., GPT) to label the samples
            df = labeler.generate_inference_data(sample_data, "clean_title")
            print("df for inference created")

            df["answer"] = df.apply(lambda x: labeler.predict_animal_product(x), axis=1)
            df["answer"] = df["answer"].str.strip()
            df["label"] = np.where(df["answer"] == "relevant animal", 1, 0)

            # Append to global labeled file for this dataset
            if os.path.exists(f"{filename}_data_labeled.csv"):
                train_data = pd.read_csv(f"{filename}_data_labeled.csv")
                train_data = pd.concat([train_data, df])
                train_data.to_csv(f"{filename}_data_labeled.csv", index=False)
            else:
                df.to_csv(f"{filename}_data_labeled.csv", index=False)
        else:
            # Labels already provided in the input file
            df = sample_data

        # --- reward is based ONLY on this newly labeled batch ---
        batch_label_counts = df["label"].value_counts()
        print(batch_label_counts)
        batch_pos = int(batch_label_counts.get(1, 0))  # positives in this iteration
        batch_neg = int(batch_label_counts.get(0, 0))  # negatives in this iteration

        # 3) Optionally add extra positive data from previous iterations
        if os.path.exists("positive_data.csv"):
            pos = pd.read_csv("positive_data.csv")
            df = pd.concat([df, pos]).sample(frac=1)
            print(f"adding positive data: {df['label'].value_counts()}")

        # 4) Optional class balancing for training
        if balance:
            if len(df[df["label"] == 1]) > 0:
                unbalanced = len(df[df["label"] == 0]) / len(df[df["label"] == 1]) > 2
                if unbalanced:
                    label_counts = df["label"].value_counts()
                    # Keep a 2:1 ratio between negatives and positives
                    min_count = min(label_counts)
                    balanced_df = pd.concat(
                        [
                            df[df["label"] == 0].sample(min_count * 2),
                            df[df["label"] == 1].sample(min_count),
                        ]
                    )
                    df = balanced_df.sample(frac=1).reset_index(drop=True)
                    print(f"Balanced data: {df.label.value_counts()}")

        # 5) Fine-tune model on the (possibly balanced) df
        model_name = trainer.get_base_model()
        print(f"using model {model_name}")

        model_results = trainer.get_last_model_acc()
        if model_results:
            baseline = model_results[model_name]
            print(f"previous model {metric} metric baseline of: {baseline}")
        else:
            print(f"Starting with metric {metric} baseline {baseline}")
        print("Starting training")

        try:
            still_unbalenced = (
                len(df[df["label"] == 0]) / len(df[df["label"] == 1]) >= 2
            )
        except Exception:
            still_unbalenced = True
        print(f"Unbalanced? {still_unbalenced}")

        results, huggingface_trainer = trainer.train_data(df, still_unbalenced)

        # Metric improvement relative to baseline (still used for model selection)
        reward_difference = results[f"eval_{metric}"] - baseline

        if reward_difference > 0:
            print(f"Model improved with {reward_difference}")
            model_name = f"models/fine_tunned_{i}_bandit_{chosen_bandit}"
            trainer.update_model(
                model_name, results[f"eval_{metric}"], save_model=True
            )

            # Persist training data used so far
            if os.path.exists(f"{filename}_training_data.csv"):
                train_data = pd.read_csv(f"{filename}_training_data.csv")
                df_to_save = pd.concat([train_data, df])
            else:
                df_to_save = df
            df_to_save.to_csv(f"{filename}_training_data.csv", index=False)

            # Clear cached positives once they have been used to train
            if os.path.exists("positive_data.csv"):
                os.remove("positive_data.csv")

            if filter_label:
                # Mark that we now have a trained classifier for inference
                trainer.set_clf(True)
        else:
            # Revert to previous best model (no improvement)
            trainer.update_model(model_name, baseline, save_model=False)

            # Accumulate positives for future training rounds
            if os.path.exists("positive_data.csv"):
                positive = pd.read_csv("positive_data.csv")
                df_pos = df[df["label"] == 1]
                df_pos = pd.concat([df_pos, positive]).drop_duplicates()
            else:
                df_pos = df[df["label"] == 1]
            df_pos.to_csv("positive_data.csv", index=False)

        # 6) Save per-bandit evaluation history to JSON
        if os.path.exists(f"{filename}_model_results.json"):
            with open(f"{filename}_model_results.json", "r") as file:
                existing_results = json.load(file)
        else:
            existing_results = {}

        if existing_results.get(str(chosen_bandit)):
            existing_results[str(chosen_bandit)].append(results)
        else:
            existing_results[str(chosen_bandit)] = [results]

        with open(f"{filename}_model_results.json", "w") as file:
            json.dump(existing_results, file, indent=4)

        # 7) Update Thompson sampler using batch-level reward (label yield)
        if sampling == "thompson":
            reward_info = {
                "n_pos": batch_pos,
                "n_neg": batch_neg,
                "metric_before": float(baseline),
                "metric_after": float(results[f"eval_{metric}"]),
                "reward_diff": float(reward_difference),
            }
            sampler.update(chosen_bandit, reward_info)

    print("Bendt with highest expected improvement:", np.argmax(sampler.wins / (sampler.wins + sampler.losses)))
    print(sampler.wins)
    print(sampler.losses)
    # Save the DataFrame with cluster labels
    # umap_df.to_csv("./data/gpt_training_with_clusters.csv", index=False)




if __name__ == "__main__":
    main()
