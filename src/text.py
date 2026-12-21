
import json
import re
import random
from pathlib import Path
from functools import lru_cache
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
    ENGLISH_STOP_WORDS,
)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

SEED = 42
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

DEVICE = torch.device("cpu")

STEMMER = PorterStemmer()

# Preserve negation words because they carry
# important meaning in customer complaints.
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {
    "no", "not", "never", "nothing",
    "without", "cannot", "nor",
}


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


# ==========================================
# 1. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    # Expand common negative contractions.
    text = text.replace("can't", "cannot")
    text = text.replace("won't", "will not")
    text = text.replace("n't", " not")

    # Remove URLs.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
    )

    # Remove special characters.
    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text,
    )

    # Normalise whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_text(text):

    cleaned = clean_text(text)

    tokens = cleaned.split()

    tokens = [
        token for token in tokens
        if token not in STOP_WORDS
    ]

    stemmed = [
        STEMMER.stem(token)
        for token in tokens
    ]

    return " ".join(stemmed)


# ==========================================
# 2. DATA LOADING AND SAFE SPLITTING
# ==========================================

def load_tickets():

    tickets = pd.read_csv(
        RAW_DIR / "tickets.csv"
    )

    groups = pd.read_csv(
        RAW_DIR / "ticket_template_groups.csv"
    )

    tickets = tickets.merge(
        groups,
        on="ticket_id",
        how="left",
        validate="one_to_one",
    )

    if tickets["template_group"].isna().any():

        raise ValueError(
            "Missing ticket template groups."
        )

    return tickets


def split_tickets(tickets):

    rng = np.random.default_rng(SEED)

    train_groups = []
    validation_groups = []
    test_groups = []

    for category in sorted(
        tickets["category"].unique()
    ):

        groups = sorted(
            tickets.loc[
                tickets["category"] == category,
                "template_group",
            ].unique()
        )

        if len(groups) != 12:

            raise ValueError(
                f"Expected 12 templates for {category}"
            )

        rng.shuffle(groups)

        train_groups.extend(groups[:8])

        validation_groups.extend(groups[8:10])

        test_groups.extend(groups[10:])

    train = tickets[
        tickets["template_group"].isin(train_groups)
    ].copy()

    validation = tickets[
        tickets["template_group"].isin(
            validation_groups
        )
    ].copy()

    test = tickets[
        tickets["template_group"].isin(test_groups)
    ].copy()

    # Confirm there is no template overlap.
    a = set(train_groups)
    b = set(validation_groups)
    c = set(test_groups)

    assert not a.intersection(b)
    assert not a.intersection(c)
    assert not b.intersection(c)

    assert len(train) + len(validation) + len(test) == len(tickets)

    print("\n========== DATA SPLIT ==========")

    print("Training tickets:", len(train))
    print("Validation tickets:", len(validation))
    print("Testing tickets:", len(test))

    print("Template overlap: 0")

    return train, validation, test


# ==========================================
# 3. BAG-OF-WORDS AND MANUAL TF-IDF
# ==========================================

def demonstrate_vectorisation():

    documents = [
        "food delivery late",
        "food delivery delayed",
        "food quality bad",
    ]

    count_vectorizer = CountVectorizer()

    bow = count_vectorizer.fit_transform(
        documents
    )

    bow_df = pd.DataFrame(
        bow.toarray(),
        columns=count_vectorizer.get_feature_names_out(),
    )

    tfidf = TfidfVectorizer()

    matrix = tfidf.fit_transform(documents)

    tfidf_df = pd.DataFrame(
        matrix.toarray(),
        columns=tfidf.get_feature_names_out(),
    )

    # Manual calculation for the word "delivery"
    # in the first document.
    term = "delivery"

    tokens = documents[0].split()

    term_count = Counter(tokens)[term]

    tf = term_count / len(tokens)

    document_frequency = sum(
        term in doc.split()
        for doc in documents
    )

    total_documents = len(documents)

    idf = np.log(
        (1 + total_documents)
        / (1 + document_frequency)
    ) + 1

    manual_tfidf = tf * idf

    # Match sklearn's raw-count TF and L2
    # normalisation for the same document.
    weights = []

    for word in sorted(set(tokens)):

        df = sum(
            word in doc.split()
            for doc in documents
        )

        word_idf = np.log(
            (1 + total_documents) / (1 + df)
        ) + 1

        weights.append(
            Counter(tokens)[word] * word_idf
        )

    normalised_weight = (
        term_count * idf
        / np.linalg.norm(weights)
    )

    sklearn_weight = float(
        tfidf_df.loc[0, term]
    )

    print("\n========== BAG-OF-WORDS ==========")
    print(bow_df.to_string(index=False))

    print("\n========== TF-IDF ==========")
    print(tfidf_df.round(4).to_string(index=False))

    print("\nManual TF-IDF:", round(manual_tfidf, 4))

    print(
        "Normalised manual TF-IDF:",
        round(normalised_weight, 4),
    )

    print(
        "Sklearn TF-IDF:",
        round(sklearn_weight, 4),
    )

    assert np.isclose(
        normalised_weight,
        sklearn_weight,
    )

    return [
        "## Bag-of-Words demonstration",
        "",
        "```text",
        bow_df.to_string(index=False),
        "```",
        "",
        "## TF-IDF demonstration",
        "",
        "```text",
        tfidf_df.round(4).to_string(index=False),
        "```",
        "",
        "Term: delivery",
        f"Term frequency: {tf:.4f}",
        f"Document frequency: {document_frequency}",
        f"Smoothed IDF: {idf:.4f}",
        f"Manual TF-IDF: {manual_tfidf:.4f}",
        f"L2-normalised TF-IDF: {normalised_weight:.4f}",
        f"Sklearn TF-IDF: {sklearn_weight:.4f}",
        "",
    ]


# ==========================================
# 4. EVALUATION
# ==========================================

def evaluate_classifier(
    name,
    actual,
    predicted,
    labels,
):

    accuracy = accuracy_score(
        actual, predicted
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        actual,
        predicted,
        labels=labels,
        zero_division=0,
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=labels,
    )

    print(f"\n========== {name} ==========")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nClassification report:")
    print(report)

    print("Confusion matrix:")
    print(matrix)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


# ==========================================
# 5. TF-IDF + LOGISTIC REGRESSION
# ==========================================

def train_tfidf(train, validation):

    best_model = None
    best_score = -1
    best_c = None

    for c in [0.1, 1.0, 10.0]:

        pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_text,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=c,
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ])

        pipeline.fit(
            train["ticket_text"],
            train["category"],
        )

        predictions = pipeline.predict(
            validation["ticket_text"]
        )

        score = f1_score(
            validation["category"],
            predictions,
            average="macro",
            zero_division=0,
        )

        print(
            f"TF-IDF C={c}: "
            f"validation macro-F1={score:.4f}"
        )

        if score > best_score:

            best_score = score
            best_model = pipeline
            best_c = c

    print("Selected Logistic Regression C:", best_c)

    # Refit using training and validation data.
    combined = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    best_model.fit(
        combined["ticket_text"],
        combined["category"],
    )

    # Save under a stable module path so that
    # joblib can reload the preprocessing function.
    joblib.dump(
        best_model,
        MODELS_DIR / "ticket_tfidf_v1.pkl",
    )

    return best_model, best_score, best_c


# ==========================================
# 6. PYTORCH MLP ARCHITECTURE
# ==========================================

class TicketMLP(nn.Module):

    def __init__(
        self,
        input_dim=384,
        num_classes=6,
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes),
        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# 7. MINILM SENTENCE EMBEDDINGS
# ==========================================

@lru_cache(maxsize=1)
def load_encoder():

    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )


def create_embeddings(texts):

    encoder = load_encoder()

    # Preserve sentence meaning for MiniLM.
    # Do not stem or remove stop words.
    texts = [
        str(text).strip()
        for text in texts
    ]

    embeddings = encoder.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return torch.tensor(
        embeddings,
        dtype=torch.float32,
    )


# ==========================================
# 8. MLP TRAINING
# ==========================================

def train_mlp(train, validation, test):

    label_encoder = LabelEncoder()

    label_encoder.fit(
        train["category"]
    )

    print("\nGenerating training embeddings...")

    X_train = create_embeddings(
        train["ticket_text"].tolist()
    )

    print("\nGenerating validation embeddings...")

    X_val = create_embeddings(
        validation["ticket_text"].tolist()
    )

    print("\nGenerating test embeddings...")

    X_test = create_embeddings(
        test["ticket_text"].tolist()
    )

    y_train = torch.tensor(
        label_encoder.transform(
            train["category"]
        ),
        dtype=torch.long,
    )

    y_val = torch.tensor(
        label_encoder.transform(
            validation["category"]
        ),
        dtype=torch.long,
    )

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    model = TicketMLP(
        input_dim=X_train.shape[1],
        num_classes=len(label_encoder.classes_),
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001,
    )

    best_score = -1
    best_state = None
    best_epoch = 0

    history = []

    print("\n========== MLP TRAINING ==========")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for inputs, targets in loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            logits = model(inputs)

            loss = criterion(logits, targets)

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * len(targets)
            )

        train_loss = (
            running_loss / len(X_train)
        )

        model.eval()

        with torch.no_grad():

            val_logits = model(X_val)

            val_loss = criterion(
                val_logits,
                y_val,
            ).item()

            val_predictions = (
                val_logits.argmax(dim=1)
                .cpu().numpy()
            )

        val_f1 = f1_score(
            y_val.numpy(),
            val_predictions,
            average="macro",
            zero_division=0,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_macro_f1": val_f1,
        })

        if val_f1 > best_score:

            best_score = val_f1
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

    model.load_state_dict(best_state)

    model.eval()

    with torch.no_grad():

        probabilities = torch.softmax(
            model(X_test),
            dim=1,
        )

        predictions = probabilities.argmax(
            dim=1
        ).numpy()

    decoded_predictions = (
        label_encoder.inverse_transform(
            predictions
        )
    )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": int(X_train.shape[1]),
            "num_classes": len(label_encoder.classes_),
            "classes": label_encoder.classes_.tolist(),
            "embedding_model": EMBEDDING_MODEL,
            "best_epoch": best_epoch,
            "epochs_trained": EPOCHS,
        },
        MODELS_DIR / "ticket_mlp_v1.pt",
    )

    pd.DataFrame(history).to_csv(
        DOCS_DIR / "mlp_training_history.csv",
        index=False,
    )

    print("\nBest MLP epoch:", best_epoch)

    print(
        "Best validation macro-F1:",
        round(best_score, 4),
    )

    return (
        decoded_predictions,
        best_score,
        best_epoch,
    )


# ==========================================
# 9. ERROR ANALYSIS
# ==========================================

def analyse_errors(
    test,
    predictions,
    model_name,
):

    errors = test[
        ["ticket_text", "category", "template_group"]
    ].copy()

    errors["predicted"] = predictions

    errors = errors[
        errors["category"] != errors["predicted"]
    ]

    distinct_errors = errors.drop_duplicates(
        subset=["template_group"]
    )

    print(f"\n{model_name} total errors:", len(errors))

    print(
        "Distinct misclassified templates:",
        len(distinct_errors),
    )

    return distinct_errors.head(5)


# ==========================================
# 10. REUSABLE CLASSIFICATION FUNCTION
# ==========================================

@lru_cache(maxsize=1)
def load_ticket_classifier():

    metadata = json.loads(
        (MODELS_DIR / "ticket_metadata.json")
        .read_text(encoding="utf-8")
    )

    if metadata["champion"] == "TF-IDF":

        model = joblib.load(
            MODELS_DIR / "ticket_tfidf_v1.pkl"
        )

    else:

        checkpoint = torch.load(
            MODELS_DIR / "ticket_mlp_v1.pt",
            map_location="cpu",
            weights_only=True,
        )

        model = TicketMLP(
            input_dim=checkpoint["input_dim"],
            num_classes=checkpoint["num_classes"],
        )

        model.load_state_dict(
            checkpoint["state_dict"]
        )

        model.eval()

    return model, metadata


def classify_ticket(text):

    if not isinstance(text, str):

        raise ValueError(
            "Ticket text must be a string."
        )

    if not clean_text(text):

        raise ValueError(
            "Ticket text cannot be empty."
        )

    model, metadata = load_ticket_classifier()

    if metadata["champion"] == "TF-IDF":

        probabilities = model.predict_proba(
            [text]
        )[0]

        classes = model.classes_

    else:

        embeddings = create_embeddings([text])

        with torch.no_grad():

            probabilities = torch.softmax(
                model(embeddings),
                dim=1,
            )[0].numpy()

        classes = metadata["classes"]

    index = int(np.argmax(probabilities))

    category = str(classes[index])

    confidence = float(probabilities[index])

    return {
        "category": category,
        "route": category.lower().replace(" ", "_"),
        "confidence": round(confidence, 6),
        "model": metadata["champion"],
        "model_version": "v1",
    }


# ==========================================
# 11. MAIN TRAINING PIPELINE
# ==========================================

def main():

    set_seed()

    MODELS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    DOCS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    tickets = load_tickets()

    print("Total tickets:", len(tickets))

    print(
        "Unique templates:",
        tickets["template_group"].nunique(),
    )

    train, validation, test = split_tickets(
        tickets
    )

    demonstration = demonstrate_vectorisation()

    labels = sorted(
        tickets["category"].unique()
    )

    print("\n========== TF-IDF TRAINING ==========")

    tfidf_model, tfidf_val, best_c = train_tfidf(
        train,
        validation,
    )

    tfidf_predictions = tfidf_model.predict(
        test["ticket_text"]
    )

    tfidf_results = evaluate_classifier(
        "TF-IDF + Logistic Regression",
        test["category"],
        tfidf_predictions,
        labels,
    )

    mlp_predictions, mlp_val, best_epoch = (
        train_mlp(train, validation, test)
    )

    mlp_results = evaluate_classifier(
        "MiniLM + PyTorch MLP",
        test["category"],
        mlp_predictions,
        labels,
    )

    # Select champion using validation results,
    # not test-set performance.
    champion = (
        "TF-IDF"
        if tfidf_val >= mlp_val
        else "MLP"
    )

    comparison = pd.DataFrame([
        {
            "model": "TF-IDF",
            "validation_macro_f1": tfidf_val,
            "test_accuracy": tfidf_results["accuracy"],
            "test_macro_f1": tfidf_results["macro_f1"],
        },
        {
            "model": "MLP",
            "validation_macro_f1": mlp_val,
            "test_accuracy": mlp_results["accuracy"],
            "test_macro_f1": mlp_results["macro_f1"],
        },
    ])

    print("\n========== MODEL COMPARISON ==========")

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nSelected champion:", champion)

    tfidf_errors = analyse_errors(
        test,
        tfidf_predictions,
        "TF-IDF",
    )

    mlp_errors = analyse_errors(
        test,
        mlp_predictions,
        "MLP",
    )

    metadata = {
        "champion": champion,
        "classes": labels,
        "random_state": SEED,
        "embedding_model": EMBEDDING_MODEL,
        "tfidf_best_c": best_c,
        "mlp_epochs": EPOCHS,
        "mlp_best_epoch": best_epoch,
        "tfidf_results": tfidf_results,
        "mlp_results": mlp_results,
        "validation_scores": {
            "TF-IDF": float(tfidf_val),
            "MLP": float(mlp_val),
        },
    }

    (MODELS_DIR / "ticket_metadata.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    report = [
        "# Ticket Text Classification",
        "",
        "## Dataset and splitting",
        "",
        f"Total tickets: {len(tickets)}",
        "Underlying templates: 72",
        f"Training tickets: {len(train)}",
        f"Validation tickets: {len(validation)}",
        f"Testing tickets: {len(test)}",
        "Template overlap: 0",
        "",
        "## Preprocessing",
        "",
        "- Regex cleaning and tokenisation.",
        "- Stop-word removal with negation preserved.",
        "- Porter stemming for traditional NLP.",
        "- Original sentence text for MiniLM.",
        "",
        *demonstration,
        "## Model comparison",
        "",
        "```text",
        comparison.round(4).to_string(index=False),
        "```",
        "",
        f"Selected champion: {champion}",
        f"Logistic Regression C: {best_c}",
        f"MLP epochs trained: {EPOCHS}",
        f"MLP best checkpoint: epoch {best_epoch}",
        "",
        "## TF-IDF classification report",
        "",
        "```text",
        tfidf_results["classification_report"],
        "```",
        "",
        "## TF-IDF confusion matrix",
        "",
        f"Label order: {labels}",
        "```text",
        str(tfidf_results["confusion_matrix"]),
        "```",
        "",
        "## MLP classification report",
        "",
        "```text",
        mlp_results["classification_report"],
        "```",
        "",
        "## MLP confusion matrix",
        "",
        f"Label order: {labels}",
        "```text",
        str(mlp_results["confusion_matrix"]),
        "```",
        "",
        "## TF-IDF error examples",
        "",
        "```text",
        tfidf_errors.to_string(index=False),
        "```",
        "",
        "## MLP error examples",
        "",
        "```text",
        mlp_errors.to_string(index=False),
        "```",
        "",
        "## Target assessment",
        "",
        "TF-IDF macro-F1 target: 0.85",
        f"Observed: {tfidf_results['macro_f1']:.4f}",
        "Target achieved: "
        + (
            "Yes"
            if tfidf_results["macro_f1"] >= 0.85
            else "No"
        ),
        "",
        "## Limitations",
        "",
        "- Tickets are synthetic and template-based.",
        "- Only 72 underlying templates exist.",
        "- Held-out templates reduce direct leakage.",
        "- Real-world generalisation is unverified.",
        "- Confidence scores are not calibrated.",
        "- Champion selected on validation macro-F1.",
        "- TF-IDF is refitted on train and validation;",
        "  MLP retains its best validation checkpoint.",
        "- Fewer than five distinct errors may exist.",
    ]

    (DOCS_DIR / "text_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n========== CLASSIFICATION SMOKE TEST ==========")

    examples = [
        "My food is late and has not arrived.",
        "One item is missing from my order.",
        "My account was charged twice.",
    ]

    for example in examples:

        print("\nTicket:", example)

        print(
            json.dumps(
                classify_ticket(example),
                indent=4,
            )
        )

    print("\n========== SAVED ARTIFACTS ==========")

    print("models/ticket_tfidf_v1.pkl")
    print("models/ticket_mlp_v1.pt")
    print("models/ticket_metadata.json")
    print("docs/text_report.md")
    print("docs/mlp_training_history.csv")

    print("\nText classification completed successfully.")


if __name__ == "__main__":

    # Import using the stable module name so that
    # saved sklearn pipelines remain reloadable.
    from src.text import main as run_training

    run_training()
EMBEDDING_MODEL = str(MODELS_DIR / "minilm")
@lru_cache(maxsize=1)
def load_encoder():
    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
        local_files_only=True,
    )