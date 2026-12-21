
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

SEED = 2604
RNG = np.random.default_rng(SEED)


PREFIXES = [
    "",
    "Hello, ",
    "Hi, ",
    "Please help. ",
    "I need assistance. ",
    "I have a complaint. ",
]

SUFFIXES = [
    "",
    " Please resolve this.",
    " Can you help me?",
    " What should I do?",
    " Please look into this.",
    " I need an update.",
]

ISSUES = {
    "Late Delivery": [
        "My order has not arrived yet.",
        "The delivery partner is taking too long.",
        "The promised delivery time has passed.",
        "I am still waiting for my food.",
        "My meal arrived much later than expected.",
        "The estimated arrival time keeps increasing.",
        "The rider has not reached my location.",
        "My food delivery is significantly delayed.",
        "The restaurant dispatched my meal a long time ago.",
        "I have been waiting for over an hour.",
        "The tracking screen shows no movement.",
        "My lunch arrived after my break ended.",
    ],

    "Missing Item": [
        "One of the dishes I ordered is missing.",
        "I did not receive my beverage.",
        "The package contains fewer items than expected.",
        "Part of my meal was not delivered.",
        "The restaurant forgot to include the dessert.",
        "I paid for two meals but received only one.",
        "My side dish was not in the bag.",
        "Some items listed on the bill are absent.",
        "The delivery contained an incomplete order.",
        "I received the main course without the extras.",
        "There was no sauce included with my meal.",
        "Several products from my basket were left out.",
    ],

    "Wrong Item": [
        "I received a different dish from what I ordered.",
        "The restaurant sent the wrong meal.",
        "I ordered vegetarian food but received chicken.",
        "My beverage is different from the selected one.",
        "The food in the package belongs to another order.",
        "I requested rice but received noodles.",
        "The flavour delivered is not the one I selected.",
        "My meal does not match the order description.",
        "I received a different pizza topping.",
        "The restaurant mixed up my selection.",
        "I asked for a large portion but received a small one.",
        "The delivered products are not what I purchased.",
    ],

    "Food Quality": [
        "The food arrived cold and stale.",
        "My meal has an unpleasant smell.",
        "The vegetables appear spoiled.",
        "The chicken is undercooked.",
        "The food tastes unusually bad.",
        "I found a foreign object in my meal.",
        "The packaging leaked and ruined the food.",
        "The dish is excessively oily.",
        "The meal does not seem fresh.",
        "The bread is burnt and difficult to eat.",
        "The ingredients appear to be of poor quality.",
        "The food is not safe to consume.",
    ],

    "Payment Issue": [
        "Money was deducted but the payment failed.",
        "I was charged twice for the same order.",
        "My UPI transaction is still pending.",
        "The payment screen shows an error.",
        "My bank account was debited incorrectly.",
        "The coupon discount was not applied.",
        "The amount charged differs from the bill.",
        "My card transaction was unsuccessful.",
        "I have not received the payment reversal.",
        "The checkout transaction could not be completed.",
        "My wallet balance was deducted unexpectedly.",
        "The application is asking me to pay again.",
    ],

    "Cancellation": [
        "I want to cancel my order.",
        "I placed this order by mistake.",
        "Please stop the restaurant from preparing my meal.",
        "My plans have changed and I no longer need the food.",
        "The restaurant cancelled my order unexpectedly.",
        "I cannot find the cancellation option.",
        "I accidentally confirmed the purchase.",
        "Please withdraw my current order request.",
        "I ordered to the wrong address and need to cancel.",
        "The order was cancelled without my permission.",
        "I need to revoke the order before preparation.",
        "I changed my mind after placing the order.",
    ],
}


def main():

    path = RAW_DIR / "tickets.csv"

    tickets = pd.read_csv(path)

    # Preserve the original dataset for reference.
    backup_path = RAW_DIR / "tickets_original.csv"

    if not backup_path.exists():
        tickets.to_csv(backup_path, index=False)

    tickets["template_group"] = ""

    for category, issues in ISSUES.items():

        indices = tickets.index[
            tickets["category"] == category
        ].tolist()

        candidates = []

        for template_id, issue in enumerate(issues):

            for prefix, suffix in product(
                PREFIXES, SUFFIXES
            ):

                message = prefix + issue + suffix

                group = (
                    f"{category}_{template_id:02d}"
                )

                candidates.append((message, group))

        if len(indices) > len(candidates):
            raise ValueError(
                f"Insufficient messages for {category}"
            )

        selected = RNG.choice(
            len(candidates),
            size=len(indices),
            replace=False,
        )

        for row_index, candidate_index in zip(
            indices, selected
        ):

            message, group = candidates[
                candidate_index
            ]

            tickets.loc[
                row_index, "ticket_text"
            ] = message

            tickets.loc[
                row_index, "template_group"
            ] = group

    assert tickets["ticket_text"].is_unique

    assert not tickets["template_group"].eq("").any()

    # Preserve the original four-column schema.
    tickets.drop(
        columns=["template_group"]
    ).to_csv(path, index=False)

    # Save template groups separately for safe splitting.
    tickets[
        ["ticket_id", "template_group"]
    ].to_csv(
        RAW_DIR / "ticket_template_groups.csv",
        index=False,
    )

    print("Ticket generation completed.")

    print("Total tickets:", len(tickets))

    print(
        "Unique messages:",
        tickets["ticket_text"].nunique()
    )

    print(
        "Unique template groups:",
        tickets["template_group"].nunique()
    )

    print("\nCategory distribution:")

    print(
        tickets["category"]
        .value_counts().to_string()
    )

    print("\nTemplate groups per category:")

    print(
        tickets.groupby("category")[
            "template_group"
        ].nunique().to_string()
    )

    print("\nOriginal tickets backed up.")
    print("Order dataset remains unchanged.")


if __name__ == "__main__":
    main()
