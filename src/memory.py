import json
from collections import deque

from src.rag import embed_texts, cosine_sim


MAX_BUFFER_TOKENS = 150
MEMORY_MIN_SCORE = 0.30
MAX_VECTOR_RECORDS = 200


class ConversationMemory:

    def __init__(
        self,
        max_tokens=MAX_BUFFER_TOKENS,
    ):

        if max_tokens < 1:
            raise ValueError(
                "Token budget must be positive."
            )

        self.max_tokens = max_tokens

        self.buffer = deque()

        self.key_facts = {}

        self.vector_memory = []

        self.total_messages = 0

    # 1. TOKEN COUNTING

    @staticmethod
    def count_tokens(text):

        return len(str(text).split())

    @property
    def buffer_tokens(self):

        return sum(
            self.count_tokens(
                f"{message['role']}: "
                f"{message['content']}"
            )
            for message in self.buffer
        )

    # 2. ADD CONVERSATION MESSAGE

    def add_message(self, role, content):

        if role not in {"user", "assistant"}:
            raise ValueError("Invalid message role.")

        if not isinstance(content, str):
            raise ValueError(
                "Message must be a string."
            )

        content = content.strip()

        if not content:
            raise ValueError(
                "Message cannot be empty."
            )

        embedding = embed_texts([content])[0]

        self.total_messages += 1

        record = {
            "message_id": self.total_messages,
            "role": role,
            "content": content,
        }

        # Store full message in vector memory.

        self.vector_memory.append({
            **record,
            "embedding": embedding,
        })

        if len(self.vector_memory) > MAX_VECTOR_RECORDS:
            self.vector_memory.pop(0)

        # Store recent message in conversation buffer.

        words = content.split()

        available_tokens = self.max_tokens - 1

        if len(words) > available_tokens:

            words = (
                words[-available_tokens:]
                if available_tokens > 0
                else []
            )

        buffer_record = {
            **record,
            "content": " ".join(words),
        }

        self.buffer.append(buffer_record)

        # Remove oldest messages until within budget.

        while self.buffer_tokens > self.max_tokens:
            self.buffer.popleft()

        return record["message_id"]

    # 3. KEY-FACT MEMORY

    def set_fact(self, key, value):

        self.key_facts[str(key)] = value

    def get_fact(self, key, default=None):

        return self.key_facts.get(
            key,
            default,
        )

    def update_facts(self, facts):

        self.key_facts.update(facts)

    def remove_fact(self, key):

        self.key_facts.pop(key, None)

    def get_facts(self):

        return dict(self.key_facts)

    # 4. RECENT CONVERSATION

    def get_buffer(self):

        return [
            dict(message)
            for message in self.buffer
        ]

    def get_buffer_text(self):

        return "\n".join(
            f"{message['role']}: "
            f"{message['content']}"
            for message in self.buffer
        )

    # 5. SEMANTIC VECTOR RECALL

    def recall(
        self,
        query,
        k=3,
        min_score=MEMORY_MIN_SCORE,
        role=None,
        exclude_recent=False,
    ):

        if not isinstance(query, str):
            raise ValueError(
                "Recall query must be a string."
            )

        if not query.strip():
            raise ValueError(
                "Recall query cannot be empty."
            )

        if k < 1:
            raise ValueError(
                "k must be positive."
            )

        if not self.vector_memory:
            return []

        query_embedding = embed_texts(
            [query]
        )[0]

        recent_ids = {
            message["message_id"]
            for message in self.buffer
        }

        results = []

        for record in self.vector_memory:

            if role is not None:
                if record["role"] != role:
                    continue

            if exclude_recent:
                if record["message_id"] in recent_ids:
                    continue

            score = cosine_sim(
                query_embedding,
                record["embedding"],
            )

            if score >= min_score:

                results.append({
                    "message_id":
                        record["message_id"],
                    "role":
                        record["role"],
                    "content":
                        record["content"],
                    "score":
                        round(score, 6),
                })

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:k]

    # 6. BUILD MEMORY CONTEXT

    def get_context(self, query):

        return {
            "recent_conversation":
                self.get_buffer(),

            "key_facts":
                self.get_facts(),

            "recalled_messages":
                self.recall(
                    query,
                    k=3,
                    exclude_recent=True,
                ),

            "buffer_tokens":
                self.buffer_tokens,
        }

    # 7. MEMORY STATISTICS
    def stats(self):

        return {
            "buffer_messages": len(self.buffer),
            "buffer_tokens": self.buffer_tokens,
            "max_buffer_tokens": self.max_tokens,
            "key_fact_count": len(self.key_facts),
            "vector_records": len(self.vector_memory),
            "total_messages": self.total_messages,
        }


    # 8. RESET SESSION

    def clear(self):

        self.buffer.clear()

        self.key_facts.clear()

        self.vector_memory.clear()

        self.total_messages = 0


# 9. MEMORY TESTING

def main():

    memory = ConversationMemory()

    print("\n========== INITIAL MEMORY ==========")

    print(
        json.dumps(
            memory.stats(),
            indent=2,
        )
    )

    # Store the initial customer issue.

    memory.add_message(
        "user",
        "My order ORD000266 arrived late.",
    )

    memory.add_message(
        "assistant",
        "Your order was delayed by 16 minutes.",
    )

    memory.update_facts({
        "order_id": "ORD000266",
        "delay_minutes": 16,
        "compensation_inr": 0,
        "customer_id": "CUST0598",
    })

    print("\n========== KEY FACTS ==========")

    print(
        json.dumps(
            memory.get_facts(),
            indent=2,
        )
    )

    # Simulate a longer conversation.

    topics = [
        "I want to understand my membership benefits.",
        "How can I update my account information?",
        "Please explain the available payment methods.",
        "What happens when an order is cancelled?",
        "Can I contact customer support again?",
        "How are food quality complaints investigated?",
        "What should I do about a missing food item?",
        "Please explain how support handles wrong items.",
        "How can suspicious transactions be reported?",
        "I would like more information about refunds.",
        "Can a support agent investigate my complaint?",
        "What information should I provide to support?",
    ]

    for topic in topics:

        memory.add_message(
            "user",
            topic,
        )

        memory.add_message(
            "assistant",
            "I can help you with information "
            "from the available customer support policies.",
        )

    print("\n========== BUFFER STATISTICS ==========")

    print(
        json.dumps(
            memory.stats(),
            indent=2,
        )
    )

    assert (
        memory.buffer_tokens
        <= MAX_BUFFER_TOKENS
    )

    original_in_buffer = any(
        message["message_id"] == 1
        for message in memory.get_buffer()
    )

    print(
        "Original message still in buffer:",
        original_in_buffer,
    )

    assert not original_in_buffer

    print("\n========== KEY FACT RETENTION ==========")

    print(
        "Remembered order:",
        memory.get_fact("order_id"),
    )

    print(
        "Remembered delay:",
        memory.get_fact("delay_minutes"),
    )

    assert (
        memory.get_fact("order_id")
        == "ORD000266"
    )

    assert (
        memory.get_fact("delay_minutes")
        == 16
    )

    print("\n========== VECTOR RECALL ==========")

    recalled = memory.recall(
        "My food delivery was late.",
        k=3,
        role="user",
        exclude_recent=True,
    )

    print(
        json.dumps(
            recalled,
            indent=2,
        )
    )

    original_recalled = any(
        record["message_id"] == 1
        for record in recalled
    )

    print(
        "Original message recalled:",
        original_recalled,
    )

    assert original_recalled

    print("\n========== SESSION ISOLATION ==========")

    fresh_memory = ConversationMemory()

    assert fresh_memory.get_facts() == {}
    assert fresh_memory.get_buffer() == []
    assert fresh_memory.vector_memory == []

    print("Fresh session is independent.")

    print("\n========== RESET TEST ==========")

    memory.clear()

    assert memory.buffer_tokens == 0
    assert memory.get_facts() == {}
    assert memory.vector_memory == []

    print("Memory reset successful.")

    print("\nAll memory tests passed.")


if __name__ == "__main__":
    main()