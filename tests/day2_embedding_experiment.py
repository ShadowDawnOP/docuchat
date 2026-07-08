from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The cat sat on the mat.",
    "A feline rested on the rug.",
    "Stock prices fell sharply today.",
    "The quarterly earnings report showed a decline.",
]

embeddings = model.encode(sentences)

print("Vector shape for one sentence:", embeddings[0].shape)
print("First 5 numbers of that vector:", embeddings[0][:5])
print()

print("Cosine similarity matrix:")
print(f"{'':45}", end="")
for i in range(len(sentences)):
    print(f"[{i}]".ljust(8), end="")
print()

for i, row_sentence in enumerate(sentences):
    label = f"[{i}] {row_sentence[:38]:<38}"
    print(label, end="")
    for j in range(len(sentences)):
        score = cos_sim(embeddings[i], embeddings[j]).item()
        print(f"{score:.3f}".ljust(8), end="")
    print()