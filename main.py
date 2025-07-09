import txtai
import pandas as pd
import numpy as np

np.random.seed(1)

df = pd.read_csv('data/train.csv')

titles = df.dropna().sample(1000)["Review_Title"].values

embeddings = txtai.Embeddings({
    "path": "sentence-transformers/all-MiniLM-L6-v2",
})

embeddings.index(titles)

embeddings.save("embeddings.tar.gz")


results = embeddings.search("good", 6)

print(results)

actual_titles = [titles[i[0]] for i in results]

print(actual_titles)
