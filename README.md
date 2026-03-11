This evaluator compares two models for 10 documents. 

For each document there needs to be a baseline summary(chat gpt, human written, ect).

The evaluator compares:

- Model A summary vs baseline
- Model B summary vs baseline

Then it produces a score per document,  a winner per document and an overall winner by average score.

Metrics used include:

1) ROUGE-L 
    -   Measures text overlap between a model summary and baseline.

2) BERTScore (F1)
    -   Meausres semantic similarity, not exact wording. Uses transformer embedddings.

FILES NEEDED:

Need to fill in JSON or CSV with summaries, See example json already.

It then returns outputs of results in /output.