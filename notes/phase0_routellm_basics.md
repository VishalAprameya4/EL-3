# 1st_run
gpt-4o-mini     | What is 12 times 8?
gpt-4o-mini     | Which gas do plants absorb during photosynthesis?
gpt-4o-mini     | A train travels 60 km in 1.5 hours. What is its average speed?
gpt-4o          | Name the capital of Japan.
gpt-4o-mini     | If a bakery packs 12 trays of 8 muffins, how many muffins are there?

# 2nd_run
gpt-4o          | What is 12 times 8?
gpt-4o          | Which gas do plants absorb during photosynthesis?
gpt-4o-mini     | A train travels 60 km in 1.5 hours. What is its average speed?
gpt-4o-mini     | Name the capital of Japan.
gpt-4o-mini     | If a bakery packs 12 trays of 8 muffins, how many muffins are there?


# Phase 0: RouteLLM Basics
## 1. First Run Output

gpt-4o-mini     | What is 12 times 8?
gpt-4o-mini     | Which gas do plants absorb during photosynthesis?
gpt-4o-mini     | A train travels 60 km in 1.5 hours. What is its average speed?
gpt-4o          | Name the capital of Japan.
gpt-4o-mini     | If a bakery packs 12 trays of 8 muffins, how many muffins are there?

## 2. Second Run Output

gpt-4o          | What is 12 times 8?
gpt-4o          | Which gas do plants absorb during photosynthesis?
gpt-4o-mini     | A train travels 60 km in 1.5 hours. What is its average speed?
gpt-4o-mini     | Name the capital of Japan.
gpt-4o-mini     | If a bakery packs 12 trays of 8 muffins, how many muffins are there?

## 3. How Does the Random Router Choose a Model?

I inspected the `RandomRouter` source code.

**Source code finding:** The router's `calculate_strong_win_rate()` method returns `random.uniform(0, 1)`, generating a random floating-point score between 0 and 1. The routing logic compares this score with a threshold to choose between the strong and weak models. The score does not depend on the prompt's content.

## 4. What Does the BERT Router's Score Mean?

I inspected the `BERTRouter` source code.

**Source code finding:** The router tokenizes the prompt and passes it to a trained sequence-classification model with three output labels. It applies softmax to the model's logits, sums the probabilities of labels 1 and 2, and subtracts that sum from 1. Therefore, the returned score equals the probability assigned to label 0. The meaning of this score depends on the classifier's training and label definitions.

## 5. What Happens When the Threshold Increases?

I inspected the `route()` method.

**Source code finding:** The router selects the strong model when `calculate_strong_win_rate(prompt) >= threshold`; otherwise, it selects the weak model. Increasing the threshold makes the strong model get selected less often, assuming the scores remain unchanged.

## 6. Experiment Observations

The same five prompts were tested twice. The selected models differed for the first two prompts, while the other three prompts received the same model in both runs. This is consistent with the random router producing a different score on each call, although two runs alone do not establish a statistical pattern.

**Source code finding:** Increasing the threshold makes the strong model get called more often.

# BERT router
The BERT router tokenizes the input prompt and passes it to a sequence-classification model with three output labels. It applies softmax to convert the logits into probabilities. The code adds the probabilities of labels 1 and 2, then subtracts their sum from 1. Therefore, the returned score equals the probability of label 0. The threshold comparison determines how this score affects model selection.

# threshold
The `route()` method compares the score returned by `calculate_strong_win_rate(prompt)` with the threshold using `>=`. If the score is greater than or equal to the threshold, the router selects the strong model; otherwise, it selects the weak model.

Therefore, increasing the threshold makes the strong model get selected less often, while decreasing it makes the strong model get selected more often, assuming the scores remain unchanged.
