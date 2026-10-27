from routellm.controller import Controller

controller = Controller(
    routers=["random"],
    strong_model="gpt-4o",       # placeholder name; random router never calls it
    weak_model="gpt-4o-mini",    # placeholder name
)

prompts = [
    "What is 12 times 8?",
    "Which gas do plants absorb during photosynthesis?",
    "A train travels 60 km in 1.5 hours. What is its average speed?",
    "Name the capital of Japan.",
    "If a bakery packs 12 trays of 8 muffins, how many muffins are there?",
]

for prompt in prompts:
    model = controller.route(prompt=prompt, router="random", threshold=0.5)
    print(f"{model:<15} | {prompt}")