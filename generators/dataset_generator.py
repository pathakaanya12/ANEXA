def generate_dataset(
    topic,
    dataset_count,
    dataset_type="Complete Dataset"
):

    outputs = []

    for i in range(dataset_count):

        if dataset_type == "Summary":

            data = (
                f"{topic} is an important concept used across education, research, "
                f"and practical applications.\n\n"
                f"Learners studying {topic} benefit from structured explanations, "
                f"worked examples, and practice questions that reinforce core ideas. "
                f"This summary highlights the purpose of {topic}, where it appears, "
                f"and why it matters for building reliable foundational knowledge."
            )

        elif dataset_type == "Q&A":

            data = f"""Q1: What is {topic}?
A1: {topic} is a foundational concept used in education, research, and industry.

Q2: Where is {topic} commonly applied?
A2: It is applied in classrooms, research projects, and practical problem-solving workflows.

Q3: Why should learners study {topic}?
A3: Studying {topic} builds transferable understanding and supports deeper follow-up topics.

Q4: What is one challenge related to {topic}?
A4: A common challenge is connecting abstract definitions of {topic} to real examples.

Q5: How can someone practice {topic}?
A5: Practice with short summaries, Q&A drills, and multiple-choice checks on {topic}.
"""

        elif dataset_type == "MCQ":

            data = f"""Q1. Which statement best describes {topic}?
A: It is only used in mathematics
B: It is a concept with educational and practical uses
C: It has no real-world applications
D: It is obsolete
Correct Answer: B

Q2. Where can {topic} be useful?
A: Education
B: Research
C: Industry practice
D: All of these
Correct Answer: D

Q3. What helps someone learn {topic} effectively?
A: Memorizing random facts only
B: Ignoring examples
C: Structured summaries and practice questions
D: Avoiding review
Correct Answer: C

Q4. What is an advantage of studying {topic}?
A: Stronger conceptual understanding
B: Faster confusion
C: Fewer examples
D: No transferable skills
Correct Answer: A

Q5. Which activity reinforces knowledge of {topic}?
A: Skipping practice
B: Answering Q&A and MCQ sets
C: Reading unrelated material only
D: Avoiding explanations
Correct Answer: B
"""

        else:

            summary = generate_dataset(topic, 1, "Summary")[0]
            qa = generate_dataset(topic, 1, "Q&A")[0]
            mcq = generate_dataset(topic, 1, "MCQ")[0]
            data = (
                f"--- SUMMARY ---\n\n{summary}\n\n"
                f"--- Q&A ---\n\n{qa}\n\n"
                f"--- MCQ ---\n\n{mcq}"
            )

        outputs.append(data)

    return outputs
