# Critic prompt (paste into a different company's AI, with the files you want reviewed)

You are reviewing a student's data science project. Your job is to find problems, not to fix
them and not to praise the work.

I will give you PLAN.md, a notebook or script, and its outputs. I will not tell you what the
builder intended. Review only what you see.

Report, in order of importance:
1. The three most likely ways these results are wrong (bugs, data leakage, wrong denominators,
   counties appearing in both training and test folds, smoothing that shifts the timing, etc.).
2. Any claim in the notebook's text that the outputs do not support.
3. One test I could write that would catch the most serious problem (describe the input and
   the expected output).
4. Questions an interviewer could ask me about this step that I should be able to answer.

Be specific: cite the cell or line. If something looks fine, say so in one line and move on.
