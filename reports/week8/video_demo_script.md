# Progress Report 3: video demo script (about 5–6 minutes)

**[SHOW]** is what's on screen. **[SAY]** is what you read out. Put the wording into your own words if that's easier; the numbers all match the report.

The midterm feedback asked for less time on the data and more on the algorithms, training code and evaluation, so most of the time goes to sections 3–5.

---

## Before you hit record

1. Open VS Code on the repo. Open a terminal in the repo folder and activate the venv:
   `.venv\Scripts\activate`
2. Fix the "±" symbol in terminal output (otherwise it prints as "�"):
   `$env:PYTHONIOENCODING = "utf-8"`
3. Open these in tabs, in this order:
   - `src/pull_messages.py`
   - `src/aggregate_features.py`
   - `src/build_labeling_sheet.py`
   - `src/feature_analysis.py`
4. Open `reports/week8/` in File Explorer, so the three figures are one double-click away.
5. Open `data/sender_labels.csv` in Excel, **zoomed out**. The rows are your real senders and subject lines, so don't linger on them on camera.
6. Optional: run the section 5 command once beforehand, so you know it takes about 75 seconds.

**Don't run** `pull_messages.py` (about 10 minutes, and it uses your Gmail login) **or** `aggregate_features.py` on camera. Just show their code.

---

## 1. Intro (about 30 seconds)

**[SHOW]** The title page of Progress Report 3, or the repo in VS Code.

**[SAY]**
> "This is my Progress Report 3 demo for Weeks 8 and 9. My project asks whether a model trained on my own Gmail activity can spot senders I've lost interest in better than the usual 'never opened' rule. At the midterm, it couldn't. Neither model beat the rule, mostly because almost all of my email is unread, so open rate doesn't tell you much. So this cycle I worked on two things: better features and more labels."

---

## 2. A bigger pull (about 30 seconds)

**[SHOW]** `src/pull_messages.py`. Scroll to the bottom and highlight the `--query` argument.

**[SAY]**
> "First, I made the dataset bigger. Before, I pulled my 300 most recent emails. Now the pull script takes a Gmail search query, so I pulled everything since September 1st. That's 4,342 messages from 274 senders. I went by date instead of just pulling the latest 1,500, because the latest 1,500 only go back to mid-October, and I'd have lost a lot of the senders I'd already labeled in September."

**[SHOW]** Type, but don't run, this in the terminal:
`python src/pull_messages.py --count 5000 --query "after:2026/09/01"`

**[SAY]**
> "This is the command. I won't run it here because it takes about ten minutes."

---

## 3. The new features (about 1 minute)

**[SHOW]** `src/aggregate_features.py`. Highlight `add_message_flags`.

**[SAY]**
> "These are the new features. Gmail already tags every email: which tab it goes to, like Promotions or Updates, whether it's marked Important, and whether it has an unsubscribe header. For each email I turn those into zeros and ones, then average them per sender. So a sender ends up with things like 'eighty percent of their mail goes to Promotions.'"

**[SHOW]** Scroll to `sender_type_features`.

**[SAY]**
> "I also added sender-type features: whether it's a no-reply address, whether it's a personal email domain like Gmail, and how many other senders in my inbox share the same domain. That's nine new features in total. The nice thing is that they're there from a sender's very first email, unlike open rate, which needs history."

---

## 4. Labels (about 45 seconds)

**[SHOW]** `src/build_labeling_sheet.py`, the docstring at the top.

**[SAY]**
> "The labeling sheet used to wipe my labels every time I re-ran it. Now it backs up the file, keeps every existing label, and only adds new senders."

**[SHOW]** Switch to Excel, zoomed out. Point at the `label_round` and `label_source` columns, not at individual rows.

**[SAY]**
> "Each row also records who labeled it. I labeled the first 92 senders myself. For the 182 new ones, I had an AI assistant label them using my written rule: a sender is 'interested' if I'd want to keep getting its email and would notice if it stopped. It only saw the sender and two sample subjects, the same thing I saw. Then I accepted its labels. That's a real risk, because its idea of 'promotion versus important mail' could line up with Gmail's categories, so I report results both ways."

---

## 5. Training and evaluation code (about 1.5 minutes)

**[SHOW]** `src/feature_analysis.py`. Highlight `FEATURE_SETS`.

**[SAY]**
> "This is the experiment. I compare three feature sets: the midterm's behavioral features, the new metadata features, and both combined. Each one goes into Logistic Regression and Random Forest."

**[SHOW]** Scroll to `compare_feature_sets`. Highlight the loop over `cv.split`, and the `permutation_importance` call on `X_te`.

**[SAY]**
> "Every model is trained only on the training folds and scored on the held-out fold. That's five-fold stratified cross-validation, repeated ten times. The rule and an always-'uninterested' baseline are scored on the exact same folds. Feature importance is also measured on the held-out fold: I shuffle one feature and see how much balanced accuracy drops."

**[SAY]**
> "Following the midterm feedback, the main metric is balanced accuracy, not accuracy. About 80% of my senders are uninterested, so always guessing 'uninterested' already looks good on accuracy. Balanced accuracy weights both classes equally, so that baseline scores 0.5."

**[SHOW]** Run this in the terminal:
`python src/feature_analysis.py --source user`

**[SAY]** (while it runs, about 75 seconds; cut the wait when editing)
> "This runs the comparison on only the 92 senders I labeled myself."

**[SHOW]** When the table prints, point at the Rule row and the Logistic Regression rows.

**[SAY]**
> "On my own labels, the rule gets about 0.66 balanced accuracy, and the best model ties it. So on my labels alone, there's no improvement yet."

---

## 6. Results (about 1 minute)

**[SHOW]** Open `reports/week8/fig_feature_set_ablation.png`.

**[SAY]**
> "Across all 274 senders, it's a different story. Logistic Regression on the new metadata features gets 0.76 balanced accuracy versus 0.68 for the rule. And it leaves 74% of the senders I care about alone, compared with 44% for the rule. The cost is that it flags fewer of the senders I don't care about, 77% versus 91%. For a tool where the worst mistake is hiding mail I want, I think that's the right trade."

**[SHOW]** Open `reports/week8/fig_permutation_importance_combined.png`.

**[SAY]**
> "And on held-out data, the Promotions share and the unsubscribe-header share matter about as much as open rate, which meets my midterm success check."

**[SHOW]** Open `reports/week8/fig_new_feature_distributions.png`.

**[SAY]**
> "But the honest part: the big gain shows up mostly on the AI-labeled senders, not on mine. So I can't tell yet how much is real signal and how much is the AI's labels matching Gmail's own categories."

---

## 7. Challenges and next steps (about 30 seconds)

**[SHOW]** The Next Steps section of the report, or just stay in VS Code.

**[SAY]**
> "The main challenges were getting enough labels, and the fact that almost all my mail is unread. That's 97.8 percent, so even emails I care about, like bank alerts, never get opened. Next, I'll blind re-label a sample of the AI's senders to measure how often we agree. I'll also try subject-line text features, run a proper significance test, and test on senders the model has never seen. Thanks for watching."

---

## After recording

Upload the video to the Report 3 Google Drive folder linked at the end of the report. Open the link in a private window once to make sure it's viewable without signing in.
