# Final Report: video demo script (about 7 minutes)

**[SHOW]** is what's on screen. **[SAY]** is what you read out. Say it in your own words if that's easier. Every number here matches the Final Report.

The midterm feedback asked for less time on the data and more on the algorithms, training code and evaluation, so sections 3 to 5 get most of the time. The live demo comes near the end, as the payoff.

---

## Before you hit record

1. Open VS Code on the repo. Open a terminal in the repo folder and run:
   ```
   .venv\Scripts\activate
   $env:PYTHONIOENCODING = "utf-8"
   ```
   The second line stops "±" from printing as "�".
2. Open these files in tabs, in this order:
   1. `src/label_consistency.py`
   2. `src/snippet_features.py`
   3. `src/snippet_analysis.py`
   4. `src/model_config.py`
   5. `src/week10_analysis.py`
   6. `src/signal_importance.py`
   7. `src/thresholds.py`
3. Open `reports/final/` in File Explorer, so the figures are one double-click away. The ones you'll use:
   - `fig_snippet_ablation.png`
   - `fig_signal_importance.png`
   - `main/fig_operating_curve.png`
4. Open `Final_Report.pdf` at Table 3 (page 4).
5. Start the dashboard in a **second** terminal with `python src/dashboard.py`, then open http://127.0.0.1:5050 in Chrome.
   - Click **Refresh from Gmail** once *before* recording. If Gmail asks you to sign in, do it now, not on camera.
   - Leave the tab open.
6. In `chrome://extensions`, click the reload icon on Inbox Disinterest Predictor so version 0.4.0 is loaded. Then open Gmail in another tab.
7. The dashboard and extension show your real senders. That's fine for a demo, but scroll at a normal pace and don't zoom in on individual rows. **Never open** `data/sender_labels.csv` or the label sheets on camera.

**Don't run on camera:**
- `week10_analysis.py` or `snippet_analysis.py`: several minutes each.
- `backfill_snippets.py`: about 20 minutes, and it needs your Gmail login.

Show their code and their saved results instead.

---

## 1. Intro (about 30 seconds)

**[SHOW]** The title page of `Final_Report.pdf`.

**[SAY]**
> "This is my final demo. My project asks whether a model trained on my own Gmail inbox can spot senders I've lost interest in better than the rule most cleanup tools use: you never open their email, so they get flagged. At the midterm, neither of my models beat that rule. By the end, the model beats it significantly on my own labels, and the biggest reason turned out to be the content of the emails, not my clicking behavior. I'll show how I got there: the labels, the models and text features, the evaluation, and then the working tool."

---

## 2. Labels: the part that changed the answer (about 1 minute)

**[SHOW]** `Final_Report.pdf`, Table 2 (Section 3).

**[SAY]**
> "Everything is judged per sender. A sender is 'interested' if I'd want to keep getting its email and would notice if it stopped. I label from the address and two subject lines, never from open rate, so the rule isn't graded against its own input. In September I labeled 92 senders. Only 18 were interested, and that's too few to measure anything. In November an AI assistant labeled 182 more, which I disclosed. This month I relabeled as many of those as I could myself."

**[SHOW]** `src/label_consistency.py`. Scroll to `apply_user_labels`.

**[SAY]**
> "I relabeled blind: a shuffled sheet with no labels on it. This function writes my label in as the ground truth, keeps the AI's old label in a separate column so I can measure agreement, and backs up the file first. I now have 198 labels of my own, 72 of them interested."

**[SHOW]** Back to the report, Section 3, "How reliable are the labels?"

**[SAY]**
> "Two agreement numbers. The AI and I agreed 80% of the time, a kappa of 0.56, which is moderate. The surprising one is that I only agree with my own September labels at a kappa of 0.22. My interest drifts. LinkedIn job emails I used to want, I don't anymore. That puts a ceiling on how good any model can look, and I report it as a limitation."

---

## 3. Text features and the model (about 1 minute 45 seconds)

**[SHOW]** `src/snippet_features.py`. Scroll to `sender_embeddings`.

**[SAY]**
> "The new feature this cycle is body text. Gmail gives every email a snippet, the first 200 or so characters of the body. I never saw bodies while labeling, so unlike subject lines, this isn't circular. Each snippet goes through MiniLM, a small pretrained sentence-embedding model, and comes out as 384 numbers. It's trained so that similar meanings get similar vectors. 'Your verification code' and 'one-time passcode' land close together even though they share no words. Then I average a sender's snippets into one vector. It all runs locally, so no email text leaves my computer."

**[SHOW]** `src/snippet_analysis.py`. Scroll to `make_model`.

**[SAY]**
> "Here's the model pipeline. 384 numbers is far too many for about 270 senders, so PCA squeezes the text down to the 10 directions where senders differ most. Importantly, PCA is fit inside each training fold, so the test senders never leak into it. The numeric features get standardized, and it all goes into logistic regression."

**[SHOW]** `src/model_config.py`. Highlight `make_live_model`.

**[SAY]**
> "Logistic regression models the log-odds of 'uninterested' as a weighted sum of the features. class_weight='balanced' weights mistakes on the smaller interested class more heavily, so the model can't just flag everyone. I also tested random forests, but logistic regression was as good or better, it's fast to refit on every refresh, and you can read its weights."

---

## 4. Evaluation: does it beat the rule? (about 1 minute 30 seconds)

**[SHOW]** `src/week10_analysis.py`. Scroll to `paired_bootstrap_diff`, then `classwise_mcnemar`.

**[SAY]**
> "Every prediction is out-of-fold: five-fold cross-validation, repeated ten times, so a sender is always scored by a model that never saw its label. For significance, this resamples the same senders 2,000 times and computes the difference between the model and the rule each time, which gives a confidence interval for the gain. I also run McNemar's test within each class, because the model trades one kind of mistake for another, and plain McNemar on total errors would hide that."

**[SHOW]** `Final_Report.pdf`, Table 3 and Table 4.

**[SAY]**
> "Here's the answer to research question one, scored only on the 198 senders I labeled myself. The rule gets 0.70 balanced accuracy. The live model gets 0.78. The gain is plus 0.09, with a confidence interval from 0.03 to 0.15, so it doesn't include zero. The model correctly leaves alone 19 interested senders the rule wrongly flags, and gets none wrong the rule gets right. Table 4 is the honest history. At the midterm the models were worse than the rule. In Report 4 the interval still crossed zero. Only with more of my own labels did it become significant."

**[SHOW]** Double-click `fig_snippet_ablation.png`.

**[SAY]**
> "And this is the text result. Snippets alone beat both my behavioral features and the Gmail metadata, and adding them to everything else is the best overall. The new-sender test was the strongest case: on senders that first emailed me after October 15, text plus metadata got 0.87 against 0.63 for the rule, because a new sender has no open history but its first email already says what it is."

---

## 5. Which signals matter? (about 45 seconds)

**[SHOW]** `src/signal_importance.py`, the shuffle loop in `run`. Then double-click `fig_signal_importance.png`.

**[SAY]**
> "For research question two, I shuffle one group of features at a time on held-out senders and measure how much the model gets worse. Shuffling the snippet text drops the AUC by 0.16, in every single fold. Behavioral is 0.06 and metadata is 0.02. On the right I retrain without each group: only removing the text really hurts, because the other groups overlap with each other. So what matters most is what the email is about. That's the opposite of what I expected, since I started this project with behavioral features only."

---

## 6. The working tool (about 1 minute 15 seconds)

**[SHOW]** The dashboard live view in Chrome.

**[SAY]**
> "This is the dashboard. It covers the same 70 days of mail the model was trained on, and only downloads new messages, so a refresh takes about ten seconds. Senders are ranked by how likely I am to be uninterested, with a link to their mail in Gmail and their real unsubscribe page. Nothing is unsubscribed automatically."

**[SHOW]** Change the **Flagging threshold** dropdown from "Protect 90% of interested" to "Default". Point at the line under it, then switch back.

**[SAY]**
> "This is the threshold control. At the default 0.5, it keeps 74% of my interested senders safe and flags 82% of the uninterested ones. 'Protect 90%' raises the bar to 0.74: it protects 90% of interested senders and still flags 57% of the rest. For an unsubscribe tool, flagging something I care about is the worse mistake, so that's the default. The presets are recomputed from my labels every time, so they stay right as I label more."

**[SHOW]** Click **Model evaluation** at the top. Pause on the two cards.

**[SAY]**
> "The evaluation page shows the same held-out comparison with the rule, live."

**[SHOW]** Switch to Gmail and open the extension popup. Change the threshold dropdown once.

**[SAY]**
> "And the Chrome extension has the same list and the same control. The badge count follows whatever threshold I pick."

---

## 7. Wrap-up (about 30 seconds)

**[SHOW]** `Final_Report.pdf`, Section 8.

**[SAY]**
> "To sum up: yes, a personalized model beats the 'never opened' rule on my own labels, mostly by not flagging senders I care about. The most useful signal is the content of the email. The biggest lesson was about measurement, not modeling. The result only showed up once I had enough labels of my own, and I turned out to be less consistent than I thought. Snippets aren't in the live tool yet, because their gain over the current model is borderline. With more labels, that's the next thing I'd switch on. Thanks for watching."

---

## After recording

1. Upload the video to your Google Drive folder and copy the share link.
2. Rebuild the report with the link (PowerShell, from the repo root):
   ```
   $env:FINAL_VIDEO_URL = "https://drive.google.com/..."
   python scripts/build_final_report.py
   ```
