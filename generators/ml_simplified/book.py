import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, PageBreak
from lib import *

B = "/private/tmp/claude-501/s/437119253141/scratchpad/build/"
R = json.load(open(B + "results.json"))
A = R["algos"]
f1 = lambda v: f"{v:.1f}"

# small sigmoid figure for logistic regression
zz = np.linspace(-6, 6, 200)
fig, ax = plt.subplots(figsize=(3.4, 1.9))
ax.plot(zz, 1 / (1 + np.exp(-zz)), color="#0EA5E9", lw=2.2); ax.axhline(.5, color="#94A3B8", ls="--", lw=1)
ax.set_xlabel("score z = w·x + b", fontsize=7); ax.set_ylabel("probability", fontsize=7); ax.tick_params(labelsize=6)
ax.set_title("Sigmoid: any score → 0 to 1", fontsize=8, color="#0B1F3A", fontweight="bold")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
plt.tight_layout(); plt.savefig(B + "fig_sig.png", dpi=200); plt.close()

CH = ["What is Machine Learning?", "How a Machine Learns: The Training Loop", "Weights and Bias", "Loss and Gradient Descent",
      "Underfitting and Overfitting", "Testing Fairly and Measuring Success", "Linear and Logistic Regression",
      "KNN and Naive Bayes", "Decision Trees", "Support Vector Machines", "Ensembles I: Bagging and Random Forest",
      "Ensembles II: Boosting and Stacking", "Regularization: Ridge, Lasso, Elastic Net", "The Overfitting Toolkit",
      "Unsupervised Learning", "Data Preparation and Features", "The House-Price Showdown", "Wrap-up: Cheat Sheet, Glossary and Quiz"]
PAGES = {i + 3: f"Chapter {i+1}: {t}" for i, t in enumerate(CH)}; PAGES[2] = "Welcome"


def cover(c, d):
    c.saveState()
    steps = 60
    for i in range(steps):
        t = i / steps
        c.setFillColorRGB(.03 + .05 * t, .09 + .10 * (1 - t) * .6, .20 + .15 * (1 - t))
        c.rect(0, H * i / steps, W, H / steps + 1, stroke=0, fill=1)
    # top ribbon
    c.setFillColor(NAVY); c.setStrokeColor(ORANGE); c.setLineWidth(2)
    c.roundRect(W / 2 - 200, H - 52, 400, 26, 13, fill=1, stroke=1)
    c.setFillColor(colors.white); c.setFont("DV-B", 10)
    c.drawCentredString(W / 2, H - 43, "DATA  →  MODEL  →  LOSS  →  PREDICTIONS")
    from reportlab.pdfbase.pdfmetrics import stringWidth as sw
    w1, w2 = sw("ML", "DV-B", 58), sw(" Simplified", "DV-B", 58); x0_ = (W - w1 - w2) / 2
    c.setFont("DV-B", 58); c.setFillColor(ORANGE); c.drawString(x0_, H - 135, "ML")
    c.setFillColor(colors.white); c.drawString(x0_ + w1, H - 135, " Simplified")
    c.setFont("DV", 12); c.setFillColor(colors.HexColor("#E2E8F0"))
    c.drawCentredString(W / 2, H - 165, "How machines learn from data: weights, overfitting, trees,")
    c.drawCentredString(W / 2, H - 181, "ensembles and regularization, all with one house-price example.")
    c.setFont("DV-B", 11); c.setFillColor(ORANGE)
    c.drawCentredString(W / 2, H - 208, "A picture-packed guide with tested demos and a glossary")
    # chips
    chips = ["Weights & Bias", "Overfit / Underfit", "Linear & Logistic", "KNN", "Naive Bayes", "Decision Trees", "SVM", "Random Forest",
             "Boosting", "Regularization", "K-Means & PCA", "Cross-validation"]
    cw_, chh = 118, 26; x0 = (W - (4 * cw_ + 3 * 12)) / 2
    for i, t in enumerate(chips):
        x = x0 + (i % 4) * (cw_ + 12); y = H - 262 - (i // 4) * (chh + 10)
        c.setFillColor(colors.HexColor("#0F2A4D")); c.setStrokeColor(BLUE); c.setLineWidth(1.2)
        c.roundRect(x, y, cw_, chh, 8, fill=1, stroke=1)
        c.setFillColor(colors.white); c.setFont("DV-B", 8.3); c.drawCentredString(x + cw_ / 2, y + 9, t)
    # chart card: scatter + fitted line + house
    cx, cy, cwid, chei = 70, 190, 330, 235
    c.setFillColor(colors.HexColor("#0F2A4D")); c.setStrokeColor(BLUE); c.setLineWidth(1.5); c.roundRect(cx, cy, cwid, chei, 12, fill=1, stroke=1)
    c.setFillColor(colors.white); c.setFont("DV-B", 9); c.drawString(cx + 14, cy + chei - 20, "House price vs size  (each dot = one sale)")
    rng = np.random.default_rng(3)
    for _ in range(95):
        x = rng.uniform(0, 1); y = .12 + .66 * x + rng.normal(0, .08)
        c.setFillColor(BLUE if rng.random() > .3 else GREEN)
        c.circle(cx + 28 + x * (cwid - 56), cy + 30 + max(0, min(1, y)) * (chei - 76), 2.6, stroke=0, fill=1)
    c.setStrokeColor(ORANGE); c.setLineWidth(3); c.line(cx + 28, cy + 30 + .12 * (chei - 76), cx + cwid - 28, cy + 30 + .78 * (chei - 76))
    c.setFillColor(ORANGE); c.setFont("DV-B", 8.5); c.drawString(cx + 36, cy + 14, "price = weight × size + bias")
    # house icon
    hx, hy = 435, 255
    c.setFillColor(colors.HexColor("#F8FAFC")); c.rect(hx, hy, 96, 70, stroke=0, fill=1)
    c.setFillColor(RED); p = c.beginPath(); p.moveTo(hx - 10, hy + 70); p.lineTo(hx + 48, hy + 122); p.lineTo(hx + 106, hy + 70); p.close(); c.drawPath(p, fill=1, stroke=0)
    c.setFillColor(ORANGE); c.rect(hx + 38, hy, 20, 38, stroke=0, fill=1)
    c.setFillColor(BLUE); c.rect(hx + 10, hy + 28, 20, 20, stroke=0, fill=1); c.rect(hx + 66, hy + 28, 20, 20, stroke=0, fill=1)
    c.setFillColor(GREEN); c.roundRect(hx - 10, hy - 36, 116, 26, 8, fill=1, stroke=0)
    c.setFillColor(colors.white); c.setFont("DV-B", 12); c.drawCentredString(hx + 48, hy - 28, "$ 231k ?")
    c.setFillColor(colors.HexColor("#E2E8F0")); c.setFont("DV", 8); c.drawCentredString(hx + 48, hy - 52, "What will it sell for?")
    # underfit / good / overfit mini strip
    sx = 70; sy = 105
    labs = [("Underfit", ORANGE), ("Just right", GREEN), ("Overfit", RED)]
    for i, (lab, col) in enumerate(labs):
        x = sx + i * 160
        c.setFillColor(colors.HexColor("#0F2A4D")); c.setStrokeColor(col); c.setLineWidth(1.4); c.roundRect(x, sy, 148, 62, 8, fill=1, stroke=1)
        c.setFillColor(colors.white); c.setFont("DV-B", 8); c.drawString(x + 9, sy + 49, lab)
        xs = np.linspace(0, 1, 40)
        pts = [(.1, .3), (.25, .45), (.4, .4), (.55, .62), (.7, .6), (.85, .8)]
        for px, py in pts: c.setFillColor(BLUE); c.circle(x + 12 + px * 124, sy + 10 + py * 30, 2, stroke=0, fill=1)
        c.setStrokeColor(col); c.setLineWidth(1.8); p = c.beginPath()
        for k, t in enumerate(xs):
            if i == 0: yy = .25 + .5 * t
            elif i == 1: yy = .3 + .55 * t - .1 * t * t
            else: yy = .4 + .35 * t + .16 * np.sin(t * 22)
            X, Y = x + 12 + t * 124, sy + 10 + yy * 30
            p.moveTo(X, Y) if k == 0 else p.lineTo(X, Y)
        c.drawPath(p, fill=0, stroke=1)
    c.setFillColor(NAVY); c.setStrokeColor(ORANGE); c.setLineWidth(1.5); c.roundRect(W / 2 - 170, 38, 340, 32, 10, fill=1, stroke=1)
    c.setFillColor(colors.white); c.setFont("DV-B", 11); c.drawCentredString(W / 2, 49, "Srinivasa Pusuluri  ·  December 2026 edition")
    c.setFont("DV", 7); c.setFillColor(colors.HexColor("#CBD5E1"))
    c.drawCentredString(W / 2, 22, "Educational guide. All numbers come from a synthetic house dataset, so treat them as illustrations. No neural networks here: see the separate deep-learning guide.")
    c.restoreState()


def later(c, d):
    c.saveState(); pg = c.getPageNumber()
    c.setFont("DV", 7.6); c.setFillColor(GREY)
    c.drawString(LM, H - 0.5 * inch, PAGES.get(pg, "")); c.drawRightString(W - RM, H - 0.5 * inch, "ML Simplified")
    c.setStrokeColor(LINE); c.setLineWidth(.6); c.line(LM, H - 0.58 * inch, W - RM, H - 0.58 * inch)
    c.drawCentredString(W / 2, 0.45 * inch, f"- {pg} -"); c.restoreState()


S = []
S.append(PageBreak())  # cover is drawn by onFirstPage

# ---------------- Welcome ----------------
S += [Mark("welcome"), P('<font size="23" color="#0B1F3A"><b>Welcome! Start Here</b></font>', ParagraphStyle("w", parent=body, leading=28, spaceAfter=6)),
      P("<b>Machine learning (ML)</b> is how computers learn patterns from examples instead of following hand-written rules. This guide explains, in plain language and with pictures, "
        "<b>how ML works, what weights and bias are, why models overfit or underfit, how every major classic algorithm thinks, how ensembles and regularization fix their weaknesses</b>. "
        "One running example, <b>predicting house prices</b>, ties everything together, and every number was produced by Python code that was run and tested."),
      P("Part 1 (chapters 1-4) covers how learning works, Part 2 (5-6) fitting and testing, Part 3 (7-10) the core algorithms, Part 4 (11-14) ensembles and regularization, "
        "Part 5 (15-16) unsupervised learning and data prep, and Part 6 (17-18) the showdown and wrap-up. Neural networks and deep learning are left for their own guide."), H2("Contents")]
rows = [[f"<b>{i+1}</b>", t, str(i + 3)] for i, t in enumerate(CH)]
ct = Table([[Paragraph(a, cell), Paragraph(b, cell), Paragraph(c_, ParagraphStyle("r", parent=cell, alignment=2))] for a, b, c_ in rows], colWidths=[28, CW - 60, 32])
ct.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), .4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4)]))
S += [ct, SP(8), P('<font color="#F59E0B" size="10"><b>Look for these boxes as you read:</b></font>', body), SP(2),
      pair("analogy", "An everyday comparison that makes a hard idea easy.", "remember", "The one thing to keep in your head."), SP(5),
      pair("think", "A question to pause on.", "watch", "A common mistake to avoid."), SP(5),
      pair("fun", "A small surprise.", "turn", "A short challenge to try yourself."), PageBreak()]

# ---------------- 1 What is ML ----------------
S += chapter(1, CH[0], "the one idea behind every ML system, and the house-price problem we use all through this guide.")
S += [P("Imagine a real-estate website that wants to show a <b>predicted price</b> for every home. Writing rules by hand (\"add $100 per square foot, subtract $1,000 per year of age...\") is hopeless: "
        "the rules interact and change. <b>Machine learning</b> flips the job: show the computer thousands of past sales and let it <b>discover the rules itself</b>."), SP(2),
      flow([("Past sales", "size, age, location + the price paid"), ("Learning algorithm", "finds the pattern"), ("Model", "a small file of numbers"), ("New house", "size, age, location..."), ("Predicted price", "e.g. $231k")]), SP(8),
      H2("The vocabulary, with house prices"),
      tbl([["Word", "Meaning", "House-price example"],
           ["Example (row)", "One thing the model learns from", "One past house sale"],
           ["Feature (input)", "A fact we know before the sale", "Size in sqft, bedrooms, age, distance to downtown, school rating"],
           ["Label (target)", "The answer we want to predict", "The sale price in $1,000s"],
           ["Model", "The recipe that maps features to a prediction", "price = w₁×sqft + w₂×age + ... + b"],
           ["Parameters", "Numbers the model <b>learns</b> (weights and bias)", "w₁ = how many dollars each sqft is worth"],
           ["Hyperparameters", "Settings <b>you</b> choose before learning", "Tree depth, number of neighbours k, penalty strength"],
           ["Training / inference", "Learning from old data / predicting new data", "Fit on 600 past sales, then price a house nobody has sold yet"]], [.2, .38, .42]), SP(7),
      H2("The three families of ML"),
      tbl([["Family", "Has labels?", "Goal", "House example", "Algorithms in this guide"],
           ["Supervised: regression", "Yes (a number)", "Predict a number", "What is this house worth?", "Linear, KNN, trees, SVR, forests, boosting"],
           ["Supervised: classification", "Yes (a category)", "Predict a class", f"Will it sell above the median (${R['median_price']:.0f}k)?", "Logistic, Naive Bayes, KNN, trees, SVM"],
           ["Unsupervised", "No", "Find structure", "Which houses form natural groups?", "K-Means, DBSCAN, PCA"],
           ["Reinforcement", "Rewards", "Learn by trial", "(not covered here)", "Left for a later guide"]], [.2, .14, .16, .27, .23]), SP(7),
      callout("fun", f"<b>Our dataset.</b> {R['n']} synthetic house sales (${R['price_min']:.0f}k to ${R['price_max']:.0f}k, average ${R['price_mean']:.0f}k). Features: size, bedrooms, bathrooms, age, miles to downtown, school rating, plus "
              f"<b>three junk columns of random noise</b> that should be ignored. We train on {R['ntrain']} houses and keep {R['ntest']} hidden for a fair final test. A guess of \"always the average price\" is wrong by about <b>${R['baseline_rmse']:.0f}k</b>; a good model must beat that."), SP(6),
      pair("analogy", "A student who studies hundreds of solved exam questions, then answers a <i>new</i> question. The student is the model, the solved questions are the training data.",
           "remember", "Good ML does not just memorise answers. It learns a pattern that works on houses it has <b>never seen</b>. That single goal explains everything in this guide."),
      PageBreak()]

# ---------------- 2 Training loop ----------------
S += chapter(2, CH[1], "the five-step loop that trains almost every ML model, and the difference between training and predicting.")
S += [P("Whatever the algorithm, learning follows the same loop. The model starts with a bad guess, measures how wrong it is, nudges its numbers to be a little less wrong, and repeats."), SP(2),
      flow([("1 Guess", "predict prices with current numbers"), ("2 Compare", "to the real sale prices"), ("3 Loss", "turn errors into one score"), ("4 Adjust", "change weights to lower loss"), ("5 Repeat", "until it stops improving")],
           cols=[BLUE, ORANGE, RED, GREEN, PURPLE]), SP(8),
      H2("The whole thing in five lines of Python"),
      code("from sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LinearRegression\n\n"
           "X_train, X_test, y_train, y_test = train_test_split(X[:, [0]], y, test_size=0.25, random_state=0)  # size only\n"
           "model = LinearRegression().fit(X_train, y_train)      # learn weights + bias\n"
           f"print(model.predict([[2000]]))                        # price of a 2,000 sqft house -> {R['line_pred_2000']:.1f}  ($k)"), SP(2),
      P("<i>Tested: with size as the only feature, the model predicts about $%.0fk for a 2,000 sqft house.</i>" % R["line_pred_2000"], small), SP(6),
      H2("Training versus inference"),
      tbl([["", "Training (learning)", "Inference (predicting)"],
           ["Data used", "Past houses <b>with</b> known prices", "A new house, price unknown"],
           ["What changes", "Weights and bias are adjusted", "Nothing changes: numbers are frozen"],
           ["Cost", "Slow (many passes over the data)", "Very fast (one calculation)"],
           ["Happens", "Once in a while, offline", "Every time someone asks"]], [.2, .4, .4]), SP(7),
      H2("Where the learning knobs live"),
      tbl([["Kind of number", "Who sets it", "Examples"],
           ["Parameters", "The algorithm, during training", "Weights, bias, split thresholds in a tree, support vectors"],
           ["Hyperparameters", "You, before training (tuned with validation data)", "Learning rate, k in KNN, max tree depth, number of trees, penalty λ"],
           ["Data split", "You", "75% to train, 25% held out; or 5-fold cross-validation (chapter 6)"]], [.2, .35, .45]), SP(7),
      pair("watch", "Never judge a model on the houses it trained on. A model can memorise those and look perfect. Always test on <b>held-out</b> houses.",
           "think", "If a model has 600 training houses and 600 free numbers, what could it do? (Hint: see chapter 5.)"), SP(6),
      callout("turn", "Open a notebook, make 30 fake houses where price = 100 + 0.1 × sqft + noise, and fit <font face='DVM'>LinearRegression</font>. Print <font face='DVM'>model.coef_</font> and <font face='DVM'>model.intercept_</font>. Are they close to 0.1 and 100?"),
      PageBreak()]

# ---------------- 3 Weights & bias ----------------
co = R["coef"]
S += chapter(3, CH[2], "what weights and bias mean, how to read them, and why they are the heart of a model.")
S += [P("A linear model prices a house by adding up its features, each multiplied by a <b>weight</b>, then adding a starting value called the <b>bias</b> (also called the intercept):"), SP(2),
      callout("remember", "<b>price = w₁ × size + w₂ × bathrooms + w₃ × age + w₄ × distance + ... + b</b><br/>Weight = how much the price moves when that feature goes up by 1. Bias = the starting price before any feature counts."), SP(6),
      H2("Worked example (one feature, tested)"),
      P(f"Trained on size alone, the model learned <b>w = {R['line_w']:.4f}</b> ($k per sqft, i.e. about <b>${R['line_w']*1000:.0f} per extra square foot</b>) and <b>b = {R['line_b']:.1f}</b> ($k). "
        f"For a 2,000 sqft house: <b>{R['line_b']:.1f} + {R['line_w']:.4f} × 2000 = {R['line_pred_2000']:.1f}</b>, i.e. about ${R['line_pred_2000']:.0f}k. Size alone explains only {R['line_r2_te']*100:.0f}% of the price variation on test houses, so we add more features."), SP(2),
      H2("All six real features plus three junk columns"),
      P("Features were standardised first (shifted and scaled so each has average 0 and spread 1), so the weights are comparable. "
        f"The weight is the change in price ($k) when a feature rises by one standard step; for size one step is about {R['x_std']:.0f} sqft. In this form the bias is simply the average training price (${R['ytr_mean']:.0f}k).", body),
      tbl([["Feature", "Learned weight ($k)", "How to read it"],
           ["size (sqft)", f"{co['sqft'][0]:+.1f}", "Biggest driver: +1 step (~1,000 sqft) adds about $83k"],
           ["distance downtown", f"{co['dist_downtown'][0]:+.1f}", "Farther from downtown = cheaper"],
           ["school rating", f"{co['school'][0]:+.1f}", "Better schools = pricier"],
           ["age", f"{co['age'][0]:+.1f}", "Older houses sell for less"],
           ["bathrooms", f"{co['bathrooms'][0]:+.1f}", "Small bonus"],
           ["bedrooms", f"{co['bedrooms'][0]:+.1f}", "About zero: size already captures it (the two move together)"],
           ["junk 1, 2, 3 (random)", f"{co['junk1'][0]:+.1f}, {co['junk2'][0]:+.1f}, {co['junk3'][0]:+.1f}", "Near zero, as hoped. In chapter 13, Lasso sets two of them exactly to zero and shrinks the third"]], [.24, .2, .56]), SP(7),
      pair("watch", "<b>Three different \"biases\".</b> (1) The <b>bias term</b> b here is just a starting number. (2) <b>Bias in bias-variance</b> (chapter 5) means a model too simple to capture the truth. (3) <b>Social bias</b> means unfair data or outcomes. Same word, different ideas.",
           "analogy", "Think of a recipe. The <b>weights</b> are how much of each ingredient to add (a lot of size, a pinch of bathrooms). The <b>bias</b> is the base stock you start with before adding anything."), SP(6),
      pair("fun", "Only <i>parametric</i> models such as linear regression have one clean weight per feature. Trees and forests learn split rules (their parameters are the questions and thresholds); KNN learns nothing at all and simply stores the examples.",
           "think", "A weight of -45 on distance means each extra step of distance cuts $45k. Does that mean moving a house closer <i>causes</i> a higher price? Why be careful?"),
      PageBreak()]

# ---------------- 4 Loss & GD ----------------
S += chapter(4, CH[3], "how a model measures its mistakes and walks downhill to better weights.")
S += [P("The <b>loss</b> is one number saying how wrong the model is. The most common for prices is the <b>mean squared error (MSE)</b>: take each error (prediction minus real price), square it, and average. "
        "Squaring makes big misses count much more than small ones. <b>Gradient descent</b> then adjusts the weights step by step to push the loss down."), SP(2)]
S += img("fig_gd.png", CW, f"Left: the line moves from flat (step 1) to a good fit. Middle: loss fell from {R['gd_loss0']:.2f} to {R['gd_loss10']:.2f} in 10 steps. Right: three learning rates on the same problem (tested).")
S += [H2("Gradient descent in four steps"),
      tbl([["Step", "What happens", "House-price picture"],
           ["1 Start", "Pick starting weights (often zero or random)", "A flat line at the average price"],
           ["2 Slope", "Compute the gradient: which direction raises the loss fastest", "Which way to tilt the line makes errors bigger"],
           ["3 Step", "Move the opposite way by <b>learning rate × gradient</b>", "Tilt the line a bit toward the data"],
           ["4 Repeat", "Stop when the loss stops falling", f"Final: w = {R['gd_w']:.5f}, b = {R['gd_b']:.2f}"]], [.12, .46, .42]), SP(4),
      P(f"<b>Check:</b> our hand-written gradient descent landed on w = {R['gd_w']:.5f}, b = {R['gd_b']:.2f}, matching the direct least-squares answer (w = {R['line_w']:.5f}, b = {R['line_b']:.2f}). Same destination, different road."), SP(2),
      H2("Choosing the learning rate"),
      tbl([["Learning rate", "What happens", "Verdict"], ["0.01 (tiny)", "Loss falls, but painfully slowly: still about 0.56 after 30 steps", "Too slow"],
           ["0.1", "Loss reaches its minimum in about 10 steps", "Just right"], ["1.05 (huge)", "Each step overshoots; loss <b>grows</b> every step", "Diverges"]], [.2, .6, .2]), SP(5),
      H2("Which algorithms learn this way?"),
      tbl([["Learns by gradient descent", "Learns another way"],
           ["Linear and logistic regression (large data), gradient boosting (descent on the errors), Ridge/Lasso solvers, many SVM solvers",
            "Trees (greedy best split), KNN (stores the data), Naive Bayes (counting), K-Means (move centres), random forests (average many trees)"]], [.5, .5], bold_first=False), SP(6),
      pair("analogy", "You are on a foggy mountain and want the valley. You can only feel the slope under your feet, so you step downhill. A tiny step is slow; a giant leap can land you on the next hill.",
           "remember", "Loss = how wrong. Gradient = which way is downhill. Learning rate = how big a step. Training = repeating until the valley."), SP(5),
      callout("think", "MAE (average absolute error) treats a $100k miss as exactly 10 times a $10k miss. MSE treats it as 100 times worse. Which would you pick if one huge miss would be a disaster?"),
      PageBreak()]

# ---------------- 5 Under/Overfit ----------------
d_tr, d_te = R["deg_tr"], R["deg_te"]
S += chapter(5, CH[4], "the most important idea in ML: a model can be too simple or too clever, and how to tell which.")
S += [P("To make the problem visible we use a tiny set: <b>15 houses sold in one neighbourhood</b>, where price rises with size but with diminishing returns. We fit curves of increasing flexibility (polynomial <i>degree</i>) and then score them on 400 unseen sales."), SP(2)]
S += img("fig_fit.png", CW, "Left three: the same 15 houses fitted with a degree 1, 3 and 12 curve. Right: error on the training houses (blue) and on new houses (red) as flexibility grows. Tested.")
S += [tbl([["", "Underfit (degree 1)", "Good fit (degree 3)", "Overfit (degree 12)"],
           ["Training error (RMSE)", f"${d_tr[0]:.0f}k", f"${d_tr[2]:.0f}k", f"${d_tr[11]:.0f}k (smallest!)"],
           ["Error on new houses", f"${d_te[0]:.0f}k", f"${d_te[2]:.0f}k (best)", f"<b>${d_te[11]:.0f}k</b>"],
           ["What went wrong", "Too simple: misses the curve", "Captures the trend, ignores noise", "Memorised noise; wild swings between points"],
           ["Also called", "High bias", "Balanced", "High variance"]], [.22, .24, .27, .27]), SP(6),
      H2("The bias-variance trade-off"),
      P("<b>Bias</b> is error from being too simple (the model cannot bend enough). <b>Variance</b> is error from being too sensitive to the particular houses it saw. "
        "We refit each model on 80 different random sets of 15 houses: the degree-1 and degree-3 predictions moved by only about "
        f"${R['bv']['1']['spread']:.0f}k and ${R['bv']['3']['spread']:.0f}k, while degree 12 swung by about <b>${R['bv']['12']['spread']:,.0f}k</b>. Total error = bias² + variance + unavoidable noise, and the best model balances the first two."), SP(2),
      tbl([["Symptom", "Training error", "Test error", "Diagnosis", "Try"],
           ["Both high", "High", "High", "Underfitting", "More features, a more flexible model, less regularization"],
           ["Big gap", "Low", "Much higher", "Overfitting", "More data, simpler model, regularization, early stopping, ensembles"],
           ["Both low, close", "Low", "Low", "Good fit", "Ship it (after a final check)"]], [.15, .13, .13, .17, .42]), SP(6),
      pair("analogy", "A student who only memorises last year's exam (overfit) fails when questions change. A student who only learned \"houses cost more when bigger\" (underfit) misses the details. The goal is understanding.",
           "watch", "Training error <b>always</b> shrinks as a model gets more flexible. Only error on <b>unseen</b> data tells you the truth, which is why we split the data in the next chapter."), SP(5),
      callout("think", "In the table, degree 12 has the lowest training error but the worst test error. Why would a modeller who only looked at training error choose exactly the wrong model?"),
      PageBreak()]

# ---------------- 6 Testing & metrics ----------------
cf = R["conf"]; g = A["Gradient boosting"]
S += chapter(6, CH[5], "how to split data fairly, cross-validate, and which numbers (MAE, RMSE, R², precision, recall) to trust.")
S += [P("Because a model can memorise, we hold data back. <b>Training set</b>: learn weights. <b>Validation set</b>: compare models and tune hyperparameters. <b>Test set</b>: touched <i>once</i> at the end for an honest score."), SP(2),
      flow([("Training ~60%", "practice questions: learn from these"), ("Validation ~20%", "mock exam: tune and choose"), ("Test ~20%", "final exam: one honest score")], cols=[BLUE, ORANGE, GREEN]), P("<i>Our experiments use a simpler 75/25 train/test split.</i>", small), SP(5),
      H2("Cross-validation: use every house for both jobs"),
      P("<b>K-fold cross-validation</b> cuts the data into k pieces (folds). Train on k-1 folds, test on the held-out fold, rotate k times, and average. It is steadier than a single split, especially with little data. "
        "Random forest, 5 folds over the 600 training houses, scored by R²:"), SP(1),
      tbl([["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "Mean ± spread"], *[[f"{v:.3f}" for v in R["cv"]] + [f"<b>{R['cv_mean']:.3f} ± {R['cv_std']:.3f}</b>"]]], [.15, .15, .15, .15, .15, .25], bold_first=False), SP(6),
      H2("Regression metrics (gradient boosting on the test houses)"),
      tbl([["Metric", "Meaning", "Our value"],
           ["MAE", "Average size of the miss, in dollars. Easy to explain.", f"${g['te_mae']:.1f}k"],
           ["RMSE", "Like MAE but punishes big misses more (square root of MSE)", f"${g['te_rmse']:.1f}k (baseline: ${R['baseline_rmse']:.0f}k)"],
           ["R²", "Share of price variation explained: 1 = perfect, 0 = no better than the average", f"{g['te_r2']:.3f}"]], [.14, .6, .26]), SP(6),
      H2(f"Classification metrics: \"is the house above the median price (${R['median_price']:.0f}k)?\"  (logistic regression on size and age only, 200 test houses)"),
      tbl([["", "Predicted: above", "Predicted: below"], ["Actually above", f"True positives: <b>{cf['tp']}</b>", f"False negatives: {cf['fn']}"],
           ["Actually below", f"False positives: {cf['fp']}", f"True negatives: <b>{cf['tn']}</b>"]], [.3, .35, .35]), SP(3),
      tbl([["Accuracy", "Precision", "Recall", "F1"], [f"{cf['acc']*100:.1f}%", f"{cf['prec']*100:.1f}%", f"{cf['rec']*100:.1f}%", f"{cf['f1']*100:.1f}%"],
           ["Right overall", "Of \"above\" calls, how many were right", "Of truly above houses, how many we found", "Balance of precision and recall"]], [.2, .27, .3, .23], bold_first=False), SP(6),
      pair("watch", "<b>Data leakage</b>: if test information sneaks into training (for example scaling with the mean of <i>all</i> data, or a column that already contains the price), your score is fake. Fit every step on training data only.",
           "remember", "Accuracy misleads when classes are lopsided: if only 1% of payments are fraud, a model that says \"not fraud\" every time is 99% accurate and useless. Check precision and recall too."),
      PageBreak()]

# ---------------- 7 Linear & Logistic ----------------
S += chapter(7, CH[6], "the simplest and most useful algorithms: a straight-line predictor, and its classification cousin.")
S += [H2("Linear regression: the weighted-sum model"),
      P(f"Chapter 3 in action. It finds the weights that minimise the squared errors (directly with algebra, or by gradient descent). On all features it scored <b>test RMSE ${A['Linear regression']['te_rmse']:.1f}k, R² {A['Linear regression']['te_r2']:.3f}</b> "
        f"(train R² {A['Linear regression']['tr_r2']:.3f}), far better than the ${R['baseline_rmse']:.0f}k baseline, and it trains in milliseconds."),
      P("<b>Curved relationships?</b> Add squared or cubed features (<i>polynomial regression</i>), as in chapter 5. It is still a linear model in the weights, just with richer inputs. The more terms, the greater the overfitting risk."), SP(2),
      tbl([["Strengths", "Weaknesses"], ["Fast, simple, hard to overfit with few features; weights are explainable; a great first baseline",
                                          "Misses interactions (for example, school quality matters more for big houses) unless you add them; sensitive to outliers and to features that move together"]], [.5, .5], bold_first=False), SP(8),
      H2("Logistic regression: linear model, probability output"),
      P("Despite the name, it <b>classifies</b>. It computes the same weighted sum z = w·x + b, then squeezes it through the <b>sigmoid</b> curve so the answer lies between 0 and 1: a probability. Pick a threshold (usually 0.5) to get a yes/no."), SP(1)]
sig = img("fig_sig.png", 3.1 * inch)[0]
side = [P(f"<b>Example.</b> A 2,800 sqft, 5-year-old house: the model says there is a <b>{R['logit_prob']*100:.0f}% chance</b> it sells above the median price, so we predict \"above\".", body),
        P(f"<b>Test results:</b> {R['cls']['Logistic regression'][1]*100:.1f}% accuracy (train {R['cls']['Logistic regression'][0]*100:.1f}%), a close match, so no overfitting. "
          "Its weights keep the same easy reading: positive weight on size pushes toward \"above\".", body),
        P("<b>Trained by:</b> minimising <i>log loss</i>, which punishes confident wrong answers heavily, using gradient descent or a faster relative of it.", body)]
t = Table([[sig, side]], colWidths=[3.2 * inch, CW - 3.2 * inch]); t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
S += [t, SP(6),
      tbl([["", "Linear regression", "Logistic regression"], ["Predicts", "A number (price)", "A probability, then a class (above/below)"],
           ["Loss", "Squared error", "Log loss"], ["Output range", "Any number", "Always 0 to 1"],
           ["Typical use", "Price, demand, temperature", "Spam, fraud, will-it-sell-fast, disease risk"],
           ["Overfit control", "Ridge / Lasso (chapter 13)", "Same penalties (the <font face='DVM'>C</font> setting is the inverse of penalty strength)"]], [.18, .38, .44]), SP(6),
      pair("analogy", "Linear regression is a bathroom scale that shows an exact number. Logistic regression is a traffic light built from the same scale: it turns the number into a confidence, then into green or red.",
           "remember", "Always start with a simple linear or logistic baseline. If a fancy model cannot beat it clearly, use the simple one."), SP(5),
      callout("turn", "Using scikit-learn's <font face='DVM'>LogisticRegression</font>, predict \"above median\" for your own made-up house. Print <font face='DVM'>predict_proba</font>. Change the size and watch the probability move."),
      PageBreak()]

# ---------------- 8 KNN & NB ----------------
c_ = R["cls"]
S += chapter(8, CH[7], "two intuitive classics: \"ask the neighbours\" (KNN) and \"count the clues\" (Naive Bayes).")
S += [H2("K-Nearest Neighbours (KNN)"),
      P("To price a new house, find the <b>k most similar sold houses</b> (the \"comps\" a real-estate agent would pull) and average their prices; for classification, take a majority vote. "
        "There is no training step: KNN just stores the data, and all the work happens at prediction time. \"Similar\" means <b>close in feature space</b>, so scale matters."), SP(2)]
S += img("fig_cls.png", CW, "Same 600 training houses, using only size and age (green = above median, orange = below), four classifiers. Shaded zones show each model's decision. k=1 carves out islands around every point.")
S += [tbl([["Setting", "Training accuracy", "Test accuracy", "Reading"],
           ["KNN, k = 1", f"{c_['KNN (k=1)'][0]*100:.0f}%", f"{c_['KNN (k=1)'][1]*100:.1f}%", "Memorises every point: perfect on training, drops on new houses (overfit)"],
           ["KNN, k = 25", f"{c_['KNN (k=25)'][0]*100:.0f}%", f"{c_['KNN (k=25)'][1]*100:.1f}%", "Smoother boundary, better on new data"],
           ["Naive Bayes", f"{c_['Naive Bayes'][0]*100:.0f}%", f"{c_['Naive Bayes'][1]*100:.1f}%", "Simple, stable, and nothing to tune"]], [.2, .17, .15, .48]), SP(4),
      P(f"<b>Scaling matters.</b> For KNN regression with k = 7, raw features (sqft values around 600-4,000, school rating 1-10) gave test RMSE <b>${R['knn_raw_rmse']:.0f}k</b>; after standardising they gave <b>${R['knn_scaled_rmse']:.0f}k</b>. "
        "Without scaling, sqft drowns out everything because its numbers are biggest."), SP(2),
      H2("Naive Bayes"),
      P("It uses <b>Bayes' rule</b>: P(class | features) ∝ P(class) × P(feature₁ | class) × P(feature₂ | class) ×... It is \"naive\" because it assumes features are independent given the class (not exactly true: size and bedrooms move together) "
        "yet it still works well. Training is just counting or computing averages, so it is extremely fast and works even with little data. It shines on <b>text classification</b> such as spam filtering."), SP(3),
      tbl([["", "KNN", "Naive Bayes"], ["Idea", "Copy the most similar examples", "Multiply the evidence from each feature"],
           ["Training", "None (stores data)", "Very fast (counting)"], ["Prediction", "Slow on big data (search all houses)", "Very fast"],
           ["Key knob", "k (small = overfit, large = underfit), distance, scaling", "Little to tune (smoothing)"],
           ["Weak spot", "Many features or unscaled features", "Correlated features break the independence assumption"]], [.16, .42, .42]), SP(6),
      pair("analogy", "KNN is asking five neighbours with similar houses what they sold for. Naive Bayes is a detective who weighs each clue (size, school, age) separately and then multiplies the odds.",
           "watch", "KNN needs scaled features and gets slow and weak with many columns (the \"curse of dimensionality\"). Always standardise first and test several values of k."),
      PageBreak()]

# ---------------- 9 Decision trees ----------------
t_ = A["Decision tree (no limit)"]; t5 = A["Decision tree (min leaf 5)"]
S += chapter(9, CH[8], "how a tree asks yes/no questions to price a house, why it overfits, and how to read feature importance.")
S += [P("A <b>decision tree</b> is a flowchart learned from data. At each step it picks the question (for example \"sqft ≤ 2,516?\") that makes the prices in the two resulting groups <b>as similar as possible</b> inside each group. "
        "It repeats until a stopping rule is hit; each final box (a <b>leaf</b>) predicts the average price of the houses that landed there."), SP(2)]
S += img("fig_tree.png", CW, "Left: a depth-2 tree learned from the 600 training houses (value = average price in $1000s). Right: random forest importance: the three junk columns (red) rank as nearly worthless.")
S += [P("<b>Reading the tree:</b> a house larger than 2,516 sqft and within 14 miles of downtown lands in the leaf worth about <b>$391k</b>; a small house (under 1,599 sqft) lands at about <b>$120k</b>. Anyone can follow these rules, which is why trees are called <i>interpretable</i>."), SP(2),
      tbl([["Tree setting", "Train R²", "Test R²", "Test RMSE", "Reading"],
           ["No limit (grow until every leaf is pure)", f"{t_['tr_r2']:.3f}", f"{t_['te_r2']:.3f}", f"${t_['te_rmse']:.1f}k", "Memorised the training set: <b>overfit</b>"],
           ["Leaf must hold at least 5 houses", f"{t5['tr_r2']:.3f}", f"{t5['te_r2']:.3f}", f"${t5['te_rmse']:.1f}k", "Smaller gap, but a single tree stays ~$47k off"]], [.34, .1, .1, .13, .33]), SP(4),
      P("<b>Lesson:</b> one tree is easy to read but wobbly (change a few houses and the whole tree can change). That is why trees are the building block of ensembles in chapters 11-12."), SP(2),
      tbl([["Controls against overfitting", "What it does"], ["max_depth", "Limits how many questions in a row"], ["min_samples_leaf", "Every leaf must contain at least this many houses"],
           ["min_samples_split", "A group must be at least this big to be split"], ["Pruning (ccp_alpha)", "Grow big, then cut back branches that do not pay for their complexity"]], [.32, .68]), SP(4),
      tbl([["Strengths", "Weaknesses"], ["No scaling needed; handles mixed data and interactions naturally; easy to explain",
                                          "Overfits easily; unstable; cannot predict outside the price range it saw (it only outputs leaf averages); boundaries are stair-steps"]], [.5, .5], bold_first=False), SP(6),
      pair("analogy", "Twenty Questions. Each good question cuts the possibilities in half; a tree learns the best questions to ask about a house.",
           "think", "A tree trained only on houses under $400k is asked about a $900k mansion. What price can it possibly output, and why?"),
      PageBreak()]

# ---------------- 10 SVM ----------------
sv = A["SVR (RBF)"]
S += chapter(10, CH[9], "how Support Vector Machines draw the widest possible boundary, and the kernel trick for curved ones.")
S += [P("For classification, many lines could separate expensive from cheap houses. An <b>SVM</b> picks the line with the <b>widest margin</b>: the biggest empty street between the two groups. "
        "Only the houses touching the street edges, the <b>support vectors</b>, decide the boundary; every other house could vanish and nothing would change."), SP(2),
      flow([("Margin", "the empty street between classes"), ("Support vectors", "the few points on the edge"), ("Soft margin (C)", "allow a few mistakes"), ("Kernel (RBF)", "bend the line to fit curves")], cols=[BLUE, ORANGE, RED, GREEN]), SP(7),
      H2("The two knobs"),
      tbl([["Hyperparameter", "Small value", "Large value"],
           ["C (strictness)", "Wide margin, tolerates mistakes: smoother, may underfit", "Narrow margin, punishes every mistake: wiggly, may overfit"],
           ["gamma (RBF reach)", "Each point has far reach: smooth, simple boundary", "Each point has tiny reach: islands around points, overfit"],
           ["kernel", "<b>linear</b>: a straight boundary, fast, good for many features", "<b>RBF</b>: curved boundary, the usual default"]], [.2, .4, .4]), SP(6),
      H2("The kernel trick, in plain words"),
      P("If houses cannot be split by a line in the original features, a kernel lets the SVM act <i>as if</i> the data were lifted into a space with many more dimensions where a flat boundary works, "
        "without ever computing that space. Seen back in the original picture, the boundary is a curve."), SP(2),
      H2("SVM results on our houses"),
      tbl([["Task", "Model", "Test result", "Reading"],
           ["Classification: above median?", "SVM (RBF)", f"{c_['SVM (RBF)'][1]*100:.1f}% accuracy", "Tied with the depth-3 tree; logistic regression was slightly better. Simple models are enough for this easy two-feature task"],
           ["Regression: price", "SVR (RBF, C=300)", f"RMSE ${sv['te_rmse']:.1f}k, R² {sv['te_r2']:.3f}", "A top-3 regressor here, beating Random Forest, thanks to smooth curves"]], [.27, .2, .23, .3]), SP(4),
      P("<b>SVR</b> (support vector regression) turns the idea around: fit a smooth curve that keeps most houses inside a tube of width ε around it, and ignore small errors inside the tube."), SP(2),
      tbl([["Strengths", "Weaknesses"], ["Strong on medium-size data; works with many features; flexible with kernels",
                                          "Needs scaled features; training slows a lot beyond ~100k rows; hard to explain; C and gamma need careful tuning"]], [.5, .5], bold_first=False), SP(6),
      pair("analogy", "Two crowds stand in a field and you place a rope between them as far from both as you can. The people standing nearest the rope are the support vectors.",
           "watch", "SVMs without feature scaling give poor results, because features with big numbers dominate the distance. Always put a StandardScaler in front."), SP(5),
      callout("think", "Why might an SVM trained on 100 houses be nearly unchanged if you delete the 90 houses that are far from the boundary?"),
      PageBreak()]

# ---------------- 11 Bagging / RF ----------------
S += chapter(11, CH[10], "why a crowd of models beats one, and how random forests tame the overfitting of single trees.")
S += [P("An <b>ensemble</b> combines many models into one stronger model. The trick works when the members make <b>different</b> mistakes: the errors cancel out in the average. "
        "<b>Bagging</b> (bootstrap aggregating) creates that diversity by training each tree on a different random resample of the houses."), SP(2),
      flow([("Bootstrap", "draw 600 houses <b>with replacement</b> (some repeat, some are left out)"), ("Grow a tree", "on each resample, unpruned"), ("Repeat 100-500 times", "each tree sees different houses"), ("Average", "mean of all tree predictions")],
           cols=[BLUE, GREEN, ORANGE, PURPLE]), SP(7),
      P("<b>Random forest</b> adds a second dose of randomness: at every split a tree may only consider a <b>random subset of features</b> (set with <font face='DVM'>max_features</font>; we used half). That stops every tree from copying the same strong feature (size) and makes the trees even more different. "
        "Houses left out of a tree's resample (about 37%) form a free <b>out-of-bag</b> test set."), SP(3),
      H2("What the crowd bought us (tested on our houses)"),
      tbl([["Model", "Train R²", "Test R²", "Test RMSE"],
           ["One decision tree (no limit)", f"{A['Decision tree (no limit)']['tr_r2']:.3f}", f"{A['Decision tree (no limit)']['te_r2']:.3f}", f"${A['Decision tree (no limit)']['te_rmse']:.1f}k"],
           ["Bagging of 100 trees", f"{A['Bagging of trees']['tr_r2']:.3f}", f"{A['Bagging of trees']['te_r2']:.3f}", f"${A['Bagging of trees']['te_rmse']:.1f}k"],
           ["Random forest (200 trees)", f"{A['Random forest']['tr_r2']:.3f}", f"{A['Random forest']['te_r2']:.3f}", f"${A['Random forest']['te_rmse']:.1f}k"]], [.4, .2, .2, .2]), SP(4),
      P("<i>Here plain bagging beat the forest: with only 9 columns (3 of them junk), hiding half the features at each split costs more than the extra diversity gains. Forests usually pull ahead on data with many features; always compare, and tune max_features.</i>", small),
      P(f"Going from 1 tree (error ${R['rf_1tree']:.1f}k) to 200 trees (${R['rf_200']:.1f}k) cut the error by about <b>{(1-R['rf_200']/R['rf_1tree'])*100:.0f}%</b> (right-hand panel of the chapter 12 figure). "
        "Adding more trees does not make a forest overfit; each extra tree just helps less than the one before."), SP(2),
      H2("Feature importance"),
      P(f"A forest can report how much each feature helped its splits (figure in chapter 9): <b>size {R['imp']['sqft']*100:.0f}%</b>, distance {R['imp']['dist_downtown']*100:.0f}%, school {R['imp']['school']*100:.0f}%, age {R['imp']['age']*100:.0f}%. "
        f"The three random junk columns got only about {R['imp']['junk1']*100:.1f}% each. Notice that bedrooms ({R['imp']['bedrooms']*100:.0f}%) shares credit with size because the two move together, so importance splits between related features. Low importance is a hint, not proof: confirm by dropping a column and checking validation error."), SP(2),
      tbl([["Hyperparameter", "Effect"], ["n_estimators", "More trees = steadier, slower. 100-500 is typical"], ["max_features", "Fewer features per split = more diversity, weaker single trees"],
           ["max_depth / min_samples_leaf", "Limit each tree's size to control overfitting"], ["bootstrap / oob_score", "Resample houses; use leftovers as a free validation score"]], [.32, .68]), SP(4),
      tbl([["Strengths", "Weaknesses"], ["Strong out of the box; little tuning; handles non-linear data and interactions; reports importances; no scaling",
                                          "Bigger and slower than one tree; less interpretable; cannot extrapolate beyond the training price range; here the linear models matched it"]], [.5, .5], bold_first=False), SP(6),
      pair("analogy", "\"Ask the audience\" on a quiz show. Any one person may be wrong, but the average of a large, independent crowd is usually very close.",
           "remember", "Bagging reduces <b>variance</b>: it turns many overfit, jumpy trees into one steady predictor. It does little for bias."),
      PageBreak()]

# ---------------- 12 Boosting / Stacking ----------------
S += chapter(12, CH[11], "how boosting learns from mistakes, and how stacking blends different model types.")
S += [P("Bagging builds trees <i>in parallel</i> and averages them. <b>Boosting</b> builds <b>small trees one after another</b>, and each new tree concentrates on what the previous ones got wrong."), SP(2),
      flow([("Start", "predict the average training price, e.g. $234k"), ("Residuals", "real price - prediction, for each house"), ("Tree 1", "learns to predict the residuals"), ("Add it", "prediction += rate × tree 2"), ("Repeat", "hundreds of small trees")],
           cols=[BLUE, RED, GREEN, ORANGE, PURPLE]), SP(5)]
S += img("fig_ens.png", CW, f"Left: gradient boosting test error as trees are added: ${R['gb_n1']:.0f}k after 1 tree, ${R['gb_best']:.1f}k near {R['gb_best_n']} trees. Right: bagging, error vs trees averaged. Tested.")
S += [tbl([["Method", "Idea", "Test RMSE (ours)", "Notes"],
           ["AdaBoost", "Re-weights the houses it got wrong so the next tree focuses on them", f"${A['AdaBoost']['te_rmse']:.1f}k", "The classic; sensitive to noisy data"],
           ["Gradient boosting", "Each tree fits the leftover errors (the gradient of the loss)", f"<b>${A['Gradient boosting']['te_rmse']:.1f}k</b>", "Best single model in our tests"],
           ["Hist. gradient boosting", "Same idea, with binned features for speed on big data", f"${A['Hist. gradient boosting']['te_rmse']:.1f}k", "Also handles missing values"],
           ["XGBoost / LightGBM / CatBoost", "Fast, regularised, production-grade gradient boosting", "(not run here)", "Usual winners on tabular data"],
           ["Stacking", "A final model learns how to blend a forest, boosting and Ridge", f"${A['Stacking']['te_rmse']:.1f}k", "Strong, but more complex"]], [.22, .38, .17, .23]), SP(5),
      H2("Bagging vs boosting vs stacking"),
      tbl([["", "Bagging / forest", "Boosting", "Stacking"], ["Built", "In parallel, independent", "In sequence, each fixes the last", "Different models + a blender"],
           ["Mainly reduces", "Variance (jumpiness)", "Bias first, then variance", "Both, by combining strengths"],
           ["Overfit risk", "Low", "Higher: needs early stopping, a small learning rate, shallow trees", "Medium: use cross-validated predictions"],
           ["Key knobs", "n_estimators, max_features", "n_estimators, learning_rate, max_depth, subsample", "Base models, final estimator"]], [.16, .27, .33, .24]), SP(6),
      pair("analogy", "Boosting is a student redoing only the questions they got wrong, over and over. Bagging is a study group where everyone takes the same test and you average their answers.",
           "watch", "Boosting can chase noise. Use a small learning rate (0.05-0.1), shallow trees (depth 3-5), subsampling, and stop when the validation error stops improving."), SP(5),
      callout("fun", f"In our run the boosted model was wrong by about ${A['Gradient boosting']['te_rmse']:.0f}k on a ${R['price_mean']:.0f}k average house, versus ${R['baseline_rmse']:.0f}k for the plain-average guess: roughly 5 times more accurate."),
      PageBreak()]

# ---------------- 13 Regularization ----------------
S += chapter(13, CH[12], "adding a penalty so weights stay small: Ridge (L2), Lasso (L1) and Elastic Net.")
S += [P("<b>Regularization</b> changes the loss: <b>loss = prediction error + λ × (size of the weights)</b>. Big weights now cost something, so the model only keeps a large weight if it truly lowers the error. "
        "Small weights mean smoother, simpler, less jumpy predictions. λ (alpha in scikit-learn) is the strength dial."), SP(2)]
S += img("fig_reg.png", CW, "How each weight changes as the penalty grows. Solid lines are real features; dashed red lines are the three junk columns. Tested on our 600 training houses.")
S += [tbl([["", "Ridge (L2)", "Lasso (L1)", "Elastic Net"],
           ["Penalty", "λ × sum of squared weights", "λ × sum of absolute weights", "A mix of both"],
           ["Effect", "Shrinks all weights smoothly, rarely exactly to zero", "Pushes weak weights <b>exactly to zero</b> (automatic feature selection)", "Selects like Lasso, stays stable with correlated features"],
           ["Best when", "Many features all matter a little; features move together", "Only a few features matter; you want a sparse, readable model", "Many correlated features and you still want selection"],
           [f"Test RMSE (ours)", f"${R['reg_rmse']['Ridge']:.1f}k", f"${R['reg_rmse']['Lasso']:.1f}k", f"${R['reg_rmse']['ElasticNet']:.1f}k"]], [.14, .27, .33, .26]), SP(5),
      H2("Weights learned (standardised features, $k)"),
      tbl([["", "size", "dist.", "school", "age", "bath", "bed", "junk1", "junk2", "junk3"],
           ["Plain linear"] + [f"{co[n][0]:+.1f}" for n in ["sqft", "dist_downtown", "school", "age", "bathrooms", "bedrooms", "junk1", "junk2", "junk3"]],
           ["Ridge"] + [f"{co[n][1]:+.1f}" for n in ["sqft", "dist_downtown", "school", "age", "bathrooms", "bedrooms", "junk1", "junk2", "junk3"]],
           ["Lasso"] + [f"{co[n][2]:+.1f}" if abs(co[n][2]) > 1e-9 else "<b>0</b>" for n in ["sqft", "dist_downtown", "school", "age", "bathrooms", "bedrooms", "junk1", "junk2", "junk3"]]],
          [.15] + [.0944] * 9), SP(4),
      P(f"Lasso zeroed {', '.join(R['lasso_zero'])} and shrank the bedrooms weight to {co['bedrooms'][2]:+.1f}. With 600 houses and six real features, the test error barely moved (${R['reg_rmse']['OLS']:.1f}k to ${R['reg_rmse']['Lasso']:.1f}k): "
        "regularization helps most when data is <b>scarce</b> or the model is <b>flexible</b>:"), SP(1),
      tbl([["Degree-10 curve fitted to just 15 houses", "Test RMSE"], ["No penalty", f"${R['reg_demo']['No penalty']:.1f}k"], ["Ridge (λ = 1)", f"<b>${R['reg_demo']['Ridge']:.1f}k</b>"], ["Lasso (λ = 0.5)", f"${R['reg_demo']['Lasso']:.1f}k"]], [.7, .3], bold_first=False), SP(5),
      H2("How to choose λ"),
      P("Try many values (for example 0.001 to 1000 on a log scale) and keep the one with the best <b>cross-validated</b> error (<font face='DVM'>RidgeCV</font>, <font face='DVM'>LassoCV</font>). Scale features first: otherwise the penalty hits big-number features unfairly."), SP(3),
      pair("analogy", "A shopper with a budget. Without one they buy everything on the shelf (huge weights on junk). With a budget (the penalty) they buy only what is worth it. Lasso's budget is so strict that unneeded items go back to zero.",
           "remember", "Regularization trades a little bias for a lot less variance. More λ = simpler model; too much λ underfits."),
      PageBreak()]

# ---------------- 14 Toolkit ----------------
S += chapter(14, CH[13], "every practical way to fight overfitting (and underfitting) in one place, with a complexity dial for each algorithm.")
S += [P("Overfitting is the main enemy of practical ML. You already met several remedies; here they are together. Think of every model as having a <b>complexity dial</b>: too low underfits, too high overfits, and validation data tells you where to stop."), SP(2),
      H2("The toolkit"),
      tbl([["Technique", "How it fights overfitting", "House-price example"],
           ["Get more data", "More examples make memorising noise harder", "5,000 sales beat 500 sales"],
           ["Simplify the model", "Fewer parameters, less room to memorise", "Degree 3 instead of degree 12"],
           ["Regularization (L1, L2)", "Penalise large weights (chapter 13)", "Ridge on the polynomial: error ↓ from $49.8k to $33.5k"],
           ["Feature selection", "Remove junk and duplicate columns", f"Drop the 3 random columns (importance ≈ {R['imp']['junk1']*100:.1f}% each)"],
           ["Pruning / depth limits", "Stop trees from growing a leaf per house", "min_samples_leaf = 5, max_depth = 5"],
           ["Early stopping", "Stop adding trees/iterations once validation error stops falling", f"Boosting: best near {R['gb_best_n']} of 400 trees, then flat"],
           ["Ensembles", "Average many models to cancel their individual noise", f"Random forest: 1 tree ${R['rf_1tree']:.0f}k → 200 trees ${R['rf_200']:.0f}k"],
           ["Cross-validation", "Reliable estimate of true error; tunes hyperparameters safely", f"5-fold R² {R['cv_mean']:.3f} ± {R['cv_std']:.3f}"],
           ["Data augmentation / noise", "Create realistic variations of existing examples", "Mostly images and text; rarely needed for tables"],
           ["Remove leakage", "Make sure no future information is in the features", "Do not include anything computed from the sale price, such as price per sqft"]], [.22, .43, .35]), SP(7),
      H2("The complexity dial for every algorithm"),
      tbl([["Algorithm", "Dial", "Overfits when...", "Underfits when..."],
           ["Linear / polynomial", "Number of features, degree", "Degree is high with little data", "Straight line for a curved trend"],
           ["Ridge / Lasso", "λ (alpha)", "λ is tiny", "λ is huge: all weights → 0"],
           ["KNN", "k", "k = 1", "k near the whole dataset size"],
           ["Decision tree", "max_depth, min_samples_leaf", "Depth unlimited", "Depth 1-2"],
           ["SVM", "C, gamma", "Large C and large gamma", "Small C, small gamma"],
           ["Random forest", "max_depth, min_samples_leaf, n_estimators", "Rarely: more trees are safe", "Trees too shallow"],
           ["Gradient boosting", "n_estimators, learning_rate, max_depth", "Too many trees or a high learning rate", "Too few trees"]], [.19, .27, .28, .26]), SP(7),
      pair("analogy", "Packing for a trip: bring too little (underfit) and you miss what you need; pack everything for every possible event (overfit) and you cannot carry it. Validation data is the scale that tells you when the bag is right.",
           "watch", "Tuning many hyperparameters against the <b>same</b> validation set slowly overfits <i>that set</i>. Keep a separate untouched test set for the final score, or use nested cross-validation."), SP(5),
      callout("turn", "Pick any model from this guide. Plot training error and validation error while you move its complexity dial. Mark the spot where validation error is lowest. That is the setting you should ship."),
      PageBreak()]

# ---------------- 15 Unsupervised ----------------
km = R["kmeans_sizes"]; pv = R["pca_var"]
S += chapter(15, CH[14], "finding structure in houses that have no price label: clusters, dimensions and oddballs.")
S += [P("Everything so far was <b>supervised</b>: each house came with a price. <b>Unsupervised learning</b> has no answer column; the algorithm must find structure by itself. Useful for market segments, compressing many features, and spotting unusual listings.")]
S += img("fig_unsup.png", CW, "Left: K-Means finds three house groups. Middle: the elbow plot (inertia vs K). Right: how much of the variation each PCA component keeps. Tested.")
S += [H2("K-Means: sort houses into K groups"),
      P("Pick K. Drop K centres at random, assign every house to its nearest centre, move each centre to the average of its houses, and repeat until nothing moves. Choose K with the <b>elbow</b> (where extra clusters stop helping much) or by whether the groups make business sense. Scale features first."),
      tbl([["Group (K = 3)", "Houses", "Average size", "Average price", "Plain-English label"],
           ["Group 1", str(km[0]), f"{R['kmeans_mean_sqft'][0]:,.0f} sqft", f"${R['kmeans_mean_price'][0]:.0f}k", "Mid-size homes"],
           ["Group 2", str(km[1]), f"{R['kmeans_mean_sqft'][1]:,.0f} sqft", f"${R['kmeans_mean_price'][1]:.0f}k", "Starter homes"],
           ["Group 3", str(km[2]), f"{R['kmeans_mean_sqft'][2]:,.0f} sqft", f"${R['kmeans_mean_price'][2]:.0f}k", "Large homes"]], [.18, .12, .2, .2, .3]), SP(2),
      P("<i>The clusters never saw the price, yet they separate cheap, mid and expensive homes, because size, age, location and schools drive price. The labels are ours, not the algorithm's.</i>", small), SP(5),
      H2("PCA: squeeze many columns into a few"),
      P(f"<b>Principal Component Analysis</b> rotates the data to new axes (components) ordered by how much variation they hold. On our six real features the first component keeps {pv[0]*100:.0f}% of the variation (size, bedrooms and bathrooms move together), and the first four keep {sum(pv[:4])*100:.0f}%, so two of the six dimensions could be dropped with little loss. "
        "Use it to speed up models, remove duplicated information, or plot high-dimensional data in 2-D. The new axes are blends of features, so they are harder to explain."), SP(2),
      tbl([["Algorithm", "Idea", "Needs K?", "Good for", "Watch out"],
           ["K-Means", "Move centres to the average", "Yes", "Round, similar-size groups", "Sensitive to scale and to the starting centres"],
           ["Hierarchical", "Merge the closest groups step by step into a tree (dendrogram)", "Cut the tree anywhere", "Seeing nested groups; small data", "Slow on big data"],
           ["DBSCAN", "Grow clusters from dense regions; sparse points are noise", "No", "Odd shapes and outliers", f"Our houses are evenly spread, so it found 1 big blob and flagged {R['dbscan_noise']} unusual houses"],
           ["PCA", "Rotate to the directions of most variation", "No (pick components)", "Compression, visualisation", "Components are hard to name"]], [.14, .28, .13, .2, .25]), SP(6),
      pair("analogy", "You dump a bag of mixed buttons on a table and sort them into piles by look, with nobody telling you what the piles should be. That is clustering.",
           "think", "A cluster algorithm separated our houses into three groups without seeing any prices. What would be a risk of using such groups to set prices for a real neighbourhood?"),
      PageBreak()]

# ---------------- 16 Data prep ----------------
S += chapter(16, CH[15], "the unglamorous 80% of ML: cleaning data, scaling, encoding, engineering features and avoiding leaks.")
S += [P("Models are only as good as their inputs. Most real projects spend more time on data than on algorithms. A solid workflow looks like this:"), SP(2),
      flow([("Collect", "past sales"), ("Clean", "missing, duplicates, errors"), ("Split", "train / validation / test"), ("Transform", "scale, encode (on training only)"), ("Train + tune", "cross-validation"), ("Final test", "once")],
           cols=[NAVY, BLUE, GREEN, ORANGE, PURPLE, RED]), SP(7),
      tbl([["Problem", "Example", "Fix"],
           ["Missing values", "Age of house blank", "Fill with the median (plus a \"was missing\" flag), or drop the row if rare. Forests and HistGradientBoosting can handle some natively"],
           ["Features on different scales", "sqft ~ 2,000 vs school rating ~ 6", f"StandardScaler (mean 0, spread 1). KNN error fell from ${R['knn_raw_rmse']:.0f}k to ${R['knn_scaled_rmse']:.0f}k. Needed for KNN, SVM, Ridge, Lasso, PCA, K-Means; <b>not</b> for trees"],
           ["Categories (text)", "Neighbourhood = \"Oak Hill\"", "One-hot encoding: one 0/1 column per neighbourhood. Avoid numbering them 1, 2, 3 (that invents an order)"],
           ["Outliers", "A $15M mansion among $250k homes", "Check if it is an error; cap extreme values (winsorise); use robust models or MAE"],
           ["Skewed numbers", "Prices with a long tail", "Predict log(price) then convert back"],
           ["Correlated / junk features", "Bedrooms vs sqft; random IDs", "Drop duplicates; Lasso or importance to select"],
           ["Class imbalance", "5% of houses are \"luxury\"", "Class weights, resampling, and judge by precision/recall"],
           ["<b>Data leakage</b>", "Scaling on all data; a column built from the sale price", "Fit scalers and encoders on training data only, using a Pipeline"]], [.22, .28, .5]), SP(7),
      H2("Feature engineering: help the model see what matters"),
      tbl([["New feature", "Built from", "Why it helps"],
           ["Total rooms", "bedrooms + bathrooms", "One strong signal replaces two overlapping ones"],
           ["Age bucket (new / middle / old)", "age", "Lets a linear model learn a jump instead of a straight slope"],
           ["Size × school rating", "sqft, school", "Teaches a linear model an interaction: good schools matter more for big homes"],
           ["Distance to the nearest park / transit", "coordinates + map data", "Brings in outside knowledge"],
           ["Log(sqft)", "sqft", "Matches diminishing returns on size"]], [.3, .27, .43]), SP(7),
      H2("The safe way: a pipeline"),
      code("from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import Ridge\n"
           "from sklearn.model_selection import cross_val_score\n\nmodel = make_pipeline(StandardScaler(), Ridge(alpha=50))   # scaler is re-fit inside every fold\n"
           "print(cross_val_score(model, X, y, cv=5, scoring='r2').mean())"), SP(6),
      pair("analogy", "A chef spends far more time shopping, washing and chopping than cooking. Good ingredients (data) matter more than the fanciest stove (algorithm).",
           "remember", "Better data and features usually beat a fancier algorithm. Put every transformation in a pipeline so test data never leaks into training."),
      PageBreak()]

# ---------------- 17 Showdown ----------------
S += chapter(17, CH[16], "all the algorithms on the same houses, and how to pick one for your own problem.")
S += [P(f"Every model below was trained on the same {R['ntrain']} houses and scored on the same {R['ntest']} hidden ones (9 features including 3 junk columns). Baseline \"always guess the average\": RMSE <b>${R['baseline_rmse']:.0f}k</b>.")]
S += img("fig_algos.png", CW * .93, "Test error (RMSE, lower is better) for every regressor. Hyperparameters were set sensibly, not exhaustively tuned.")
rows = [["Model", "Train R²", "Test R²", "Test RMSE", "MAE", "Verdict"]]
verd = {"Gradient boosting": "Best single model", "Stacking": "Ties best; more complex", "SVR (RBF)": "Smooth and strong",
        "Hist. gradient boosting": "Fast boosting", "Bagging of trees": "Big gain over one tree", "Random forest": "Big gain over one tree; here behind bagging",
        "Lasso": "Simple baseline, still good", "Ridge": "Stable linear", "Linear regression": "Hard baseline to beat",
        "AdaBoost": "Weaker than gradient boosting", "KNN (k=7)": "Needs scaling; lags", "Decision tree (min leaf 5)": "Readable but wobbly", "Decision tree (no limit)": "Overfit: train R² = 1.0"}
for k in R["order"]:
    a = A[k]; rows.append([k, f"{a['tr_r2']:.3f}", f"{a['te_r2']:.3f}", f"${a['te_rmse']:.1f}k", f"${a['te_mae']:.1f}k", verd[k]])
tt = tbl(rows, [.26, .11, .11, .12, .1, .3])
tt.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
S += [tt, SP(4),
      P("<b>Pattern:</b> the single decision trees show by far the biggest train/test gap: they overfit. KNN's gap is small, but its test error is still high because it lacks flexibility in the right places rather than because it memorises. The ensembles keep a gap of about 0.05-0.07 in R², yet reach a much lower test error because they fit the curved parts of the price formula that straight lines miss.", body),
      H2("Which algorithm should I try?"),
      tbl([["Your situation", "Start with", "Why"],
           ["Need to explain every weight to a client", "Linear / Ridge / Lasso, a small tree", "Transparent"],
           ["Tabular data and you want accuracy fast", "Gradient boosting or random forest", "Handle curves and interactions with little tuning"],
           ["Small dataset, many features", "Regularised linear model, SVM", "Low variance"],
           ["Need to prototype quickly", "Linear baseline, then a forest", "Cheap and informative"],
           ["No labels", "K-Means, PCA, DBSCAN", "Find structure first"]], [.37, .31, .32]), SP(5),
      callout("remember", "No algorithm wins everywhere (the \"no free lunch\" idea). Try a simple baseline, then one tree-ensemble, compare with <b>cross-validation</b>, and let honest test error decide. These rankings come from <i>our synthetic data</i>; on yours the order can change."),
      PageBreak()]

# ---------------- 18 Wrap-up ----------------
S += chapter(18, CH[17], "a one-page recap, a glossary of the key terms, and a short quiz.")
S += [H2("Cheat sheet"),
      tbl([["Algorithm", "Type", "Learns by", "Main knob", "Needs scaling?", "Overfit risk"],
           ["Linear / Logistic", "Reg. / Class.", "Gradient descent or algebra", "Features, λ", "Yes (for penalties)", "Low"],
           ["KNN", "Both", "Stores data", "k", "<b>Yes</b>", "High at small k"],
           ["Naive Bayes", "Class.", "Counting", "Smoothing", "No", "Low"],
           ["Decision tree", "Both", "Greedy best splits", "Depth, leaf size", "No", "<b>High</b>"],
           ["SVM / SVR", "Both", "Maximise margin", "C, gamma, kernel", "<b>Yes</b>", "Medium"],
           ["Random forest", "Both", "Average many trees", "Trees, max_features", "No", "Low"],
           ["Gradient boosting", "Both", "Trees fix errors", "Trees, learning rate, depth", "No", "Medium"],
           ["K-Means / PCA / DBSCAN", "Unsupervised", "Move centres / rotate / densities", "K, components, eps", "Yes", "n/a"]], [.2, .13, .22, .21, .14, .1]), SP(4),
      H2("Glossary")]
gl = [("Feature", "an input fact (sqft)"), ("Label", "the answer to predict (price)"), ("Weight", "a learned multiplier on a feature"), ("Bias (term)", "the starting value b"),
      ("Loss", "one number for how wrong the model is"), ("Gradient descent", "stepping downhill on the loss"), ("Learning rate", "size of each step"),
      ("Overfitting", "memorising noise: great on train, poor on new data"), ("Underfitting", "too simple to see the pattern"), ("Variance", "sensitivity to which examples were seen"), ("Bias (bias-variance)", "error from a model too simple for the pattern"),
      ("Regularization", "a penalty that keeps weights small"), ("Hyperparameter", "a setting you choose, not learned"), ("Cross-validation", "rotating train/test folds"),
      ("Ensemble", "many models combined"), ("Bagging", "average models built on resamples"), ("Boosting", "models built in turn to fix errors"),
      ("Support vector", "a point that defines the SVM margin"), ("Cluster", "a group of similar examples"), ("Data leakage", "test info sneaking into training"), ("RMSE", "typical size of the error")]
half = (len(gl) + 1) // 2
g_rows = []
for i in range(half):
    l = gl[i]; r = gl[i + half] if i + half < len(gl) else ("", "")
    g_rows.append([f"<b>{l[0]}</b>: {l[1]}", f"<b>{r[0]}</b>: {r[1]}" if r[0] else ""])
gt = Table([[Paragraph(a, ParagraphStyle("g", parent=cell, fontSize=7.4, leading=9.6)), Paragraph(b, ParagraphStyle("g2", parent=cell, fontSize=7.4, leading=9.6))] for a, b in g_rows], colWidths=[CW / 2] * 2)
gt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), .4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
S += [gt, SP(4), H2("Quiz (answers below)"),
      P("<b>1.</b> What do weights and bias do in price = w×size + b? &nbsp; <b>2.</b> Training error is tiny but test error is huge. What is happening, and what are two fixes? &nbsp; "
        "<b>3.</b> Which of Ridge and Lasso can set a weight exactly to zero? &nbsp; <b>4.</b> Does bagging mainly lower bias or variance? &nbsp; <b>5.</b> How does boosting differ from bagging? &nbsp; "
        "<b>6.</b> Why scale features before KNN or SVM? &nbsp; <b>7.</b> Why must the test set stay untouched until the end? &nbsp; <b>8.</b> Why is k = 1 in KNN risky?", ParagraphStyle("q", parent=body, fontSize=7.9, leading=10.8)),
      P("<b>Answers:</b> 1) Weight = dollars per unit of size, bias = starting price. 2) Overfitting: more data, regularization, a simpler model, early stopping or an ensemble. 3) Lasso. 4) Variance. "
        "5) Boosting builds trees in sequence, each fixing the previous errors; bagging averages independent trees. 6) Distances are dominated by big-number features. 7) Otherwise the score is optimistic (leakage). 8) It memorises every point, so it overfits.",
        ParagraphStyle("a", parent=body, fontSize=7.4, leading=10, textColor=GREEN)), SP(4),
      callout("remember", "ML in one sentence: <b>choose a model with the right amount of flexibility, learn its weights from data by reducing a loss, and check it honestly on houses it has never seen.</b> Next: neural networks and deep learning have their own guide.")]

doc = BaseDocTemplate("/private/tmp/claude-501/s/437119253141/scratchpad/build/ML_Simplified_Pusuluri.pdf", pagesize=letter, leftMargin=LM, rightMargin=RM, topMargin=0.72 * inch, bottomMargin=0.62 * inch,
                      title="ML Simplified", author="Srinivasa Pusuluri", subject="Machine learning explained with house prices")
fr = Frame(LM, 0.62 * inch, CW, H - 1.36 * inch, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="f")
doc.addPageTemplates([PageTemplate("p", [fr], onPage=lambda c, d: cover(c, d) if c.getPageNumber() == 1 else later(c, d))])
doc.build(S)
print({str(k): v for k, v in Mark.pages.items()})
