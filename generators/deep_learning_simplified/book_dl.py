import json
import numpy as np
import torch
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, PageBreak
from reportlab.pdfbase.pdfmetrics import stringWidth as sw
from lib import *

B = "/private/tmp/claude-501/s/437119253141/scratchpad/build_dl/"
R = json.load(open(B + "results_dl.json"))
D = R["digits"]; S_ = R["seq"]; Ts = R["seq_T"]
pc = lambda v: f"{v*100:.1f}%"

CH = ["What is Deep Learning?", "The Neuron: Weights, Bias, Activation", "Layers and the Forward Pass", "Activation Functions and Vanishing Gradients",
      "Loss and Backpropagation", "Optimizers and the Training Loop", "Overfitting and Regularization in Deep Nets", "Training Practice and Debugging",
      "CNNs I: Convolution, Filters, Pooling", "CNNs II: Architectures and Transfer Learning", "RNNs: Sequences and Memory", "LSTM and GRU",
      "Embeddings, Seq2Seq and Attention", "Transformers", "Generative Models: Autoencoders, GANs, Diffusion", "Frameworks, GPUs and Code",
      "The Showdown: Which Architecture?", "Wrap-up: Cheat Sheet, Glossary and Quiz"]
PAGES = {i + 3: f"Chapter {i+1}: {t}" for i, t in enumerate(CH)}; PAGES[2] = "Welcome"

# ---------- worked numbers (computed, and checked against finite differences) ----------
x = np.array([2.0, 1.0]); y_t = 3.0
w1 = np.array([.5, .3]); b1 = .1; v = 1.2; c0 = .2
z1 = w1 @ x + b1; h = max(z1, 0); yh = v * h + c0; L0 = (yh - y_t) ** 2
dy = 2 * (yh - y_t); dv = dy * h; dc = dy; dh = dy * v; dz = dh * (1.0 if z1 > 0 else 0.0); dw = dz * x; db = dz
def loss_fn(w1_, b1_, v_, c_): return (v_ * max(w1_ @ x + b1_, 0) + c_ - y_t) ** 2
eps = 1e-6
fd = (loss_fn(w1 + np.array([eps, 0]), b1, v, c0) - loss_fn(w1 - np.array([eps, 0]), b1, v, c0)) / (2 * eps)
assert abs(fd - dw[0]) < 1e-4, (fd, dw)
lr0 = .05; w1n, b1n, vn, cn = w1 - lr0 * dw, b1 - lr0 * db, v - lr0 * dv, c0 - lr0 * dc
yh2 = vn * max(w1n @ x + b1n, 0) + cn; L1 = (yh2 - y_t) ** 2
# neuron example
xn = np.array([2.0, 10.0, 0.7]); wn = np.array([60., -1.5, 25.]); bn = 20.; zn = wn @ xn + bn
nparams = lambda widths: sum(a * b + b for a, b in zip(widths[:-1], widths[1:]))


def cover(c, d):
    c.saveState()
    steps = 60
    for i in range(steps):
        t = i / steps
        c.setFillColorRGB(.03 + .05 * t, .08 + .09 * (1 - t) * .6, .20 + .16 * (1 - t))
        c.rect(0, H * i / steps, W, H / steps + 1, stroke=0, fill=1)
    c.setFillColor(NAVY); c.setStrokeColor(ORANGE); c.setLineWidth(2); c.roundRect(W / 2 - 215, H - 52, 430, 26, 13, fill=1, stroke=1)
    c.setFillColor(colors.white); c.setFont("DV-B", 10); c.drawCentredString(W / 2, H - 43, "NEURONS  →  LAYERS  →  TRAINING  →  INTELLIGENCE")
    t1, t2 = "Deep Learning", " Simplified"; f = 40
    w_ = sw(t1, "DV-B", f) + sw(t2, "DV-B", f); x0 = (W - w_) / 2
    c.setFont("DV-B", f); c.setFillColor(ORANGE); c.drawString(x0, H - 125, t1); c.setFillColor(colors.white); c.drawString(x0 + sw(t1, "DV-B", f), H - 125, t2)
    c.setFont("DV", 12); c.setFillColor(colors.HexColor("#E2E8F0"))
    c.drawCentredString(W / 2, H - 156, "How neural networks learn: neurons, backpropagation, CNNs, RNNs, LSTMs,")
    c.drawCentredString(W / 2, H - 172, "attention and transformers, generative models, in plain language.")
    c.setFont("DV-B", 11); c.setFillColor(ORANGE); c.drawCentredString(W / 2, H - 199, "A picture-packed guide with tested PyTorch demos and a glossary")
    chips = ["Neurons", "Backprop", "Activations", "Optimizers", "Dropout", "CNN", "RNN", "LSTM / GRU", "Attention", "Transformers", "Autoencoders", "GANs & Diffusion"]
    cw_, chh = 118, 26; xs0 = (W - (4 * cw_ + 3 * 12)) / 2
    for i, t in enumerate(chips):
        xx = xs0 + (i % 4) * (cw_ + 12); yy = H - 252 - (i // 4) * (chh + 10)
        c.setFillColor(colors.HexColor("#0F2A4D")); c.setStrokeColor(BLUE); c.setLineWidth(1.2); c.roundRect(xx, yy, cw_, chh, 8, fill=1, stroke=1)
        c.setFillColor(colors.white); c.setFont("DV-B", 8.3); c.drawCentredString(xx + cw_ / 2, yy + 9, t)
    # network card
    cx, cy, cwid, chei = 62, 215, 488, 190
    c.setFillColor(colors.HexColor("#0F2A4D")); c.setStrokeColor(BLUE); c.setLineWidth(1.5); c.roundRect(cx, cy, cwid, chei, 12, fill=1, stroke=1)
    layers = [3, 5, 5, 4, 1]; lx = [cx + 55 + i * 96 for i in range(5)]; rng = np.random.default_rng(1)
    pos = [[(lx[i], cy + chei / 2 + (j - (n - 1) / 2) * 30) for j in range(n)] for i, n in enumerate(layers)]
    for i in range(4):
        for a in pos[i]:
            for b in pos[i + 1]:
                c.setStrokeColor(colors.HexColor("#3B82F6") if rng.random() > .5 else colors.HexColor("#F59E0B")); c.setLineWidth(.35 + rng.random() * .9)
                c.setStrokeAlpha(.55); c.line(a[0], a[1], b[0], b[1])
    c.setStrokeAlpha(1)
    cols = [GREEN, BLUE, BLUE, PURPLE, ORANGE]
    for i, L in enumerate(pos):
        for (px, py) in L:
            c.setFillColor(cols[i]); c.setStrokeColor(colors.white); c.setLineWidth(1); c.circle(px, py, 8, fill=1, stroke=1)
    c.setFillColor(colors.white); c.setFont("DV-B", 8)
    for i, t in enumerate(["Input", "Hidden 1", "Hidden 2", "Hidden 3", "Output"]): c.drawCentredString(lx[i], cy + 10, t)
    c.setFont("DV-B", 9); c.drawString(cx + 14, cy + chei - 18, "A deep network: every dot is a neuron, every line a learned weight")
    # three mini cards: CNN / RNN / attention
    sx, sy = 62, 100; cards = [("CNN", BLUE, "filters slide over pixels"), ("RNN · LSTM", GREEN, "a memory carried step to step"), ("Attention", PURPLE, "every token looks at every token")]
    for i, (t, col, sub) in enumerate(cards):
        xx = sx + i * 166
        c.setFillColor(colors.HexColor("#0F2A4D")); c.setStrokeColor(col); c.setLineWidth(1.4); c.roundRect(xx, sy, 156, 90, 8, fill=1, stroke=1)
        c.setFillColor(colors.white); c.setFont("DV-B", 9); c.drawString(xx + 10, sy + 73, t); c.setFont("DV", 7); c.setFillColor(colors.HexColor("#CBD5E1")); c.drawString(xx + 10, sy + 7, sub)
        if i == 0:
            for r in range(5):
                for q in range(5):
                    c.setFillColor(colors.HexColor("#1E3A66") if (r + q) % 2 else colors.HexColor("#27508C")); c.rect(xx + 14 + q * 9, sy + 22 + r * 9, 8, 8, stroke=0, fill=1)
            c.setStrokeColor(ORANGE); c.setLineWidth(1.6); c.rect(xx + 14 + 9, sy + 22 + 9, 27, 27, fill=0, stroke=1)
            c.setFillColor(GREEN); c.rect(xx + 90, sy + 40, 14, 14, stroke=0, fill=1); c.setStrokeColor(colors.white); c.setLineWidth(1); c.line(xx + 66, sy + 47, xx + 88, sy + 47)
        elif i == 1:
            for k in range(4):
                bx = xx + 14 + k * 34; c.setFillColor(GREEN); c.roundRect(bx, sy + 30, 24, 24, 5, fill=1, stroke=0)
                c.setStrokeColor(colors.white); c.setLineWidth(1.2)
                if k < 3: c.line(bx + 24, sy + 42, bx + 34, sy + 42)
                c.line(bx + 12, sy + 54, bx + 12, sy + 64)
        else:
            pts = [(xx + 22 + k * 28, sy + 30) for k in range(5)]; tp = [(xx + 22 + k * 28, sy + 62) for k in range(5)]
            for a in pts:
                for b in tp: c.setStrokeColor(PURPLE); c.setStrokeAlpha(.5); c.setLineWidth(.8); c.line(a[0], a[1], b[0], b[1])
            c.setStrokeAlpha(1)
            for a in pts + tp: c.setFillColor(colors.white); c.circle(a[0], a[1], 3.6, stroke=0, fill=1)
    c.setFillColor(NAVY); c.setStrokeColor(ORANGE); c.setLineWidth(1.5); c.roundRect(W / 2 - 170, 38, 340, 32, 10, fill=1, stroke=1)
    c.setFillColor(colors.white); c.setFont("DV-B", 11); c.drawCentredString(W / 2, 49, "Srinivasa Pusuluri  ·  December 2026 edition")
    c.setFont("DV", 7); c.setFillColor(colors.HexColor("#CBD5E1"))
    c.drawCentredString(W / 2, 22, "Educational guide. Demo numbers come from small PyTorch experiments on synthetic and toy data and illustrate ideas, not benchmarks.")
    c.restoreState()


def later(c, d):
    c.saveState(); pg = c.getPageNumber(); c.setFont("DV", 7.6); c.setFillColor(GREY)
    c.drawString(LM, H - 0.5 * inch, PAGES.get(pg, "")); c.drawRightString(W - RM, H - 0.5 * inch, "Deep Learning Simplified")
    c.setStrokeColor(LINE); c.setLineWidth(.6); c.line(LM, H - 0.58 * inch, W - RM, H - 0.58 * inch); c.drawCentredString(W / 2, 0.45 * inch, f"- {pg} -"); c.restoreState()


S = [PageBreak()]
# ---------------- Welcome ----------------
S += [Mark("welcome"), P('<font size="23" color="#0B1F3A"><b>Welcome! Start Here</b></font>', ParagraphStyle("w", parent=body, leading=28, spaceAfter=6)),
      P("<b>Deep learning</b> is machine learning with many-layered <b>neural networks</b>: the technology behind image recognition, speech, translation, ChatGPT-style chatbots and image generators. "
        "This guide explains <b>how neurons compute, how networks learn by backpropagation, how to keep them from overfitting, and how the big architectures work: CNNs for images, RNNs and LSTMs for sequences, attention and transformers, and generative models</b>. "
        "It is the sequel to <i>ML Simplified</i>, so we keep the house-price example for the basics and add handwritten digits (images) and a memory test (sequences). Every experimental number was produced by code that was run (PyTorch, plus scikit-learn for the classic-ML baselines)."),
      P("Part 1 (chapters 1-4) covers neurons and layers, Part 2 (5-8) learning and training, Part 3 (9-10) CNNs, Part 4 (11-14) sequences, attention and transformers, "
        "Part 5 (15-16) generative models and tools, and Part 6 (17-18) the showdown and wrap-up. Large language models themselves are in <i>LLMs Simplified</i>."), H2("Contents")]
ct = Table([[Paragraph(f"<b>{i+1}</b>", cell), Paragraph(t, cell), Paragraph(str(i + 3), ParagraphStyle("r", parent=cell, alignment=2))] for i, t in enumerate(CH)], colWidths=[28, CW - 60, 32])
ct.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), .4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4)]))
S += [ct, SP(8), P('<font color="#F59E0B" size="10"><b>Look for these boxes as you read:</b></font>', body), SP(2),
      pair("analogy", "An everyday comparison that makes a hard idea easy.", "remember", "The one thing to keep in your head."), SP(5),
      pair("think", "A question to pause on.", "watch", "A common mistake to avoid."), SP(5),
      pair("fun", "A small surprise.", "turn", "A short challenge to try yourself."), PageBreak()]

# ---------------- 1 ----------------
S += chapter(1, CH[0], "what deep learning is, how it differs from classic ML, and the three data types we will meet.")
S += [P("A <b>neural network</b> is a function built from many simple units (<b>neurons</b>) arranged in <b>layers</b>. Each layer transforms its input a little and hands the result on. "
        "<b>Deep</b> learning just means <i>many</i> layers. Early layers learn simple features, later layers combine them into complex ones, and nobody writes those features by hand."), SP(2),
      flow([("Raw input", "pixels, words, numbers"), ("Layer 1", "edges, simple patterns"), ("Layer 2-N", "shapes, parts, meaning"), ("Output", "label, number or new content")], cols=[NAVY, BLUE, PURPLE, GREEN]), SP(6),
      H2("Classic ML versus deep learning"),
      tbl([["", "Classic ML (ML Simplified)", "Deep learning (this guide)"],
           ["Features", "You design them (size, age, school rating)", "The network <b>learns</b> them from raw data"],
           ["Best on", "Small and medium tables (rows and columns)", "Images, audio, text, video, huge datasets"],
           ["Data needed", "Hundreds to thousands of rows", "Thousands to billions of examples"],
           ["Compute", "A laptop CPU is fine", "Often GPUs; training can take hours to months"],
           ["Explainable?", "Often (weights, trees)", "Usually a black box; needs extra tools"],
           ["Typical models", "Linear, trees, forests, boosting", "MLP, CNN, RNN/LSTM, transformers, GANs, diffusion"]], [.16, .38, .46]), SP(6),
      H2("Three kinds of data, three families of networks"),
      tbl([["Data", "Example", "Natural architecture", "Chapter"],
           ["Tables of numbers", "House features → price", "MLP (fully connected network)", "3"],
           ["Images (grids)", "Photo of a house → \"has a garage\"", "CNN (convolutional network)", "9-10"],
           ["Sequences", "Words, sensor readings, price history", "RNN, LSTM, GRU, transformer", "11-14"],
           ["Creating new data", "Generate a house photo", "Autoencoder, GAN, diffusion", "15"]], [.2, .3, .35, .15]), SP(6),
      callout("remember", f"<b>Our experiments.</b> (1) The same 800 synthetic house sales as ML Simplified (600 train, 200 test; gradient boosting scored ${R['ml_gb_rmse']:.1f}k RMSE, linear regression ${R['ml_linear_rmse']:.1f}k). "
              f"(2) The classic 8×8 handwritten-digit images ({R['digits_n']:,} of them: {R['digits_train']:,} train, {R['digits_test']} test). (3) A synthetic memory test for sequence models. All in PyTorch on a laptop CPU, no GPU needed."), SP(6),
      pair("analogy", "Classic ML is a chef following a recipe you wrote (your features). Deep learning is a chef who tastes thousands of dishes and works out the recipe themselves, but needs far more tasting to do it.",
           "remember", "Deep learning shines when the raw data is complex and plentiful (pixels, audio, text). On a small table of house features, boosted trees are often just as good."),
      PageBreak()]

# ---------------- 2 neuron ----------------
S += chapter(2, CH[1], "how one artificial neuron turns inputs into an output using weights, a bias and an activation function.")
S += [P("A neuron does three things: <b>multiply</b> each input by a weight, <b>add</b> everything plus a bias, then pass the total through an <b>activation function</b>. "
        "You already met the first two steps as linear regression in <i>ML Simplified</i>; the activation is the new ingredient."), SP(2),
      callout("remember", "<b>output = activation( w₁×x₁ + w₂×x₂ + ... + b )</b><br/>Weights = importance of each input. Bias = how easily the neuron fires. Activation = the bend that makes networks powerful."), SP(6),
      H2("A worked example (computed in code)"),
      P(f"A neuron prices a house from size (thousands of sqft), age (years) and school quality (0-1). Weights = {wn.tolist()}, bias = {bn:.0f}, inputs = {xn.tolist()}."),
      tbl([["Step", "Calculation", "Result"],
           ["Weighted sum + bias", f"{wn[0]:.0f}×{xn[0]:.1f} + ({wn[1]:.1f})×{xn[1]:.0f} + {wn[2]:.0f}×{xn[2]:.1f} + {bn:.0f}", f"z = {zn:.1f}"],
           ["ReLU activation", "max(0, z)", f"{max(zn, 0):.1f}  (i.e. ${max(zn,0):.1f}k)"],
           ["Sigmoid activation", "1 / (1 + e^(-z))", f"{1/(1+np.exp(-zn)):.3f}  (squashed to 0-1)"]], [.25, .5, .25]), SP(6),
      H2("Why a plain weighted sum is not enough"),
      P("Stack ten layers of purely linear neurons and the whole network is still just <i>one</i> weighted sum: it can only draw straight lines. The <b>non-linear activation</b> after each layer is what lets "
        "a network bend and fold space to fit curves, such as the way price rises steeply with size near a good school but flattens elsewhere."), SP(2),
      tbl([["Part", "Biology (loose analogy)", "In the code"], ["Inputs x", "Signals arriving at dendrites", "A vector of numbers"],
           ["Weights w", "Strength of each connection (synapse)", "Learned numbers"], ["Bias b", "Firing threshold", "One learned number per neuron"],
           ["Activation", "Fire or stay quiet", "ReLU, sigmoid, tanh, GELU..."]], [.2, .45, .35]), SP(6),
      code("import torch.nn as nn\nneuron = nn.Sequential(nn.Linear(3, 1), nn.ReLU())   # 3 weights + 1 bias = 4 parameters"), SP(6),
      pair("analogy", "A neuron is a voter in a committee. Each input has a different vote weight; the bias is the voter's stubbornness; the activation decides whether the vote is loud enough to pass on.",
           "watch", "The brain analogy is only loose inspiration. Artificial neurons are simple maths, and a network's learning (backpropagation) is not how brains learn."), SP(5),
      callout("turn", "Change the bias in the example from 20 to -200. What does ReLU output now? What does that tell you about what a bias does?"),
      PageBreak()]

# ---------------- 3 layers ----------------
S += chapter(3, CH[2], "how neurons stack into layers, what a forward pass is, and how to count a network's parameters.")
S += [P("Put many neurons side by side and you have a <b>layer</b>. Feed the layer's outputs into the next layer and you have a <b>multi-layer perceptron (MLP)</b>, also called a fully connected or dense network. "
        "Running data from input to output is the <b>forward pass</b>; it is what happens every time the network makes a prediction."), SP(2),
      flow([("Input layer", "9 house features"), ("Hidden layer 1", "32 neurons + ReLU"), ("Hidden layer 2", "16 neurons + ReLU"), ("Output layer", "1 number: the price")], cols=[GREEN, BLUE, BLUE, ORANGE]), SP(6),
      H2("Counting parameters"),
      P("Each neuron has one weight per input plus one bias, so a layer going from <i>a</i> inputs to <i>b</i> neurons has <b>a × b + b</b> parameters."),
      tbl([["Network", "Calculation", "Parameters"],
           ["Small house MLP (9 → 32 → 16 → 1)", f"(9×32+32) + (32×16+16) + (16×1+1) = 320 + 528 + 17", f"<b>{R['small_params']:,}</b>"],
           ["Big house MLP (9 → 256 → 256 → 256 → 1)", "three wide hidden layers", f"<b>{R['big_params']:,}</b>"],
           ["Digit MLP (64 → 128 → 64 → 10)", "see chapter 9", f"<b>{D['MLP']['params']:,}</b>"],
           ["Large language models", "same idea, vastly bigger", "billions to trillions"]], [.4, .38, .22]), SP(6),
      H2("Our house-price network, tested"),
      P(f"We standardise the features and the price, then train the small MLP with the Adam optimiser and early stopping (chapters 6-7). Result on the 200 hidden houses: "
        f"<b>RMSE ${R['small_rmse']:.1f}k</b>. For comparison: always guessing the average gives ${R['baseline_rmse']:.0f}k; a single linear neuron gives ${R['nn_linear_rmse']:.1f}k; "
        f"linear regression from ML Simplified gave ${R['ml_linear_rmse']:.1f}k; gradient boosting gave ${R['ml_gb_rmse']:.1f}k. The small network is the best of the five: the hidden layers learned the interactions that straight lines miss."), SP(2),
      tbl([["Why depth helps", "Plain explanation"],
           ["Learns interactions", "School quality matters more for big houses: a hidden neuron can combine size and school into one new feature"],
           ["Learns curves", "Each ReLU adds a bend; many bends approximate any smooth price curve (the <i>universal approximation</i> idea)"],
           ["Reuses features", "Later layers build on earlier ones, like words → phrases → sentences"]], [.25, .75]), SP(6),
      pair("analogy", "An assembly line. Each layer is a station that adds a little processing: raw metal (house facts) goes in, a finished price comes out, and each station's settings are the weights.",
           "think", "A network with 134,401 parameters trained on only 600 houses. What could go wrong? (Chapter 7 answers this.)"), SP(5),
      callout("fun", f"Here the small MLP (${R['small_rmse']:.1f}k) roughly tied gradient boosting (${R['ml_gb_rmse']:.1f}k; one run, so the gap is within noise), helped by the mostly smooth formulas behind our synthetic prices. On messy real-world tables, boosting often matches or beats an MLP with far less tuning. Deep learning's biggest wins are on images, sound and text."),
      PageBreak()]

# ---------------- 4 activations ----------------
S += chapter(4, CH[3], "the activation functions in use today, and why the wrong choice makes deep networks stop learning.")
S += img("fig_act.png", CW, "Left: five activation functions. Middle: their slopes. Right: gradient size in each layer of a 10-layer network at the start of training (tested).")
S += [tbl([["Activation", "Formula (idea)", "Output range", "Use it for", "Watch out"],
           ["Sigmoid", "1 / (1 + e^-z)", "0 to 1", "Output layer for yes/no probability", "Slope ≤ 0.25: gradients shrink fast in deep nets"],
           ["Tanh", "(e^z - e^-z) / (e^z + e^-z)", "-1 to 1", "Inside LSTM/GRU (candidate memory, cell output)", "Also saturates at the ends"],
           ["ReLU", "max(0, z)", "0 to ∞", "Default for hidden layers", "\"Dying ReLU\": a neuron stuck at 0 never learns"],
           ["Leaky ReLU", "z if z>0 else 0.1z", "-∞ to ∞", "Fix for dying ReLU", "One more setting to pick"],
           ["GELU", "smooth ReLU-like curve", "about -0.17 to ∞", "Transformers", "Slightly slower than ReLU"],
           ["Softmax", "e^zᵢ / Σ e^zⱼ", "0 to 1, sums to 1", "Output layer for many classes (digits 0-9)", "Not for hidden layers (except inside attention)"]], [.12, .22, .15, .25, .26]), SP(6),
      H2("The vanishing-gradient problem"),
      P(f"During learning, each layer's gradient is multiplied by the activation's slope on the way back. Sigmoid's slope is at most 0.25, so after many layers the signal almost disappears. "
        f"In our 10-layer test the first layer's gradient was <b>{R['vg_sigmoid_first']:.1e}</b> (a few billionths) with sigmoid, against <b>{R['vg_sigmoid_last']:.2f}</b> in the last layer: the early layers <i>barely learn</i>. "
        f"With ReLU and a matching initialisation (He init) the gradients stayed healthy: {R['vg_relu_first']:.2f} in the first layer, {R['vg_relu_last']:.2f} in the last."), SP(2),
      tbl([["Problem", "Cause", "Fixes"],
           ["Vanishing gradients", "Slopes below 1 multiplied many times", "ReLU-family activations, good initialisation, batch norm, residual connections (ResNet), LSTM gates"],
           ["Exploding gradients", "Slopes or weights above 1 multiplied many times", "Gradient clipping, smaller learning rate, careful initialisation"],
           ["Dying ReLU", "A neuron's input is always negative, so its gradient is exactly 0", "Leaky ReLU, lower learning rate"]], [.2, .35, .45]), SP(6),
      pair("analogy", "A whisper passed down a line of ten people. If each person repeats only a quarter of the volume, the last person hears nothing. ReLU keeps the volume at full strength wherever the signal is positive.",
           "remember", "Default recipe: ReLU (or GELU) in hidden layers; sigmoid for a yes/no output; softmax for many-class output; no activation (a plain number) for a price."),
      PageBreak()]

# ---------------- 5 loss & backprop ----------------
S += chapter(5, CH[4], "how a network measures its error, and how backpropagation works out which weight to blame.")
S += [P("Training needs two things: a <b>loss</b> (a single number for how wrong the network is) and a way to compute <b>how each weight changes that loss</b> (the gradient). "
        "<b>Backpropagation</b> computes every gradient efficiently by applying the chain rule from the output back to the input."), SP(2),
      tbl([["Task", "Output layer", "Loss function", "House / digit example"],
           ["Regression", "1 neuron, no activation", "Mean squared error (MSE) or MAE", "Predict the price"],
           ["Yes/no", "1 neuron + sigmoid", "Binary cross-entropy", "Is the house above the median price?"],
           ["Many classes", "N neurons + softmax", "Cross-entropy", "Which digit, 0-9?"]], [.17, .26, .3, .27]), SP(5),
      H2("Backpropagation by hand: a 2-input, 1-hidden-neuron network"),
      P(f"Input x = {x.tolist()} (size in 1,000 sqft, bathrooms). Target price = {y_t} (that is $300k). Start: w = {w1.tolist()}, b = {b1}, output weight v = {v}, output bias c = {c0}."),
      tbl([["Direction", "Step", "Value"],
           ["Forward", "z = w·x + b → h = ReLU(z)", f"z = {z1:.2f}, h = {h:.2f}"],
           ["Forward", "prediction ŷ = v×h + c", f"ŷ = {yh:.3f}"],
           ["Forward", "loss = (ŷ - target)²", f"{L0:.4f}"],
           ["Backward", "∂loss/∂ŷ = 2(ŷ - target)", f"{dy:.3f}"],
           ["Backward", "∂loss/∂v = ∂loss/∂ŷ × h;  ∂loss/∂h = ∂loss/∂ŷ × v", f"{dv:.3f};  {dh:.3f}"],
           ["Backward", "ReLU slope is 1 (z > 0), so ∂loss/∂w = ∂loss/∂h × x", f"[{dw[0]:.3f}, {dw[1]:.3f}]"],
           ["Update", f"every parameter -= {lr0} × its gradient (∂loss/∂b = {db:.3f}, ∂loss/∂c = {dc:.3f})", f"w = [{w1n[0]:.3f}, {w1n[1]:.3f}], b = {b1n:.3f}, v = {vn:.3f}, c = {cn:.3f}"],
           ["Check", "forward pass again with new weights", f"ŷ = {yh2:.3f}, loss = {L1:.4f}"]], [.14, .6, .26]), SP(4),
      P(f"<b>One update cut the loss from {L0:.2f} to {L1:.2f}</b> (it even overshot the target slightly, {yh2:.2f} against {y_t}, a hint that 0.05 is a big step). We checked the gradient against a numerical estimate (nudge a weight by 0.000001 and re-measure): they agree. Real networks do exactly this with millions of weights, automatically.", body), SP(2),
      tbl([["Idea", "What it means"], ["Chain rule", "A weight's effect on the loss = the product of the slopes along the path from that weight to the output"],
           ["Autograd", "PyTorch records the forward calculations, then runs this backward pass for you with <font face='DVM'>loss.backward()</font>"],
           ["Reuse", "Backprop shares work between weights, so it costs only about as much as 2-3 forward passes"]], [.2, .8]), SP(5),
      pair("analogy", "A team misses a deadline. Backpropagation walks backward from the final failure and assigns each person a share of the blame, proportional to how much their step affected the result.",
           "remember", "Forward pass = predict. Loss = how wrong. Backward pass = which weights to blame. Update = nudge each weight against its blame. Repeat."), SP(4),
      callout("watch", "Backprop needs every step to have a slope. A hard yes/no step function has slope 0 almost everywhere, so networks use activations with useful slopes (ReLU, sigmoid, GELU) instead."),
      PageBreak()]

# ---------------- 6 optimizers ----------------
o = R["opt"]
S += chapter(6, CH[5], "gradient descent in practice: mini-batches, epochs, momentum, Adam and the learning rate.")
S += [P("Computing the gradient on all the data for every step is slow, so we use <b>mini-batches</b>: small random groups (for example 32 houses). One pass through all the data is an <b>epoch</b>. "
        "The <b>optimizer</b> decides how to turn gradients into weight changes.")]
S += img("fig_opt.png", CW, "Left: the same house network trained with three optimisers. Right: Adam with a tiny, a good and a huge learning rate (tested, 60 epochs).")
S += [tbl([["Optimizer", "Idea", "Training loss after 5 / 20 / 60 epochs (ours)"],
           ["SGD", "Step opposite the gradient: w -= lr × g", f"{o['SGD']['loss_ep5']:.3f} / {o['SGD']['loss_ep20']:.3f} / {o['SGD']['loss_ep60']:.3f}"],
           ["SGD + momentum", "Keep a running average of gradients, like a rolling ball", f"{o['SGD + momentum']['loss_ep5']:.3f} / {o['SGD + momentum']['loss_ep20']:.3f} / {o['SGD + momentum']['loss_ep60']:.3f}"],
           ["Adam", "Momentum plus a separate adaptive step size for each weight", f"{o['Adam']['loss_ep5']:.3f} / {o['Adam']['loss_ep20']:.3f} / {o['Adam']['loss_ep60']:.3f}"]], [.2, .46, .34]), SP(4),
      P("Momentum and Adam both reached low loss faster than plain SGD. Adam is the usual default: it works well with little tuning. Lower <i>training</i> loss is not always better, though; see chapter 7."), SP(2),
      tbl([["Term", "Meaning", "Typical values"], ["Learning rate", "How big each step is. The most important setting",
                                                    f"Adam: 0.001-0.003; SGD: 0.01-0.1. Ours: lr 0.0001 ended at loss {R['adam_lr_0.0001']:.2f}, 0.005 at {R['adam_lr_0.005']:.3f}, 0.3 at {R['adam_lr_0.3']:.2f} (failed)"],
           ["Batch size", "Examples per step. Small = noisy but regularising; large = smooth but needs memory", "16-256"],
           ["Epoch", "One full pass over the training data", "10-1000"],
           ["LR schedule", "Shrink the learning rate over time (step decay, cosine, warm-up)", "Big steps early, tiny steps late"]], [.17, .43, .4]), SP(5),
      H2("The training loop (the same for every network)"),
      code("for epoch in range(epochs):\n    for xb, yb in loader:                  # mini-batches\n        optimizer.zero_grad()              # clear old gradients\n"
           "        loss = loss_fn(model(xb), yb)      # forward pass + loss\n        loss.backward()                    # backpropagation\n        optimizer.step()                   # update the weights"), SP(5),
      pair("analogy", "Hiking down in fog. SGD feels the slope and steps. Momentum is a heavy ball that keeps rolling through small bumps. Adam is a hiker who takes small careful steps on steep, noisy ground and bigger ones on gentle slopes.",
           "watch", "Learning rate too high: the loss bounces or explodes (as in the red lr = 0.3 curve on the right). Too low: it crawls. If training looks broken, check the learning rate first."),
      PageBreak()]

# ---------------- 7 overfitting ----------------
S += chapter(7, CH[6], "why big networks memorise, and the deep-learning toolkit: dropout, weight decay, early stopping, augmentation.")
S += [P(f"Deep networks have enormous capacity. Our big house network has <b>{R['big_params']:,}</b> parameters for just 600 training houses, so it can memorise them. Below we trained it with no safeguards, then with three.")]
S += img("fig_house.png", CW, "Left: unprotected big net (dashed line = best validation epoch). Middle: the same net with dropout, weight decay and early stopping. Right: test RMSE (tested).")
S += [P(f"<b>What happened:</b> the unprotected net drove training loss to {R['big_train_loss_final']:.4f} while validation loss, which bottomed at {R['big_val_loss_best']:.3f} around epoch {R['big_best_epoch']}, climbed back to {R['big_val_loss_final']:.3f}: classic overfitting (see ML Simplified, chapter 5). "
        f"With the safeguards, early stopping kept the weights from its best epoch ({R['reg_best_epoch']}) and scored RMSE <b>${R['reg_rmse']:.1f}k</b> against ${R['big_final_rmse']:.1f}k unprotected. Simply keeping the unprotected net's best-epoch weights (early stopping alone) gave ${R['big_early_stop_rmse']:.1f}k too. Gradient boosting scored ${R['ml_gb_rmse']:.1f}k, with less tuning.", body), SP(2),
      tbl([["Technique", "How it works", "In PyTorch"],
           ["Early stopping", "Stop when validation loss stops improving; keep the best weights", "Track validation loss; save the best state"],
           ["Dropout", "Randomly switch off a fraction of neurons each step, so none can be relied on alone. Off at prediction time", "<font face='DVM'>nn.Dropout(0.2)</font>"],
           ["Weight decay (L2)", "Penalise large weights (the Ridge idea from ML Simplified)", "<font face='DVM'>Adam(..., weight_decay=1e-3)</font>"],
           ["Data augmentation", "Make extra training examples by flipping, shifting, cropping, adding noise", "<font face='DVM'>torchvision.transforms</font>"],
           ["More data", "The best cure of all", "Collect, label, or generate"],
           ["Smaller network", "Fewer parameters, less to memorise", "Fewer layers/neurons"],
           ["Batch norm", "Normalise each layer's inputs: steadier training and a mild regularising effect", "<font face='DVM'>nn.BatchNorm1d(n)</font>"],
           ["Transfer learning", "Start from a network pre-trained on huge data (chapter 10)", "Load pretrained weights"]], [.2, .5, .3]), SP(5),
      pair("analogy", "Dropout is a sports team where random players sit out every practice. No one star can carry the game, so everyone learns to contribute, and the team is stronger on game day.",
           "remember", "The overfitting rules are the same as classic ML: training error always falls; only validation error tells the truth. Deep nets just overfit faster, so safeguards are not optional."), SP(4),
      callout("watch", "Call <font face='DVM'>model.eval()</font> before predicting and <font face='DVM'>model.train()</font> before training. Forgetting this leaves dropout and batch norm in the wrong mode and silently ruins your results."),
      PageBreak()]

# ---------------- 8 practice ----------------
S += chapter(8, CH[7], "the practical habits that decide whether a network trains well: preparing data, initialising, tuning, debugging.")
S += [H2("Before training"),
      tbl([["Step", "Why", "How"],
           ["Scale the inputs", "Features on wildly different scales make the loss landscape stretched and slow", "Standardise (mean 0, spread 1). We scaled house features and price"],
           ["Split properly", "Honest evaluation", "Train / validation / test; never tune on the test set"],
           ["Encode categories", "Networks need numbers", "One-hot, or learned embeddings (chapter 13)"],
           ["Shuffle", "Avoid order effects", "<font face='DVM'>DataLoader(shuffle=True)</font>"],
           ["Start small", "Prove the code works", "First overfit 20 examples: loss should go to ~0"]], [.2, .4, .4]), SP(5),
      H2("Initialisation and normalisation"),
      P("Starting weights matter. All zeros leaves every neuron identical. Too large explodes, too small vanishes. <b>Xavier/Glorot</b> init suits sigmoid and tanh; <b>He/Kaiming</b> init suits ReLU (see the vanishing-gradient test in chapter 4). "
        "<b>Batch normalisation</b> and <b>layer normalisation</b> re-centre each layer's activations so training is faster and more stable; transformers use layer norm. <b>Residual (skip) connections</b> add a layer's input to its output, giving gradients a shortcut."), SP(3),
      H2("Hyperparameters to tune, in order of importance"),
      tbl([["Setting", "Try first", "Tip"],
           ["Learning rate", "1e-3 for Adam", "Try ×3 and ÷3 steps; plot loss"],
           ["Architecture size", "2-3 hidden layers of 64-256", "Start small, grow only if underfitting"],
           ["Batch size", "32-128", "Larger batches may need a higher learning rate"],
           ["Regularisation", "Dropout 0.1-0.5, weight decay 1e-4 to 1e-2", "Raise it when validation loss climbs"],
           ["Epochs", "Many, with early stopping", "Let validation loss decide"]], [.22, .38, .4]), SP(5),
      H2("When training goes wrong"),
      tbl([["Symptom", "Likely cause", "Try"],
           ["Loss is NaN or explodes", "Learning rate too high; bad inputs", "Lower the learning rate; clip gradients; check for NaN data"],
           ["Loss never decreases", "Learning rate too low, bug, or wrong loss", "Overfit a tiny batch; check labels and output activation"],
           ["Train good, validation bad", "Overfitting", "Chapter 7 toolkit"],
           ["Train and validation both bad", "Underfitting or too little training", "Bigger network, train longer, better features"],
           ["Results change every run", "Random seeds", "Set seeds; compare over several runs, as we did for sequences"]], [.27, .33, .4]), SP(5),
      pair("analogy", "Training a network is tuning a car engine: the parts (architecture) matter, but so do fuel quality (clean scaled data), the starter (initialisation) and the dashboard (loss curves) that tells you what is wrong.",
           "remember", "Most training failures are boring: unscaled inputs, a bad learning rate, mixed-up labels, or train/eval mode. Check these before blaming the architecture."), SP(4),
      callout("turn", "Take the small MLP from chapter 3 and train it first on just 20 houses for 200 epochs. If the loss does not approach zero, you have a bug."),
      PageBreak()]

# ---------------- 9 CNN I ----------------
S += chapter(9, CH[8], "how convolutional networks see images: filters that slide, feature maps, and pooling.")
S += [P("A 64-pixel digit fed into an MLP is just a flat list of numbers: the network has no idea which pixels are neighbours. A <b>convolutional neural network (CNN)</b> keeps the grid. "
        "It slides small <b>filters</b> (for example 3×3) across the image; at each spot the filter computes a weighted sum, so the same few weights detect the same pattern (an edge, a curve) <i>anywhere</i> in the picture."), SP(2),
      flow([("Image", "8×8 pixels"), ("Convolution", "filters slide, make feature maps"), ("ReLU", "keep positive responses"), ("Pooling", "shrink, keep the strongest"), ("Repeat", "deeper = more complex"), ("Dense + softmax", "10 digit scores")],
           cols=[NAVY, BLUE, GREEN, ORANGE, PURPLE, RED]), SP(5)]
S += img("fig_cnn.png", CW, "Left: sample digits and the eight 3×3 filters our CNN learned. Right: test accuracy, normal and with the image shifted one pixel (tested).")
S += [tbl([["Model (digits, 1,347 train / 450 test)", "Parameters", "Test accuracy", "Test, shifted 1 px"],
           ["Logistic regression (classic ML)", "650", pc(R["digits_logreg"]), "n/a"],
           ["MLP 64 → 128 → 64 → 10", f"{D['MLP']['params']:,}", pc(D["MLP"]["test"]), pc(D["MLP"]["shifted"])],
           ["CNN (2 conv layers + dense)", f"{D['CNN']['params']:,}", pc(D["CNN"]["test"]), pc(D["CNN"]["shifted"])],
           ["Same CNN trained with shift augmentation", f"{D['CNN + shift augmentation']['params']:,}", pc(D["CNN + shift augmentation"]["test"]), f"<b>{pc(D['CNN + shift augmentation']['shifted'])}</b>"]], [.4, .16, .2, .24]), SP(4),
      P(f"<b>Reading the table.</b> The CNN matched the MLP with about <b>{D['MLP']['params']/D['CNN']['params']:.0f}× fewer parameters</b> because one filter is reused at every position (<i>weight sharing</i>). "
        "On these tiny, centred 8×8 images the accuracy gap is small. Shifting every test image by one pixel wrecked both models, since convolution plus pooling is only <i>partly</i> shift-tolerant; "
        f"training with shifted copies (augmentation) restored accuracy to {pc(D['CNN + shift augmentation']['shifted'])}."), SP(2),
      tbl([["Building block", "What it does", "Key settings"],
           ["Convolution", "Slides a filter; output is a feature map showing where the pattern appears", "Filter size (3×3), number of filters, stride, padding"],
           ["Pooling", "Shrinks the map: max-pool keeps the strongest response in each 2×2 patch", "Pool size, max or average"],
           ["Stride / padding", "Step size of the slide / border of zeros so edges are not lost", "Stride 1-2, padding \"same\""],
           ["Flatten + dense", "Turns the final maps into a vector and scores each class", "Output units = classes"]], [.2, .5, .3]), SP(5),
      pair("analogy", "A detective with a magnifying glass sweeping across a photo. The same lens (filter) looks for the same clue (an edge) everywhere. Early lenses find edges; later ones, built from them, find eyes, wheels, digits.",
           "remember", "CNNs exploit two facts about images: nearby pixels belong together (local filters) and a pattern means the same thing wherever it appears (weight sharing)."),
      PageBreak()]

# ---------------- 10 CNN II ----------------
S += chapter(10, CH[9], "the landmark CNN designs, why ResNet's shortcut mattered, and how transfer learning saves months of training.")
S += [P("Since LeNet in 1998, and especially since 2012, bigger and cleverer CNNs have each solved a limit of the one before. The ideas, not the exact numbers, are what to remember."), SP(2),
      tbl([["Model", "Year", "Key idea", "Why it mattered"],
           ["LeNet-5", "1998", "Conv → pool → conv → pool → dense, for digits", "Proved CNNs work (our digit network is its tiny cousin)"],
           ["AlexNet", "2012", "Deep CNN + ReLU + dropout + GPUs", "Won ImageNet by a wide margin and started the deep-learning boom"],
           ["VGG", "2014", "Many stacked 3×3 filters", "Simple and deep, but heavy (over 100M parameters)"],
           ["Inception / GoogLeNet", "2014", "Parallel filters of different sizes in one block", "More accuracy per parameter"],
           ["ResNet", "2015", "<b>Skip connections</b>: output = layer(x) + x", "Made 50-150+ layer networks trainable by giving gradients a shortcut path"],
           ["EfficientNet / ConvNeXt", "2019+", "Scale depth, width and resolution together; modernised design", "Strong accuracy at lower compute"],
           ["Vision Transformer (ViT)", "2020", "Cut the image into patches, process with a transformer (chapter 14)", "Rivals CNNs when trained on huge data"]], [.2, .09, .37, .34]), SP(6),
      H2("Beyond classification: what CNNs can do"),
      tbl([["Task", "Output", "Example"], ["Classification", "One label per image", "Digit 7; cat vs dog"],
           ["Object detection", "Boxes + labels", "Find every car in a street photo (YOLO, Faster R-CNN)"],
           ["Segmentation", "A label for every pixel", "Outline the house in a satellite photo (U-Net)"],
           ["Regression from images", "A number", "Estimate house price from a photo or satellite image"]], [.25, .25, .5]), SP(6),
      H2("Transfer learning: do not start from zero"),
      P("Training a big CNN from scratch needs millions of images. But the early layers learn <b>universal</b> features (edges, textures) that are useful for almost any picture. "
        "So we download a network <i>pre-trained</i> on a giant dataset, keep its early layers, and train only a small new final layer on our own few hundred images."),
      tbl([["Approach", "What you train", "Data needed", "When"],
           ["Feature extraction", "Only a new final layer; everything else frozen", "Hundreds of images", "Little data, similar to the original"],
           ["Fine-tuning", "New layer first, then unfreeze and train all layers gently (small learning rate)", "Thousands", "More data or a different domain"],
           ["From scratch", "Everything", "Millions", "Unusual data, or you need a custom design"]], [.2, .4, .15, .25]), SP(5),
      code("import torch, torchvision\nmodel = torchvision.models.resnet18(weights=\"DEFAULT\")      # pre-trained on ImageNet\nfor p in model.parameters(): p.requires_grad = False       # freeze\n"
           "model.fc = torch.nn.Linear(512, 2)                          # new head: e.g. \"has a garage\" yes/no"), SP(2),
      P("<i>This snippet is shown for illustration; it downloads weights, so it was not run in our offline experiments.</i>", small), SP(4),
      pair("analogy", "Hiring an experienced chef for your restaurant: they already know knife skills and heat control (early layers), so you only teach your own menu (the final layer) instead of training a beginner from scratch.",
           "remember", "ResNet's shortcut gives gradients a highway back through the network. The same trick appears in transformers, so it is one of the most important ideas in modern deep learning."),
      PageBreak()]

# ---------------- 11 RNN ----------------
S += chapter(11, CH[10], "how recurrent networks read sequences one step at a time, and why plain RNNs forget.")
S += [P("Some data comes in order: words in a sentence, daily sensor readings, a house's price history. An MLP or CNN sees a fixed-size input; a <b>recurrent neural network (RNN)</b> reads a sequence "
        "<b>one step at a time</b> and carries a <b>hidden state</b>, a running summary of everything so far, from each step to the next. The <i>same</i> weights are reused at every step."), SP(2),
      flow([("Step 1", "read x₁, update hidden state h₁"), ("Step 2", "read x₂ + h₁ → h₂"), ("Step 3", "read x₃ + h₂ → h₃"), ("...", "repeat for every item"), ("Output", "prediction from the last h (or every h)")], cols=[BLUE, BLUE, BLUE, GREY, GREEN]), SP(5),
      callout("remember", "<b>hₜ = tanh( W·xₜ + U·hₜ₋₁ + b )</b>   The new memory mixes the new input with the old memory, using the same W, U and b at every step."), SP(5),
      H2("Where RNNs are used"),
      tbl([["Pattern", "Example"], ["Many → one", "Read a sentence, output its sentiment; read a month of sales, output a forecast"],
           ["One → many", "Image → caption of several words"], ["Many → many (aligned)", "Label every word of a sentence (noun, verb...)"],
           ["Many → many (different lengths)", "Translate a sentence: encoder-decoder (chapter 13)"]], [.3, .7]), SP(5)]
S += img("fig_seq.png", CW, "Left: accuracy at remembering the first item of a sequence as it gets longer (mean of 2 runs; chance is 17%). Right: how much learning signal reaches each time step in an untrained model (tested).")
S += [P(f"<b>The vanishing-gradient problem again.</b> To learn, an RNN uses <i>backpropagation through time</i>: the gradient travels back through every step, multiplied at each one. "
        f"In our untrained 30-step test the gradient reaching the <i>first</i> step was only <b>{R['grad_first_over_last']['RNN']:.0e}</b> (a few billionths) of the one at the last step for the plain RNN, so it effectively cannot learn long-range links. "
        f"In the memory test the plain RNN scored {S_['RNN'][0]*100:.0f}% at length {Ts[0]}, {S_['RNN'][1]*100:.0f}% at {Ts[1]}, then fell to guessing ({S_['RNN'][2]*100:.0f}% at {Ts[2]}). Fixes are the next chapter."), SP(3),
      pair("analogy", "Reading a novel while keeping a single sticky note of what has happened so far. After each page you rewrite the note. After 300 pages the first chapter's details have been overwritten.",
           "watch", "RNNs process steps one after another, so they cannot be parallelised across a sequence. That slowness is a big reason transformers took over (chapter 14)."),
      PageBreak()]

# ---------------- 12 LSTM / GRU ----------------
S += chapter(12, CH[11], "how gates let LSTM and GRU networks keep important information for hundreds of steps.")
S += [P("The <b>LSTM</b> (Long Short-Term Memory) adds a separate <b>cell state</b>, a conveyor belt of memory that runs through time with only small, controlled edits. "
        "Three learned <b>gates</b> (numbers between 0 and 1 from a sigmoid) decide what to do:"), SP(2),
      flow([("Forget gate", "how much old memory to keep"), ("Input gate", "how much new information to write"), ("Candidate", "the new information (tanh)"), ("Output gate", "how much memory to reveal as hₜ")], cols=[RED, GREEN, BLUE, ORANGE]), SP(5),
      callout("remember", "<b>cₜ = forget × cₜ₋₁ + input × candidate</b> &nbsp;&nbsp; <b>hₜ = output × tanh(cₜ)</b><br/>When the forget gate is near 1, the memory passes through almost untouched, so the gradient does not vanish. That is the whole trick."), SP(5),
      H2("LSTM versus GRU versus plain RNN"),
      tbl([["", "Plain RNN", "LSTM", "GRU"],
           ["Memory", "One hidden state", "Hidden state + cell state", "One hidden state"],
           ["Gates", "None", "3 (forget, input, output)", "2 (update, reset)"],
           ["Parameters (our model, hidden size 32)", f"{R['seq_params']['RNN']:,}", f"{R['seq_params']['LSTM']:,}", f"{R['seq_params']['GRU']:,}"],
           ["Long memory", "Poor", "Strong", "Good (simpler, often similar)"],
           ["Speed", "Fastest", "Slowest of the three", "Between"]], [.3, .22, .26, .22]), SP(5),
      H2("Memory test results (tested)"),
      P("We showed each model a sequence of random digits and asked it, at the very end, for the class of the <b>first</b> digit (6 classes, so guessing gets about 17%). Everything else is distraction. Longer sequences mean longer memory is needed. Each cell is the mean of two training runs."),
      tbl([["Sequence length"] + [str(t) for t in Ts]] + [[k] + [f"{v*100:.0f}%" for v in S_[k]] for k in ("RNN", "GRU", "LSTM", "Attention")], [.2] + [.16] * 5), SP(4),
      P(f"<b>What we saw:</b> the plain RNN dropped to chance by length {Ts[2]} (in an untrained test, the gradient reaching step 1 was {R['grad_first_over_last']['LSTM']*100:.0f}% of the last step's for the LSTM versus {R['grad_first_over_last']['RNN']:.0e} for the RNN); the LSTM stayed strong far longer ({S_['LSTM'][4]*100:.0f}% at length {Ts[4]}); our GRU also fell to chance from length {Ts[2]} with these settings, although in a trial run with a different learning rate it did succeed at length 30. Small tests like this are sensitive to settings and random seeds, so never trust one run. We started the LSTM's forget-gate bias at a positive value (1 in each of PyTorch's two bias vectors, so 2 in total), a standard trick that keeps memory open early in training. "
        "The attention model (chapter 13) never struggled, because it can look at the first position directly."), SP(3),
      pair("analogy", "An LSTM cell is a notebook with a pencil and an eraser. The forget gate decides what to erase, the input gate what to write, and the output gate which lines to read aloud. Important notes survive for pages.",
           "remember", "Use gates to protect memory. Use gradient clipping against exploding gradients. Use GRU when you want a lighter LSTM."),
      PageBreak()]

# ---------------- 13 Embeddings, seq2seq, attention ----------------
S += chapter(13, CH[12], "how words become vectors, how encoder-decoders translate, and how attention fixed the memory bottleneck.")
S += [H2("Embeddings: meaning as numbers"),
      P("Networks need numbers, but words are symbols. An <b>embedding</b> maps each word (or category) to a short vector of learned numbers, so that similar items land close together. "
        "It is just a lookup table whose entries are trained like any other weights. (<i>LLMs Simplified</i> covers tokens in depth.)"),
      tbl([["Encoding", "Example for the word \"garage\"", "Problem / benefit"],
           ["Integer ID", "42", "Implies a false order (is 42 > 41?)"],
           ["One-hot", "[0, 0, ..., 1, ..., 0] (vocabulary-length)", "No notion of similarity; huge"],
           ["Embedding", "[0.2, -1.1, 0.7, ...] (e.g. 64 numbers, learned)", "Small, and similar words (garage, carport) end up near each other"]], [.2, .45, .35]), SP(3),
      H2("Sequence-to-sequence: translating one sequence into another"),
      flow([("Encoder RNN", "reads the whole input sentence"), ("Context vector", "a summary of the sentence"), ("Decoder RNN", "writes the output one word at a time")], cols=[BLUE, ORANGE, GREEN]), SP(3),
      P("The first encoder-decoder models squeezed the entire sentence into <b>one fixed-size vector</b>, a bottleneck that hurt long sentences. <b>Attention</b> removed it."), SP(2),
      H2("Attention: look back at what matters"),
      P("Instead of one summary, the decoder gets to <b>look at every input position</b> and decide how much each matters right now. For each position it computes a score, "
        "turns the scores into weights that sum to 1 (softmax), and takes a weighted average."),
      callout("remember", "<b>Attention(Q, K, V) = softmax( Q·Kᵀ / √d ) · V</b> &nbsp;(d = length of each key vector)<br/>Query Q = what I am looking for. Keys K = what each position offers. Values V = the content to retrieve. Matching queries to keys decides how much of each value to blend in."), SP(4),
      tbl([["Version", "Where Q, K, V come from", "Used for"],
           ["Cross-attention", "Q from the decoder; K and V from the encoder", "Translation: while writing a word, look at the source words"],
           ["Self-attention", "Q, K, V all from the same sequence", "Every word looks at every other word in its sentence"],
           ["Multi-head", "Several attention \"views\" in parallel", "Different heads track grammar, meaning, position..."]], [.2, .4, .4]), SP(4),
      P(f"<b>Tested payoff:</b> in the memory test, a one-layer self-attention model with position embeddings scored <b>{S_['Attention'][4]*100:.0f}%</b> at length {Ts[4]}, where the plain RNN was at chance, because attention connects the last position to the first in a single step instead of 60 fragile steps. "
        f"It also costs more: {R['seq_params']['Attention']:,} parameters at length 60 against {R['seq_params']['LSTM']:,} for the LSTM, and attention compares every pair of positions, so its cost grows with the square of the length."), SP(4),
      pair("analogy", "Translating a long paragraph. The old way: read it all, close the book, translate from memory. Attention: keep the book open and glance back at the exact sentence you need for each word you write.",
           "think", "In \"The house that Maria bought last spring is big\", which earlier word should \"is\" attend to most to choose the right verb form?"),
      PageBreak()]

# ---------------- 14 Transformers ----------------
S += chapter(14, CH[13], "the architecture behind modern language and vision models: attention blocks, stacked and scaled.")
S += [P("The 2017 paper <i>Attention Is All You Need</i> dropped recurrence completely. A <b>transformer</b> processes all positions <b>at once</b> using self-attention, which makes it easy to parallelise across thousands of GPUs and "
        "to connect distant words directly. This is the engine inside GPT, Claude, Gemini and BERT. (<i>LLMs Simplified</i> goes deeper on language models.)"), SP(2),
      flow([("Embed + position", "word vectors plus order information"), ("Self-attention", "each token gathers context"), ("Add + norm", "residual shortcut, layer norm"), ("Feed-forward", "a small MLP per token"), ("Repeat N times", "12 to 100+ blocks"), ("Output head", "next word, class, ...")],
           cols=[NAVY, PURPLE, GREY, BLUE, ORANGE, GREEN]), SP(6),
      H2("Why transformers beat RNNs"),
      tbl([["", "RNN / LSTM", "Transformer"],
           ["Processing", "One step after another (sequential)", "All positions in parallel"],
           ["Link between far-apart items", "Many fragile steps (memory can fade)", "Direct, one attention step"],
           ["Training speed on GPUs", "Slow (cannot parallelise over time)", "Fast"],
           ["Cost with sequence length n", "Grows linearly (n)", "Attention grows with n² (a known limit)"],
           ["Order information", "Built in by reading in order", "Must be added: positional embeddings"]], [.3, .35, .35]), SP(5),
      H2("Three transformer families"),
      tbl([["Type", "Sees", "Trained to", "Examples", "Good for"],
           ["Encoder-only", "Whole input, both directions", "Fill in masked words", "BERT", "Classification, search, understanding"],
           ["Decoder-only", "Only earlier tokens", "Predict the next token", "GPT, Claude, Llama", "Chatbots, writing, code"],
           ["Encoder-decoder", "Input, then writes output", "Translate / summarise", "T5, original transformer", "Translation, summarisation"],
           ["Vision transformer", "Image patches as tokens", "Classify images", "ViT", "Images at large scale"]], [.17, .22, .22, .18, .21]), SP(5),
      H2("Ingredients worth knowing"),
      tbl([["Piece", "Role"], ["Positional encoding", "Tells the model where each token is (attention alone ignores order)"],
           ["Causal mask", "In decoders, hides future tokens so the model cannot cheat when predicting the next one"],
           ["Layer norm + residuals", "Keep very deep stacks trainable (the ResNet idea, chapter 10)"],
           ["Pre-training + fine-tuning", "Learn language from huge text once; adapt to a task with little data (transfer learning, chapter 10)"],
           ["Scaling", "More data, parameters and compute keep improving results (scaling laws), which is why models grew from millions to trillions of parameters"]], [.28, .72]), SP(5),
      pair("analogy", "A meeting where everyone can hear everyone at once and a note-taker (attention) highlights who is most relevant to each person's question. An RNN is a game of telephone down a line.",
           "remember", "Transformer = embeddings + (self-attention + feed-forward) × N, with residual shortcuts and normalisation. Everything else is scale and training recipe."), SP(4),
      callout("fun", "Self-attention scores every pair of positions: 1,000 tokens means a million pairs, and 100,000 tokens means ten billion. Making long context cheap is an active research area."),
      PageBreak()]

# ---------------- 15 Generative ----------------
S += chapter(15, CH[14], "networks that create: autoencoders, GANs and diffusion models.")
S += [P("So far networks <i>recognised</i> or <i>predicted</i>. <b>Generative</b> models learn what the data looks like so they can produce new examples: faces, music, text, house-listing photos."), SP(2),
      H2("Autoencoders: squeeze, then rebuild"),
      P(f"An <b>autoencoder</b> has an <b>encoder</b> that compresses the input to a few numbers (the <i>bottleneck</i> or latent code) and a <b>decoder</b> that rebuilds the input from them. The loss is the reconstruction error, and no labels are needed. "
        f"We squeezed each 64-pixel digit into <b>8 numbers</b> ({R['ae_ratio']:.0f}× smaller). Reconstruction error (MSE) on unseen digits: <b>autoencoder {R['ae_mse']:.4f}</b> versus <b>PCA with 8 components {R['pca8_mse']:.4f}</b>, "
        "a little better, because the network can learn curved patterns while PCA can only project onto a flat (linear) surface.")]
S += img("fig_ae.png", CW * .72, "Top: original test digits. Middle: rebuilt by the autoencoder from 8 numbers. Bottom: rebuilt by PCA from 8 numbers (tested).")
S += [tbl([["Family", "Core idea", "Strengths", "Weak spots"],
           ["Autoencoder", "Compress → rebuild", "Compression, denoising, anomaly detection (bad rebuild = unusual input)", "Plain version makes blurry new samples"],
           ["VAE (variational)", "Autoencoder with a smooth, random latent space so you can sample new items", "Stable training; smooth interpolation", "Samples are often soft"],
           ["GAN", "A <b>generator</b> forges samples; a <b>discriminator</b> tries to spot forgeries; both improve by competing", "Very sharp images", "Hard to train (instability, mode collapse)"],
           ["Diffusion", "Learn to remove noise a little at a time; generate by starting from pure noise and denoising step by step", "Top image/video quality; stable training (Stable Diffusion, DALL·E 2/3)", "Slow: many denoising steps"],
           ["Autoregressive (LLMs)", "Predict the next token, repeatedly (chapter 14)", "Text, code, audio", "Sequential generation"]], [.17, .38, .25, .2]), SP(4),
      P("<i>GANs and diffusion are described here, not run: training them needs far more compute than our laptop demos.</i>", small), SP(4),
      pair("analogy", "A GAN is a forger and an art detective locked in a contest. Each time the detective catches a fake, the forger improves; each time a fake slips through, the detective sharpens. Eventually the fakes are hard to tell apart.",
           "remember", "Autoencoders learn <i>compressed codes</i>, GANs learn by <i>competition</i>, diffusion learns by <i>denoising</i>. All three learn the shape of the data without needing labels."),
      PageBreak()]

# ---------------- 16 Frameworks ----------------
S += chapter(16, CH[15], "the tools: tensors, PyTorch and friends, GPUs, and a complete training script.")
S += [P("A <b>tensor</b> is a grid of numbers with any number of dimensions (a vector is 1-D, a table 2-D, a colour image 3-D, a batch of images 4-D). Frameworks give you fast tensors, automatic gradients and ready-made layers."), SP(2),
      tbl([["Tool", "What it is", "Notes"],
           ["PyTorch", "The most popular research and production framework", "Used for all demos in this guide; flexible, Pythonic"],
           ["TensorFlow / Keras", "Google's framework; Keras is a friendly layer API on top", "Strong deployment tools (TF Lite, TF Serving)"],
           ["JAX", "NumPy-style code with autograd and compilation", "Popular for large-scale research"],
           ["Hugging Face", "Hub of pre-trained models and datasets, plus libraries", "The usual way to use transformers"],
           ["scikit-learn", "Classic ML (ML Simplified)", "Preprocessing, metrics, baselines"],
           ["ONNX", "A common file format for trained models", "Move between frameworks and devices"]], [.2, .45, .35]), SP(5),
      H2("A complete, minimal PyTorch script (the house network)"),
      code("import torch, torch.nn as nn\n\nmodel = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))\n"
           "opt = torch.optim.Adam(model.parameters(), lr=5e-3)\nloss_fn = nn.MSELoss()\n\nfor epoch in range(300):\n    model.train()\n    opt.zero_grad()\n"
           "    loss = loss_fn(model(X_train), y_train)   # forward pass\n    loss.backward()                           # backpropagation\n    opt.step()                                # update weights\n\n"
           "model.eval()                                   # switch off dropout / batch-norm updates\nwith torch.no_grad():                          # no gradients needed to predict\n    price = model(X_new)\n"
           "torch.save(model.state_dict(), \"house.pt\")   # keep the learned weights"), SP(5),
      H2("Hardware and practical costs"),
      tbl([["Resource", "Why it matters", "Rule of thumb"],
           ["GPU / TPU", "Thousands of cores do the matrix maths of layers in parallel: often 10-100× faster than a CPU for big networks", "Move model and data with <font face='DVM'>.to(\"cuda\")</font>"],
           ["Memory (VRAM)", "Holds weights, activations and gradients", "Big models and batches need lots; reduce batch size if you run out"],
           ["Mixed precision", "Use 16-bit numbers for speed and memory", "A few extra lines; often 2× faster"],
           ["Our demos", "Tiny networks and data", f"All experiments in this guide ran in about {R['runtime_s']:.0f} seconds on one laptop CPU thread"]], [.2, .5, .3]), SP(5),
      H2("Deployment checklist"),
      P("Save the weights; record the exact preprocessing (scalers!); test in <font face='DVM'>eval()</font> mode; monitor predictions in production for drift; and consider smaller or <b>quantised</b> models for phones and servers."), SP(4),
      pair("analogy", "PyTorch is a well-stocked kitchen: tensors are ingredients, layers are appliances, autograd is a sous-chef who tracks every step so the recipe can be corrected afterwards.",
           "watch", "Forgetting <font face='DVM'>optimizer.zero_grad()</font> makes gradients pile up across batches, and forgetting <font face='DVM'>torch.no_grad()</font> at prediction time wastes memory."),
      PageBreak()]

# ---------------- 17 Showdown ----------------
S += chapter(17, CH[16], "all the architectures side by side, what each is good at, and how to choose for your problem.")
S += [P("Putting the guide's measured results together (small, honest experiments: they illustrate behaviour, they are not benchmarks):"), SP(2),
      tbl([["Problem", "Candidates tested", "Result", "Lesson"],
           ["House price (table, 600 rows)", "Linear / small MLP / big MLP / boosting", f"RMSE: linear ${R['ml_linear_rmse']:.0f}k, <b>small MLP ${R['small_rmse']:.0f}k</b>, big MLP unprotected ${R['big_final_rmse']:.0f}k, protected ${R['reg_rmse']:.0f}k, gradient boosting ${R['ml_gb_rmse']:.0f}k",
            "A small MLP matched boosting on mostly smooth synthetic data; real messy tables often favour boosting; the unprotected big net overfit"],
           ["Digits (8×8 images)", "Logistic / MLP / CNN", f"{pc(R['digits_logreg'])} / {pc(D['MLP']['test'])} / {pc(D['CNN']['test'])}; CNN uses {D['MLP']['params']/D['CNN']['params']:.0f}× fewer parameters", "CNN: same accuracy, far fewer weights; shifts need augmentation"],
           [f"Remember first item (length {Ts[4]})", "RNN / GRU / LSTM / attention", f"{S_['RNN'][4]*100:.0f}% / {S_['GRU'][4]*100:.0f}% / {S_['LSTM'][4]*100:.0f}% / {S_['Attention'][4]*100:.0f}% (chance 17%)", "LSTM gates and attention kept long memory; our GRU did not (settings matter)"],
           ["Compress digits to 8 numbers", "PCA / autoencoder", f"MSE {R['pca8_mse']:.4f} / {R['ae_mse']:.4f}", "Non-linear compression can beat linear"]], [.2, .22, .34, .24]), SP(6),
      H2("Which architecture should I use?"),
      tbl([["Your data / task", "Start with", "Why", "Chapter"],
           ["Small table (under ~100k rows)", "Gradient boosting or forest first; a small MLP as a challenger", "Faster, often more accurate, easier to explain", "ML Simplified"],
           ["Large table with many categories", "MLP with embeddings", "Learns category similarity", "3, 13"],
           ["Images", "CNN, preferably a pre-trained ResNet / EfficientNet (fine-tune)", "Weight sharing; transfer learning", "9-10"],
           ["Short time series / sensors", "LSTM or GRU; compare with simple baselines and boosting", "Handles order and memory", "11-12"],
           ["Text, code, long sequences", "Transformer (use a pre-trained one)", "Parallel, long-range attention", "13-14"],
           ["Create images / audio / text", "Diffusion, autoregressive transformer; GAN for narrow sharp tasks", "State of the art generators", "15"],
           ["Unusual or tiny data", "Classic ML first; augment; transfer learn", "Deep nets are data-hungry", "7, 10"]], [.25, .33, .3, .12]), SP(6),
      H2("Cost of going deeper"),
      tbl([["You gain", "You pay"], ["Learned features, top accuracy on images, audio, text", "More data, GPUs, time and energy"],
           ["One flexible toolkit for many data types", "Harder to explain, test and debug; more ways to overfit"]], [.5, .5], bold_first=False), SP(6),
      callout("remember", "The best practitioners start with the simplest model that could work, measure honestly on held-out data, and only then add depth. Do not use a transformer when a spreadsheet formula, or gradient boosting, answers the question."), SP(5),
      callout("think", "A bank wants to predict loan defaults from 30 columns and 50,000 customers. Based on this guide, what would you try first, and what would make you reach for a neural network?"),
      PageBreak()]

# ---------------- 18 wrap-up ----------------
S += chapter(18, CH[17], "a one-page recap, a glossary of the key terms, and a short quiz.")
S += [H2("Cheat sheet"),
      tbl([["Architecture", "Best for", "Core idea", "Typical weakness"],
           ["MLP", "Tables, small tasks, building block", "Stacked dense layers + non-linear activations", "Ignores structure; overfits small data"],
           ["CNN", "Images, audio spectrograms", "Sliding shared filters + pooling", "Not rotation/scale invariant without augmentation"],
           ["RNN", "Short sequences", "Hidden state passed along time", "Vanishing gradients; sequential"],
           ["LSTM / GRU", "Longer sequences", "Gates protect memory", "Still sequential and slow; limited context"],
           ["Transformer", "Text, code, vision, almost everything at scale", "Self-attention in parallel", "Cost grows with length²; data and compute hungry"],
           ["Autoencoder / VAE", "Compression, anomaly detection", "Compress then rebuild", "Blurry samples"],
           ["GAN / Diffusion", "Generating images and media", "Competition / step-by-step denoising", "Unstable (GAN) / slow (diffusion)"]], [.17, .26, .31, .26]), SP(4),
      H2("Glossary")]
gl = [("Neuron", "weighted sum + bias + activation"), ("Layer", "a group of neurons working side by side"), ("Activation", "the non-linear bend (ReLU, sigmoid...)"), ("Forward pass", "input → prediction"),
      ("Loss", "one number for how wrong the network is"), ("Backpropagation", "chain rule to get every weight's gradient"), ("Gradient descent", "step against the gradient"), ("Epoch", "one pass over the training data"),
      ("Mini-batch", "a small group of examples per step"), ("Adam", "adaptive-step optimiser, the usual default"), ("Dropout", "randomly switch off neurons while training"), ("Overfitting", "memorising training data"),
      ("Vanishing gradient", "signal shrinking toward early layers"), ("Convolution", "a filter sliding over the input"), ("Pooling", "shrink a feature map"), ("Hidden state", "an RNN's running summary"),
      ("Gate", "a 0-1 valve that controls information"), ("Embedding", "learned vector for a word or category"), ("Attention", "weighted look at all positions"), ("Transfer learning", "reuse a pre-trained network")]
half = (len(gl) + 1) // 2; g_rows = []
for i in range(half):
    l = gl[i]; r = gl[i + half]; g_rows.append([f"<b>{l[0]}</b>: {l[1]}", f"<b>{r[0]}</b>: {r[1]}"])
gt = Table([[Paragraph(a, ParagraphStyle("g", parent=cell, fontSize=7.3, leading=9.4)), Paragraph(b, ParagraphStyle("g2", parent=cell, fontSize=7.3, leading=9.4))] for a, b in g_rows], colWidths=[CW / 2] * 2)
gt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), .4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
S += [gt, SP(3), H2("Quiz (answers below)"),
      P("<b>1.</b> Why do networks need non-linear activations? &nbsp; <b>2.</b> What does backpropagation compute? &nbsp; <b>3.</b> Name two fixes for vanishing gradients. &nbsp; <b>4.</b> Why does a CNN need far fewer parameters than an MLP on images? &nbsp; "
        "<b>5.</b> Training loss keeps falling but validation loss rises: what is happening and what can you do? &nbsp; <b>6.</b> What problem do LSTM gates solve? &nbsp; <b>7.</b> How does self-attention connect distant words? &nbsp; <b>8.</b> Why call <font face='DVM'>model.eval()</font> before predicting?", ParagraphStyle("q", parent=body, fontSize=7.8, leading=10.6)),
      P("<b>Answers:</b> 1) Without them, stacked layers collapse into one linear map. 2) The gradient of the loss with respect to every weight. 3) ReLU-type activations, He/Xavier initialisation, batch norm, residual connections, LSTM gates. "
        "4) Weight sharing: one small filter is reused at every position. 5) Overfitting: early stopping, dropout, weight decay, augmentation, more data. 6) They keep a protected memory so gradients survive many steps. "
        "7) Every position scores every other directly, in a single step. 8) It turns off dropout and fixes batch-norm statistics.", ParagraphStyle("a", parent=body, fontSize=7.2, leading=9.6, textColor=GREEN)), SP(3),
      callout("remember", "Deep learning in one sentence: <b>stack simple neurons into layers, learn their weights by backpropagation on lots of data, and protect against overfitting with honest validation.</b> You now have the map: from here, build something small and run it.")]

doc = BaseDocTemplate(B + "DeepLearning_Simplified_Pusuluri.pdf", pagesize=letter, leftMargin=LM, rightMargin=RM, topMargin=0.72 * inch, bottomMargin=0.62 * inch,
                      title="Deep Learning Simplified", author="Srinivasa Pusuluri", subject="Neural networks and deep learning explained simply")
fr = Frame(LM, 0.62 * inch, CW, H - 1.36 * inch, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="f")
doc.addPageTemplates([PageTemplate("p", [fr], onPage=lambda c, d: cover(c, d) if c.getPageNumber() == 1 else later(c, d))])
doc.build(S)
print({str(k): v for k, v in Mark.pages.items()})
